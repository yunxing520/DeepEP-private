"""Check full-K Liquid GMM INT32 dots and changing device prefixes."""

import argparse
import ctypes
import fcntl
from pathlib import Path
import re
import subprocess

from bench_int8_int4 import WORLD, sha, write


COUNT_PATTERNS = ((0, 3, 259, 0, 17, 513, 1, 5), (1, 0, 0, 21, 0, 0, 257, 0), (0,) * 8)
CASES = (("fc1", 3840), ("fc1", 4096), ("fc2", 1280), ("fc2", 1536))
SENTINEL = 0x60001000


def fixture(layer, k):
    import numpy as np
    import torch
    from deep_ep_experimental.megamoe.int4_weights import IntWeightSpec, _pack

    rng = np.random.default_rng(20261216 + k)
    experts, n = len(COUNT_PATTERNS[0]), 1024
    packed = rng.integers(0, 256, (experts, n, k // 2), dtype=np.uint8)
    step = rng.integers(2, 16, (experts, n, k // 256), dtype=np.uint8)
    offset = rng.integers(9, 30, step.shape, dtype=np.uint8)
    data = rng.integers(-127, 128, (max(map(sum, COUNT_PATTERNS)), k), dtype=np.int8)
    raw = tuple(torch.from_numpy(a) for a in (packed, np.ones(packed.shape[:2], np.float32), step, offset))
    gate = layer == "fc1"
    weight = _pack(raw, IntWeightSpec.liquid256(0, layer), gate_up=gate, smooth=torch.ones(k))

    # Recover from the input nibbles, independently of the device tile layout.
    logical = np.empty((experts, n, k), dtype=np.int16)
    logical[..., ::2] = packed & 15
    logical[..., 1::2] = packed >> 4
    logical = (logical.reshape(experts, n, k // 256, 256) * step[..., None] + offset[..., None] - 128)
    order = np.arange(n)
    if gate:
        order = order.reshape(2, -1, 128).transpose(1, 0, 2).reshape(n)
    physical = logical.reshape(experts, n, k)[:, order, :]
    expected = []
    for counts in COUNT_PATTERNS:
        result = np.full((data.shape[0], n), SENTINEL, dtype=np.int32)
        begin = 0
        for expert, count in enumerate(counts):
            if count:
                end = begin + count
                # FP64 is exact for these integer products and all K partial sums.
                result[begin:end] = data[begin:end].astype(np.float64) @ physical[expert].T.astype(np.float64)
                begin = end
        expected.append(result)
    return torch.from_numpy(data), weight, expected


def launcher(path):
    lib = ctypes.CDLL(str(path))
    func = lib.liquid_gmm
    func.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_int] * 3
    func.restype = None
    return func


def check_device(args):
    import numpy as np
    import torch
    import torch_npu  # noqa: F401

    torch.npu.set_device(args.rank)
    dev = torch.device(f"npu:{args.rank}")
    # This standalone process owns the stream for input copies, launches and replay.
    stream = torch.npu.Stream(device=dev)
    torch.npu.set_stream(stream)
    variants = {"tile": launcher(args.control), "prefetch": launcher(args.candidate)}
    report = []
    for layer, k in CASES:
        data, weight, expected = fixture(layer, k)
        x = data.to(dev)
        w, p = weight.tiles.to(dev), weight.params.to(dev)
        experts, nb, kb = w.shape[:3]
        prefixes = torch.empty(experts, device=dev, dtype=torch.int64)
        output = torch.empty(x.size(0), nb * 256, device=dev, dtype=torch.int32)
        ends = [torch.tensor(counts, dtype=torch.int64, device=dev).cumsum(0) for counts in COUNT_PATTERNS]
        for name, gmm in variants.items():
            def call():
                gmm(stream.npu_stream, x.data_ptr(), w.data_ptr(), p.data_ptr(), prefixes.data_ptr(),
                    output.data_ptr(), experts, nb * 256, kb * 256)

            prefixes.copy_(ends[0])
            call()
            stream.synchronize()
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph, stream=stream):
                call()
            for index in (0, 1, 2, 0):
                prefixes.copy_(ends[index])
                output.fill_(SENTINEL)
                graph.replay()
                got = output.cpu().numpy()
                mismatch = np.argwhere(got != expected[index])
                count = COUNT_PATTERNS[index]
                record = dict(layer=layer, k=k, n=nb * 256, variant=name, m=list(count))
                if mismatch.size:
                    row, col = map(int, mismatch[0])
                    record.update(row=row, col=col, got=int(got[row, col]), expected=int(expected[index][row, col]))
                    write(args.output / "mismatch.json", record)
                    raise RuntimeError(f"INT32 dot mismatch: {record}")
                report.append(dict(record, dot_values=sum(count) * nb * 256, sentinel_rows=x.size(0) - sum(count)))
            del graph
    write(args.output / "result.json", dict(
        rank=args.rank, probes=report, control_sha256=sha(args.control), candidate_sha256=sha(args.candidate),
        test_sha256=sha(__file__),
    ))
    print(f"INT32 and unwritten rows match for {len(report)} graph replays")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--control", type=Path)
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--lock", type=Path)
    parser.add_argument("--rank", type=int, choices=range(WORLD), default=0)
    args = parser.parse_args()
    if not any((args.control, args.candidate, args.lock)):
        args.output.mkdir(parents=True, exist_ok=False)
        checks = []
        for layer, k in CASES:
            x, packed, expected = fixture(layer, k)
            assert packed.tiles.shape[2] == k // 256
            assert all(r.shape == (x.size(0), 1024) for r in expected)
            assert (expected[-1] == SENTINEL).all()
            assert (expected[1][:sum(COUNT_PATTERNS[1])] != SENTINEL).all()
            checks.append(dict(layer=layer, k=k, columns=1024, counts=COUNT_PATTERNS))
        write(args.output / "fixtures.json", dict(probes=checks))
        return 0
    if not all((args.control, args.candidate, args.lock)):
        parser.error("device probes require --control, --candidate and the shared --lock")

    with args.lock.open("r+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return 75
        smi = subprocess.check_output(["npu-smi", "info"], text=True)
        if (len(re.findall(r"No running processes found in NPU [0-9]+", smi)) != WORLD
                or len(re.findall(r"Ascend950PR +\| OK", smi)) != WORLD):
            return 75
        args.output.mkdir(parents=True, exist_ok=False)
        (args.output / "npu-before.log").write_text(smi)
        check_device(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
