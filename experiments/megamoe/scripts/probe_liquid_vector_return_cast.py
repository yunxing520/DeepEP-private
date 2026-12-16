"""Compare the two vector FC2 encoders on exact q and scale bits."""

import argparse
import ctypes
import fcntl
from pathlib import Path
import re
import subprocess

from bench_int8_int4 import WORLD, sha, write


WIDTHS = (3840, 4096)
COUNTS = ((0, 3, 0, 256, 0, 3, 245, 14), (0, 0, 0, 0, 0, 1, 0, 0), (0,) * 8)
Q_SENTINEL = -128
S_SENTINEL = -32.0


def fixture(width):
    import torch

    experts, rows = len(COUNTS[0]), max(map(sum, COUNTS)) + 16
    rng = torch.Generator().manual_seed(20261216 + width)
    dot = torch.randint(-(1 << 17), 1 << 17, (rows, width), dtype=torch.int32, generator=rng)
    channels = torch.rand(experts, width, generator=rng) * 0.025 + 0.002
    row_scales = torch.rand(rows, generator=rng) * 0.008 + 0.001
    cols = (0, 1, 2047, 2048, width - 2, width - 1)
    dot[:2].zero_()
    dot[0, cols] = torch.tensor([254, 5, 7, -5, -7, -254], dtype=torch.int32)
    channels[:, cols] = 0.5
    row_scales[:2] = 1
    return (dot, channels, row_scales), cols, torch.randperm(rows, generator=rng, dtype=torch.int32)


def launcher(path):
    fn = ctypes.CDLL(str(path)).liquid_epilogue_vector_return
    fn.argtypes = [ctypes.c_void_p] * 9 + [ctypes.c_int] * 2
    fn.restype = None
    return fn


def check_device(args):
    import torch
    import torch_npu  # noqa: F401

    torch.npu.set_device(args.rank)
    dev = torch.device(f"npu:{args.rank}")
    # This standalone process owns the stream for input copies, launches and replay.
    stream = torch.npu.Stream(device=dev)
    torch.npu.set_stream(stream)
    variants = [launcher(path) for path in (args.control, args.candidate)]
    results = []
    for width in WIDTHS:
        (dot, chans, row_scales), cols, dst = fixture(width)
        dot, chans, row_scales = (t.to(dev) for t in (dot, chans, row_scales))
        rows = dot.shape[0]
        ends = torch.empty(len(COUNTS[0]), device=dev, dtype=torch.int64)
        ids = torch.empty(rows, device=dev, dtype=torch.int32)
        maps = [dst.roll(17 * index) for index in range(len(COUNTS))]
        destinations = torch.empty_like(dst, device=dev)
        codes = [torch.empty((rows, width), device=dev, dtype=torch.int8) for _ in variants]
        scales = [torch.empty(rows, device=dev, dtype=torch.float32) for _ in variants]

        def set_prefix(index):
            counts = torch.tensor(COUNTS[index], dtype=torch.int64)
            groups = torch.arange(len(counts), dtype=torch.int32).repeat_interleave(counts)
            ends.copy_(counts.cumsum(0).to(dev))
            ids.fill_(-1)
            ids[:groups.numel()].copy_(groups.to(dev))
            destinations.copy_(maps[index].to(dev))

        def apply(index):
            variants[index](
                stream.npu_stream, dot.data_ptr(), chans.data_ptr(), row_scales.data_ptr(),
                ids.data_ptr(), ends.data_ptr(), destinations.data_ptr(), codes[index].data_ptr(),
                scales[index].data_ptr(), len(COUNTS[0]), width,
            )

        set_prefix(0)
        graphs = []
        for index in range(len(variants)):
            apply(index)
            stream.synchronize()
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph, stream=stream):
                apply(index)
            graphs.append(graph)

        for prefix in (0, 1, 2, 0):
            active = sum(COUNTS[prefix])
            set_prefix(prefix)
            for graph, q, s in zip(graphs, codes, scales, strict=True):
                q.fill_(Q_SENTINEL)
                s.fill_(S_SENTINEL)
                graph.replay()
            qs, ss = [q.cpu() for q in codes], [s.cpu().view(torch.int32) for s in scales]
            record = dict(width=width, counts=COUNTS[prefix], codes=active * width, scales=active,
                          unwritten_rows=rows - active)
            if not torch.equal(qs[0], qs[1]) or not torch.equal(ss[0], ss[1]):
                qbad = (qs[0] != qs[1]).nonzero()
                sbad = (ss[0] != ss[1]).nonzero()
                if qbad.numel():
                    r, c = qbad[0].tolist()
                    record.update(code_mismatch=[r, c, int(qs[0][r, c]), int(qs[1][r, c])])
                if sbad.numel():
                    r = int(sbad[0, 0])
                    record.update(scale_bits_mismatch=[r, int(ss[0][r]), int(ss[1][r])])
                write(args.output / "mismatch.json", record)
                raise RuntimeError(f"FC2 vector cast changed output: {record}")
            unseen = maps[prefix][active:].long()
            assert (qs[0][unseen] == Q_SENTINEL).all() and (ss[0].view(torch.float32)[unseen] == S_SENTINEL).all()
            if active:
                r = int(maps[prefix][0])
                assert qs[0][r, cols].tolist() == [127, 2, 4, -2, -4, -127]
                assert ss[0].view(torch.float32)[r] == 1
            if active > 1:
                r = int(maps[prefix][1])
                assert (qs[0][r] == 0).all() and ss[0].view(torch.float32)[r] > 0
            results.append(record)
        del graphs
    write(args.output / "result.json", dict(
        rank=args.rank, probes=results, control_sha256=sha(args.control), candidate_sha256=sha(args.candidate),
        test_sha256=sha(__file__),
    ))
    print(f"FC2 INT8 codes, FP32 scale bits and untouched rows matched in {len(results)} paired replays")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--control", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--lock", type=Path, required=True)
    parser.add_argument("--rank", type=int, choices=range(WORLD), default=0)
    args = parser.parse_args()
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
