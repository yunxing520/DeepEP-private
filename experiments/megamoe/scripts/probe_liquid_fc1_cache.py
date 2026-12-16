"""Check exact FC1 q and scale, and untouched rows under changing graph prefixes."""

import argparse
import ctypes
import fcntl
from pathlib import Path
import re
import subprocess

from bench_int8_int4 import WORLD, sha, write


WIDTHS = (1280, 1536, 1024)  # Last width exercises the host fallback.
COUNTS = ((0, 1, 0, 256, 0, 191, 2, 63), (1, 0, 0, 0, 0, 0, 0, 0), (0,) * 8)
SENTINEL = -128
SCALE_SENTINEL = -32.0


def fixture(width, device):
    import torch

    experts, rows = len(COUNTS[0]), max(map(sum, COUNTS)) + 16
    rng = torch.Generator().manual_seed(20261216 + width)
    dot = torch.randint(-(1 << 17), 1 << 17, (rows, width * 2), dtype=torch.int32, generator=rng)
    channels = torch.rand(experts, width * 2, generator=rng) * 0.025 + 0.002
    row_scales = torch.rand(rows, generator=rng) * 0.008 + 0.001
    smooth = torch.rand(width, generator=rng) * 3 + 0.25
    # Saturated sigmoid, then exact +/-2.5 and +/-3.5 INT8 ties.
    dot[0].zero_()
    dot[0, :5] = 32
    dot[0, 128:133] = torch.tensor([1, 1, 1, -1, -1], dtype=torch.int32)
    channels[:, :5] = channels[:, 128:133] = 1
    row_scales[0] = 1
    smooth[:5] = torch.tensor([127, 2.5, 3.5, 2.5, 3.5]) / 32
    dot[1].zero_()
    # Halfway between two BF16 numbers in the Gate/Up dequantization.
    dot[2, :2] = torch.tensor([257, -257], dtype=torch.int32)
    dot[2, 128:130] = torch.tensor([259, -259], dtype=torch.int32)
    row_scales[2] = 1
    return tuple(t.to(device) for t in (dot, channels, row_scales, smooth))


def launcher(path, *, cached):
    lib = ctypes.CDLL(str(path))
    fn = lib.liquid_epilogue_cached_fc1 if cached else lib.liquid_epilogue
    fn.argtypes = [ctypes.c_void_p] * 9 + [ctypes.c_int] * (2 if cached else 3)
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
    variants = (launcher(args.control, cached=False), launcher(args.candidate, cached=True))
    report = []
    for width in WIDTHS:
        dot, channels, row_scales, smooth = fixture(width, dev)
        rows = dot.size(0)
        ends = torch.empty(len(COUNTS[0]), device=dev, dtype=torch.int64)
        ids = torch.empty(rows, device=dev, dtype=torch.int32)
        codes = [torch.empty((rows, width), device=dev, dtype=torch.int8) for _ in variants]
        scales = [torch.empty(rows, device=dev, dtype=torch.float32) for _ in variants]
        patterns = []
        for counts in COUNTS:
            counts = torch.tensor(counts, dtype=torch.int64)
            expert_ids = torch.arange(len(counts), dtype=torch.int32).repeat_interleave(counts)
            patterns.append((counts.cumsum(0).to(dev), expert_ids.to(dev)))

        def apply(index):
            variants[index](
                stream.npu_stream, dot.data_ptr(), channels.data_ptr(), row_scales.data_ptr(),
                ids.data_ptr(), ends.data_ptr(), smooth.data_ptr(), codes[index].data_ptr(), scales[index].data_ptr(),
                len(COUNTS[0]), width, *((1,) if index == 0 else ()),
            )

        def replay_prefix(index):
            prefix, expert = patterns[index]
            ends.copy_(prefix)
            ids.fill_(-1)
            ids[:expert.numel()].copy_(expert)

        replay_prefix(0)
        graphs = []
        for index in range(len(variants)):
            apply(index)
            stream.synchronize()
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph, stream=stream):
                apply(index)
            graphs.append(graph)

        for prefix_index in (0, 1, 2, 0):
            active = sum(COUNTS[prefix_index])
            replay_prefix(prefix_index)
            for graph, q, s in zip(graphs, codes, scales, strict=True):
                q.fill_(SENTINEL)
                s.fill_(SCALE_SENTINEL)
                graph.replay()
            qs, ss = [q.cpu() for q in codes], [s.cpu().view(torch.int32) for s in scales]
            record = dict(width=width, counts=COUNTS[prefix_index], tested_codes=active * width,
                          tested_scales=active, sentinel_rows=rows - active)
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
                raise RuntimeError(f"FC1 quantization differs: {record}")
            assert (qs[0][active:] == SENTINEL).all()
            assert (ss[0].view(torch.float32)[active:] == SCALE_SENTINEL).all()
            if active:
                assert qs[0][0, :5].tolist() == [127, 2, 4, -2, -4]
                assert ss[0].view(torch.float32)[0] == 1
            if active > 1:
                assert (qs[0][1] == 0).all() and ss[0].view(torch.float32)[1] > 0
            report.append(record)
        del graphs

    write(args.output / "result.json", dict(
        rank=args.rank, probes=report, control_sha256=sha(args.control), candidate_sha256=sha(args.candidate),
        test_sha256=sha(__file__),
    ))
    print(f"FC1 codes, scale bits and untouched rows match for {len(report)} paired graph replays")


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
