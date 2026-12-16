"""Check Gather's payload, scale bits and untouched rows under ACLGraph."""

import argparse
import ctypes
import fcntl
from pathlib import Path
import re
import subprocess

from bench_int8_int4 import WORLD, sha, write


SLOTS = 384
RANK = 7
OWN_BEGIN = 11
SENTINEL_Q = -128
SENTINEL_S = -19.0


def maps():
    # Dense stripes, discontiguous peers, cross-peer adjacent wire positions
    # and all possible partial payload lengths.
    dense = [p * SLOTS + i for p in range(WORLD) for i in range(80 + p % 7)]
    fragmented = [p * SLOTS + 3 * r + i for r in range(24) for p in range(WORLD)
                  for i in range((p ^ r) % 3 + 1)]
    boundary = list(range(RANK * SLOTS - 3, RANK * SLOTS + 17))
    return dense, fragmented, boundary, [RANK * SLOTS + 91], []


def check_device(args):
    import torch
    import torch_npu  # noqa: F401

    torch.npu.set_device(args.device)
    dev = torch.device(f"npu:{args.device}")
    stream = torch.npu.Stream(device=dev)
    torch.npu.set_stream(stream)
    a = ctypes.CDLL(str(args.control)).liquid_move
    b = ctypes.CDLL(str(args.candidate)).liquid_gather_mte
    for fn, ints in ((a, 6), (b, 4)):
        fn.argtypes = [ctypes.c_void_p] * 9 + [ctypes.c_int] * ints
        fn.restype = None

    result = []
    for width, local in ((3840, 24), (4096, 40)):
        experts = WORLD * local
        inbox_rows = WORLD * SLOTS
        inbox_offset = 4096 + WORLD * experts * 4
        lengths = [len(m) for m in maps()]
        capacity = max(lengths) + 32
        rng = torch.Generator().manual_seed(20261216 + width)
        wire_q = torch.randint(-127, 128, (inbox_rows, width), dtype=torch.int8, generator=rng)
        self_q = torch.randint(-127, 128, (SLOTS, width), dtype=torch.int8, generator=rng)
        wire_s = torch.arange(inbox_rows, dtype=torch.float32) * 0.001 + 0.125
        self_s = torch.arange(SLOTS, dtype=torch.float32) * 0.001 + 8.0
        base = torch.empty(inbox_offset + inbox_rows * (width + 4), dtype=torch.uint8, device=dev)
        base[inbox_offset:inbox_offset + inbox_rows * width].copy_(wire_q.flatten().view(torch.uint8))
        base[inbox_offset + inbox_rows * width:].copy_(wire_s.view(torch.uint8))
        self_codes, self_scales = self_q.to(dev), self_s.to(dev)
        ends_cpu = torch.full((experts,), SLOTS, dtype=torch.int32)
        ends_cpu[:RANK * local] = OWN_BEGIN
        ends = ends_cpu.to(dev)
        indices = torch.empty(capacity, dtype=torch.int32, device=dev)
        groups = torch.empty(local, dtype=torch.int64, device=dev)
        codes = [torch.empty((capacity, width), dtype=torch.int8, device=dev) for _ in range(2)]
        scales = [torch.empty(capacity, dtype=torch.float32, device=dev) for _ in range(2)]
        wire = (RANK, SLOTS, width, local)

        def apply(i):
            argv = (stream.npu_stream, base.data_ptr(), self_codes.data_ptr(), self_scales.data_ptr(),
                    codes[i].data_ptr(), scales[i].data_ptr(), ends.data_ptr(), groups.data_ptr(),
                    indices.data_ptr(), *wire)
            if i == 0:
                a(*argv, 0, 0)
            else:
                b(*argv)

        def update(m):
            n = len(m)
            indices.fill_(-1)
            if n:
                indices[:n].copy_(torch.tensor(m, dtype=torch.int32))
            groups.fill_(n)

        update(maps()[0])
        graphs = []
        for i in range(2):
            apply(i)
            stream.synchronize()
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph, stream=stream):
                apply(i)
            graphs.append(graph)

        for m in (*maps(), maps()[0]):
            n = len(m)
            update(m)
            mapping = torch.tensor(m, dtype=torch.long)
            own = mapping // SLOTS == RANK
            self_rows = OWN_BEGIN + mapping[own] % SLOTS
            expected_q, expected_s = wire_q[mapping], wire_s[mapping]
            expected_q[own] = self_q[self_rows]
            expected_s[own] = self_s[self_rows]
            for i, (q, s, graph) in enumerate(zip(codes, scales, graphs, strict=True)):
                q.fill_(SENTINEL_Q)
                s.fill_(SENTINEL_S)
                graph.replay()
                qh, sh = q.cpu(), s.cpu()
                assert torch.equal(qh[:n], expected_q), (i, width, n, "q")
                assert torch.equal(sh[:n].view(torch.int32), expected_s.view(torch.int32)), (i, width, n, "scale")
                assert (qh[n:] == SENTINEL_Q).all() and (sh[n:] == SENTINEL_S).all(), (i, width, n, "tail")
            result.append(dict(width=width, rows=n, self_rows=int(own.sum()), untouched=capacity - n))
        del graphs
    write(args.output / "result.json", dict(probes=result, control_sha256=sha(args.control),
          candidate_sha256=sha(args.candidate), test_sha256=sha(__file__)))
    print(f"Gather Q, FP32 scale bits and untouched rows matched in {len(result)} paired replays")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("output", "control", "candidate", "lock"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--device", type=int, choices=range(WORLD), default=0)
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
