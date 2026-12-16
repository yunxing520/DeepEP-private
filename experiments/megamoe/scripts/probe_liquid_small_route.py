"""Verify exact route metadata and in-place route changes on ACLGraph replay."""

import argparse
import ctypes
import fcntl
from pathlib import Path
import re
import subprocess

from bench_int8_int4 import sha, write


def rows(experts, slots, bits):
    return {
        "all-mask": [-1] * slots,
        "one-expert": [experts - 1] * slots,
        "mixed": [
            (3, -1, experts - 1, 3, 0, experts, -(1 << (bits - 1)),
             (1 << (bits - 1)) - 1, 1 << 32 if bits == 64 else 0)[i % 9]
            for i in range(slots)
        ],
        "shuffled": [(i * 157 + 9) % experts for i in reversed(range(slots))],
    }


def expected_metadata(values, experts):
    valid = lambda value: 0 <= value < experts
    permutation = sorted(range(len(values)), key=lambda i: values[i] if valid(values[i]) else experts)
    ends = [sum(0 <= value <= e for value in values) for e in range(experts)]
    return permutation, ends


def run_device(args):
    import torch
    import torch_npu  # noqa: F401

    lib = ctypes.CDLL(str(args.library))
    route = lib.liquid_small_route
    route.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 3
    route.restype = None
    torch.npu.set_device(0)
    device = torch.device("npu:0")
    # This standalone process owns the stream for input copies, launches and replay.
    stream = torch.npu.Stream(device=device)
    torch.npu.set_stream(stream)
    results = []
    for experts in (384, 640):
        for bs in (1, 3, 5, 10):
            slots = bs * 8
            for dtype in (torch.int32, torch.int64):
                metadata = rows(experts, slots, torch.iinfo(dtype).bits)
                inputs = {name: torch.tensor(values, dtype=dtype, device=device)
                          for name, values in metadata.items()}
                ids = torch.empty_like(inputs["all-mask"])
                permutation = torch.empty(slots, dtype=torch.int32, device=device)
                ends = torch.empty(experts, dtype=torch.int32, device=device)

                def call():
                    route(stream.npu_stream, ids.data_ptr(), permutation.data_ptr(), ends.data_ptr(),
                          slots, experts, dtype == torch.int64)

                def check(name, mode):
                    target_perm, target_ends = expected_metadata(metadata[name], experts)
                    got_perm, got_ends = permutation.cpu().tolist(), ends.cpu().tolist()
                    record = dict(experts=experts, bs=bs, dtype=str(dtype), route=name, mode=mode)
                    if (got_perm, got_ends) != (target_perm, target_ends):
                        write(args.output / "mismatch.json", dict(
                            record, permutation=got_perm, ends=got_ends,
                            expected_permutation=target_perm, expected_ends=target_ends,
                        ))
                        raise AssertionError(f"Route metadata mismatch: {record}")
                    results.append(record)

                ids.copy_(inputs["mixed"])
                call()
                check("mixed", "eager")
                stream.synchronize()
                graph = torch.npu.NPUGraph()
                with torch.npu.graph(graph, stream=stream):
                    call()
                for name, src in inputs.items():
                    ids.copy_(src)
                    permutation.fill_(-9)
                    ends.fill_(-9)
                    graph.replay()
                    check(name, "aclgraph")
                del graph
    write(args.output / "result.json", dict(candidate_sha256=sha(args.library), tests=results))
    print(f"{len(results)} eager/ACLGraph route checks passed", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--lock", type=Path, required=True)
    args = parser.parse_args()
    with args.lock.open("r+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return 75
        smi = subprocess.check_output(["npu-smi", "info"], text=True)
        if (len(re.findall(r"No running processes found in NPU [0-9]+", smi)) != 16
                or len(re.findall(r"Ascend950PR +\| OK", smi)) != 16):
            return 75
        args.output.mkdir(parents=True, exist_ok=False)
        (args.output / "npu-before.log").write_text(smi)
        run_device(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
