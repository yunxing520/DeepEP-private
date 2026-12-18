"""Isolate both LiquidQuant weight decodes and predecoded grouped GMMs.

Single rank diagnostic using the complete EP16 route matrix. No communication,
epilogue, or formal ABBA samples. Run from the shared tmp directory.
"""

import argparse
import fcntl
from pathlib import Path
import re
import subprocess

from bench_int8_int4 import (
    ROUTE_SEED, SHAPES, TOPK, WORLD, build_weights, digest, sample_graph, sha, write,
)


def projection_groups(routes, rank, local, torch):
    total = routes.size(0) * local
    slots = routes.flatten().long()
    counts = torch.bincount(slots[(slots >= 0) & (slots < total)], minlength=total)
    return counts[rank * local:(rank + 1) * local].cumsum(0)


def sample_rows(ends):
    rows = []
    lo = 0
    for expert, hi in enumerate(ends):
        if hi > lo:
            rows.append((expert, lo))
            if hi - lo > 1:
                rows.append((expert, hi - 1))
        lo = hi
    return rows


def routes_and_groups(case, bs, rank, hot, torch):
    from moe_comm_bench import routing

    local = SHAPES[case][2]
    routes = routing.make_ref_balanced_expert_ids(bs, WORLD, WORLD * local, TOPK, ROUTE_SEED, hot)
    return routes, projection_groups(routes, rank, local, torch)


def time_stage(fn, stream, torch):
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=stream):
        result = fn()
    for _ in range(4):
        graph.replay()
    stream.synchronize()
    us = sample_graph(graph, stream, lambda: None, lambda _: None, torch)
    if min(us) <= 0 or not all(0 < t < float("inf") for t in us):
        raise RuntimeError(f"Invalid stage times: {us}")
    return us, result


def run(args):
    import numpy as np
    import torch
    import torch_npu
    from deep_ep_experimental import megamoe
    from deep_ep_experimental.megamoe.int4_native import LiquidKernels

    h, i, local = SHAPES[args.case]
    torch.set_num_threads(1)
    torch.npu.set_device(args.rank)
    device = torch.device(f"npu:{args.rank}")
    routes, host_ends = routes_and_groups(args.case, args.bs, args.rank, args.hot_multiplier_x2, torch)
    rows = WORLD * TOPK * args.bs  # Same padded gather extent as UrmaPlan.run.
    selected = sample_rows(host_ends.tolist())
    if not selected or host_ends[-1].item() > rows:
        raise RuntimeError("Invalid grouped row bounds")
    args.schedule = "urma"
    weights, hashes = build_weights(args, args.rank, h, i, local, torch, np, megamoe)
    kernels = LiquidKernels(urma=True)
    stream = torch.npu.Stream(device=device)
    stream.wait_stream(torch.npu.current_stream(device))
    matrix = q = dot = None
    write(args.output / "manifest.json", dict(
        case=args.case, bs=args.bs, rank=args.rank, hot=args.hot_multiplier_x2,
        route_sha256=digest(routes), weight_sha256=hashes, padded_rows=rows,
        expert_ends=host_ends.tolist(), device=torch.npu.get_device_name(device),
        kernel_sha256=sha(kernels.lib._name), driver_sha256=sha(__file__),
        torch=torch.__version__, torch_npu=torch_npu.__version__,
        scope="isolated_synthetic_single_rank_warm_graph",
    ))
    with torch.npu.stream(stream):
        ends = host_ends.to(device)
        for index, (name, weight, width) in enumerate((("w1", weights.w1, h), ("w2", weights.w2, i))):
            rng = np.random.default_rng(20261216 + args.rank * 2 + index)
            q = torch.from_numpy(rng.integers(-127, 128, size=(rows, width), dtype=np.int8)).to(device)
            decode_us, matrix = time_stage(lambda: kernels.decode(weight), stream, torch)
            write(args.output / f"{name}-decode.json", {"samples_us": decode_us})
            transposed = matrix.transpose(1, 2)

            def gmm():
                return torch_npu.npu_grouped_matmul(
                    [q], [transposed], group_list=ends, split_item=3, group_type=0,
                    output_dtype=torch.int32,
                )[0]

            gmm_us, dot = time_stage(gmm, stream, torch)
            if dot.dtype != torch.int32:
                raise RuntimeError(f"{name}: expected INT32 output, got {dot.dtype}")
            # Check expert ownership and full K at group edges on the host.
            # This checks GMM against the predecoded operand, not decode accuracy.
            for expert, row in selected:
                expected = q[row].cpu().long() @ matrix[expert, :4].cpu().long().T
                if not torch.equal(dot[row, :4].cpu().long(), expected):
                    raise RuntimeError(f"{name}: INT32 mismatch at expert {expert}, row {row}")
            write(args.output / f"{name}-gmm.json", {"samples_us": gmm_us, "checked_rows": len(selected)})
            del transposed, matrix, q, dot
    write(args.output / "completed.json", {"success": True})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", required=True, choices=SHAPES)
    parser.add_argument("--bs", required=True, type=int, choices=range(448, 513), metavar="448..512")
    parser.add_argument("--rank", type=int, default=0, choices=range(WORLD), metavar="0..15")
    parser.add_argument("--hot-multiplier-x2", type=int, choices=(2, 4), default=2)
    parser.add_argument("--lock", type=Path, required=True, help="Shared run-ep16 lock file")
    parser.add_argument("--output", type=Path, required=True, help="New directory for this diagnostic")
    args = parser.parse_args()
    try:
        lock = args.lock.open("r+")
        with lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                print("Active phase1-v10 EP16 run")
                return 75
            args.output.mkdir(parents=True, exist_ok=False)
            smi = subprocess.check_output(["npu-smi", "info"], text=True)
            (args.output / "npu-before.log").write_text(smi)
            if (len(re.findall(r"No running processes found in NPU [0-9]+", smi)) != WORLD
                    or len(re.findall(r"Ascend950PR +\| OK", smi)) != WORLD):
                print(f"EP16 unavailable; see {args.output / 'npu-before.log'}")
                return 75
            run(args)
    except FileNotFoundError as error:
        parser.exit(1, f"{error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
