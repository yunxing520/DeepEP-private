"""Paired static W4A8 graph replay. Run with torchrun --standalone --nproc-per-node=16."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics

import torch
import torch.distributed as dist
import torch_npu  # noqa: F401

from deep_ep_experimental.megamoe import IntWeightSpec, SymmBuffer, int8_int4_mega_moe, prepare_int8_int4_weights
from liquid_ep16 import SHAPES, balanced_routes, digest, projection, reference


def capture(buf, weights, x, expected, timer):
    y = torch.empty_like(x)
    int8_int4_mega_moe(y, weights, buf, x=x, timer=timer)
    if not torch.equal(y.cpu(), expected):
        raise AssertionError("Eager output differs from CPU Golden")
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        int8_int4_mega_moe(y, weights, buf, x=x, timer=timer)
    return graph, y


def sample(graph, y, expected, warmup, rounds):
    events = [(torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)) for _ in range(rounds)]
    dist.barrier()
    for _ in range(warmup):
        graph.replay()
    for start, stop in events:
        start.record()
        graph.replay()
        stop.record()
    torch.npu.synchronize()
    if not torch.equal(y.cpu(), expected):
        raise AssertionError("Timed graph output differs from CPU Golden")
    return [start.elapsed_time(stop) * 1000 for start, stop in events]


def measure(args, rank, buf, weights, x, ids, expected):
    timer = buf.allocate_timer(bs=args.bs)
    graphs = {"A": capture(buf, weights, x, expected, None), "B": capture(buf, weights, x, expected, timer)}
    windows = []
    for index, arm in enumerate("ABBA" * args.repeats):
        graph, y = graphs[arm]
        if arm == "B":
            timer.zero_()
        y.fill_(float("nan"))
        samples = sample(graph, y, expected, args.warmup, args.rounds)
        if arm == "B":
            # Each kernel overwrites its own slots. Only the final replay is copied.
            timer.cpu().numpy().tofile(args.output / f"window{index:02d}_rank{rank:02d}.bin")
        gathered = [None] * dist.get_world_size()
        dist.all_gather_object(gathered, samples)
        maxima = list(map(max, zip(*gathered, strict=True)))
        if len(maxima) != args.rounds or not all(0 < x < float("inf") for x in maxima):
            raise ValueError("Invalid replay timing")
        windows.append(dict(arm=arm, rank_max_us=maxima, per_rank_us=gathered))
        if rank == 0:
            print(f"{index:02d} {arm} p50={statistics.median(maxima):.3f} us", flush=True)

    checks = [None] * dist.get_world_size()
    dist.all_gather_object(checks, dict(rank=rank, route=digest(ids), output=digest(expected)))
    if rank != 0:
        return
    stats = {}
    for arm in ("A", "B"):
        values = [t for w in windows if w["arm"] == arm for t in w["rank_max_us"]]
        stats[arm] = dict(p50=statistics.median(values),
                          p95=statistics.quantiles(values, n=100, method="inclusive")[94],
                          mean=statistics.mean(values))
    overhead = {k: (stats["B"][k] / stats["A"][k] - 1) * 100 for k in stats["A"]}
    libraries = {}
    for key, kernels in (("A", buf._runtime.kernels), ("B", buf._runtime.trace_kernels)):
        path = Path(kernels.lib._name)
        libraries[key] = dict(library=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    result = dict(case=args.case, bs=args.bs, group_k=weights.w1.spec.group_k, capacity=512, world=16, topk=8, warmup=args.warmup,
                  rounds=args.rounds, clocks_per_us=1000, shape=list(timer.shape), checks=checks,
                  libraries=libraries, statistics_us=stats, overhead_percent=overhead, windows=windows)
    (args.output / "samples.json").write_text(json.dumps(result, indent=2) + "\n")
    print("CPU Golden and replay PASS", stats, overhead, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--case", choices=SHAPES, default="case3")
    parser.add_argument("--bs", type=int, default=448)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--rounds", type=int, default=100)
    parser.add_argument("--repeats", type=int, default=4)
    args = parser.parse_args()
    if args.rounds < 2 or args.repeats < 1 or args.warmup < 1:
        parser.error("Require at least two rounds, one ABBA cycle and one warmup")
    args.output.mkdir(parents=True, exist_ok=True)
    rank = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(rank)
    dist.init_process_group("hccl")
    try:
        if dist.get_world_size() != 16 or dist.get_rank() != rank:
            raise ValueError("Requires single-node EP16")
        h, i, local = SHAPES[args.case]
        w1, ref1 = projection(2 * i, h, local, rank, 100)
        w2, ref2 = projection(h, i, local, rank, 200)
        m1 = 0.5 + torch.arange(h).remainder(13).float() / 16
        m2 = 0.5 + torch.arange(i).remainder(17).float() / 16
        weights = prepare_int8_int4_weights(
            w1, w2, spec1=IntWeightSpec.liquid64(0, "fc1"), spec2=IntWeightSpec.liquid64(0, "fc2"),
            smooth1=m1.npu(), smooth2=m2.npu(),
        )
        buf = SymmBuffer(dist.group.WORLD, 16 * local, 512, 8, h, i, mma_type="int8xint4",
                         quant_spec=weights.spec, schedule="static")
        try:
            buf.prepare(args.bs)
            rng = torch.Generator().manual_seed(20261207 + rank + args.bs)
            x = torch.randn((args.bs, h), generator=rng).bfloat16()
            probs = torch.randn((args.bs, 8), generator=rng) / 8
            ids = balanced_routes(args.bs, rank, local)
            buf.topk_idx[:args.bs].copy_(ids)
            buf.topk_weights[:args.bs].copy_(probs)
            expected = reference(x, ids, probs, m1, m2, ref1, ref2)
            measure(args, rank, buf, weights, x.npu(), ids, expected)
            dist.barrier()
        finally:
            buf.destroy()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
