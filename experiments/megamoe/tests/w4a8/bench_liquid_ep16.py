"""EP16 INT8xINT4 end-to-end timing against the phase-one targets.

torchrun --standalone --nproc-per-node=16 tests/w4a8/bench_liquid_ep16.py --cases case3 case4 --bs 448 512
"""

import argparse
import json
import os
import time

import torch
import torch.distributed as dist
import torch_npu  # noqa: F401

from deep_ep_experimental.megamoe import (
    IntWeightSpec,
    SymmBuffer,
    gate_quant_dispatch,
    int8_int4_mega_moe,
    prepare_int8_int4_weights,
)
from deep_ep_experimental.megamoe.int4_runtime import SHAPES
from liquid_ep16 import balanced_routes, projection, reference

# 2x throughput over the historical FP p50 (see MegaMoE-今日进展-2026-12-15.md).
TARGETS_US = {"case3": {448: 291.42, 512: 295.06}, "case4": {448: 333.90, 512: 348.27}}


def percentile(values, q):
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def summarize(per_rank):
    """per_rank[rank][iteration] in microseconds; one round is as slow as its slowest rank."""
    iterations = len(per_rank[0])
    rounds = [max(samples[i] for samples in per_rank) for i in range(iterations)]
    half = rounds[iterations // 2 :]
    return {
        "rounds": iterations,
        "rank_max_p50_us": percentile(half, 0.5),
        "rank_max_p95_us": percentile(half, 0.95),
        "rank_max_mean_us": sum(half) / len(half),
        "rank_max_min_us": min(half),
        "rank_max_p50_all_us": percentile(rounds, 0.5),
        "rank_max_p95_all_us": percentile(rounds, 0.95),
        "rank_p50_us": [percentile(samples, 0.5) for samples in per_rank],
    }



def profile_replays(graph, directory, iterations, inputs):
    """Profile a few eager forwards on this rank and aggregate device kernels by name.

    Eager mode is used because profiling ACLGraph replays did not complete. Launch gaps show up as
    idle time between kernels; kernel durations are what the breakdown needs.
    """
    import glob
    import json

    from torch.npu.profiler import ProfilerActivity, ProfilerLevel, profile, schedule, tensorboard_trace_handler

    os.makedirs(directory, exist_ok=True)
    with profile(
        activities=[ProfilerActivity.CPU, ProfilerActivity.NPU],
        schedule=schedule(wait=0, warmup=0, active=iterations, repeat=1),
        on_trace_ready=tensorboard_trace_handler(directory),
        profiler_level=ProfilerLevel.Level1,
    ) as prof:
        buf, weights, device_x, y, stats = inputs
        for _ in range(iterations):
            int8_int4_mega_moe(y, weights, buf, x=device_x, cumulative_local_expert_recv_stats=stats)
            prof.step()
    torch.npu.synchronize()
    paths = sorted(glob.glob(os.path.join(directory, "*.json")), key=os.path.getmtime)
    if not paths:
        return None
    totals = {}
    for event in json.load(open(paths[-1])).get("traceEvents", []):
        if event.get("cat", "").lower() != "kernel":
            continue
        name = event["name"]
        count, duration = totals.get(name, (0, 0.0))
        totals[name] = (count + 1, duration + float(event.get("dur", 0.0)))
    table = [
        {"name": name[:120], "count": count // iterations, "us_per_replay": round(duration / iterations, 1)}
        for name, (count, duration) in totals.items()
    ]
    table.sort(key=lambda row: -row["us_per_replay"])
    return {"trace": paths[-1], "kernel_sum_us": round(sum(r["us_per_replay"] for r in table), 1), "kernels": table}


def prepare_case(name, rank):
    h, i, local = SHAPES[name]
    w1, ref1 = projection(2 * i, h, local, rank, 100)
    w2, ref2 = projection(h, i, local, rank, 200)
    m1 = 0.5 + torch.arange(h).remainder(13).float() / 16
    m2 = 0.5 + torch.arange(i).remainder(17).float() / 16
    weights = prepare_int8_int4_weights(
        w1, w2, spec1=IntWeightSpec.liquid256(0, "fc1"), spec2=IntWeightSpec.liquid256(0, "fc2"),
        smooth1=m1.npu(), smooth2=m2.npu(),
    )
    del w1, w2
    return weights, m1, m2, ref1, ref2


def make_buffer(name, group, weights, capacity):
    h, i, local = SHAPES[name]
    return SymmBuffer(
        group, 16 * local, capacity, 8, h, i, mma_type="int8xint4", quant_spec=weights.spec, schedule="urma"
    )


def run_bs(prepared, buf, rank, group, bs, args):
    weights, m1, m2, ref1, ref2 = prepared
    graph = None
    try:
        buf.prepare(bs)
        rng = torch.Generator().manual_seed(20261207 + rank + bs)
        x = torch.randn((bs, buf.hidden), generator=rng).bfloat16()
        probs = torch.randn((bs, 8), generator=rng) / 8
        ids = balanced_routes(bs, rank, buf.num_experts // 16)
        buf.topk_idx[:bs].copy_(ids)
        buf.topk_weights[:bs].copy_(probs)
        y = torch.empty_like(x, device=buf.x.device)
        stats = torch.ones(buf.num_experts // 16, dtype=torch.int32, device=buf.x.device)
        device_x = x.npu()

        if args.gate:
            # The gate quantizes and lays out the rows; the forward receives only the dispatch.
            def call():
                return int8_int4_mega_moe(
                    y, weights, buf, dispatch=gate_quant_dispatch(buf, weights, device_x),
                    cumulative_local_expert_recv_stats=stats,
                )
        else:
            def call():
                return int8_int4_mega_moe(y, weights, buf, x=device_x, cumulative_local_expert_recv_stats=stats)

        call()
        torch.npu.synchronize()
        mismatches = (y.cpu() != reference(x, ids, probs, m1, m2, ref1, ref2)).sum().item() if args.check else 0
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            call()
        torch.npu.synchronize()
        for _ in range(args.warmup):
            graph.replay()
        torch.npu.synchronize()
        dist.barrier()
        # Back-to-back replays without host syncs: event pairs give the device time of each round.
        starts = [torch.npu.Event(enable_timing=True) for _ in range(args.iters)]
        ends = [torch.npu.Event(enable_timing=True) for _ in range(args.iters)]
        torch.npu.reset_peak_memory_stats()
        wall = time.perf_counter()
        for start, end in zip(starts, ends):
            start.record()
            graph.replay()
            end.record()
            if args.gap_ms:
                # Let the device idle between replays, to time a forward that does not follow another one.
                torch.npu.synchronize()
                time.sleep(args.gap_ms / 1000)
        torch.npu.synchronize()
        wall = (time.perf_counter() - wall) / args.iters * 1e6
        trace = getattr(buf._runtime.kernels, "trace", None)
        if trace is not None and trace.enabled and args.output:
            os.makedirs(args.output, exist_ok=True)
            trace.save(args.output, rank)
        result = {
            "samples_us": [s.elapsed_time(e) * 1000.0 for s, e in zip(starts, ends)],
            "mismatches": mismatches,
            "wall_us": wall,
            "peak_mb": torch.npu.max_memory_allocated() / 2**20,
        }
        if args.profile and rank == 0 and args.output:
            # The kernel list of a few replays, with every launch the graph makes.
            os.makedirs(args.output, exist_ok=True)
            profiled = profile_replays(graph, os.path.join(args.output, "profile"), args.profile,
                                       (buf, weights, device_x, y, stats))
            json.dump(profiled, open(os.path.join(args.output, "profile.json"), "w"), ensure_ascii=False)
        return result
    finally:
        del graph


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", nargs="+", default=list(SHAPES), choices=list(SHAPES))
    parser.add_argument("--bs", type=int, nargs="+", default=[448, 512])
    parser.add_argument("--iters", type=int, default=200)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--capacity", type=int, default=512)
    parser.add_argument("--no-check", dest="check", action="store_false", help="Skip the CPU Golden check")
    parser.add_argument("--output", help="Directory for summary.json and a timestamped copy")
    parser.add_argument("--profile", type=int, default=0, help="Profile this many replays on rank 0")
    parser.add_argument("--gap-ms", type=float, default=0.0, help="Idle time between timed replays")
    parser.add_argument("--gate", action="store_true", help="Quantize at the gate and pass a dispatch")
    args = parser.parse_args()
    rank = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(rank)
    dist.init_process_group("hccl")
    results, failure = [], None
    try:
        for case in args.cases:
            prepared = prepare_case(case, rank)
            buf = make_buffer(case, dist.group.WORLD, prepared[0], args.capacity)
            try:
                for bs in args.bs:
                    gathered = [None] * dist.get_world_size()
                    dist.all_gather_object(
                        gathered, run_bs(prepared, buf, rank, dist.group.WORLD, bs, args), group=dist.group.WORLD
                    )
                    if rank == 0:
                        report = summarize([item["samples_us"] for item in gathered])
                        target = TARGETS_US[case].get(bs)
                        report.update(
                            case=case, bs=bs, target_us=target,
                            met=None if target is None else report["rank_max_p50_us"] <= target,
                            speedup_vs_target=None if target is None else target / report["rank_max_p50_us"],
                            mismatches=max(item["mismatches"] for item in gathered),
                            wall_us=max(item["wall_us"] for item in gathered),
                            peak_mb=max(item["peak_mb"] for item in gathered),
                        )
                        results.append(report)
                        print(json.dumps({k: v for k, v in report.items() if k != "rank_p50_us"}), flush=True)
            finally:
                buf.destroy()
        dist.barrier()
    except Exception as error:
        failure = f"{type(error).__name__}: {error}"
    finally:
        dist.destroy_process_group()
    if rank == 0:
        stamp = time.strftime("%Y%m%d_%H%M%S")
        summary = {
            "created": stamp,
            "git_head": os.popen("git rev-parse --short HEAD").read().strip(),
            "git_dirty": bool(os.popen("git status --porcelain").read().strip()),
            "schedule": "urma", "iters": args.iters, "warmup": args.warmup, "capacity": args.capacity,
            "check": args.check, "gate": args.gate, "failure": failure, "results": results,
            "all_met": (None if not any(r["met"] is not None for r in results) else all(r["met"] for r in results if r["met"] is not None)),
        }
        text = json.dumps(summary, indent=2)
        if args.output:
            os.makedirs(args.output, exist_ok=True)
            with open(os.path.join(args.output, f"perf_{stamp}.json"), "w") as stream:
                stream.write(text)
            with open(os.path.join(args.output, "summary.json"), "w") as stream:
                stream.write(text)
        print("PERF_SUMMARY " + json.dumps({k: v for k, v in summary.items() if k != "results"}), flush=True)
    raise SystemExit(0 if failure is None else 2)
