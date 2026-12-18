"""EP16 INT8xINT4 timing by the DC/Mega performance acceptance paradigm.

torchrun --standalone --nproc-per-node=16 tests/w4a8/bench_liquid_ep16_paradigm.py --cases case3 case4 \
    --bs 1 448 --loads balanced unbalanced_p99

Every timed iteration runs on one stream in this order: L2 refresh, prefetch of the inputs, the
64 KiB ICache refresh, a rank alignment that releases every rank at the same instant of the clock
of rank 0, and the forward captured in an ACL graph. The forward alone lies between the two events
of an iteration. The first `--discard` iterations are dropped, as the paradigm asks.

The unbalanced load follows the online P99 slice of the paradigm (peak-to-average 1.7, the hottest
slot of that rank takes 51.4% of its rows, the top fifth of the slots take 87.5% of all rows);
`p99_routes.py` builds it and the achieved ratios are reported with every result.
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
    int8_int4_mega_moe,
    prepare_int8_int4_weights,
)
from deep_ep_experimental.megamoe.int4_runtime import SHAPES
from deep_ep_experimental.megamoe.paradigm import CacheControl, ClockAlign
from liquid_ep16 import balanced_routes, projection, reference
from bench_liquid_ep16 import TARGETS_US, make_buffer, percentile, prepare_case
from p99_routes import P90, P99, PROFILES, p90_routes, p99_routes, route_profile

LOADS = ("balanced", "unbalanced_p99", "unbalanced_p90")
# Environment switches of the forward that decide whether an item of the paradigm is in place.
SWITCHES = ("DEEPEP_URMA_RETURN_CHUNKS", "DEEPEP_URMA_EXPERTS_PER_CHUNK", "DEEPEP_LIQUID_STATIC_GMM",
            "DEEPEP_LIQUID_STATIC_EPILOGUE", "DEEPEP_LIQUID_STATIC_QUANT", "DEEPEP_LIQUID_FUSED_DISPATCH",
            "DEEPEP_URMA_FUSED_DISPATCH_GMM", "DEEPEP_URMA_FUSED_CHUNKS", "DEEPEP_URMA_FUSED_SLICE",
            "DEEPEP_URMA_FUSED_START")


def paradigm_info():
    """The items of the paradigm and the state each one is in for this run.

    Unless `DEEPEP_URMA_RETURN_CHUNKS` is 0 the forward sends the return chunks from a second
    stream, so only that setting keeps every task on the one stream the paradigm asks for. The
    kernels are compiled per shape and take their arguments by value; whether this is the
    StaticKernel mode of the paradigm has not been confirmed on the CANN side.
    """
    switches = {name: os.getenv(name) for name in SWITCHES}
    return {
        "document": "DC/Mega performance acceptance paradigm (docs/DC_Mega性能验收范式.md)",
        "order": ["l2_refresh", "input_prefetch", "icache_refresh", "rank_align", "operator"],
        "same_stream": switches["DEEPEP_URMA_RETURN_CHUNKS"] == "0",
        "acl_graph": True,
        "super_kernel": False,
        "static_kernel": "compiled per shape, arguments by value; not confirmed as the CANN StaticKernel mode",
        "rank_alignment": "A5 clock alignment: calibrate against rank 0, release at a common deadline",
        # Paradigm revision of 2026-12-18 (SHA-256 442626b6...06ad): "when replaying, discard the first
        # three repeated calls of every replay". Every timed replay of this bench holds one call and
        # is preceded by the cache refresh, so the first three timed replays are dropped.
        "replay_discard": "first three timed replays; one operator call per replay",
        "document_sha256": "442626b603fd56bd83a0ed8a0adc5993b689dbb61062044895be11c6f22906ad",
        "quick_points": [1, 448],
        "sweep": "TokenPerRank 1..512: every point up to 16, then every 8",
        "unbalanced_load": {name: dict(profile) for name, profile in PROFILES.items()},
        "switches": switches,
    }


def environment_info():
    """What the numbers were measured with."""
    import platform

    import torch_npu

    return {
        "python": platform.python_version(),
        "torch": __import__("torch").__version__,
        "torch_npu": torch_npu.__version__,
        "device": torch_npu.npu.get_device_properties(0).name,
        "npu_count": __import__("torch").npu.device_count(),
    }


def raise_frequency(device):
    """Twenty large products bring the cores to their working frequency, as the reference runner does."""
    left = torch.randn((4096, 4096), dtype=torch.float16, device=device)
    right = torch.randn((4096, 4096), dtype=torch.float16, device=device)
    for _ in range(20):
        torch.matmul(left, right)
    torch.npu.synchronize()


def run_point(prepared, buf, rank, group, bs, load, args):
    weights, m1, m2, ref1, ref2 = prepared
    local = buf.num_experts // 16
    graph = refresh = None
    try:
        buf.prepare(bs)
        rng = torch.Generator().manual_seed(20261207 + rank + bs)
        x = torch.randn((bs, buf.hidden), generator=rng).bfloat16()
        probs = torch.randn((bs, 8), generator=rng) / 8
        if load == "balanced":
            ids = balanced_routes(bs, rank, local)
        else:
            builder = p99_routes if load == "unbalanced_p99" else p90_routes
            ids = builder(bs, local, 20261207 + bs, rank)
        buf.topk_idx[:bs].copy_(ids)
        buf.topk_weights[:bs].copy_(probs)
        y = torch.empty_like(x, device=buf.x.device)
        stats = torch.ones(local, dtype=torch.int32, device=buf.x.device)
        device_x = x.npu()

        def call():
            return int8_int4_mega_moe(y, weights, buf, x=device_x, cumulative_local_expert_recv_stats=stats)

        call()
        torch.npu.synchronize()
        mismatches = (y.cpu() != reference(x, ids, probs, m1, m2, ref1, ref2)).sum().item() if args.check else 0
        routes = [None] * dist.get_world_size(group)
        dist.all_gather_object(routes, ids.cpu(), group=group)

        # The forward keeps its own graph so that the two events of an iteration bracket it alone.
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            call()
        # One replay of the refresh: L2 filled with unrelated data, the inputs brought back, and
        # the ICache filled with NOPs last so that nothing runs between it and the forward.
        control = CacheControl(buf.x.device)
        refresh = torch.npu.NPUGraph()
        with torch.npu.graph(refresh):
            control.refresh_l2()
            control.prefetch_inputs((device_x, buf.topk_idx[:bs], buf.topk_weights[:bs]))
            control.refresh_icache()
        torch.npu.synchronize()
        align = ClockAlign(buf.x.device, group, lead_us=args.lead_us)
        for _ in range(args.warmup):
            refresh.replay()
            graph.replay()
        torch.npu.synchronize()

        starts = [torch.npu.Event(enable_timing=True) for _ in range(args.iters)]
        ends = [torch.npu.Event(enable_timing=True) for _ in range(args.iters)]
        torch.npu.reset_peak_memory_stats()
        wall = time.perf_counter()
        def one(start, end):
            if not args.no_refresh:
                refresh.replay()
            if args.no_align:
                dist.barrier(group=group)
                start.record()
                graph.replay()
                end.record()
                return
            with align.launch("forward") as (_, before_launch):
                before_launch()
                start.record()
                graph.replay()
                end.record()

        # With DEEPEP_MEGAMOE_TRACE=1 and --trace, every iteration keeps a copy of the pipeline timer.
        trace = getattr(buf._runtime.kernels, "trace", None)
        marks = [] if args.trace and trace is not None and trace.enabled else None
        for start, end in zip(starts, ends):
            one(start, end)
            if marks is not None:
                # The copy must see this iteration and nothing of the next one.
                torch.npu.synchronize()
                marks.append(trace.buffer.clone())
        if marks is not None:
            # standard_bench.py names a folder per point; a plain run keeps the single "trace" folder.
            folder = os.path.join(args.output, "trace", getattr(args, "trace_name", ""))
            os.makedirs(folder, exist_ok=True)
            torch.save(torch.stack(marks), os.path.join(folder, f"rank{rank}.pt"))
        torch.npu.synchronize()
        wall = (time.perf_counter() - wall) / args.iters * 1e6
        info = align.metadata()
        return {
            "samples_us": [s.elapsed_time(e) * 1000.0 for s, e in zip(starts, ends)],
            "mismatches": mismatches,
            "wall_us": wall,
            "peak_mb": torch.npu.max_memory_allocated() / 2**20,
            "release_skew_us": info.get("release_skew_us"),
            "cache": control.metadata() if rank == 0 else None,
            "alignment": {key: info.get(key) for key in ("cycles_per_us", "lead_us", "tick_cycles",
                                                           "error_bound_cycles")} if rank == 0 else None,
            "route_profile": route_profile(torch.stack(routes), local) if rank == 0 else None,
        }
    finally:
        del graph, refresh


def summarize(per_rank, discard):
    """per_rank[rank][iteration] in microseconds. The first `discard` iterations are dropped, then
    one round is as slow as its slowest rank."""
    kept = [samples[discard:] for samples in per_rank]
    iterations = len(kept[0])
    rounds = [max(samples[i] for samples in kept) for i in range(iterations)]
    return {
        "rounds": iterations,
        "rank_max_p50_us": percentile(rounds, 0.5),
        "rank_max_p95_us": percentile(rounds, 0.95),
        "rank_max_mean_us": sum(rounds) / len(rounds),
        "rank_max_min_us": min(rounds),
        "rank_p50_us": [percentile(samples, 0.5) for samples in kept],
        "rank_max_samples_us": rounds,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", nargs="+", default=list(SHAPES), choices=list(SHAPES))
    parser.add_argument("--bs", type=int, nargs="+", default=[1, 448])
    parser.add_argument("--loads", nargs="+", default=list(LOADS), choices=list(LOADS))
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--discard", type=int, default=3, help="Timed iterations dropped first")
    parser.add_argument("--lead-us", type=int, default=200_000, help="Rank alignment lead")
    parser.add_argument("--capacity", type=int, default=512)
    parser.add_argument("--no-check", dest="check", action="store_false", help="Skip the CPU Golden check")
    parser.add_argument("--no-power-warmup", dest="power_warmup", action="store_false")
    parser.add_argument("--output", help="Directory for summary.json")
    # Diagnostics only: a run with either switch off does not follow the paradigm.
    parser.add_argument("--no-refresh", action="store_true", help="Diagnostic: skip the L2 and ICache refresh")
    parser.add_argument("--no-align", action="store_true", help="Diagnostic: skip the clock alignment")
    parser.add_argument("--trace", action="store_true", help="Save the pipeline timer of every iteration")
    args = parser.parse_args()
    rank = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(rank)
    dist.init_process_group("hccl")
    results, failure, cache = [], None, None
    try:
        for case in args.cases:
            if args.power_warmup:
                raise_frequency(torch.device("npu", rank))
            prepared = prepare_case(case, rank)
            buf = make_buffer(case, dist.group.WORLD, prepared[0], args.capacity)
            try:
                for bs in args.bs:
                    for load in args.loads:
                        gathered = [None] * dist.get_world_size()
                        dist.all_gather_object(
                            gathered, run_point(prepared, buf, rank, dist.group.WORLD, bs, load, args),
                            group=dist.group.WORLD,
                        )
                        cache = next((item["cache"] for item in gathered if item["cache"]), cache)
                        alignment = next((item["alignment"] for item in gathered if item["alignment"]), None)
                        if rank == 0:
                            report = summarize([item["samples_us"] for item in gathered], args.discard)
                            target = TARGETS_US[case].get(bs)
                            report.update(
                                case=case, bs=bs, load=load, target_us=target,
                                met=None if target is None or load != "balanced"
                                else report["rank_max_p50_us"] <= target,
                                speedup_vs_target=None if target is None else target / report["rank_max_p50_us"],
                                mismatches=max(item["mismatches"] for item in gathered),
                                wall_us=max(item["wall_us"] for item in gathered),
                                peak_mb=max(item["peak_mb"] for item in gathered),
                                release_skew_us=max(item["release_skew_us"] or 0.0 for item in gathered),
                                route_profile=gathered[0]["route_profile"],
                                alignment=alignment,
                            )
                            results.append(report)
                            print(json.dumps({k: v for k, v in report.items()
                                              if k not in ("rank_p50_us", "rank_max_samples_us")}), flush=True)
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
            "paradigm": dict(paradigm_info(), discard_first=args.discard, iters=args.iters, warmup=args.warmup,
                             cache=cache),
            "capacity": args.capacity,
            "environment": environment_info(),
            "diagnostic": None if not (args.no_refresh or args.no_align) else {
                "l2_refresh": not args.no_refresh, "rank_align": not args.no_align, "follows_paradigm": False},
            "check": args.check,
            "power_warmup": args.power_warmup,
            "failure": failure,
            "results": results,
        }
        text = json.dumps(summary, indent=2)
        if args.output:
            os.makedirs(args.output, exist_ok=True)
            with open(os.path.join(args.output, "summary.json"), "w") as stream:
                stream.write(text)
        print("PERF_SUMMARY " + json.dumps({k: v for k, v in summary.items() if k != "results"}), flush=True)
    raise SystemExit(0 if failure is None else 2)
