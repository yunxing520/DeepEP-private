"""Every scenario of the standard scope in one process, so the device is occupied once.

    DEEPEP_MEGAMOE_TRACE=1 python tests/w4a8/standard_bench.py [--output DIR] [--trace]

Two steps run back to back under one torchrun:
  1. the regression of `liquid_ep16.py`: every case on the given batch sizes, ACL graphs included;
  2. the performance data: the acceptance paradigm (`bench_liquid_ep16_paradigm.py`) on every case,
     batch size and load, with the coarse kernel marks of every iteration.

With --trace a third step follows: the fine pipeline trace (DEEPEP_MEGAMOE_TRACE=2 behaviour) of
the trace cases on every batch size and load. It is not part of a plain performance run.

The default scope is BS 1 and 448, case3 and case4, balanced and unbalanced P90: eight points; with
--trace also the fine trace of case3 on four scenarios. One summary.json holds everything; the marks
of every point are in trace/<case>_bs<n>_<load>/rank*.pt and the fine marks in trace/<...>_fine/.
"""

import argparse
import copy
import json
import os
import sys
import time

import torch
import torch.distributed as dist
import torch_npu  # noqa: F401

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_liquid_ep16_paradigm as paradigm  # noqa: E402
import liquid_ep16  # noqa: E402
from deep_ep_experimental.megamoe.int4_runtime import SHAPES  # noqa: E402


def measure(prepared, buf, rank, case, bs, load, args, fine):
    """One point; every rank returns its own record, rank 0 also writes the report."""
    trace = getattr(buf._runtime.kernels, "trace", None)
    point = copy.copy(args)
    point.trace = trace is not None and trace.enabled
    fine = fine and point.trace
    point.trace_name = f"{case}_bs{bs}_{load}" + ("_fine" if fine else "")
    point.iters = args.trace_iters if fine else args.iters
    # The fine marks cost cycles inside the kernels, so the timed points keep the coarse marks.
    level = None if trace is None else trace.level
    if fine:
        trace.level = 2
    try:
        gathered = [None] * dist.get_world_size()
        dist.all_gather_object(
            gathered, paradigm.run_point(prepared, buf, rank, dist.group.WORLD, bs, load, point),
            group=dist.group.WORLD,
        )
    finally:
        if trace is not None:
            trace.level = level
    report = None
    if rank == 0:
        report = paradigm.summarize([item["samples_us"] for item in gathered], args.discard)
        target = paradigm.TARGETS_US[case].get(bs)
        report.update(
            case=case, bs=bs, load=load, fine=fine, target_us=target,
            met=None if target is None or load != "balanced" else report["rank_max_p50_us"] <= target,
            speedup_vs_target=None if target is None else target / report["rank_max_p50_us"],
            mismatches=max(item["mismatches"] for item in gathered),
            wall_us=max(item["wall_us"] for item in gathered),
            peak_mb=max(item["peak_mb"] for item in gathered),
            release_skew_us=max(item["release_skew_us"] or 0.0 for item in gathered),
            route_profile=gathered[0]["route_profile"],
            alignment=next((item["alignment"] for item in gathered if item["alignment"]), None),
        )
        print(json.dumps({k: v for k, v in report.items() if k not in ("rank_p50_us", "rank_max_samples_us")}),
              flush=True)
    return report, next((item["cache"] for item in gathered if item["cache"]), None)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", nargs="+", default=["case3", "case4"], choices=list(SHAPES))
    parser.add_argument("--bs", type=int, nargs="+", default=[1, 448])
    parser.add_argument("--loads", nargs="+", default=["balanced", "unbalanced_p90"], choices=list(paradigm.LOADS))
    parser.add_argument("--trace", action="store_true",
                        help="Also take the fine pipeline trace of the trace cases (not needed for performance data)")
    parser.add_argument("--trace-cases", nargs="+", default=["case3"], choices=list(SHAPES),
                        help="Cases that get the fine trace with --trace; empty for none")
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--discard", type=int, default=3, help="Timed iterations dropped first")
    parser.add_argument("--trace-iters", type=int, default=6, help="Iterations of one fine trace")
    parser.add_argument("--lead-us", type=int, default=200_000, help="Rank alignment lead")
    parser.add_argument("--capacity", type=int, default=512)
    parser.add_argument("--no-check", dest="check", action="store_false", help="Skip the CPU Golden check")
    parser.add_argument("--no-power-warmup", dest="power_warmup", action="store_false")
    parser.add_argument("--output", help="Directory for summary.json and trace/")
    # Diagnostics only: a run with either switch off does not follow the paradigm.
    parser.add_argument("--no-refresh", action="store_true", help="Diagnostic: skip the L2 and ICache refresh")
    parser.add_argument("--no-align", action="store_true", help="Diagnostic: skip the clock alignment")
    args = parser.parse_args()
    rank = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(rank)
    dist.init_process_group("hccl")
    summary = {"regression": [], "results": [], "failure": None, "cache": None}
    try:
        # 1. Regression: the checks of liquid_ep16.py on every case.
        schedule = os.environ.get("LIQUID_SCHEDULE", "grouped")
        for case in args.cases:
            liquid_ep16.run_case(case, rank, dist.group.WORLD, schedule, args.bs, args.capacity)
            summary["regression"].append({"case": case, "bs": args.bs, "passed": True})
            if rank == 0:
                print(f"REGRESSION {case} BS {args.bs} PASS", flush=True)
        dist.barrier()
        if rank == 0:
            print("EP16 PASS", flush=True)
        # 2: the points of the paradigm; with --trace also 3, the fine trace of the trace cases.
        for case in args.cases:
            if args.power_warmup:
                paradigm.raise_frequency(torch.device("npu", rank))
            prepared = paradigm.prepare_case(case, rank)
            buf = paradigm.make_buffer(case, dist.group.WORLD, prepared[0], args.capacity)
            try:
                for bs in args.bs:
                    for load in args.loads:
                        report, cache = measure(prepared, buf, rank, case, bs, load, args, fine=False)
                        summary["cache"] = cache or summary["cache"]
                        if report is not None:
                            summary["results"].append(report)
                        if args.trace and case in args.trace_cases:
                            report, _ = measure(prepared, buf, rank, case, bs, load, args, fine=True)
                            if report is not None:
                                summary["results"].append(report)
            finally:
                buf.destroy()
        dist.barrier()
    except Exception as error:  # reported in the summary; the exit code tells the launcher
        summary["failure"] = f"{type(error).__name__}: {error}"
        if rank == 0:
            raise
    finally:
        dist.destroy_process_group()
    if rank == 0:
        summary.update(
            created=time.strftime("%Y%m%d_%H%M%S"),
            git_head=os.popen("git rev-parse --short HEAD").read().strip(),
            git_dirty=bool(os.popen("git status --porcelain").read().strip()),
            scope=dict(cases=args.cases, bs=args.bs, loads=args.loads,
                       trace_cases=args.trace_cases if args.trace else [],
                       iters=args.iters, warmup=args.warmup, discard=args.discard, trace_iters=args.trace_iters),
            paradigm=dict(paradigm.paradigm_info(), discard_first=args.discard, iters=args.iters,
                          warmup=args.warmup, cache=summary.pop("cache")),
            capacity=args.capacity,
            environment=paradigm.environment_info(),
            diagnostic=None if not (args.no_refresh or args.no_align) else {
                "l2_refresh": not args.no_refresh, "rank_align": not args.no_align, "follows_paradigm": False},
            check=args.check,
            power_warmup=args.power_warmup,
        )
        text = json.dumps(summary, indent=2)
        if args.output:
            os.makedirs(args.output, exist_ok=True)
            with open(os.path.join(args.output, "summary.json"), "w") as stream:
                stream.write(text)
        print("PERF_SUMMARY " + json.dumps({k: v for k, v in summary.items() if k != "results"}), flush=True)
    raise SystemExit(0 if summary["failure"] is None else 2)


if __name__ == "__main__":
    main()
