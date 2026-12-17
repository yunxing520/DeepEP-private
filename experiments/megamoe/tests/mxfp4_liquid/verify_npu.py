# Copyright (c) 2026, Lu Lu
# Modified by liuzonggu 2026

"""Ascend NPU verification entry for the MXFP4 + LiquidGEMM MegaMoE recipe.

Run either directly (spawns ``--ep-size`` local workers) or under torchrun:

  python experiments/megamoe/tests/mxfp4_liquid/verify_npu.py --mode small --ep-size 2 --output reports/mxfp4_liquid/small
  torchrun --nproc-per-node=16 experiments/megamoe/tests/mxfp4_liquid/verify_npu.py --mode target --ep-size 16 --output reports/mxfp4_liquid/target
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import random
import socket
import sys
import traceback

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
for entry in (ROOT, ROOT / "experiments/megamoe/python"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from deep_ep_experimental.megamoe import mxfp4_liquid_reference as ref  # noqa: E402
from deep_ep_experimental.megamoe.mxfp4_liquid import (  # noqa: E402
    mxfp4_liquid_mega_moe,
    prepare_mxfp4_liquid_weights,
)


SMALL_CASES = [
    # bs, hidden, intermediate, global_experts, topk, local_experts, rotate_block
    dict(bs_values=[1, 3], hidden=256, intermediate=128, topk=2, local_experts=2, rotate_block=128),
    dict(bs_values=[2], hidden=128, intermediate=256, topk=4, local_experts=2, rotate_block=32),
]

TARGET_CASES = [
    dict(bs_values=[1, 448], hidden=4096, intermediate=1536, topk=8, local_experts=40, rotate_block=128),
]


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _load_case_config(args):
    if args.mode == "small":
        cases = [dict(c) for c in SMALL_CASES]
    elif args.mode == "target":
        cases = [dict(c) for c in TARGET_CASES]
    elif args.mode == "both":
        cases = [dict(c) for c in SMALL_CASES + TARGET_CASES]
    else:
        raise ValueError(args.mode)
    if args.bs_values:
        for case in cases:
            case["bs_values"] = list(args.bs_values)
    if args.hidden is not None:
        for case in cases:
            case["hidden"] = args.hidden
    if args.intermediate is not None:
        for case in cases:
            case["intermediate"] = args.intermediate
    if args.topk is not None:
        for case in cases:
            case["topk"] = args.topk
    if args.local_experts is not None:
        for case in cases:
            case["local_experts"] = args.local_experts
    if args.rotate_block is not None:
        for case in cases:
            case["rotate_block"] = args.rotate_block
    return cases


def _make_weight_inputs(rank, case, seed):
    rng = np.random.default_rng(seed + rank * 1009)
    local_experts, hidden, intermediate = case["local_experts"], case["hidden"], case["intermediate"]
    w1 = (rng.standard_normal((local_experts, 2 * intermediate, hidden)) * (1.0 / np.sqrt(hidden))).astype(
        np.float32
    )
    w2 = (rng.standard_normal((local_experts, hidden, intermediate)) * (1.0 / np.sqrt(intermediate))).astype(
        np.float32
    )
    smooth2 = (0.5 + rng.random(intermediate)).astype(np.float32)
    return w1, w2, smooth2


def _make_inputs(rank, case, bs, total_experts, seed):
    rng = np.random.default_rng(seed + rank * 1009 + bs)
    hidden, topk = case["hidden"], case["topk"]
    x = ref.bf16_round((rng.standard_normal((bs, hidden)) * 0.25).astype(np.float32))
    ids = np.stack([rng.choice(total_experts, topk, replace=False) for _ in range(bs)]).astype(np.int64)
    probs = rng.random((bs, topk)).astype(np.float32)
    probs /= probs.sum(axis=1, keepdims=True)
    if bs >= 2:
        ids[0, 0] = -1
        probs[0, 0] = 0.0
    return x, ids, probs


def _weight_view(weights):
    fields = {
        name: np.ascontiguousarray(getattr(weights, name))
        for name in ("w1_q", "w1_sf", "w2_q4", "w2_step", "w2_offset", "w2_s1", "smooth2")
    }

    class View:
        def __init__(self, data):
            self._np = data

    return View(fields)


def _run_worker(rank, world, args):
    import torch
    import torch_npu  # noqa: F401
    import torch.distributed as dist

    if args.devices:
        devices = [int(v) for v in args.devices.split(",")]
        if len(devices) < world:
            raise ValueError("--devices must list at least ep-size physical cards")
        device_id = devices[rank]
    else:
        device_id = int(os.environ.get("LOCAL_RANK", rank)) if args.torchrun else rank
    torch.npu.set_device(device_id)
    device = torch.device(f"npu:{device_id}")

    if args.torchrun:
        dist.init_process_group(backend="hccl")
    else:
        dist.init_process_group(
            backend="hccl",
            init_method=f"tcp://127.0.0.1:{args.port}",
            rank=rank,
            world_size=world,
        )
    group = dist.group.WORLD
    records = []
    report_dir = Path(args.output)
    if rank == 0:
        report_dir.mkdir(parents=True, exist_ok=True)
    try:
        cases = _load_case_config(args)
        for case_index, case in enumerate(cases):
            for bs in case["bs_values"]:
                record = _run_case(rank, world, group, device, case, case_index, bs, args)
                records.append(record)
        dist.barrier()
        if rank == 0:
            (report_dir / "report.json").write_text(
                json.dumps({"world_size": world, "mode": args.mode, "ranks": records}, indent=2),
                encoding="utf-8",
            )
            print(f"[MXFP4_LIQUID] report written to {report_dir / 'report.json'}", flush=True)
    except Exception as error:  # report failures from any rank through a file
        failure = {
            "rank": rank,
            "error": f"{type(error).__name__}: {error}",
            "traceback": traceback.format_exc(),
        }
        try:
            report_dir.mkdir(parents=True, exist_ok=True)
            (report_dir / f"rank_{rank}_error.json").write_text(json.dumps(failure, indent=2), encoding="utf-8")
        finally:
            raise
    finally:
        try:
            dist.destroy_process_group()
        except Exception:
            pass


def _run_case(rank, world, group, device, case, case_index, bs, args):
    import torch
    import torch.distributed as dist
    from deep_ep_experimental.megamoe import SymmBuffer

    hidden = int(case["hidden"])
    intermediate = int(case["intermediate"])
    topk = int(case["topk"])
    local_experts = int(case["local_experts"])
    rotate_block = int(case["rotate_block"])
    total_experts = world * local_experts
    seed = args.seed + case_index * 17
    capacity = max(bs, args.capacity or bs)

    w1, w2, smooth2 = _make_weight_inputs(rank, case, seed)
    weights = prepare_mxfp4_liquid_weights(w1, w2, smooth2, rotate_block=rotate_block)
    del w1, w2, smooth2
    weights.verify_layout_roundtrip()

    buf = SymmBuffer(
        group,
        num_experts=total_experts,
        num_max_tokens_per_rank=capacity,
        num_topk=topk,
        hidden=hidden,
        intermediate_hidden=intermediate,
        mma_type="mxfp4xfp4_int8xint4",
        rotate_block=rotate_block,
    )
    try:
        x_np, ids_np, probs_np = _make_inputs(rank, case, bs, total_experts, seed + 1000)
        buf.x[:bs].copy_(torch.from_numpy(x_np).to(device).to(torch.bfloat16))
        buf.topk_idx[:bs].copy_(torch.from_numpy(ids_np.astype(np.int32)).to(device))
        buf.topk_weights[:bs].copy_(torch.from_numpy(probs_np).to(device))
        buf.validate_inputs(bs)
        buf.prepare(bs)
        y = torch.empty((bs, hidden), dtype=torch.bfloat16, device=device)
        stats = torch.ones((local_experts,), dtype=torch.int32, device=device)
        mxfp4_liquid_mega_moe(y, weights, buf, cumulative_local_expert_recv_stats=stats)
        torch.npu.synchronize()
        y_np = y.to(torch.float32).cpu().numpy()
        stats_np = stats.cpu().numpy()
        assert np.isfinite(y_np).all(), "non-finite output"
        # Exact per-rank local expert counts from globally gathered routing.
        all_ids = [None] * world
        dist.all_gather_object(all_ids, ids_np.astype(np.int64), group=group)
        expected_counts = np.zeros((local_experts,), dtype=np.int64)
        for src_ids in all_ids:
            flat = src_ids.reshape(-1)
            for le in range(local_experts):
                expected_counts[le] += int((flat == rank * local_experts + le).sum())
        assert np.array_equal(stats_np, expected_counts + 1), (
            f"stats mismatch rank={rank}: got {stats_np.tolist()} expected {(expected_counts + 1).tolist()}"
        )
        # Masked rows must be exactly zero.
        masked_rows = np.where((ids_np < 0).all(axis=1))[0]
        if masked_rows.size:
            assert not y_np[masked_rows].any(), "all-masked row is not zero"

        # Small configurations additionally verify against the exact CPU golden.
        record = {
            "rank": rank,
            "bs": bs,
            "hidden": hidden,
            "intermediate": intermediate,
            "topk": topk,
            "local_experts": local_experts,
            "rotate_block": rotate_block,
            "world_size": world,
            "stats": stats_np.tolist(),
            "finite": True,
            "backend": buf.last_launched_backend,
        }
        check_golden = args.golden == "on" or (
            args.golden == "auto" and hidden * intermediate * world <= 1024 * 256 * 4
        )
        if check_golden:
            all_inputs = [None] * world
            dist.all_gather_object(all_inputs, (x_np, ids_np, probs_np), group=group)
            all_weights = [None] * world
            dist.all_gather_object(
                all_weights,
                {
                    name: np.ascontiguousarray(getattr(weights, name))
                    for name in ("w1_q", "w1_sf", "w2_q4", "w2_step", "w2_offset", "w2_s1", "smooth2")
                },
                group=group,
            )
            xs = [item[0] for item in all_inputs]
            idss = [item[1] for item in all_inputs]
            pss = [item[2] for item in all_inputs]

            class _View:
                def __init__(self, data):
                    self._np = data

            weight_views = [_View(item) for item in all_weights]
            expected_outputs, expected_stats = ref.full_reference(
                xs, idss, pss, weight_views, rotate_block=rotate_block
            )
            expected = expected_outputs[rank]
            diff = np.abs(y_np - expected)
            rel = float(
                np.sqrt(np.mean((y_np.astype(np.float64) - expected.astype(np.float64)) ** 2))
                / max(float(np.sqrt(np.mean(expected.astype(np.float64) ** 2))), 1e-12)
            )
            record.update(
                {
                    "golden_checked": True,
                    "relative_rmse": rel,
                    "max_abs": float(diff.max(initial=0.0)),
                }
            )
            assert rel < 0.03 or float(np.abs(expected).max()) == 0.0, f"golden mismatch rel_rmse={rel}"
        else:
            record["golden_checked"] = False
        # Determinism on a second call with the same inputs.
        y2 = torch.empty_like(y)
        stats2 = torch.zeros_like(stats)
        buf.prepare(bs)
        mxfp4_liquid_mega_moe(y2, weights, buf, cumulative_local_expert_recv_stats=stats2)
        torch.npu.synchronize()
        y2_np = y2.to(torch.float32).cpu().numpy()
        assert np.array_equal(y_np, y2_np), "second call output changed"
        record["deterministic"] = True
        return record
    finally:
        buf.destroy()


def _spawn_worker(rank, world, args_dict):
    args = argparse.Namespace(**args_dict)
    _run_worker(rank, world, args)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("small", "target", "both"), default="small")
    parser.add_argument("--ep-size", type=int, default=None)
    parser.add_argument("--bs-values", type=int, nargs="+", default=None)
    parser.add_argument("--hidden", type=int, default=None)
    parser.add_argument("--intermediate", type=int, default=None)
    parser.add_argument("--topk", type=int, default=None)
    parser.add_argument("--local-experts", type=int, default=None)
    parser.add_argument("--rotate-block", type=int, choices=(32, 128), default=None)
    parser.add_argument("--capacity", type=int, default=None)
    parser.add_argument("--seed", type=int, default=20261217)
    parser.add_argument("--devices", default="", help="comma-separated physical NPU ids")
    parser.add_argument("--golden", choices=("auto", "on", "off"), default="auto")
    parser.add_argument("--output", default="reports/mxfp4_liquid/latest")
    parser.add_argument("--port", type=int, default=0)
    args = parser.parse_args()
    torchrun = "RANK" in os.environ and "WORLD_SIZE" in os.environ
    args.torchrun = torchrun
    if args.ep_size is None:
        args.ep_size = 16 if args.mode == "target" else 2
    if torchrun:
        world = int(os.environ["WORLD_SIZE"])
        if world != args.ep_size:
            args.ep_size = world
        _run_worker(int(os.environ["RANK"]), world, args)
    else:
        if args.port == 0:
            args.port = _free_port()
        import torch.multiprocessing as mp

        world = int(args.ep_size)
        mp.spawn(
            _spawn_worker,
            args=(world, vars(args)),
            nprocs=world,
            join=True,
        )


if __name__ == "__main__":
    main()
