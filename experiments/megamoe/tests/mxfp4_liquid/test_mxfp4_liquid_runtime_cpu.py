# Copyright (c) 2026, Lu Lu
# Modified by liuzonggu 2026

"""Torch CPU runtime tests (no NPU required) for the eager mxfp4 liquid path."""

from types import SimpleNamespace
import threading

import numpy as np
import pytest

from deep_ep_experimental.megamoe import mxfp4_liquid_reference as ref
from deep_ep_experimental.megamoe.mxfp4_liquid import (
    mxfp4_liquid_mega_moe,
    prepare_mxfp4_liquid_weights,
)


class _FakeBuffer:
    def __init__(self, torch, world, rank, local_experts, topk, hidden, intermediate, capacity, rotate_block):
        self.mma_type = "mxfp4xfp4_int8xint4"
        self._device = torch.device("cpu")
        self._runtime = SimpleNamespace(ensure_alive=lambda: None, world_size=world, rank=rank)
        self.group = None
        self._lock = threading.RLock()
        self._plan_bs = None
        self.num_experts = world * local_experts
        self.num_topk = topk
        self.hidden = hidden
        self.intermediate_hidden = intermediate
        self.num_max_tokens_per_rank = capacity
        self.rotate_block = rotate_block
        self.x = torch.zeros((capacity, hidden), dtype=torch.bfloat16)
        self.topk_idx = torch.zeros((capacity, topk), dtype=torch.int32)
        self.topk_weights = torch.zeros((capacity, topk), dtype=torch.float32)
        self._liquid_last_backend = ""

    def prepare(self, bs):
        self._plan_bs = int(bs)
        return self


def _numpy_weights(weights):
    fields = {}
    for name in ("w1_q", "w1_sf", "w2_q4", "w2_step", "w2_offset", "w2_s1", "smooth2"):
        value = getattr(weights, name)
        fields[name] = value.detach().cpu().numpy()
    class _View:
        def __init__(self, data):
            self._np = data
    return _View(fields)


def _single_rank_case():
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(314)
    local_experts, topk, hidden, intermediate = 2, 2, 128, 128
    bs = 4
    w1 = torch.from_numpy((rng.standard_normal((local_experts, 2 * intermediate, hidden)) * 0.05).astype(np.float32))
    w2 = torch.from_numpy((rng.standard_normal((local_experts, hidden, intermediate)) * 0.05).astype(np.float32))
    smooth2 = torch.from_numpy((0.5 + rng.random(intermediate)).astype(np.float32))
    weights = prepare_mxfp4_liquid_weights(w1, w2, smooth2, rotate_block=128)
    x_np = ref.bf16_round((rng.standard_normal((bs, hidden)) * 0.25).astype(np.float32))
    ids_np = np.stack([rng.choice(local_experts, topk, replace=False) for _ in range(bs)]).astype(np.int64)
    probs_np = rng.random((bs, topk)).astype(np.float32)
    probs_np /= probs_np.sum(axis=1, keepdims=True)
    ids_np[0, 0] = -1
    probs_np[0, 0] = 0.0
    buf = _FakeBuffer(torch, 1, 0, local_experts, topk, hidden, intermediate, bs, 128)
    buf.x[:bs] = torch.from_numpy(x_np).to(torch.bfloat16)
    buf.topk_idx[:bs] = torch.from_numpy(ids_np.astype(np.int32))
    buf.topk_weights[:bs] = torch.from_numpy(probs_np)
    y = torch.empty((bs, hidden), dtype=torch.bfloat16)
    stats = torch.ones((local_experts,), dtype=torch.int32)
    mxfp4_liquid_mega_moe(y, weights, buf, cumulative_local_expert_recv_stats=stats)
    expected, ref_stats = ref.full_reference(
        [x_np], [ids_np], [probs_np], [_numpy_weights(weights)], rotate_block=128
    )
    actual = y.to(torch.float32).numpy()
    np.testing.assert_allclose(actual, expected[0], rtol=2e-2, atol=2e-2)
    np.testing.assert_array_equal(stats.numpy(), ref_stats[0] + 1)
    assert buf._liquid_last_backend == "eager_mxfp4_liquid"
    # Repeat with a different batch size and all-masked rows.
    bs2 = 2
    ids2 = np.full((bs2, topk), -1, dtype=np.int64)
    probs2 = np.zeros((bs2, topk), dtype=np.float32)
    buf.topk_idx[:bs2] = torch.from_numpy(ids2.astype(np.int32))
    buf.topk_weights[:bs2] = torch.from_numpy(probs2)
    y2 = torch.empty((bs2, hidden), dtype=torch.bfloat16)
    mxfp4_liquid_mega_moe(y2, weights, buf)
    assert not y2.to(torch.float32).numpy().any()
    # Zero input with valid route stays zero as well.
    buf.x[:bs2] = 0
    ids2[:, 0] = 0
    probs2[:, 0] = 1.0
    buf.topk_idx[:bs2] = torch.from_numpy(ids2.astype(np.int32))
    buf.topk_weights[:bs2] = torch.from_numpy(probs2)
    mxfp4_liquid_mega_moe(y2, weights, buf)
    assert not y2.to(torch.float32).numpy().any()


def test_mxfp4_liquid_eager_cpu_single_rank():
    _single_rank_case()


def _gloo_worker(rank, world, init_file, out_dir, local_experts, topk, hidden, intermediate, bs):
    import os

    import torch
    import torch.distributed as dist

    torch = __import__("torch")
    dist.init_process_group(
        backend="gloo", init_method=f"file://{init_file}", rank=rank, world_size=world
    )
    try:
        rng = np.random.default_rng(900 + rank)
        raw_w1 = (rng.standard_normal((local_experts, 2 * intermediate, hidden)) * 0.05).astype(np.float32)
        raw_w2 = (rng.standard_normal((local_experts, hidden, intermediate)) * 0.05).astype(np.float32)
        smooth2 = (0.5 + rng.random(intermediate)).astype(np.float32)
        weights = prepare_mxfp4_liquid_weights(
            torch.from_numpy(raw_w1), torch.from_numpy(raw_w2), torch.from_numpy(smooth2), rotate_block=128
        )
        total_experts = world * local_experts
        rng_x = np.random.default_rng(1000 + rank)
        x_np = ref.bf16_round((rng_x.standard_normal((bs, hidden)) * 0.2).astype(np.float32))
        ids_np = np.stack(
            [rng_x.choice(total_experts, topk, replace=False) for _ in range(bs)]
        ).astype(np.int64)
        probs_np = rng_x.random((bs, topk)).astype(np.float32)
        probs_np /= probs_np.sum(axis=1, keepdims=True)
        if bs > 1:
            ids_np[0, 0] = -1
            probs_np[0, 0] = 0.0
        buf = _FakeBuffer(torch, world, rank, local_experts, topk, hidden, intermediate, bs, 128)
        buf.group = dist.group.WORLD
        buf.x[:bs] = torch.from_numpy(x_np).to(torch.bfloat16)
        buf.topk_idx[:bs] = torch.from_numpy(ids_np.astype(np.int32))
        buf.topk_weights[:bs] = torch.from_numpy(probs_np)
        y = torch.empty((bs, hidden), dtype=torch.bfloat16)
        stats = torch.zeros((local_experts,), dtype=torch.int32)
        mxfp4_liquid_mega_moe(y, weights, buf, cumulative_local_expert_recv_stats=stats)
        np.savez(
            os.path.join(out_dir, f"rank_{rank}.npz"),
            y=y.to(torch.float32).numpy(),
            stats=stats.numpy(),
            x=x_np,
            ids=ids_np,
            probs=probs_np,
            w1=raw_w1,
            w2=raw_w2,
            smooth2=smooth2,
        )
    finally:
        dist.destroy_process_group()


def test_mxfp4_liquid_eager_cpu_two_rank_gloo(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch.distributed")
    import torch.multiprocessing as mp

    world, local_experts, topk, hidden, intermediate, bs = 2, 1, 2, 128, 128, 3
    init_file = tmp_path / "gloo_init"
    import os

    if not hasattr(os, "fork"):
        pytest.skip("two-rank gloo CPU test requires fork context")
    ctx = mp.get_context("fork")
    procs = [
        ctx.Process(
            target=_gloo_worker,
            args=(rank, world, init_file, str(tmp_path), local_experts, topk, hidden, intermediate, bs),
        )
        for rank in range(world)
    ]
    for proc in procs:
        proc.start()
    for proc in procs:
        proc.join(timeout=120)
        assert proc.exitcode == 0, f"worker exit code {proc.exitcode}"
    xs, idss, pss, actuals, stats_all = [], [], [], [], []
    for rank in range(world):
        with np.load(tmp_path / f"rank_{rank}.npz") as data:
            actuals.append(data["y"])
            stats_all.append(data["stats"])
            xs.append(data["x"])
            idss.append(data["ids"])
            pss.append(data["probs"])
    # Rebuild the same per-rank weights from saved raw inputs and compare to reference.
    weights_views = []
    for rank in range(world):
        with np.load(tmp_path / f"rank_{rank}.npz") as data:
            weights = prepare_mxfp4_liquid_weights(
                data["w1"], data["w2"], data["smooth2"], rotate_block=128
            )
            weights_views.append(_numpy_weights(weights))
    expected, ref_stats = ref.full_reference(xs, idss, pss, weights_views, rotate_block=128)
    for rank in range(world):
        np.testing.assert_allclose(actuals[rank], expected[rank], rtol=2e-2, atol=2e-2)
        np.testing.assert_array_equal(stats_all[rank], ref_stats[rank])
