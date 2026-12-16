"""Validate the persistent Gate/Dispatch tensor contract without an NPU."""

from types import SimpleNamespace

import pytest
import torch

from deep_ep_experimental.megamoe import IntWeightSpec
from deep_ep_experimental.megamoe.int4_runtime import check_config


def make_buffer():
    return SimpleNamespace(
        _plan_bs=3, _device=torch.device("cpu"), hidden=3840, num_max_tokens_per_rank=10,
        x=torch.empty(10, 3840, dtype=torch.int8),
        x_sf=torch.empty(10, dtype=torch.float32),
        topk_idx=torch.empty(10, 8, dtype=torch.int64),
        topk_weights=torch.empty(10, 8, dtype=torch.float32),
    )


def test_gate_uses_existing_dispatch_storage_and_only_active_rows():
    from deep_ep_experimental.megamoe.int4_gate import gate_outputs

    b = make_buffer()
    b.x.fill_(63)
    b.x_sf.fill_(2)
    b.topk_idx.fill_(0)
    b.topk_weights.fill_(0)
    o = gate_outputs(torch.zeros(3, 3840, dtype=torch.bfloat16), b)
    for target, full in zip(o, (b.x, b.x_sf, b.topk_idx, b.topk_weights), strict=True):
        assert target.data_ptr() == full.data_ptr()
        target.fill_(7)
        assert torch.all(full[:3] == 7)
        assert torch.all(full[3:] != 7)


def test_gate_rejects_wrong_batch_or_alias():
    from deep_ep_experimental.megamoe.int4_gate import gate_outputs

    b = make_buffer()
    with pytest.raises(ValueError, match="x"):
        gate_outputs(torch.zeros(4, 3840, dtype=torch.bfloat16), b)
    b.x_sf = b.topk_weights.view(-1)[:10]
    with pytest.raises(ValueError, match="overlap"):
        gate_outputs(torch.zeros(3, 3840, dtype=torch.bfloat16), b)


@pytest.mark.parametrize("schedule", [
    "urma_gate_pack", "urma_gate_tile", "urma_gate_packet", "urma_gate_direct_return",
    "urma_gate_vector_return", "urma_gate_vector_combine", "urma_gate_vector_roundtrip", "urma_gate_tile_prefetch",
])
def test_gate_candidates_are_liquid_urma_schedules(monkeypatch, schedule):
    import torch.distributed as dist

    class Group:
        def size(self):
            return 16

    monkeypatch.setattr(dist, "ProcessGroup", Group)
    monkeypatch.setattr(dist, "get_backend", lambda _: "hccl")
    cfg = (Group(), 384, 512, 8, 3840, 1280)
    specs = tuple(IntWeightSpec.liquid256(0, k) for k in ("fc1", "fc2"))
    check_config(*cfg, specs, schedule)
    with pytest.raises(ValueError, match="liquid256"):
        check_config(*cfg, (IntWeightSpec(), IntWeightSpec()), schedule)


def test_packet_reserves_aligned_inbox_without_expanding_return():
    from deep_ep_experimental.megamoe.int4_urma import symmetric_bytes

    for width, experts in ((3840, 384), (4096, 640)):
        for cap in (1, 10, 448, 512):
            slots = 8 * cap
            exact = 4096 + 16 * experts * 4 + 16 * slots * (width + 32) + slots * (width + 4)
            assert symmetric_bytes(cap, width, experts, packet=True) == ((exact + (2 << 20) - 1) // (2 << 20)) * (2 << 20)
