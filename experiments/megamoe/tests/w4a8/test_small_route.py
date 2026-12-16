"""Small-route selection and stable metadata contract."""

import ctypes
from types import SimpleNamespace

import pytest
import torch

from deep_ep_experimental.megamoe.int4_runtime import uses_small_route
from deep_ep_experimental.megamoe.int4_urma import UrmaPlan


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("bs,experts", [(1, 384), (3, 640), (10, 640), (448, 384)])
def test_route_selection_and_metadata(bs, experts, dtype):
    small = bs <= 10
    schedule = "urma_gate_small_route"
    assert uses_small_route(schedule, bs) == small
    assert not uses_small_route("urma_gate_tile", bs)
    n = bs * 8
    values = [3, -1, experts - 1, 3, 0, experts, 0, (1 << (torch.iinfo(dtype).bits - 1)) - 1]
    ids = torch.tensor(values * bs, dtype=dtype)
    normalized = [x if 0 <= x < experts else experts for x in ids.tolist()]
    expected_perm = sorted(range(n), key=normalized.__getitem__)
    expected_ends = [sum(dest <= e for dest in normalized) for e in range(experts)]
    stream = 123
    used = []

    def launch(handle, ids_ptr, perm_ptr, ends_ptr, slots, num_experts, wide):
        used.append((handle, ids_ptr, slots, num_experts, wide))
        (ctypes.c_int32 * n).from_address(perm_ptr)[:] = expected_perm
        (ctypes.c_int32 * experts).from_address(ends_ptr)[:] = expected_ends

    plan = UrmaPlan.__new__(UrmaPlan)
    plan.small_route = small
    plan.device = ids.device
    plan.row_ids = None if small else torch.arange(n, dtype=torch.int32)
    plan.kernels = SimpleNamespace(lib=SimpleNamespace(liquid_small_route=launch))
    perm, ends = plan._route(ids, experts, lambda: (stream, None))
    assert perm.dtype == ends.dtype == torch.int32
    assert perm.tolist() == expected_perm
    assert ends.tolist() == expected_ends
    assert used == ([(stream, ids.data_ptr(), n, experts, dtype == torch.int64)] if small else [])
