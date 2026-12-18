"""Exercise the direct return's output routing against the split path."""

from types import SimpleNamespace

import pytest
import torch

from deep_ep_experimental.megamoe.int4_native import LiquidKernels


@pytest.mark.parametrize("destinations", [
    [],
    [14, 0, 10, 20, 3, 7],              # Separate peers, a gap and reordering.
    [64, 65, 66, 67, 68, 69, 70, 71],  # One peer owns all active rows.
])
def test_direct_projection_writes_only_wire_positions(monkeypatch, destinations):
    # This is a CPU contract test of the Python launcher; ACL kernels are tested by EP16 Golden.
    rows, hidden, experts = 128, 256, 3
    q = torch.zeros(rows, 256, dtype=torch.int8)
    sf = torch.ones(rows)
    idx = torch.empty(rows, dtype=torch.int32)
    idx[:len(destinations)] = torch.tensor(destinations, dtype=torch.int32)
    ends = torch.tensor([0, len(destinations), len(destinations)], dtype=torch.int64)
    owner = torch.zeros(rows, dtype=torch.int32)
    dot = torch.empty(rows, hidden, dtype=torch.int32)
    weights = SimpleNamespace(gate_up=False, scales=torch.ones(experts, hidden))
    calls = []

    def launch(*args):
        calls.append(args)

    kernels = object.__new__(LiquidKernels)
    kernels.vector_return = False
    kernels.cache_fc1 = False
    kernels.matmul = lambda *_, **kw: dot
    kernels.lib = SimpleNamespace(liquid_epilogue_direct_return=launch)
    monkeypatch.setattr(torch, "npu", SimpleNamespace(current_stream=lambda _: SimpleNamespace(npu_stream=123)), raising=False)
    txq, txs = kernels.project(q, sf, weights, ends, owner, output_rows=idx)
    assert txq.shape == (rows, hidden) and txq.dtype == torch.int8
    assert txs.shape == (rows,) and txs.dtype == torch.float32
    assert calls == [(123, dot.data_ptr(), weights.scales.data_ptr(), sf.data_ptr(),
                      owner.data_ptr(), ends.data_ptr(), idx.data_ptr(),
                      txq.data_ptr(), txs.data_ptr(), experts, hidden)]
    weights.gate_up = True
    with pytest.raises(ValueError, match="FC2"):
        kernels.project(q, sf, weights, ends, owner, output_rows=idx)


@pytest.mark.parametrize("shape", [
    (3840, False, True, True, "vector"),
    (4096, False, True, True, "vector"),
    (4096, True, True, True, "direct"),
    (256, False, True, True, "direct"),
    (3840, False, True, False, "direct"),
    (4096, False, False, True, "unmapped"),
    (1536, False, False, True, "activation"),
    (1280, False, False, True, "cached"),
])
def test_epilogue_variants_only_replace_their_intended_projection(monkeypatch, shape):
    hidden, small, mapped, enabled, expected = shape
    activation = expected in ("activation", "cached")
    rows, experts = 4, 2
    q = torch.empty(rows, 256, dtype=torch.int8)
    sf = torch.empty(rows)
    idx = torch.tensor([3, 1, 2, 0], dtype=torch.int32)
    ends = torch.tensor([0, rows], dtype=torch.int64)
    owner = torch.ones(rows, dtype=torch.int32)
    dot = torch.empty(rows, hidden * (2 if activation else 1), dtype=torch.int32)
    weight = SimpleNamespace(gate_up=activation, scales=torch.empty(experts, dot.size(1)))
    smooth = torch.empty(hidden) if activation else None
    calls = []
    kernels = object.__new__(LiquidKernels)
    kernels.vector_return = enabled
    kernels.cache_fc1 = expected != "activation"
    kernels.matmul = lambda *_, **kw: dot
    kernels.lib = SimpleNamespace(
        liquid_epilogue=lambda *args: calls.append(("activation" if args[-1] else "unmapped", args)),
        liquid_epilogue_direct_return=lambda *args: calls.append(("direct", args)),
        liquid_epilogue_vector_return=lambda *args: calls.append(("vector", args)),
        liquid_epilogue_cached_fc1=lambda *args: calls.append(("cached", args)),
    )
    monkeypatch.setattr(torch, "npu", SimpleNamespace(current_stream=lambda _: SimpleNamespace(npu_stream=123)), raising=False)
    txq, txs = kernels.project(q, sf, weight, ends, owner, smooth, small=small, output_rows=idx if mapped else None)
    prefix = (123, dot.data_ptr(), weight.scales.data_ptr(), sf.data_ptr(), owner.data_ptr(), ends.data_ptr())
    outputs = (txq.data_ptr(), txs.data_ptr(), experts, hidden)
    if mapped:
        args = (idx.data_ptr(), *outputs)
    else:
        args = (None if smooth is None else smooth.data_ptr(), *outputs)
        if expected != "cached":
            args += (activation,)
    assert calls == [(expected, (*prefix, *args))]
