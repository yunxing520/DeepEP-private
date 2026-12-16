"""Gate producer for the phase-one prequantized Dispatch contract."""

from __future__ import annotations

from typing import NamedTuple, TYPE_CHECKING

from .int4_runtime import _tensor, check_batch
from .int4_weights import Int4Weights

if TYPE_CHECKING:
    from torch import Tensor


class Int4GateOutput(NamedTuple):
    q: Tensor
    scale: Tensor
    topk_idx: Tensor
    topk_weights: Tensor


def gate_outputs(x, buf):
    import torch

    bs, cap = buf._plan_bs, buf.num_max_tokens_per_rank
    check_batch(bs, cap)
    device = buf._device
    _tensor(x, "x", device, (torch.bfloat16,), (bs, buf.hidden))
    _tensor(buf.x, "Gate q", device, (torch.int8,), (cap, buf.hidden))
    _tensor(buf.x_sf, "Gate scale", device, (torch.float32,), (cap,))
    _tensor(buf.topk_idx, "Gate topk_idx", device, (torch.int64,), (cap, 8))
    _tensor(buf.topk_weights, "Gate topk_weights", device, (torch.float32,), (cap, 8))
    outputs = Int4GateOutput(buf.x[:bs], buf.x_sf[:bs], buf.topk_idx[:bs], buf.topk_weights[:bs])
    addresses = [t.untyped_storage().data_ptr() for t in (x, *outputs)]
    if len(set(addresses)) != len(addresses):
        raise ValueError("Gate input and outputs must not overlap")
    return outputs


def int8_int4_mega_gate(x, weights, sym_buffer, *, router=None):
    """Run the model router and FC1 SmoothQuant into the Dispatch inputs.

    Call after prepare(BS). The optional router accepts the original BF16 x and
    writes the supplied out=(INT64 IDs, FP32 weights) views. With no router, the
    caller must have populated the route views. Returned views belong to the
    buffer and are overwritten on reuse.

    Follow with int8_int4_mega_moe(y, weights, sym_buffer) on the same stream
    using the same prepared weights, or establish an explicit stream dependency.
    Do not interleave two requests on one buffer. For ACLGraph, warm up and
    capture both calls with stable tensor storage and a graph-safe router.
    """
    import torch
    from .api import SymmBuffer, URMA_SCHEDULES

    buf = sym_buffer
    if not isinstance(buf, SymmBuffer) or buf.mma_type != "int8xint4" or buf.schedule not in URMA_SCHEDULES:
        raise TypeError("Gate requires an INT8xINT4 URMA SymmBuffer")
    if not isinstance(weights, Int4Weights) or weights.spec != buf.quant_spec or weights.w1.smooth is None:
        raise ValueError("Gate requires matching prepared LiquidQuant weights and FC1 Smooth")
    with buf._lock, torch.no_grad():
        buf._runtime.ensure_alive()
        outputs = gate_outputs(x, buf)
        smooth = weights.w1.smooth
        _tensor(smooth, "FC1 Smooth", buf._device, (torch.float32,), (buf.hidden,))
        if any(t.untyped_storage().data_ptr() == smooth.untyped_storage().data_ptr() for t in outputs):
            raise ValueError("Gate FC1 Smooth and outputs must not overlap")
        if router is not None:
            router(x, out=(outputs.topk_idx, outputs.topk_weights))
        buf._runtime.kernels.quantize_into(x, smooth, outputs.q, outputs.scale)
        return outputs
