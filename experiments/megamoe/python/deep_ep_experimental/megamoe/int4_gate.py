"""Gate-side dispatch preparation: the router hands over quantized rows straight to Dispatch."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from torch import Tensor


@dataclass(frozen=True)
class GateDispatch:
    """Rows quantized with the FC1 Smooth and laid out in dispatch order."""

    packed: Tensor  # INT8 [bs * 8, hidden], sorted position -> row
    scales: Tensor  # FP32 [bs * 8]
    permutation: Tensor  # INT32 [bs * 8], sorted position -> TopK slot
    ends: Tensor  # INT32 [experts], rows bound for the experts below each index


def gate_quant_dispatch(sym_buffer, weights, x):
    """Quantize after the gate has written topk_idx; pass the result as `dispatch` to int8_int4_mega_moe."""
    import torch

    buf = sym_buffer
    bs = buf._plan_bs
    if (x.dtype != torch.bfloat16 or not x.is_contiguous() or tuple(x.shape) != (bs, buf.hidden)
            or x.device != buf._device):
        raise ValueError(f"Expected contiguous BF16 input of shape {(bs, buf.hidden)} on {buf._device}")
    kernels = buf._runtime.kernels
    permutation, inverse, ends = kernels.gate_route(buf.topk_idx[:bs], buf.num_experts)
    packed, scales = kernels.gate_quant(x, weights.w1.smooth, inverse)
    return GateDispatch(packed, scales, permutation, ends)
