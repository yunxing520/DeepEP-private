"""Eager INT4 integer execution for bring-up on CPU and Ascend."""

from __future__ import annotations

from .int4_weights import Int4Projection


def quantize_rows(x, smooth=None, *, liquid=False):
    import torch

    values = x.float()
    if smooth is not None:
        values = values * smooth
    maximum = values.abs().amax(dim=-1)
    # Scalar division may lower to reciprocal multiplication on NPU and flip RNE ties.
    divisor = torch.full_like(maximum, 127.0)
    if liquid or smooth is not None:
        scales = maximum.clamp_min(1e-12) / divisor
    else:
        scales = torch.where(maximum == 0, 1.0, maximum / divisor)
    codes = torch.round(values / scales[:, None]).clamp(-127, 127).to(torch.int8)
    return codes, scales


def _decode_groups(weight: Int4Projection, expert):
    """Expand one expert from its physical tiles to [groups,N,256]."""
    import torch

    tiles = weight.tiles[expert]
    nb, groups = tiles.shape[:2]
    if weight.tiles.ndim == 6:
        pairs = tiles.permute(1, 0, 3, 2, 4)
        codes = torch.cat((pairs & 15, pairs >> 4), dim=-1).reshape(groups, nb * 256, 256)
    else:
        pairs = tiles.permute(1, 0, 3, 4, 2, 5).reshape(groups, nb * 256, 128)
        codes = torch.stack((pairs & 15, pairs >> 4), dim=-1).reshape(groups, nb * 256, 256)
    if weight.params is not None:
        # K256 tiles contain four consecutive K64 parameter rows per output channel.
        group_k = weight.spec.group_k
        codes = codes.view(groups, nb * 256, 256 // group_k, group_k)
        params = weight.params[expert].reshape(nb, groups, 256 // group_k, 256, 2)
        params = params.permute(1, 0, 3, 2, 4).reshape(groups, nb * 256, 256 // group_k, 1, 2)
        step, offset = params.unbind(-1)
        # Preparation checked every code against the byte carry bound.
        return ((codes * step + offset) ^ 128).view(torch.int8).flatten(2)
    if weight.spec.encoding == "signed_group":
        codes = (codes ^ 8).to(torch.int8) - 8
    else:
        codes = codes.to(torch.int8)
    if weight.zeros is not None:
        zeros = weight.zeros[expert].transpose(0, 1).reshape(groups, nb * 256, 1)
        codes = codes - zeros.to(torch.int8)
    return codes


def _integer_mm(lhs, rhs):
    import torch

    if lhs.device.type == "npu":
        import torch_npu

        unit = torch.ones(1, device=lhs.device, dtype=torch.float32)
        return torch_npu.npu_quant_matmul(lhs, rhs, unit, output_dtype=torch.int32)
    return lhs.int() @ rhs.int()


def _group_project(q, sx, weight, expert, codes):
    groups, columns, _ = codes.shape
    lhs = q.reshape(q.size(0), groups, 256).transpose(0, 1).contiguous()
    partials = _integer_mm(lhs, codes.transpose(1, 2))
    scales = weight.scales[expert].transpose(0, 1).reshape(groups, columns)
    products = partials.float() * scales[:, None, :]
    # Group order is part of the contract, including FP32 rounding after each addition.
    total = products[0]
    for group in range(1, groups):
        total = total + products[group]
    return (total * sx[:, None]).bfloat16()


def project(q, sx, weight: Int4Projection, expert):
    """LiquidQuant restores signed bytes before one full-K INT32 dot product."""
    codes = _decode_groups(weight, expert)
    groups, columns, _ = codes.shape
    rows = q.size(0)
    if weight.params is None:
        result = _group_project(q, sx, weight, expert, codes)
    else:
        matrix = codes.transpose(0, 1).reshape(columns, groups * 256)
        dot = _integer_mm(q, matrix.T)
        channel_scale = weight.scales[expert].reshape(1, columns)
        result = (dot.float() * sx[:, None] * channel_scale).bfloat16()
    if weight.gate_up:
        result = result.reshape(rows, columns // 256, 2, 128).transpose(1, 2).reshape(rows, columns)
    return result


def expert_forward(q, sx, weights, expert):
    import torch

    gate, up = project(q, sx, weights.w1, expert).float().chunk(2, dim=1)
    liquid = weights.w1.params is not None
    if liquid:
        silu = gate * torch.sigmoid(gate)
    else:
        silu = gate / (1.0 + torch.exp((-gate).clamp(-80, 80)))
    qa, sa = quantize_rows((silu * up).bfloat16(), weights.w2.smooth)
    y2 = project(qa, sa, weights.w2, expert)
    return quantize_rows(y2, liquid=liquid)


def reduce_slots(q, scales, route_weights, *, round_bf16=False):
    """Accumulate contributions in original TopK slot order."""
    import torch

    result = torch.zeros((q.shape[0], q.shape[2]), device=q.device, dtype=torch.float32)
    for slot in range(q.shape[1]):
        contribution = q[:, slot].float() * scales[:, slot, None]
        if round_bf16:
            contribution = contribution.bfloat16().float()
        result.add_(contribution * route_weights[:, slot, None])
    return result.bfloat16()
