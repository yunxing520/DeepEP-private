# Copyright (c) 2026, Lu Lu
# Modified by liuzonggu 2026

"""Correctness-first eager runtime for the MXFP4 + LiquidGEMM MegaMoE recipe.

The transport uses ``torch.distributed.all_to_all_single`` for ProcessGroups (HCCL/Gloo)
or ``StoreGroup.all_to_all_bytes`` when only a host StoreGroup is available.  Compute
stages match the frozen contract in ``mxfp4_liquid_reference`` and use device matmuls
(BF16 GMM1, INT8xINT8 -> INT32 GMM2) on Ascend NPU.
"""

from __future__ import annotations

import numpy as np

from .mxfp4_liquid_reference import (
    E2M1_CODES,
    combine_quant,
    mxfp4_dequantize,
    mxfp4_quantize,
    rotate_last_dim,
)
from .validation import check_routing, collective_check


def _torch():
    import torch

    return torch


def _dtype_name(dtype) -> str:
    return str(dtype)


def _is_torch_tensor(value) -> bool:
    return hasattr(value, "detach") and hasattr(value, "device") and hasattr(value, "dtype")


def _tensor_like(value) -> bool:
    return hasattr(value, "shape") and hasattr(value, "dtype") and hasattr(value, "device")


class LiquidRuntime:
    """Minimal runtime surface shared with SymmBuffer lifecycle helpers."""

    def __init__(self, group, *, rank: int, world_size: int, timeout: int = 120):
        self.group = group
        self.rank = rank
        self.world_size = world_size
        self.timeout = timeout
        self.closed = False
        self.native = None

    def ensure_alive(self):
        if self.closed:
            raise RuntimeError("Buffer runtime has been destroyed")

    def barrier(self, stage="barrier"):
        if hasattr(self.group, "barrier"):
            self.group.barrier(stage)

    def close(self):
        self.closed = True


def _local_rank_world(group):
    import torch.distributed as dist

    if isinstance(group, dist.ProcessGroup):
        return dist.get_rank(group), dist.get_world_size(group)
    if hasattr(group, "rank") and hasattr(group, "size"):
        return group.rank(), group.size()
    raise TypeError("mxfp4 liquid recipe requires a ProcessGroup or StoreGroup")


def _all_to_all_variable(group, rank: int, world: int, tensor, send_counts, recv_counts, *, stage: str):
    """Variable-split all_to_all for row tensors, sorted by destination rank."""
    torch = _torch()
    import torch.distributed as dist

    send_counts = [int(c) for c in send_counts]
    recv_counts = [int(c) for c in recv_counts]
    if sum(send_counts) != tensor.shape[0]:
        raise ValueError(f"{stage}: send_counts sum differs from local rows")
    if world == 1:
        return tensor
    if hasattr(group, "all_to_all_bytes") and not isinstance(group, dist.ProcessGroup):
        array = tensor.detach().cpu().contiguous().numpy()
        tail = tuple(array.shape[1:])
        row_bytes = int(array.dtype.itemsize * (int(np.prod(tail)) if tail else 1))
        payloads = []
        offset = 0
        for count in send_counts:
            payloads.append(array[offset : offset + count].tobytes())
            offset += count
        received = group.all_to_all_bytes(payloads, stage=f"mxfp4_liquid:{stage}")
        chunks = []
        for source, payload in enumerate(received):
            count = recv_counts[source]
            if len(payload) != count * row_bytes:
                raise RuntimeError(f"{stage}: StoreGroup payload size mismatch from rank {source}")
            if count:
                chunks.append(np.frombuffer(payload, dtype=array.dtype).reshape((count, *tail)))
        if chunks:
            merged = np.ascontiguousarray(np.concatenate(chunks, axis=0))
        else:
            merged = np.empty((0, *tail), dtype=array.dtype)
        return torch.from_numpy(merged).to(tensor.device)

    if not isinstance(group, dist.ProcessGroup):
        raise TypeError("mxfp4 liquid transport requires ProcessGroup or StoreGroup")
    backend = str(dist.get_backend(group))
    if backend not in ("gloo", "hccl"):
        raise NotImplementedError(f"Unsupported ProcessGroup backend {backend!r} for mxfp4 liquid recipe")
    comm_device = tensor.device if backend == "hccl" else torch.device("cpu")
    local = tensor.to(comm_device, copy=False).contiguous()
    tail = tuple(local.shape[1:])
    output = torch.empty((sum(recv_counts), *tail), dtype=local.dtype, device=comm_device)
    dist.all_to_all_single(
        output,
        local,
        output_split_sizes=recv_counts,
        input_split_sizes=send_counts,
        group=group,
    )
    return output.to(tensor.device)


def _exchange_counts(group, rank: int, world: int, send_counts, device, *, stage: str):
    if world == 1:
        return [int(send_counts[0])]
    torch = _torch()
    counts = torch.tensor([int(c) for c in send_counts], dtype=torch.int32, device=device)
    received = _all_to_all_variable(
        group, rank, world, counts, [1] * world, [1] * world, stage=stage
    )
    return [int(v) for v in received.detach().cpu().tolist()]


def _mxfp4_dequantize_torch(packed, sf):
    torch = _torch()
    if packed.shape[0] == 0:
        hidden = int(packed.shape[1]) * 2
        return torch.empty((0, hidden), dtype=torch.bfloat16, device=packed.device)
    low = packed.to(torch.int64) & 15
    high = (packed.to(torch.int64) >> 4) & 15
    codes = torch.stack((low, high), dim=-1).reshape(packed.shape[0], -1)
    table = torch.tensor(E2M1_CODES.tolist(), dtype=torch.float32, device=packed.device)
    values = table[codes]
    sf_i = sf.to(torch.int32)
    bits = sf_i << 23
    bits = torch.where(sf_i == 0, torch.full_like(bits, 0x00400000), bits)
    scales = bits.view(torch.float32).repeat_interleave(32, dim=-1)
    return (values * scales).to(torch.bfloat16)


def _int8_matmul_torch(a, b_t):
    """[M,K] int8 x [K,N] int8 -> [M,N] int32 exact accumulation."""
    torch = _torch()
    if a.shape[0] == 0:
        return torch.empty((0, int(b_t.shape[1])), dtype=torch.int32, device=a.device)
    if a.device.type == "npu":
        import torch_npu

        unit = torch.ones(1, dtype=torch.float32, device=a.device)
        return torch_npu.npu_quant_matmul(a.contiguous(), b_t.contiguous(), unit, output_dtype=torch.int32)
    lhs = a.detach().cpu().numpy().astype(np.int64)
    rhs = b_t.detach().cpu().numpy().astype(np.int64)
    dot = lhs @ rhs
    if dot.size and (dot.min() < -(1 << 31) or dot.max() > (1 << 31) - 1):
        raise OverflowError("GMM2 INT32 accumulator overflow")
    return torch.from_numpy(dot.astype(np.int32)).to(a.device)


def validate_liquid_inputs(buf, bs: int, x=None) -> None:
    """Validate liquid buffer inputs without launching a kernel."""
    from deep_ep._runtime import integer

    torch = _torch()
    integer("BS", bs, 1, buf.num_max_tokens_per_rank)
    device = buf._device
    topk_idx = buf.topk_idx
    topk_weights = buf.topk_weights
    if topk_idx is None or topk_weights is None:
        raise ValueError("Assign sym_buffer.topk_idx and sym_buffer.topk_weights before validation")
    for name, tensor, dtypes in (
        ("topk_idx", topk_idx, (torch.int32, torch.int64)),
        ("topk_weights", topk_weights, (torch.float32,)),
    ):
        if not _tensor_like(tensor) or tensor.ndim != 2 or tensor.shape[1] != buf.num_topk:
            raise ValueError(f"{name} must be a 2D tensor [tokens,{buf.num_topk}]")
        if tensor.shape[0] < bs or tensor.shape[0] > buf.num_max_tokens_per_rank:
            raise ValueError(f"{name} row count must cover BS within capacity")
        if tensor.device != device or tensor.dtype not in dtypes or not tensor.is_contiguous():
            raise ValueError(f"{name} has unsupported dtype/device/contiguity")
    x_tensor = x if x is not None else buf.x
    if x_tensor is None:
        raise ValueError("Assign BF16 x to sym_buffer.x or pass x= to the call")
    if not _tensor_like(x_tensor) or x_tensor.ndim != 2 or x_tensor.shape[1] != buf.hidden:
        raise ValueError("x must be a 2D BF16 tensor [tokens,H]")
    if x is not None:
        if tuple(x_tensor.shape) != (bs, buf.hidden):
            raise ValueError("x override must be BF16 [BS,H]")
    elif x_tensor.shape[0] < bs or x_tensor.shape[0] > buf.num_max_tokens_per_rank:
        raise ValueError("sym_buffer.x row count must cover BS within capacity")
    if x_tensor.device != device or x_tensor.dtype != torch.bfloat16 or not x_tensor.is_contiguous():
        raise ValueError("x must be contiguous BF16 on the buffer device")
    detach = lambda value: value.detach() if hasattr(value, "detach") else value
    ids = detach(topk_idx[:bs]).cpu().tolist()
    probs = detach(topk_weights[:bs]).cpu().tolist()
    check_routing(ids, probs, buf.num_experts, buf.num_topk, allow_invalid=True)


def _validate_weights_for_buffer(weights, buf, local_experts: int):
    if not hasattr(weights, "w1_q") or not hasattr(weights, "w2_q4"):
        raise TypeError("weights must be an Mxfp4LiquidWeights instance")
    fields = weights.numpy_fields()
    if fields["w1_q"].shape[0] != local_experts or fields["w2_q4"].shape[0] != local_experts:
        raise ValueError("Weight local expert count differs from EP configuration")
    if fields["w1_q"].shape[1] != 2 * buf.intermediate_hidden or fields["w1_q"].shape[2] != buf.hidden // 2:
        raise ValueError("W1 shape differs from buffer H/I configuration")
    if fields["w2_q4"].shape[1:] != (buf.hidden, buf.intermediate_hidden // 2):
        raise ValueError("W2 shape differs from buffer H/I configuration")
    if weights.group_k != 64 or weights.mx_block != 32:
        raise ValueError("Only LQQ group_k=64 and MXFP4 block=32 are supported")
    if weights.w1_rotate_block not in (32, 128) or buf.hidden % weights.w1_rotate_block:
        raise ValueError("Invalid rotate_block for buffer hidden dimension")
    if getattr(buf, "rotate_block", None) is not None and buf.rotate_block != weights.w1_rotate_block:
        raise ValueError(
            f"Buffer rotate_block={buf.rotate_block} differs from weights rotate_block={weights.w1_rotate_block}"
        )
    if len(fields["smooth2"]) != buf.intermediate_hidden:
        raise ValueError("smooth2 length differs from intermediate_hidden")


def run_liquid_mega_moe(y, weights, buf, cumulative_local_expert_recv_stats=None, *, x=None):
    """Eager correctness-first forward for the MXFP4 + LiquidGEMM MegaMoE recipe."""
    torch = _torch()
    from .mxfp4_liquid_reference import resolve_rotate_matrix

    if buf.mma_type != "mxfp4xfp4_int8xint4":
        raise TypeError("run_liquid_mega_moe requires a SymmBuffer with mma_type='mxfp4xfp4_int8xint4'")
    if not _tensor_like(y) or y.ndim != 2 or y.dtype != torch.bfloat16:
        raise ValueError("y must be a BF16 [BS,H] tensor")
    if not y.is_contiguous() or y.device != buf._device:
        raise ValueError("y must be contiguous on the buffer device")
    if y.requires_grad:
        raise ValueError("mxfp4 liquid recipe is inference-only")
    bs = int(y.shape[0])
    if bs <= 0 or bs > buf.num_max_tokens_per_rank or y.shape[1] != buf.hidden:
        raise ValueError("y shape must be [BS,H] with 1 <= BS <= capacity")
    buf._runtime.ensure_alive()
    if buf._plan_bs != bs:
        buf.prepare(bs)
    validate_liquid_inputs(buf, bs, x=x)
    world = buf._runtime.world_size
    rank = buf._runtime.rank
    local_experts = buf.num_experts // world
    _validate_weights_for_buffer(weights, buf, local_experts)
    if cumulative_local_expert_recv_stats is not None:
        stats = cumulative_local_expert_recv_stats
        if (
            not _tensor_like(stats)
            or stats.dtype != torch.int32
            or stats.device != buf._device
            or tuple(stats.shape) != (local_experts,)
            or not stats.is_contiguous()
        ):
            raise ValueError("cumulative stats must be contiguous int32 [local_experts] on buffer device")
    device = buf._device
    hidden = buf.hidden
    intermediate = buf.intermediate_hidden
    topk = buf.num_topk
    total_experts = buf.num_experts

    ids_t = buf.topk_idx[:bs]
    probs_t = buf.topk_weights[:bs]
    if probs_t.dtype != torch.float32:
        probs_t = probs_t.to(torch.float32)
    ids_np = ids_t.detach().to(torch.int64).cpu().numpy()
    probs_np = probs_t.detach().to(torch.float32).cpu().numpy()
    x_tensor = x if x is not None else buf.x[:bs]
    x_np = x_tensor.detach().to(torch.float32).cpu().contiguous().numpy()
    if not np.isfinite(x_np).all():
        raise ValueError("x contains non-finite values")

    # 1) Dispatch quantization: each source token is rotated and quantized exactly once.
    rotate_matrix = weights.rotation_matrix()
    x_rot = rotate_last_dim(x_np, weights.w1_rotate_block, rotate_matrix)
    q_x_np, sf_x_np = mxfp4_quantize(x_rot)
    q_x_dev = torch.from_numpy(q_x_np).to(device)
    sf_x_dev = torch.from_numpy(sf_x_np).to(device)

    # 2) Route/fan-out slots for this source rank, ordered by destination rank.
    records = []
    for token in range(bs):
        for slot in range(topk):
            expert = int(ids_np[token, slot])
            if expert < 0:
                continue
            if expert >= total_experts:
                raise ValueError(f"topk_idx[{token},{slot}]={expert} exceeds global experts {total_experts}")
            target = expert // local_experts
            local = expert % local_experts
            records.append((target, local, token, slot))
    records.sort(key=lambda item: item[0])
    if records:
        arr = np.asarray(records, dtype=np.int64)
        targets = arr[:, 0]
        send_counts = np.bincount(targets, minlength=world).astype(np.int64).tolist()
        meta_np = np.stack(
            (arr[:, 1], arr[:, 2], arr[:, 3], np.full(arr.shape[0], rank, dtype=np.int64)), axis=1
        ).astype(np.int32)
        tokens_t = torch.from_numpy(arr[:, 2].astype(np.int64)).to(device)
        q_out = q_x_dev.index_select(0, tokens_t).contiguous()
        sf_out = sf_x_dev.index_select(0, tokens_t).contiguous()
        meta_out = torch.from_numpy(meta_np).to(device)
    else:
        send_counts = [0] * world
        q_out = torch.empty((0, hidden // 2), dtype=torch.uint8, device=device)
        sf_out = torch.empty((0, hidden // 32), dtype=torch.uint8, device=device)
        meta_out = torch.empty((0, 4), dtype=torch.int32, device=device)

    recv_counts = _exchange_counts(
        buf.group, rank, world, send_counts, device, stage="dispatch_counts"
    )
    q_rx = _all_to_all_variable(buf.group, rank, world, q_out, send_counts, recv_counts, stage="dispatch_a1")
    sf_rx = _all_to_all_variable(buf.group, rank, world, sf_out, send_counts, recv_counts, stage="dispatch_sfa")
    meta_rx = _all_to_all_variable(buf.group, rank, world, meta_out, send_counts, recv_counts, stage="dispatch_meta")

    total_rows = int(sum(recv_counts))
    if q_rx.shape[0] != total_rows or sf_rx.shape[0] != total_rows or meta_rx.shape[0] != total_rows:
        raise RuntimeError("Dispatch exchange row count mismatch")
    meta_rx_np = meta_rx.detach().cpu().numpy().astype(np.int64, copy=False)
    if total_rows:
        # Expanded order: local expert -> source rank -> source token -> topk slot.
        order_np = np.lexsort(
            (meta_rx_np[:, 2], meta_rx_np[:, 1], meta_rx_np[:, 3], meta_rx_np[:, 0])
        )
        order_t = torch.from_numpy(order_np.astype(np.int64)).to(device)
        q_exp = q_rx.index_select(0, order_t).contiguous()
        sf_exp = sf_rx.index_select(0, order_t).contiguous()
        meta_exp_np = meta_rx_np[order_np]
        counts_e = np.bincount(meta_exp_np[:, 0], minlength=local_experts).astype(np.int64)
    else:
        order_np = np.empty((0,), dtype=np.int64)
        q_exp = q_rx
        sf_exp = sf_rx
        meta_exp_np = np.empty((0, 4), dtype=np.int64)
        counts_e = np.zeros((local_experts,), dtype=np.int64)

    # 3) GMM1 (MXFP4 x MXFP4 -> BF16), SwigluQuant, GMM2 (INT8 x LQQ INT4 -> INT32 -> BF16).
    a1_bf16 = _mxfp4_dequantize_torch(q_exp, sf_exp)
    smooth2_dev = weights.device_smooth2(device)
    s1_dev = weights.device_s1(device)
    y2_all = torch.empty((total_rows, hidden), dtype=torch.bfloat16, device=device)
    start = 0
    for local in range(local_experts):
        count = int(counts_e[local])
        end = start + count
        if count:
            a_e = a1_bf16[start:end]
            w1_e = weights.device_w1_bf16(local, device)
            if device.type == "npu":
                y1 = torch.matmul(a_e, w1_e.t())
            else:
                y1 = (torch.matmul(a_e.to(torch.float32), w1_e.t().to(torch.float32))).to(torch.bfloat16)
            gate = y1[:, :intermediate].to(torch.float32)
            up = y1[:, intermediate:].to(torch.float32)
            sigmoid = 1.0 / (1.0 + torch.exp((-gate).clamp(-80.0, 80.0)))
            act = (gate * sigmoid * up).to(torch.bfloat16)
            v = act.to(torch.float32) * smooth2_dev.unsqueeze(0)
            amax = torch.amax(torch.abs(v), dim=1)
            s2 = torch.clamp(amax, min=1e-12) / 127.0
            q2 = torch.clamp(torch.round(v / s2.unsqueeze(1)), -127.0, 127.0).to(torch.int8)
            w2_e = weights.device_w2_i8(local, device)
            dot = _int8_matmul_torch(q2, w2_e.t().contiguous())
            y2 = (
                dot.to(torch.float32) * s2.unsqueeze(1) * s1_dev[local].unsqueeze(0)
            ).to(torch.bfloat16)
            y2_all[start:end] = y2
        start = end

    # 4) Combine send quantization: per expanded row INT8 + FP32 scale.
    if total_rows:
        y2_f = y2_all.to(torch.float32)
        amax = torch.amax(torch.abs(y2_f), dim=1)
        sc_all = torch.clamp(amax, min=1e-12) / 127.0
        qc_all = torch.clamp(torch.round(y2_f / sc_all.unsqueeze(1)), -127.0, 127.0).to(torch.int8)
        src_col = meta_exp_np[:, 3]
        ret_order_np = np.argsort(src_col, kind="stable")
        ret_order_t = torch.from_numpy(ret_order_np.astype(np.int64)).to(device)
        qc_send = qc_all.index_select(0, ret_order_t).contiguous()
        sc_send = sc_all.index_select(0, ret_order_t).contiguous()
        ret_meta_np = meta_exp_np[ret_order_np][:, 1:3].astype(np.int32)
        ret_meta_send = torch.from_numpy(ret_meta_np).to(device)
        send_counts_ret = np.bincount(src_col, minlength=world).astype(np.int64).tolist()
    else:
        qc_send = torch.empty((0, hidden), dtype=torch.int8, device=device)
        sc_send = torch.empty((0,), dtype=torch.float32, device=device)
        ret_meta_send = torch.empty((0, 2), dtype=torch.int32, device=device)
        send_counts_ret = [0] * world

    recv_counts_ret = _exchange_counts(
        buf.group, rank, world, send_counts_ret, device, stage="return_counts"
    )
    qc_rx = _all_to_all_variable(
        buf.group, rank, world, qc_send, send_counts_ret, recv_counts_ret, stage="return_qc"
    )
    sc_rx = _all_to_all_variable(
        buf.group, rank, world, sc_send, send_counts_ret, recv_counts_ret, stage="return_sc"
    )
    ret_meta_rx = _all_to_all_variable(
        buf.group, rank, world, ret_meta_send, send_counts_ret, recv_counts_ret, stage="return_meta"
    )
    total_ret = int(sum(recv_counts_ret))
    if qc_rx.shape[0] != total_ret or sc_rx.shape[0] != total_ret or ret_meta_rx.shape[0] != total_ret:
        raise RuntimeError("Return exchange row count mismatch")

    # 5) Receive-side dequantize, multiply route weight, FP32 reduction in slot order.
    slots_qc = torch.zeros((bs * topk, hidden), dtype=torch.int8, device=device)
    slots_sc = torch.zeros((bs * topk,), dtype=torch.float32, device=device)
    ret_meta_rx_np = ret_meta_rx.detach().cpu().numpy().astype(np.int64, copy=False)
    offset = 0
    for source in range(world):
        count = int(recv_counts_ret[source])
        if count == 0:
            continue
        span = slice(offset, offset + count)
        slots = ret_meta_rx_np[span]
        flat_idx = torch.from_numpy((slots[:, 0] * topk + slots[:, 1]).astype(np.int64)).to(device)
        slots_qc.index_copy_(0, flat_idx, qc_rx[span].to(torch.int8))
        slots_sc.index_copy_(0, flat_idx, sc_rx[span].to(torch.float32))
        offset += count
    q_view = slots_qc.view(bs, topk, hidden).to(torch.float32)
    sc_view = slots_sc.view(bs, topk)
    acc = torch.zeros((bs, hidden), dtype=torch.float32, device=device)
    for slot in range(topk):
        contrib = q_view[:, slot] * sc_view[:, slot].unsqueeze(1)
        acc = acc + contrib * probs_t[:, slot].unsqueeze(1)
    y.copy_(acc.to(torch.bfloat16))

    if cumulative_local_expert_recv_stats is not None:
        counts_tensor = torch.from_numpy(counts_e.astype(np.int32)).to(device)
        cumulative_local_expert_recv_stats.add_(counts_tensor)
    buf._liquid_last_backend = "eager_mxfp4_liquid"


def mxfp4_liquid_mega_moe(
    y,
    weights,
    sym_buffer,
    cumulative_local_expert_recv_stats=None,
    *,
    x=None,
    activation_clamp=None,
) -> None:
    """Write BF16 ``y`` in place and return ``None``.

    ``weights`` is an immutable :class:`Mxfp4LiquidWeights`; ``sym_buffer`` must have
    ``mma_type='mxfp4xfp4_int8xint4'``.  ``x`` optionally overrides ``sym_buffer.x``.
    """
    from .mxfp4_liquid import Mxfp4LiquidWeights

    if activation_clamp not in (None, 0, 0.0):
        raise NotImplementedError("mxfp4 liquid recipe fixes the default SwiGLU formula")
    if not hasattr(sym_buffer, "mma_type"):
        raise TypeError("sym_buffer must be a MegaMoE SymmBuffer")
    if not isinstance(weights, Mxfp4LiquidWeights):
        raise TypeError("weights must be produced by prepare_mxfp4_liquid_weights")
    torch = _torch()
    with sym_buffer._lock, torch.no_grad():
        sym_buffer._runtime.ensure_alive()
        run_liquid_mega_moe(
            y,
            weights,
            sym_buffer,
            cumulative_local_expert_recv_stats,
            x=x,
        )


__all__ = [
    "LiquidRuntime",
    "mxfp4_liquid_mega_moe",
    "run_liquid_mega_moe",
    "validate_liquid_inputs",
]
