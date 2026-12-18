"""Static-capacity EP16 plan. Actual peer counts and expert ends stay on device."""

from __future__ import annotations

import ctypes
import os

from .int4_native import LiquidKernels
from .int4_runtime import SMALL_BATCHES


def symmetric_bytes(capacity, hidden, experts):
    # Handshake slots, source prefixes, 16 dispatch segments and one return segment.
    size = 4096 + 16 * experts * 4 + 17 * capacity * 8 * (hidden + 4)
    alignment = 2 << 20
    return (size + alignment - 1) // alignment * alignment


class UrmaKernels(LiquidKernels):
    def __init__(self, *, fused=False):
        super().__init__(urma=True, fused=fused)
        for func, pointers, integers in (
            (self.lib.liquid_barrier, 2, 1),
            (self.lib.liquid_send, 5, 5),
            (self.lib.liquid_map, 6, 4),
            (self.lib.liquid_move, 9, 5),
        ):
            func.argtypes = [ctypes.c_void_p] * pointers + [ctypes.c_int] * integers
            func.restype = None
        if fused:
            self.lib.liquid_route.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 3
            self.lib.liquid_route.restype = None
            self.lib.liquid_pack_dispatch.argtypes = [ctypes.c_void_p] * 7 + [ctypes.c_int] * 3
            self.lib.liquid_pack_dispatch.restype = None
            self.lib.liquid_smooth_dispatch.argtypes = self.lib.liquid_pack_dispatch.argtypes
            self.lib.liquid_smooth_dispatch.restype = None
            self.lib.liquid_combine.argtypes = [ctypes.c_void_p] * 8 + [ctypes.c_int] * 4
            self.lib.liquid_combine.restype = None


class UrmaPlan:
    """Single-stream plan. Graphs retain their own tensor arguments until buffer teardown."""

    def __init__(self, buf, bs):
        import torch
        from deep_ep._native import require_native

        self.bs = bs
        self.local = buf.num_experts // 16
        # prepare() agrees on BS across all ranks. Keep the symmetric allocation
        # at capacity, but use the active stride on both sides of each transfer.
        self.wire = (buf.group.rank(), bs * 8, buf.hidden, self.local)
        self.small = bs in SMALL_BATCHES
        self.base = require_native("integer URMA").megamoe_workspace_address(buf._runtime.native)
        self.kernels = buf._runtime.kernels
        if os.getenv('DEEPEP_MEGAMOE_STATIC_SHAPE','0') == '1':
            self.kernels = self.kernels.with_static_shape((buf.hidden,buf.intermediate_hidden,self.local,bs))
        self.device = buf._device
        self.workspace_bytes = 0
        if not self.kernels.fused:
            self.row_ids = torch.arange(bs * 8, device=self.device, dtype=torch.int32)
            self.workspace_bytes = self.row_ids.numel() * self.row_ids.element_size()
        self.warm_inputs = None
        self.graph_inputs = []

    def run(self, buf, weights, x, y, stats, *, trace=None):
        import torch

        rank, slots, width, local = self.wire
        rows = 16 * slots
        kernels = self.kernels if trace is None else trace.kernels
        lib = kernels.lib
        # Fetch the stream immediately before every direct launch. torch_npu
        # drains pending host tasks when exposing the underlying ACL stream.
        def context():
            return torch.npu.current_stream(self.device).npu_stream, self.base

        ids = buf.topk_idx[:self.bs].flatten()
        experts = local * 16
        if kernels.fused:
            inverse = torch.empty(slots, dtype=torch.int32, device=self.device)
            ends = inverse.new_empty(experts)
            lib.liquid_route(
                torch.npu.current_stream(self.device).npu_stream, ids.data_ptr(), inverse.data_ptr(),
                ends.data_ptr(), experts, slots, ids.element_size(),
            )
        else:
            dest = torch.where((ids >= 0) & (ids < experts), ids, experts).int()
            # Unique FP32-exact keys order equal experts by token and original slot.
            permutation = (dest * slots + self.row_ids).float().argsort().int()
            counts = torch.zeros(experts + 1, dtype=torch.int32, device=self.device)
            counts.scatter_add_(0, dest.long(), torch.ones_like(dest))
            ends = counts[:-1].cumsum(0, dtype=torch.int32)
        # The fused packer takes BF16 and channel multipliers. The other
        # paths take already quantized INT8 and one FP32 scale per token.
        fuse_smooth = kernels.fused and not self.small and x is not None
        if fuse_smooth:
            data, scales = x, weights.w1.smooth
        elif x is None:
            data, scales = buf.x[:self.bs], buf.x_sf[:self.bs]
        else:
            data, scales = kernels.quantize(x, weights.w1.smooth)
        if kernels.fused:
            packed = data.new_empty((slots, width), dtype=torch.int8), scales.new_empty(slots)
            pack = lib.liquid_smooth_dispatch if fuse_smooth else lib.liquid_pack_dispatch
            pack(
                torch.npu.current_stream(self.device).npu_stream, data.data_ptr(), scales.data_ptr(),
                inverse.data_ptr(), ends.data_ptr(), packed[0].data_ptr(), packed[1].data_ptr(),
                experts, slots, width,
            )
        else:
            tokens = (permutation // 8).long()
            packed = data.index_select(0, tokens), scales.index_select(0, tokens)

        def send(pair, returning):
            lib.liquid_send(*context(), ends.data_ptr(), pair[0].data_ptr(), pair[1].data_ptr(), *self.wire, returning)
            if not kernels.fused:
                lib.liquid_barrier(*context(), rank)

        def move(pair, mapping, phase):
            size = self.bs * 8 if phase == 2 else rows
            # Gather/scatter consumers read only active rows. Unpack leaves
            # masked slots untouched, so only that output needs zero fill.
            allocate = torch.zeros if phase == 2 else torch.empty
            data = allocate((size, width), device=self.device, dtype=torch.int8)
            scales = allocate(size, device=self.device, dtype=torch.float32)
            lib.liquid_move(
                *context(), pair[0].data_ptr(), pair[1].data_ptr(), data.data_ptr(), scales.data_ptr(),
                ends.data_ptr(), groups.data_ptr(), mapping.data_ptr(), *self.wire, phase,
            )
            return data, scales

        # Static senders handshake individually before reuse and after Quiet.
        if not kernels.fused:
            lib.liquid_barrier(*context(), rank)
        dispatch_overlap = getattr(kernels,'dispatch_overlap',False)
        if dispatch_overlap:
            from .int4_dispatch import tail_layout
            tail_layout(buf.num_max_tokens_per_rank,width,experts)
            if not getattr(buf._runtime,'dispatch_initialized',False):
                lib.liquid_dispatch_reset(*context(),width)
                buf._runtime.dispatch_initialized = True
            lib.liquid_dispatch_metadata(*context(),ends.data_ptr(),*self.wire)
        else:
            send(packed, False)
        groups = torch.empty(local, device=self.device, dtype=torch.int64)
        index = torch.empty(rows, device=self.device, dtype=torch.int32)
        row_experts = torch.empty_like(index)
        lib.liquid_map(*context(), ends.data_ptr(), groups.data_ptr(), index.data_ptr(), row_experts.data_ptr(), *self.wire)
        if dispatch_overlap:
            i = buf.intermediate_hidden
            rx_q = torch.empty((rows,width),device=self.device,dtype=torch.int8)
            rx_s = torch.empty(rows,device=self.device,dtype=torch.float32)
            d1 = torch.empty((rows,2*i),device=self.device,dtype=torch.int32)
            d2 = torch.empty((rows,width),device=self.device,dtype=torch.int32)
            act = torch.empty((rows,i),device=self.device,dtype=torch.int8)
            act_scale = torch.empty_like(rx_s)
            output = torch.empty_like(rx_q),torch.empty_like(rx_s)
            capacity = (rows+255)//256+local
            flags = torch.empty((capacity*88+28)*32,device=self.device,dtype=torch.int32)
            lib.liquid_dispatch_mix(*context(),packed[0].data_ptr(),packed[1].data_ptr(),ends.data_ptr(),
                rx_q.data_ptr(),rx_s.data_ptr(),groups.data_ptr(),
                weights.w1.tiles.data_ptr(),weights.w1.params.data_ptr(),weights.w1.scales.data_ptr(),
                weights.w2.tiles.data_ptr(),weights.w2.params.data_ptr(),weights.w2.scales.data_ptr(),
                weights.w2.smooth.data_ptr(),d1.data_ptr(),d2.data_ptr(),act.data_ptr(),act_scale.data_ptr(),
                output[0].data_ptr(),output[1].data_ptr(),index.data_ptr(),flags.data_ptr(),
                capacity,local,rank,slots,width)
        else:
            rx_q, rx_s = move(packed, index, 0)
            # The static GMM2 epilogue places codes/scales in source segments.
            output = kernels.grouped(rx_q, rx_s, groups, row_experts, weights, small=self.small,
                                     destinations=index if kernels.fused else None)
        tx = output if kernels.fused else move(output, index, 1)
        send(tx, True)
        if kernels.fused:
            lib.liquid_combine(
                *context(), tx[0].data_ptr(), tx[1].data_ptr(), inverse.data_ptr(), ends.data_ptr(),
                buf.topk_weights.data_ptr(), y.data_ptr(), *self.wire,
            )
        else:
            ordered = move(tx, permutation, 2)
            kernels.reduce(*ordered, buf.topk_weights[:self.bs], y)
        if stats is not None:
            stats.add_(torch.diff(groups, prepend=groups.new_zeros(1)).int())


def forward(buf, y, weights, x, stats, *, trace=None):
    from .int4_runtime import preflight

    capturing = buf._stream_is_capturing()
    bs = buf._plan_bs
    preflight(buf, bs, x, outputs=(y, weights, stats), capturing=capturing)
    plan = buf._plan
    current = (weights, x, buf.x, buf.x_sf, buf.topk_idx, buf.topk_weights)
    if capturing:
        if plan is None or plan.warm_inputs is None:
            raise RuntimeError("Warm up the integer URMA plan with the capture arguments first")
        if any(a is not b for a, b in zip(plan.warm_inputs, current)):
            raise ValueError("Changed URMA capture inputs require another warm-up")
        buf._graph_plans[bs] = plan
        plan.graph_inputs.append((*current, y, stats))
    plan.run(buf, weights, x, y, stats, trace=trace)
    if not capturing:
        plan.warm_inputs = current
    buf._last_integer_backend = "urma_static" if plan.kernels.fused else "urma_grouped"
