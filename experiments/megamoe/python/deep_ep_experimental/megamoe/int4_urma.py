"""Static-capacity EP16 plan. Actual peer counts and expert ends stay on device."""

from __future__ import annotations

import ctypes
import os

from .int4_native import RETURN_SCALE_BYTES, LiquidKernels
from .int4_runtime import SMALL_BATCHES

# Fixed source directory shared by every captured batch size (Wire::SourceMeta).
SOURCE_WORDS = 16 * (512 * 8 + 32)


def symmetric_bytes(capacity, hidden, experts, *, bf16_return=False, group_return=False):
    # Handshake slots, source prefixes, 16 dispatch segments and one return segment.
    return_bytes = 2 * hidden if bf16_return else hidden + 4
    if group_return:
        return_bytes = hidden + RETURN_SCALE_BYTES
    size = 4096 + (16 * experts + SOURCE_WORDS) * 4 + capacity * 8 * (16 * (hidden + 4) + return_bytes)
    alignment = 2 << 20
    return (size + alignment - 1) // alignment * alignment


class UrmaKernels(LiquidKernels):
    def __init__(self, *, fused=False, trace=False, group_k=256, bf16_return=False, group_return=False):
        super().__init__(urma=True, fused=fused, trace=trace, group_k=group_k,
                         bf16_return=bf16_return, group_return=group_return)
        for func, pointers, integers in (
            (self.lib.liquid_barrier, 2, 1),
            (self.lib.liquid_send, 5, 6),
            (self.lib.liquid_map, 11, 6),
            (self.lib.liquid_move, 9, 6),
        ):
            func.argtypes = [ctypes.c_void_p] * pointers + [ctypes.c_int] * integers
            func.restype = None
        if fused:
            self.lib.liquid_standalone_slots.argtypes = [ctypes.c_int]
            self.lib.liquid_standalone_slots.restype = ctypes.c_int
            self.lib.liquid_gmm_activation.argtypes = [ctypes.c_void_p] * 23 + [ctypes.c_int] * 6
            self.lib.liquid_gmm_activation.restype = None
            self.lib.liquid_route.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 3
            self.lib.liquid_route.restype = None
            self.lib.liquid_route_pack.argtypes = [ctypes.c_void_p] * 8 + [ctypes.c_int] * 3
            self.lib.liquid_route_pack.restype = None
            self.lib.liquid_route_pack_int8.argtypes = [*self.lib.liquid_route_pack.argtypes, ctypes.c_void_p, ctypes.c_int]
            self.lib.liquid_route_pack_int8.restype = None
            self.lib.liquid_pack_dispatch.argtypes = [ctypes.c_void_p] * 7 + [ctypes.c_int] * 3
            self.lib.liquid_pack_dispatch.restype = None
            self.lib.liquid_smooth_dispatch.argtypes = self.lib.liquid_pack_dispatch.argtypes
            self.lib.liquid_smooth_dispatch.restype = None
            self.lib.liquid_return.argtypes = [ctypes.c_void_p] * 10 + [ctypes.c_int] * 6
            self.lib.liquid_return.restype = None
            self.lib.liquid_combine_return.argtypes = [ctypes.c_void_p] * 15 + [ctypes.c_int] * 6
            self.lib.liquid_combine_return.restype = None
            self.lib.liquid_combine.argtypes = [ctypes.c_void_p] * 9 + [ctypes.c_int] * 5
            self.lib.liquid_combine.restype = None
        if trace:
            for function in (
                self.lib.liquid_route, self.lib.liquid_route_pack, self.lib.liquid_route_pack_int8,
                self.lib.liquid_pack_dispatch, self.lib.liquid_smooth_dispatch,
                self.lib.liquid_send, self.lib.liquid_map, self.lib.liquid_move, self.lib.liquid_return,
                self.lib.liquid_gmm_activation, self.lib.liquid_combine, self.lib.liquid_combine_return,
            ):
                function.argtypes = [*function.argtypes, ctypes.c_void_p]


class UrmaPlan:
    """Single-stream plan. Graphs retain their own tensor arguments until buffer teardown."""

    def __init__(self, buf, bs):
        import torch
        from deep_ep._native import require_native

        self.bs = bs
        self.local = buf.num_experts // 16
        # Active strides within the two regions, fixed boundary across graph replays.
        self.wire = (buf.group.rank(), bs * 8, buf.hidden, self.local, buf.num_max_tokens_per_rank * 8)
        self.kernels = buf._runtime.kernels
        # MTE reads use peer mappings. The return path owns each peer queue.
        # Fifteen peer headers (32 words each) share the sixteenth scale stripe.
        # On sparse per-token returns the fused prefix protocol can diverge
        # on a fresh launch. Use the staged reader below one 128-token
        # source stripe. All peers decide from the global shape.
        per_token = not (self.kernels.bf16_return or self.kernels.group_return)
        min_slots = 128 * 8 if per_token else 15 * 32
        self.hybrid = (self.kernels.fused and bs * 8 >= min_slots and self.local == 24 and
                       os.getenv("DEEPEP_MEGAMOE_RESOURCE_MODE") != "elastic")
        self.small = bs in SMALL_BATCHES
        if self.kernels.fused:
            self.small = bs * 8 <= self.kernels.lib.liquid_standalone_slots(self.local)
        self.base = require_native("integer URMA").megamoe_workspace_address(buf._runtime.native)
        self.device = buf._device
        self.workspace_bytes = 0
        if not self.kernels.fused:
            self.row_ids = torch.arange(bs * 8, device=self.device, dtype=torch.int32)
            self.workspace_bytes = self.row_ids.numel() * self.row_ids.element_size()
        self.warm_inputs = None
        self.graph_inputs = []

    def run(self, buf, weights, x, y, stats, *, timer=None):
        import torch

        rank, slots, width, local, _ = self.wire
        rows = 16 * slots
        kernels = self.kernels if timer is None else buf._runtime.trace_kernels
        trace_args = () if timer is None else (timer.data_ptr(),)
        lib = kernels.lib
        # Fetch the stream immediately before every direct launch. torch_npu
        # drains pending host tasks when exposing the underlying ACL stream.
        def context():
            return torch.npu.current_stream(self.device).npu_stream, self.base

        ids = buf.topk_idx[:self.bs].flatten()
        experts = local * 16
        fuse_smooth = kernels.fused and x is not None
        # All ranks must use the same wire layout even when callers use
        # different index widths. Preflight validates the global expert IDs.
        merged = self.hybrid and not fuse_smooth
        if merged or kernels.bf16_return or kernels.group_return:
            ids = ids.int()
        route_pack = kernels.fused and ids.element_size() == 4
        if kernels.fused:
            if merged and not (kernels.bf16_return or kernels.group_return):
                # Map writes the inverse after the prefix. Keep this private
                # through Combine even if a peer publishes a different BS.
                routing = torch.empty(experts + slots, dtype=torch.int32, device=self.device)
                ends, inverse = routing[:experts], routing[experts:]
            else:
                inverse = torch.empty(slots, dtype=torch.int32, device=self.device)
                ends = inverse.new_empty(experts)
            if not route_pack:
                lib.liquid_route(
                    torch.npu.current_stream(self.device).npu_stream, ids.data_ptr(), inverse.data_ptr(),
                    ends.data_ptr(), experts, slots, ids.element_size(),
                    *trace_args,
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
        if fuse_smooth:
            data, scales = x, weights.w1.smooth
        elif x is None:
            data, scales = buf.x[:self.bs], buf.x_sf[:self.bs]
        else:
            data, scales = kernels.quantize(x, weights.w1.smooth, trace_args=trace_args)
        if kernels.fused:
            # The per-token path publishes raw tokens in its symmetric stripe.
            # Receivers build their own row boundaries and inverse in Map.
            if merged:
                dispatch_s = self.base + 4096 + 16 * experts * 4
                inbox = dispatch_s + SOURCE_WORDS * 4
                dispatch_q = inbox + rank * slots * width
            else:
                packed = data.new_empty((slots, width), dtype=torch.int8), scales.new_empty(slots)
                dispatch_q, dispatch_s = packed[0].data_ptr(), packed[1].data_ptr()
            if route_pack:
                pack = lib.liquid_route_pack if fuse_smooth else lib.liquid_route_pack_int8
                peer_args = () if fuse_smooth else (self.base if merged else None, rank)
                pack(
                    torch.npu.current_stream(self.device).npu_stream, ids.data_ptr(), inverse.data_ptr(), ends.data_ptr(),
                    data.data_ptr(), scales.data_ptr(), dispatch_q, dispatch_s,
                    experts, slots, width, *peer_args, *trace_args,
                )
            else:
                pack = lib.liquid_smooth_dispatch if fuse_smooth else lib.liquid_pack_dispatch
                pack(
                    torch.npu.current_stream(self.device).npu_stream, data.data_ptr(), scales.data_ptr(),
                    inverse.data_ptr(), ends.data_ptr(), dispatch_q, dispatch_s,
                    experts, slots, width,
                    *trace_args,
                )
        else:
            tokens = (permutation // 8).long()
            packed = data.index_select(0, tokens), scales.index_select(0, tokens)
            dispatch_q, dispatch_s = packed[0].data_ptr(), packed[1].data_ptr()

        def payload(pair):
            data, scale = pair
            return data.data_ptr(), None if scale is None else scale.data_ptr()

        def send(pair, returning):
            lib.liquid_send(*context(), ends.data_ptr(), *payload(pair), *self.wire, returning, *trace_args)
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
                ends.data_ptr(), groups.data_ptr(), mapping.data_ptr(), *self.wire, phase, *trace_args,
            )
            return data, scales

        # The grouped path reuses the symmetric inbox across launches.
        if not kernels.fused:
            lib.liquid_barrier(*context(), rank)
        if not merged:
            send(packed, False)
        # The fused large-batch map appends the common dispatch boundary.
        group_count = local + int(kernels.fused and not self.small)
        groups = torch.empty(group_count, device=self.device, dtype=torch.int64)
        index = torch.empty(rows, device=self.device, dtype=torch.int32)
        row_experts = torch.empty_like(index)
        # Each map warp copies a single source/expert run. Longer hot runs
        # benefit from the row-parallel gather even on the standalone path.
        gather_in_map = kernels.fused and self.bs <= 8
        outputs = (None, None)
        gather_in_mix = kernels.fused and not self.small
        if gather_in_map or gather_in_mix:
            # Only the short MIX needs a GM counter for activation readiness.
            completion = index.new_empty((1, 32)) if gather_in_map else None
            rx_q = torch.empty((rows, width), dtype=torch.int8, device=self.device)
            rx_s = scales.new_empty(rows)
        if gather_in_map:
            outputs = rx_q.data_ptr(), rx_s.data_ptr()
        stats_ptr = None if stats is None else stats.data_ptr()
        if not merged:
            lib.liquid_map(*context(), ends.data_ptr(), groups.data_ptr(), index.data_ptr(), row_experts.data_ptr(),
                           stats_ptr, dispatch_q, dispatch_s, *outputs, *self.wire, False, *trace_args)
        if not (gather_in_map or gather_in_mix):
            rx_q, rx_s = move(packed, index, 0)
        if gather_in_mix or gather_in_map:
            # Outbound peer slots may alias still-live FC1 inputs in expert
            # order. Keep them separate until the final per-peer Quiet.
            if kernels.group_return:
                tx = (rx_q.new_empty((rows, width + RETURN_SCALE_BYTES)), None)
            elif kernels.bf16_return:
                tx = (torch.empty_like(rx_q, dtype=torch.bfloat16), None)
            else:
                tx = (torch.empty_like(rx_q), torch.empty_like(rx_s))
            intermediate = buf.intermediate_hidden
            qa = rx_q.new_empty((rows, intermediate))
            sa = torch.empty_like(rx_s)
            # Both shapes have H >= 2I. FC2 reuses FC1 rows after SwiGLU reads them.
            dot = index.new_empty((rows, width))
            lib.liquid_gmm_activation(
                torch.npu.current_stream(self.device).npu_stream, rx_q.data_ptr(), weights.w1.tiles.data_ptr(),
                weights.w1.params.data_ptr(), groups.data_ptr(), dot.data_ptr(), weights.w1.scales.data_ptr(),
                rx_s.data_ptr(), row_experts.data_ptr(), weights.w2.smooth.data_ptr(), qa.data_ptr(), sa.data_ptr(),
                completion.data_ptr() if gather_in_map else stats_ptr, self.base, ends.data_ptr(),
                dispatch_q, dispatch_s,
                *payload(tx), index.data_ptr(), weights.w2.tiles.data_ptr(),
                weights.w2.params.data_ptr(), weights.w2.scales.data_ptr(), *self.wire, merged, *trace_args,
            )
            del completion
            if gather_in_map:
                send(tx, True)
            elif merged:
                lib.liquid_combine_return(
                    *context(), dot.data_ptr(), weights.w2.scales.data_ptr(), sa.data_ptr(), row_experts.data_ptr(),
                    groups.data_ptr(), index.data_ptr(), *payload(tx), inverse.data_ptr(),
                    ends.data_ptr(), buf.topk_weights.data_ptr(), y.data_ptr(), ids.data_ptr(),
                    *self.wire, merged, *trace_args,
                )
                return
            else:
                lib.liquid_return(
                    *context(), dot.data_ptr(), weights.w2.scales.data_ptr(), sa.data_ptr(), row_experts.data_ptr(),
                    groups.data_ptr(), index.data_ptr(), *payload(tx), *self.wire, merged, *trace_args,
                )
        else:
            # The short static path uses vector epilogues and one send.
            # Only the grouped backend needs sparse decoding for small BS.
            output = kernels.grouped(
                rx_q, rx_s, groups, row_experts, weights, small=self.small and not kernels.fused,
                destinations=index if kernels.fused else None, trace_args=trace_args,
            )
            tx = output if kernels.fused else move(output, index, 1)
            send(tx, True)
        if kernels.fused:
            lib.liquid_combine(
                *context(), *payload(tx), inverse.data_ptr(), ends.data_ptr(),
                buf.topk_weights.data_ptr(), y.data_ptr(), ids.data_ptr(), *self.wire, *trace_args,
            )
        else:
            ordered = move(tx, permutation, 2)
            kernels.reduce(*ordered, buf.topk_weights[:self.bs], y)


def forward(buf, y, weights, x, stats, *, timer=None):
    from .int4_runtime import preflight

    capturing = buf._stream_is_capturing()
    bs = buf._plan_bs
    preflight(buf, bs, x, outputs=(y, weights, stats), timer=timer, capturing=capturing)
    plan = buf._plan
    current = (weights, x, buf.x, buf.x_sf, buf.topk_idx, buf.topk_weights, timer)
    if capturing:
        if plan is None or plan.warm_inputs is None:
            raise RuntimeError("Warm up the integer URMA plan with the capture arguments first")
        if any(a is not b for a, b in zip(plan.warm_inputs, current)):
            raise ValueError("Changed URMA capture inputs require another warm-up")
        buf._graph_plans[bs] = plan
        plan.graph_inputs.append((*current, y, stats))
    plan.run(buf, weights, x, y, stats, timer=timer)
    if not capturing:
        plan.warm_inputs = current
    buf._last_integer_backend = "urma_static" if plan.kernels.fused else "urma_grouped"
