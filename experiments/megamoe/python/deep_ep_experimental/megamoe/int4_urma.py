"""Static-capacity EP16 plan. Actual peer counts and expert ends stay on device."""

from __future__ import annotations

import ctypes
import os


def expert_chunks(local, per_chunk=None):
    """Split the local experts into chunks of equal size. Returns (experts per chunk, count).

    DEEPEP_URMA_EXPERTS_PER_CHUNK sets the chunk size; 0 keeps the single-stream path. The default of
    eight measured best on both phase-one shapes and passed the EP16 check bitwise.
    """
    if per_chunk is None:
        # The on-chip grouped matmul is a Cube-and-vector kernel that keeps the vector cores busy, so
        # the two-stream pipeline buys nothing there; it stays the default for the other matmul.
        default = "0" if int(os.getenv("DEEPEP_LIQUID_STATIC_GMM", "1")) else "8"
        per_chunk = int(os.getenv("DEEPEP_URMA_EXPERTS_PER_CHUNK", default))
    if per_chunk <= 0 or per_chunk >= local:
        return 0, 1
    return per_chunk, -(-local // per_chunk)

from .int4_native import LiquidKernels
from .int4_runtime import SMALL_BATCHES


def symmetric_bytes(capacity, hidden, experts):
    # Epoch, rank barriers, source prefixes, 16 dispatch segments and one return segment.
    size = 4096 + 16 * experts * 4 + 17 * capacity * 8 * (hidden + 4)
    alignment = 2 << 20
    return (size + alignment - 1) // alignment * alignment


class UrmaKernels(LiquidKernels):
    def __init__(self):
        super().__init__(urma=True)

    def declare(self):
        # Called from LiquidKernels.__init__, before the trace wrapper reads the signatures.
        for func, pointers, integers in (
            (self.lib.liquid_barrier, 2, 1),
            # liquid_map appends two pointers after the Wire integers, so its types are listed separately below.
            (self.lib.liquid_map, 8, 4),
            # liquid_reduce_urma takes the per-forward words after the output.
            (self.lib.liquid_reduce_urma, 9, 5),
            (self.lib.liquid_move, 9, 7),
        ):
            func.argtypes = [ctypes.c_void_p] * pointers + [ctypes.c_int] * integers
            func.restype = None
        # (stream, base, ends, groups, index, expert, inverse, permutation), rank, slots, width, local,
        # then groupRel, compactStore, stats, perChunk, chunkStride.
        self.lib.liquid_map.argtypes = (
            [ctypes.c_void_p] * 8 + [ctypes.c_int] * 4 + [ctypes.c_void_p] * 3 + [ctypes.c_int] * 3
        )
        self.lib.liquid_map.restype = None
        # (stream, base, ends, codes, scales), rank, slots, width, local, returning, handshake,
        # flags, chunks, waiters, per.
        self.lib.liquid_send.argtypes = (
            [ctypes.c_void_p] * 5 + [ctypes.c_int] * 6 + [ctypes.c_void_p] + [ctypes.c_int] * 3
        )
        self.lib.liquid_send.restype = None
        # (stream, base, words, ends, codes, scales, weight tiles, weight params, groups, index, row experts,
        # stats, rx codes, rx scales, dot), rank, slots, width, local, chunks, slice, start rows, n, k.
        func = getattr(self.lib, "liquid_dispatch_gmm", None)
        if func is not None:
            func.argtypes = [ctypes.c_void_p] * 15 + [ctypes.c_int] * 9
            func.restype = None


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
        self.device = buf._device
        self.row_ids = torch.arange(bs * 8, device=self.device, dtype=torch.int32)
        self.workspace_bytes = self.row_ids.numel() * self.row_ids.element_size()
        self.warm_inputs = None
        self.graph_inputs = []
        # Expert chunks let the Cube stream multiply one chunk while the vector stream
        # post-processes an earlier one. Zero keeps the single-stream path.
        # Small batches decode only the experts that have rows, which the chunked path does not do.
        # 1 moves the three rank barriers into the send kernel as per-peer handshakes.
        self.handshake = int(os.getenv("DEEPEP_URMA_HANDSHAKE", "1")) != 0
        # DEEPEP_URMA_READY_FLAG=1 lets a plain send end with a readiness word at the peer instead
        # of a closing handshake; the map kernel then waits for the words of all sources. Off by
        # default: the on mode passed the BS=3 run alone but hung in a run that went from BS=1 to
        # BS=3, which is not understood yet.
        self.handshake_mode = 0 if not self.handshake else (1 if os.getenv("DEEPEP_URMA_READY_FLAG", "0") == "1" else 2)
        # 1 replaces the routing torch ops by one kernel; it needs the fused dispatch packing.
        self.route_kernel = int(os.getenv("DEEPEP_URMA_ROUTE_KERNEL", "1")) != 0
        # 2 or more splits the return into expert chunks: the epilogue of each chunk runs on the main
        # stream while the previous chunk is sent from another stream. 0 keeps the single-stream path.
        self.return_chunks = int(os.getenv("DEEPEP_URMA_RETURN_CHUNKS", "4"))
        self.return_workers = int(os.getenv("DEEPEP_URMA_RETURN_WORKERS", "41"))
        self.send_stream = torch.npu.Stream(self.device) if self.return_chunks else None
        # One flag per epilogue block per chunk, 64 slots per chunk.
        assert self.return_chunks <= 32 and self.return_workers <= 64, "at most 32 chunks and 64 epilogue blocks"
        self.return_flags = (torch.zeros(32 * 64, dtype=torch.int32, device=self.device)
                             if self.return_chunks else None)
        self.return_events = [torch.npu.Event()] if self.return_chunks else []
        self.per_chunk, self.chunks = expert_chunks(self.local) if not self.small else (0, 1)
        if self.per_chunk:
            self.cube = torch.npu.Stream(self.device)
            self.vector = torch.npu.Stream(self.device)
        # 1 runs the dispatch, the map, the gather and the first matmul in one kernel. It passed the
        # EP16 check, but measured by the acceptance paradigm it is slower than the four kernels
        # (case3 BS448 balanced 552 against 536 us): a signal of a chunk reaches the peer only
        # about 70 us after it was queued, the time at which the whole transfer is confirmed anyway,
        # so the Cube cannot start earlier, and the producers that poll and gather feed it more
        # slowly. It needs the handshakes, the vector gather (hidden width up to 4096) and the
        # single-stream matmul.
        self.fused_dispatch = int(os.getenv("DEEPEP_URMA_FUSED_DISPATCH_GMM", "0")) != 0
        # Chunks of local experts per dispatch; rows per transfer of a sender; rows a sender issues
        # before its first weight tile.
        self.fused_chunks = int(os.getenv("DEEPEP_URMA_FUSED_CHUNKS", "4"))
        self.fused_slice = int(os.getenv("DEEPEP_URMA_FUSED_SLICE", "32"))
        self.fused_start = int(os.getenv("DEEPEP_URMA_FUSED_START", "32"))
        # Edge sequences, gather and map counts and Cube progress of the fused kernel; the reduce
        # kernel zeroes them at the end of every forward.
        self.local_flags = torch.zeros(64, dtype=torch.int32, device=self.device)

    def fused(self, width):
        """Whether this forward takes the fused dispatch kernel."""
        return (self.fused_dispatch and not self.small and self.handshake and not self.per_chunk
                and width <= 4096 and self.local <= 28 and 1 < self.fused_chunks <= 8)

    def dispatch_matmul(self, packed, weights, ends, groups, index, row_experts, stats, width):
        """Dispatch and the first matmul in one kernel; returns the activation codes and scales."""
        import torch

        lib = self.kernels.lib
        rows = 16 * self.wire[1]
        # The kernel keeps a band of unused rows between the chunks of the matmul buffer.
        rx_q = torch.empty((rows + self.fused_chunks * 32, width), device=self.device, dtype=torch.int8)
        rx_s = torch.empty(rows, device=self.device, dtype=torch.float32)
        tiles = weights.w1.tiles
        n, k = int(tiles.shape[1]) * 256, int(tiles.shape[2]) * 256
        dot = torch.empty((rows, n), device=self.device, dtype=torch.int32)
        pointer = lambda tensor: None if tensor is None else tensor.data_ptr()
        lib.liquid_dispatch_gmm(
            torch.npu.current_stream(self.device).npu_stream, self.base, self.local_flags.data_ptr(),
            ends.data_ptr(), packed[0].data_ptr(), packed[1].data_ptr(), tiles.data_ptr(),
            weights.w1.params.data_ptr(), groups.data_ptr(), index.data_ptr(), row_experts.data_ptr(),
            pointer(stats), rx_q.data_ptr(), rx_s.data_ptr(), dot.data_ptr(), *self.wire, self.fused_chunks,
            self.fused_slice, self.fused_start, n, k,
        )
        # The launch returns before the kernel ends; the buffers stay alive until the forward is done.
        self.keep_alive = (rx_q, rx_s, dot)
        # The epilogue takes its output width from the code buffer: gate and up halves of one row.
        qa = torch.empty((rows, n // 2), device=self.device, dtype=torch.int8)
        sa = torch.empty(rows, device=self.device, dtype=torch.float32)
        self.kernels._epilogue(dot, weights.w1, rx_s, row_experts, groups, weights.w2.smooth, qa, sa, None)
        return qa, sa

    def run(self, buf, weights, x, y, stats, dispatch=None):
        import torch

        rank, slots, width, local = self.wire
        rows = 16 * slots
        kernels = self.kernels
        lib = kernels.lib
        if kernels.trace is not None:
            kernels.trace.begin()
        # Fetch the stream immediately before every direct launch. torch_npu
        # drains pending host tasks when exposing the underlying ACL stream.
        def context():
            return torch.npu.current_stream(self.device).npu_stream, self.base

        experts = local * 16
        if dispatch is not None:
            # The gate already quantized the rows and laid them out in dispatch order.
            permutation, ends = dispatch.permutation, dispatch.ends
            packed = dispatch.packed, dispatch.scales
            routed = None
        else:
            # The gate-side kernels are slower than these ops so far, so a BF16 input keeps the
            # original path; see the ledger before switching it.
            ids = buf.topk_idx[:self.bs].flatten()
            if self.route_kernel and kernels.fused_dispatch and x is not None:
                permutation = None
                routed, ends = kernels.route(ids, experts, slots)
            else:
                routed = None
                dest = torch.where((ids >= 0) & (ids < experts), ids, experts).int()
                # Unique FP32-exact keys order equal experts by token and original slot.
                permutation = (dest * slots + self.row_ids).float().argsort().int()
                counts = torch.zeros(experts + 1, dtype=torch.int32, device=self.device)
                counts.scatter_add_(0, dest.long(), torch.ones_like(dest))
                ends = counts[:-1].cumsum(0, dtype=torch.int32)
            if x is None:
                q, sx = buf.x[:self.bs], buf.x_sf[:self.bs]
                tokens = (permutation // 8).long()
                packed = q.index_select(0, tokens), sx.index_select(0, tokens)
            elif kernels.fused_dispatch:
                # The quantized row of a token is written once per destination slot, so the expanded
                # buffer never exists. inverse maps an original slot to its sorted position.
                inverse = routed
                if inverse is None:
                    inverse = torch.empty_like(self.row_ids)
                    inverse.scatter_(0, permutation.long(), self.row_ids)
                packed = kernels.dispatch_pack(x, weights.w1.smooth, inverse, ends, experts, slots)
            else:
                q, sx = kernels.quantize(x, weights.w1.smooth)
                tokens = (permutation // 8).long()
                packed = q.index_select(0, tokens), sx.index_select(0, tokens)

        def barrier():
            if not self.handshake:
                lib.liquid_barrier(*context(), rank)

        def send(pair, returning):
            lib.liquid_send(*context(), ends.data_ptr(), pair[0].data_ptr(), pair[1].data_ptr(), *self.wire, returning,
                            self.handshake_mode, None, 0, 0, 0)
            # Each sending AIV drains its own QP before the rank barrier; with handshakes the send
            # kernel itself returns only once every peer has finished this stage.
            barrier()

        def move(pair, mapping, phase, parts=1):
            size = (self.bs * 8 if phase == 2 else rows) * parts
            # Gather/scatter consumers read only active rows. Unpack leaves
            # masked slots untouched, so only that output needs zero fill.
            allocate = torch.zeros if phase == 2 else torch.empty
            data = allocate((size, width), device=self.device, dtype=torch.int8)
            scales = allocate(size, device=self.device, dtype=torch.float32)
            lib.liquid_move(
                *context(), pair[0].data_ptr(), pair[1].data_ptr(), data.data_ptr(), scales.data_ptr(),
                ends.data_ptr(), groups.data_ptr(), mapping.data_ptr(), *self.wire, phase,
                self.per_chunk, stride,
            )
            return data, scales

        # No peer may overwrite the previous invocation's inbox until its last consumer retires.
        barrier()
        # The routing kernel already returns the slot -> sorted position map. Without it, liquid_map
        # builds the map from the permutation, and the fused kernel needs it ready.
        fused = self.fused(width)
        inverse = torch.empty(slots, device=self.device, dtype=torch.int32) if routed is None else routed
        if fused and routed is None:
            inverse = torch.empty_like(self.row_ids)
            inverse.scatter_(0, permutation.long(), self.row_ids)
        groups = torch.empty(local, device=self.device, dtype=torch.int64)
        index = torch.empty(rows, device=self.device, dtype=torch.int32)
        # Chunked rows are compact per chunk, so the row arrays take one stride per chunk.
        stride = rows
        row_experts = torch.empty(stride * self.chunks, device=self.device, dtype=torch.int32)
        pointer = lambda tensor: None if tensor is None else tensor.data_ptr()
        if fused:
            # The kernel sends, maps, gathers and multiplies; its start handshakes are the barrier.
            qa, sa = self.dispatch_matmul(packed, weights, ends, groups, index, row_experts, stats, width)
            rx_q = rx_s = None
        else:
            send(packed, False)
            group_rel = torch.empty(local, device=self.device, dtype=torch.int64)
            compact_store = torch.empty(stride * self.chunks, device=self.device, dtype=torch.int32)
            lib.liquid_map(
                *context(), ends.data_ptr(), groups.data_ptr(), index.data_ptr(), row_experts.data_ptr(),
                inverse.data_ptr(), pointer(permutation), *self.wire,
                pointer(group_rel), pointer(compact_store), pointer(stats), self.per_chunk, stride,
                int(self.handshake_mode == 1),
            )
            rx_q, rx_s = move(packed, index, 0, self.chunks)
        # The FC2 epilogue scatters straight into the return wire layout, and the
        # reduce gathers from the return inbox, so no move lands the returning rows.
        tx = torch.empty((rows, width), device=self.device, dtype=torch.int8)
        tx_s = torch.empty(rows, device=self.device, dtype=torch.float32)
        if self.per_chunk:
            local_experts = self.local
            chunks = [
                (c * self.per_chunk, min(local_experts, (c + 1) * self.per_chunk), c * stride, stride)
                for c in range(self.chunks)
            ]
            kernels.grouped_chunked(
                rx_q, rx_s, group_rel, row_experts, compact_store, weights, chunks, (self.cube, self.vector),
                out=(tx, tx_s),
            )
        elif self.return_chunks and not self.small:
            # The FC2 epilogue walks the local experts in chunks and flags each one as stored. The
            # return send waits for the flags chunk by chunk, so the transfer of a chunk overlaps the
            # epilogue of the next instead of waiting for the whole batch.
            if not fused:
                qa, sa = kernels.project(rx_q, rx_s, weights.w1, groups, row_experts, weights.w2.smooth, small=self.small)
            dot = kernels.matmul_onchip(qa, weights.w2, groups)
            chunks = min(self.return_chunks, local)
            per = -(-local // chunks)
            current = torch.npu.current_stream(self.device)
            self.send_stream.wait_stream(current)
            kernels.epilogue_chunks(dot, weights.w2, sa, row_experts, groups, tx, tx_s, index, self.return_flags,
                                    chunks, per, self.return_workers)
            with torch.npu.stream(self.send_stream):
                lib.liquid_send(*context(), ends.data_ptr(), tx.data_ptr(), tx_s.data_ptr(), *self.wire, 1,
                                 self.handshake_mode, self.return_flags.data_ptr(), chunks, self.return_workers, per)
                self.return_events[0].record(self.send_stream)
            current.wait_event(self.return_events[0])
            barrier()
        else:
            kernels.grouped(
                rx_q, rx_s, groups, row_experts, weights, small=self.small, out=(tx, tx_s), store_index=index
            )
            send((tx, tx_s), True)
        lib.liquid_reduce_urma(
            *context(), tx.data_ptr(), tx_s.data_ptr(), inverse.data_ptr(), ends.data_ptr(),
            buf.topk_weights[:self.bs].data_ptr(), y.data_ptr(), self.local_flags.data_ptr(), *self.wire, self.bs,
        )


def forward(buf, y, weights, x, stats, dispatch=None):
    from .int4_runtime import preflight

    capturing = buf._stream_is_capturing()
    bs = buf._plan_bs
    preflight(buf, bs, x, outputs=(y, weights, stats), capturing=capturing, external=dispatch is not None)
    plan = buf._plan
    current = (weights, x, buf.x, buf.x_sf, buf.topk_idx, buf.topk_weights)
    if capturing:
        if plan is None or plan.warm_inputs is None:
            raise RuntimeError("Warm up the integer URMA plan with the capture arguments first")
        if any(a is not b for a, b in zip(plan.warm_inputs, current)):
            raise ValueError("Changed URMA capture inputs require another warm-up")
        buf._graph_plans[bs] = plan
        plan.graph_inputs.append((*current, y, stats, dispatch))
    plan.run(buf, weights, x, y, stats, dispatch)
    if not capturing:
        plan.warm_inputs = current
    buf._last_integer_backend = "urma_grouped"
