"""Ascend 950PR LiquidQuant kernels and grouped INT32 projections for phase one."""

from __future__ import annotations

import ctypes
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import tempfile


def _compile(urma=False):
    import deep_ep

    relative = Path("kernels/mega_moe_urma/int8_int4/liquid.hpp")
    header = Path(__file__).resolve().parents[3] / "csrc" / relative
    if not header.is_file():
        header = Path(deep_ep.__file__).resolve().parent / "_kernel_src/megamoe/urma" / relative
    compiler = shutil.which("bisheng")
    if not compiler:
        raise RuntimeError("LiquidQuant requires bisheng in PATH")
    flags = ["--npu-arch=dav-3510", "-O2", "-ffp-contract=off", "-fPIC", "-shared"]
    source_headers = [header]
    inputs = [header]
    gate = header.with_name("gate.hpp")
    if gate.is_file():
        source_headers.append(gate)
        inputs.append(gate)
    # The vector post-processing ported from DeepEP-gpt6.3 compiles only with its switch.
    static = header.with_name("liquid_static.hpp")
    if static.is_file():
        source_headers.append(static)
        inputs.append(static)
        flags.append("-DDEEPEP_LIQUID_STATIC=1")
    gmm = header.with_name("liquid_gmm.hpp")
    if gmm.is_file():
        source_headers.append(gmm)
        inputs.append(gmm)
    timer = header.with_name("pipeline_timer.hpp")
    if timer.is_file():
        inputs.append(timer)
    if urma:
        sdk = Path(deep_ep.__file__).resolve().parent
        shmem = sdk / "_kernel_src/shmem"
        root = header.parents[3]
        source_headers.append(header.with_name("exchange.hpp"))
        inputs.extend([source_headers[-1], sdk / "_build_info.json", header.parent.parent / "mega_moe_urma_tiling.hpp"])
        inputs.extend(sorted((header.parent.parent / "common").glob("*.hpp")))
        include = [root, shmem / "include", shmem / "src", shmem / "src/device", shmem / "src/device_simt"]
        flags.extend(f"-I{folder}" for folder in include)
        flags.extend(["-std=c++17", "-DACLSHMEMI_HNS_1825_PI_ON_CHIP=1", "-DDEEPEP_MEGAMOE_URMA=1"])
    version = subprocess.check_output([compiler, "--version"])
    identity = (os.path.realpath(compiler), flags, os.getenv("ASCEND_HOME_PATH"))
    key = hashlib.sha256(b"".join(path.read_bytes() for path in inputs) + version + repr(identity).encode()).hexdigest()
    cache = Path(os.getenv("DEEPEP_MEGAMOE_INT4_CACHE", "~/.cache/deep_ep/int4")).expanduser().resolve()
    cache.mkdir(parents=True, exist_ok=True)
    target = cache / f"liquid-{key}.so"
    if not target.is_file():
        # Multiple local ranks can prepare the same variant. Publish only a complete library.
        import fcntl

        with (cache / f"{key}.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not target.is_file():
                with tempfile.TemporaryDirectory(dir=cache) as scratch:
                    source = Path(scratch) / "liquid.asc"
                    source.write_text("".join(f'#include "{item.name}"\n' for item in source_headers))
                    library = source.with_suffix(".so")
                    subprocess.run(
                        [compiler, *flags, "-I", str(header.parent), str(source), "-o", str(library)],
                        cwd=scratch, check=True,
                    )
                    library.replace(target)
    lib = ctypes.CDLL(str(target))
    for func, integers in ((lib.liquid_decode, 3), (lib.liquid_quant, 2), (lib.liquid_reduce, 2)):
        func.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int] * integers
        func.restype = None
    lib.liquid_epilogue.argtypes = [ctypes.c_void_p] * 10 + [ctypes.c_int] * 3
    lib.liquid_epilogue.restype = None
    for name, types in (("liquid_route", [ctypes.c_void_p] * 4 + [ctypes.c_int] * 3),
                        ("liquid_smooth_dispatch", [ctypes.c_void_p] * 7 + [ctypes.c_int] * 3),
                        ("liquid_gmm", [ctypes.c_void_p] * 6 + [ctypes.c_int] * 4),
                        ("liquid_static_epilogue", [ctypes.c_void_p] * 10 + [ctypes.c_int] * 3
                         + [ctypes.c_void_p] + [ctypes.c_int] * 3),
                        ("liquid_static_quant", lib.liquid_quant.argtypes)):
        func = getattr(lib, name, None)
        if func is not None:
            func.argtypes = types
            func.restype = None
    for name, pointers, integers in (("liquid_gate_count", 3, 2), ("liquid_gate_place", 5, 2),
                                     ("liquid_gate_quant", 6, 2)):
        func = getattr(lib, name, None)
        if func is not None:
            func.argtypes = [ctypes.c_void_p] * pointers + [ctypes.c_int] * integers
            func.restype = None
    return lib


class LiquidKernels:
    """Launch on the caller's stream. Inputs have passed integer buffer preflight."""

    def __init__(self, urma=False):
        self.lib = _compile(urma)
        # 0 keeps the kernels this repository had; 1 uses the vector post-processing and row
        # quantization ported from DeepEP-gpt6.3 for large batches.
        self.static_epilogue = int(os.getenv("DEEPEP_LIQUID_STATIC_EPILOGUE", "1")) != 0
        self.static_quant = int(os.getenv("DEEPEP_LIQUID_STATIC_QUANT", "1")) != 0
        self.static_gmm = int(os.getenv("DEEPEP_LIQUID_STATIC_GMM", "1")) != 0
        # 1 quantizes each token once and writes its row straight into every destination slot.
        self.fused_dispatch = int(os.getenv("DEEPEP_LIQUID_FUSED_DISPATCH", "1")) != 0
        # Weights are immutable after preparation, so the expanded INT8 matrix is decoded once
        # per layer instead of on every projection.
        self._decoded = {}
        # A subclass declares the ctypes signature of its extra entries before the trace wrapper
        # reads the signatures.
        self.declare()
        # With DEEPEP_MEGAMOE_TRACE=1 every traced launch also stores the system cycle of that block.
        from .int4_trace import Trace, enabled
        self.trace = Trace(self, enabled())

    def declare(self):
        """Set the ctypes signature of the entries beyond those _compile declares."""

    def quantize(self, x, smooth=None):
        import torch

        rows, width = x.shape
        if width > 4096 or x.dtype != torch.bfloat16 or not x.is_contiguous() or x.device.type != "npu":
            raise ValueError("Expected contiguous NPU BF16 rows with up to 4096 columns")
        if smooth is not None and (
            smooth.device != x.device or smooth.dtype != torch.float32
            or smooth.shape != (width,) or not smooth.is_contiguous()
        ):
            raise ValueError("Expected contiguous FP32 multiplier matching the input channels")
        q = torch.empty_like(x, dtype=torch.int8)
        scale = torch.empty(rows, dtype=torch.float32, device=x.device)
        name = "liquid_static_quant" if self.static_quant and width in (3840, 4096) else "liquid_quant"
        getattr(self.lib, name)(
            torch.npu.current_stream(x.device).npu_stream, x.data_ptr(),
            None if smooth is None else smooth.data_ptr(), q.data_ptr(), scale.data_ptr(), rows, width,
        )
        return q, scale

    def matmul_onchip(self, q, weight, ends, base=0):
        """INT8 x INT4 projection whose weights are expanded to INT8 on chip, one tile at a time."""
        import torch

        experts, nb, groups = weight.tiles.shape[:3]
        dot = torch.empty((q.size(0), nb * 256), device=q.device, dtype=torch.int32)
        self.lib.liquid_gmm(
            torch.npu.current_stream(q.device).npu_stream, q.data_ptr(), weight.tiles.data_ptr(),
            weight.params.data_ptr(), ends.data_ptr(), dot.data_ptr(), ends.numel(), nb * 256, groups * 256,
            base,
        )
        return dot

    def epilogue_chunks(self, dot, weight, scale, row_experts, ends, codes, scales, store_index, flags, chunks,
                        per, workers):
        """The FC2 epilogue in `chunks` passes of `per` experts; every block sets its flag of a chunk once
        the rows of the chunk are stored."""
        self._epilogue(dot, weight, scale, row_experts, ends, None, codes, scales, store_index, flags, chunks, per,
                       workers)

    def _epilogue(self, dot, weight, scale, row_experts, ends, smooth, codes, scales, store_index, flags=None,
                  chunks=0, per=0, workers=0):
        """One post-processing launch; large batches may take the ported vector kernels."""
        import torch

        arguments = (
            torch.npu.current_stream(dot.device).npu_stream, dot.data_ptr(), weight.scales.data_ptr(),
            scale.data_ptr(), row_experts.data_ptr(), ends.data_ptr(), None if smooth is None else smooth.data_ptr(),
            codes.data_ptr(), scales.data_ptr(), None if store_index is None else store_index.data_ptr(),
        )
        if self.static_epilogue:
            self.lib.liquid_static_epilogue(*arguments, ends.numel(), codes.size(1), 1,
                                            None if flags is None else flags.data_ptr(), chunks, per, workers)
        else:
            self.lib.liquid_epilogue(*arguments, ends.numel(), codes.size(1), weight.gate_up)

    def route(self, ids, experts, slots):
        """Positions of the slots after sorting by expert, and the cumulative rows per expert."""
        import torch

        inverse = torch.empty(slots, device=ids.device, dtype=torch.int32)
        ends = torch.empty(experts, device=ids.device, dtype=torch.int32)
        self.lib.liquid_route(
            torch.npu.current_stream(ids.device).npu_stream, ids.data_ptr(), inverse.data_ptr(), ends.data_ptr(),
            experts, slots, ids.element_size(),
        )
        return inverse, ends

    def dispatch_pack(self, x, smooth, inverse, ends, experts, slots):
        """Smooth, quantize and fan each token row out to its sorted dispatch positions."""
        import torch

        width = x.size(1)
        packed = torch.empty((slots, width), device=x.device, dtype=torch.int8)
        scales = torch.empty(slots, device=x.device, dtype=torch.float32)
        self.lib.liquid_smooth_dispatch(
            torch.npu.current_stream(x.device).npu_stream, x.data_ptr(), smooth.data_ptr(), inverse.data_ptr(),
            ends.data_ptr(), packed.data_ptr(), scales.data_ptr(), experts, slots, width,
        )
        return packed, scales

    def gate_route(self, topk, experts):
        """Routing plan from global TopK ids: permutation (sorted position -> slot), its inverse and
        the per-expert ends; the same result as where / argsort / scatter_add / cumsum."""
        import torch

        slots = topk.numel()
        chunks = (slots + 255) // 256
        work = torch.empty(chunks * (256 + experts + 1), dtype=torch.int32, device=topk.device)
        permutation = torch.empty(slots, dtype=torch.int32, device=topk.device)
        inverse = torch.empty_like(permutation)
        ends = torch.empty(experts, dtype=torch.int32, device=topk.device)
        stream = torch.npu.current_stream(topk.device).npu_stream
        self.lib.liquid_gate_count(stream, topk.data_ptr(), work.data_ptr(), slots, experts)
        self.lib.liquid_gate_place(
            stream, work.data_ptr(), permutation.data_ptr(), inverse.data_ptr(), ends.data_ptr(), slots, experts
        )
        return permutation, inverse, ends

    def gate_quant(self, x, smooth, inverse):
        """Quantize rows exactly as `quantize` does and write each row into the dispatch
        positions of its TopK slots, replacing quantize plus two index_select."""
        import torch

        rows, width = x.shape
        if width > 4096 or x.dtype != torch.bfloat16 or not x.is_contiguous() or x.device.type != "npu":
            raise ValueError("Expected contiguous NPU BF16 rows with up to 4096 columns")
        if (smooth.device != x.device or smooth.dtype != torch.float32 or smooth.shape != (width,)
                or not smooth.is_contiguous()):
            raise ValueError("Expected contiguous FP32 multiplier matching the input channels")
        slots = inverse.numel()
        if (inverse.dtype != torch.int32 or inverse.device != x.device or not inverse.is_contiguous()
                or slots != rows * 8):
            raise ValueError("Expected contiguous INT32 inverse map with one entry per TopK slot")
        packed = torch.empty((slots, width), dtype=torch.int8, device=x.device)
        scales = torch.empty(slots, dtype=torch.float32, device=x.device)
        self.lib.liquid_gate_quant(
            torch.npu.current_stream(x.device).npu_stream, x.data_ptr(), smooth.data_ptr(),
            inverse.data_ptr(), packed.data_ptr(), scales.data_ptr(), rows, width,
        )
        return packed, scales

    def decode(self, weight, active_ends=None):
        import torch

        experts, nb, groups = weight.tiles.shape[:3]
        key = weight.tiles.data_ptr()
        result = self._decoded.get(key)
        if result is not None and result.shape[0] == experts:
            return result
        result = torch.empty((experts, nb * 256, groups * 256), device=weight.tiles.device, dtype=torch.int8)
        self.lib.liquid_decode(
            torch.npu.current_stream(result.device).npu_stream, weight.tiles.data_ptr(),
            weight.params.data_ptr(), result.data_ptr(), None,
            weight.tiles.numel(), groups, experts,
        )
        self._decoded[key] = result
        return result

    def project(self, q, scale, weight, ends, row_experts, smooth=None, *, small=False, out=None, store_index=None):
        import torch
        import torch_npu

        if self.static_gmm and not small:
            dot = self.matmul_onchip(q, weight, ends)
        else:
            matrix = self.decode(weight, ends if small else None)
            dot = torch_npu.npu_grouped_matmul(
                [q], [matrix.transpose(1, 2)], group_list=ends, split_item=3, group_type=0,
                output_dtype=torch.int32,
            )[0]
        width = dot.size(1) // 2 if weight.gate_up else dot.size(1)
        if out is None:
            codes = torch.empty((q.size(0), width), device=q.device, dtype=torch.int8)
            scales = torch.empty_like(scale)
        else:
            codes, scales = out
        self._epilogue(dot, weight, scale, row_experts, ends, smooth, codes, scales, store_index)
        return codes, scales

    def experts(self, q, scale, counts, weights, *, small=False):
        import torch

        if not q.size(0):
            return q, scale
        ends = torch.tensor(counts, dtype=torch.int64).cumsum(0).to(q.device)
        row_experts = torch.arange(len(counts), dtype=torch.int32).repeat_interleave(torch.tensor(counts)).to(q.device)
        return self.grouped(q, scale, ends, row_experts, weights, small=small)

    def grouped(self, q, scale, ends, row_experts, weights, *, small=False, out=None, store_index=None):
        qa, sa = self.project(q, scale, weights.w1, ends, row_experts, weights.w2.smooth, small=small)
        return self.project(qa, sa, weights.w2, ends, row_experts, small=small, out=out, store_index=store_index)

    def grouped_chunked(
        self, q, scale, rel, row_experts, store_index, weights, chunks, streams, *, out, check=False
    ):
        """Project expert chunks on two streams.

        The Cube stream multiplies one chunk while the vector stream post-processes an earlier
        chunk. q, scale, row_experts and store_index hold the rows of each chunk compactly at
        the chunk's offset; rel holds each chunk's cumulative row ends, indexed by expert.
        """
        import torch
        import torch_npu

        cube, vector = streams
        codes, scales = out
        device = q.device
        matrix1 = None if self.static_gmm else self.decode(weights.w1)
        matrix2 = None if self.static_gmm else self.decode(weights.w2)
        count = len(chunks)
        first, active, second = ([torch.npu.Event() for _ in range(count)] for _ in range(3))
        dot1, dot2, codes1, scales1 = ([None] * count for _ in range(4))
        keep = [matrix1, matrix2]

        def window(chunk):
            _, _, offset, capacity = chunk
            return offset, capacity

        def multiply(x, matrix, index, event, weight):
            e0, e1 = chunks[index][:2]
            if self.static_gmm:
                dot = self.matmul_onchip(x, weight, rel[e0:e1], e0)
            else:
                dot = torch_npu.npu_grouped_matmul(
                    [x], [matrix[e0:e1].transpose(1, 2)], group_list=rel[e0:e1], split_item=3, group_type=0,
                    output_dtype=torch.int32,
                )[0]
            keep.append(dot)
            event.record(cube)
            return dot

        def postprocess(dot, weight, chunk, row_scales, smooth, codes_out, scales_out, store, event):
            # row_scales is this chunk's window: the input scales for FC1, the FC1 output scales for FC2.
            e0, e1, offset, capacity = chunk
            event.wait(vector)
            self._epilogue(
                dot, weight, row_scales, row_experts[offset:offset + capacity], rel[e0:e1], smooth, codes_out,
                scales_out, None if store is None else store[offset:offset + capacity],
            )

        def activation(index):
            chunk = chunks[index]
            offset, capacity = window(chunk)
            codes1[index] = torch.empty((capacity, weights.w1.tiles.shape[1] * 128), dtype=torch.int8, device=device)
            scales1[index] = torch.empty(capacity, dtype=torch.float32, device=device)
            offset, capacity = window(chunk)
            postprocess(
                dot1[index], weights.w1, chunk, scale[offset:offset + capacity], weights.w2.smooth,
                codes1[index], scales1[index], None, first[index]
            )
            active[index].record(vector)

        # Both streams start after whatever the caller's stream has already enqueued.
        current = torch.npu.current_stream(device)
        cube.wait_stream(current)
        vector.wait_stream(current)
        with torch.npu.stream(cube):
            for index in range(min(2, count)):
                offset, capacity = window(chunks[index])
                dot1[index] = multiply(q[offset:offset + capacity], matrix1, index, first[index], weights.w1)
        with torch.npu.stream(vector):
            for index in range(min(2, count)):
                activation(index)
        for index in range(count):
            chunk = chunks[index]
            with torch.npu.stream(cube):
                active[index].wait(cube)
                dot2[index] = multiply(codes1[index], matrix2, index, second[index], weights.w2)
                if index + 2 < count:
                    offset, capacity = window(chunks[index + 2])
                    dot1[index + 2] = multiply(
                        q[offset:offset + capacity], matrix1, index + 2, first[index + 2], weights.w1
                    )
            with torch.npu.stream(vector):
                postprocess(
                    dot2[index], weights.w2, chunk, scales1[index], None, codes, scales, store_index, second[index]
                )
                if index + 2 < count:
                    activation(index + 2)
        # Nothing allocated on one stream may be reused by the other before both have drained.
        # Graph capture also requires every side stream to end with an event that the caller waits on.
        cube.wait_stream(vector)
        vector.wait_stream(cube)
        done = (torch.npu.Event(), torch.npu.Event())
        done[0].record(cube)
        done[1].record(vector)
        current.wait_event(done[0])
        current.wait_event(done[1])
        return codes, scales

    def reduce(self, q, scale, weights, y):
        import torch

        self.lib.liquid_reduce(
            torch.npu.current_stream(y.device).npu_stream, q.data_ptr(), scale.data_ptr(),
            weights.data_ptr(), y.data_ptr(), *y.shape,
        )
