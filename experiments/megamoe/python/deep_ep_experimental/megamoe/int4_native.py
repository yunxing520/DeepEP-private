"""Ascend 950PR LiquidQuant kernels and grouped INT32 projections for phase one."""

from __future__ import annotations

import ctypes
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import tempfile


def _compile(urma=False, *, fused=False, trace=False, trace_cores=1, trace_detail=False, decode_unroll=0,
             gmm_stages=3, projection_mode='baseline', gmm_prefetch=False, combine_mode='baseline',
             gmm_activation_prefetch=False,trace_scalar_only=False,coalesced_scales=False):
    import deep_ep

    if type(trace_detail) is not bool or (trace_detail and not trace):
        raise ValueError('Detailed tracing requires trace=True')
    if type(trace_scalar_only) is not bool or (trace_scalar_only and not trace):
        raise ValueError('Scalar-only diagnostics require trace=True')
    if type(decode_unroll) is not int or decode_unroll not in (0, 4, 8) or (decode_unroll and not fused):
        raise ValueError('Decode unroll requires fused kernels and 0, 4 or 8')
    if type(gmm_stages) is not int or gmm_stages not in (3, 4) or (gmm_stages != 3 and not fused):
        raise ValueError('GMM stages requires fused kernels and 3 or 4')
    if projection_mode not in ('baseline', 'contiguous', 'cache') or (projection_mode != 'baseline' and not fused):
        raise ValueError('Projection mode requires fused kernels and baseline, contiguous or cache')
    if type(gmm_prefetch) is not bool or (gmm_prefetch and not fused):
        raise ValueError('GMM input prefetch requires fused kernels and a boolean selector')
    if type(gmm_activation_prefetch) is not bool or (gmm_activation_prefetch and not fused):
        raise ValueError('GMM activation prefetch requires fused kernels and a boolean selector')
    if combine_mode not in ('baseline', 'simt', 'simd', 'simd4') or (combine_mode != 'baseline' and not (urma and fused)):
        raise ValueError('Combine mode requires static URMA kernels and baseline, simt, simd or simd4')
    if type(coalesced_scales) is not bool or (coalesced_scales and not (urma and fused)):
        raise ValueError('Scale coalescing requires static URMA kernels and a boolean selector')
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
    if fused:
        flags.append("-DDEEPEP_LIQUID_STATIC=1")
        source_headers.append(header.with_name("liquid_gmm.hpp"))
        inputs.append(source_headers[-1])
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
    generated = {}
    if projection_mode != 'baseline':
        from .int4_projection_source import projection_variant
        inputs.append(Path(__file__).with_name('int4_projection_source.py'))
        flags.append(f'-DDEEPEP_LIQUID_PROJECTION_{projection_mode.upper()}=1')
        generated[header.name] = projection_variant(header.read_text(), projection_mode)
    if combine_mode != 'baseline':
        from .int4_combine_source import combine_variant
        inputs.append(Path(__file__).with_name('int4_combine_source.py'))
        flags.append(f'-DDEEPEP_LIQUID_COMBINE_{combine_mode.upper()}=1')
        generated['exchange.hpp'] = combine_variant(header.with_name('exchange.hpp').read_text(), 'simt')
        if combine_mode in ('simd', 'simd4'):
            from .int4_combine_simd_source import simd_variant
            inputs.append(Path(__file__).with_name('int4_combine_simd_source.py'))
            generated['exchange.hpp'] = simd_variant(generated['exchange.hpp'], combine_mode)
    if coalesced_scales:
        from .int4_exchange_source import coalesced_scale_variant
        inputs.append(Path(__file__).with_name('int4_exchange_source.py'))
        flags.append('-DDEEPEP_LIQUID_COALESCED_SCALES=1')
        name = 'exchange.hpp'
        generated[name] = coalesced_scale_variant(generated.get(name, header.with_name(name).read_text()), True)
    if trace:
        if not urma or not fused or type(trace_cores) is not int or not 1 <= trace_cores <= 28:
            raise ValueError("Pipeline tracing requires static URMA and 1..28 cores")
        from .int4_pipeline_source import instrument
        inputs.extend((header.with_name("liquid_pipeline_timer.hpp"),
                       header.with_name("liquid_gmm_pipeline.hpp"), Path(__file__).with_name("int4_pipeline_source.py")))
        flags.append(f"-DDEEPEP_PIPELINE_CORES={trace_cores}")
        for item in source_headers:
            if item.name in ("liquid.hpp", "exchange.hpp"):
                generated[item.name] = instrument(item.name, generated.get(item.name, item.read_text()), detail=trace_detail)
        source_headers.append(header.with_name("liquid_gmm_pipeline.hpp"))
        if trace_detail:
            flags.append('-DDEEPEP_PIPELINE_DETAIL=1')
        if trace_scalar_only:
            from .int4_pipeline_source import scalar_timer_variant
            flags.append('-DDEEPEP_PIPELINE_SCALAR_ONLY=1')
            name='liquid_pipeline_timer.hpp'
            generated[name]=scalar_timer_variant(header.with_name(name).read_text(),True)
            # Keep quoted timer includes in the same generated directory.
            name='liquid_gmm_pipeline.hpp'
            generated[name]=header.with_name(name).read_text()
    if decode_unroll or gmm_stages != 3:
        from .int4_pipeline_source import decode_variant, stage_variant

        inputs.append(Path(__file__).with_name('int4_pipeline_source.py'))
        if decode_unroll:
            flags.append(f'-DDEEPEP_LIQUID_DECODE_UNROLL={decode_unroll}')
        if gmm_stages != 3:
            flags.append(f'-DDEEPEP_LIQUID_GMM_STAGES={gmm_stages}')
        generated.setdefault(header.name, header.read_text())
        generated['liquid_gmm.hpp'] = stage_variant(
            decode_variant(header.with_name('liquid_gmm.hpp').read_text(), decode_unroll), gmm_stages)
        if trace:
            generated['liquid_gmm_pipeline.hpp'] = header.with_name('liquid_gmm_pipeline.hpp').read_text()
    if gmm_prefetch:
        from .int4_gmm_prefetch_source import prefetch_variant
        inputs.append(Path(__file__).with_name('int4_gmm_prefetch_source.py'))
        flags.append('-DDEEPEP_LIQUID_GMM_INPUT_PREFETCH=1')
        generated.setdefault(header.name, header.read_text())
        name = 'liquid_gmm.hpp'
        generated[name] = prefetch_variant(name, generated.get(name, header.with_name(name).read_text()))
        if trace:
            name = 'liquid_gmm_pipeline.hpp'
            generated[name] = prefetch_variant(name, generated.get(name, header.with_name(name).read_text()))
    if gmm_activation_prefetch:
        from .int4_gmm_activation_prefetch_source import activation_prefetch_variant
        inputs.append(Path(__file__).with_name('int4_gmm_activation_prefetch_source.py'))
        flags.append('-DDEEPEP_LIQUID_GMM_ACTIVATION_PREFETCH=1')
        generated.setdefault(header.name, header.read_text())
        for name in ('liquid_gmm.hpp', 'liquid_gmm_pipeline.hpp') if trace else ('liquid_gmm.hpp',):
            generated[name] = activation_prefetch_variant(name, generated.get(name, header.with_name(name).read_text()))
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
                    if generated:
                        for name, content in generated.items():
                            (Path(scratch) / name).write_text(content)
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
    lib.liquid_epilogue.argtypes = [ctypes.c_void_p] * 9 + [ctypes.c_int] * 3
    lib.liquid_epilogue.restype = None
    if fused:
        lib.liquid_gmm.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_int] * 3
        lib.liquid_gmm.restype = None
        lib.liquid_static_quant.argtypes = lib.liquid_quant.argtypes
        lib.liquid_static_quant.restype = None
        epilogue = lib.liquid_static_epilogue_pipeline if trace else lib.liquid_static_epilogue
        epilogue.argtypes = [ctypes.c_void_p] * 10 + [ctypes.c_int] * 3 + ([ctypes.c_void_p] if trace else [])
        epilogue.restype = None
    return lib


class LiquidKernels:
    """Launch on the caller's stream. Inputs have passed integer buffer preflight."""

    def __init__(self, urma=False, *, fused=False):
        self.fused = fused
        self.gmm_prefetch, self.combine_mode = False, 'baseline'
        self.gmm_activation_prefetch = False
        self.projection_mode = os.getenv('DEEPEP_MEGAMOE_PROJECTION_MODE', 'baseline') if fused else 'baseline'
        self.lib = _compile(urma, fused=fused, projection_mode=self.projection_mode)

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
        quant = self.lib.liquid_static_quant if self.fused and width in (3840, 4096) else self.lib.liquid_quant
        quant(
            torch.npu.current_stream(x.device).npu_stream, x.data_ptr(),
            None if smooth is None else smooth.data_ptr(), q.data_ptr(), scale.data_ptr(), rows, width,
        )
        return q, scale

    def decode(self, weight, active_ends=None):
        import torch

        experts, nb, groups = weight.tiles.shape[:3]
        result = torch.empty((experts, nb * 256, groups * 256), device=weight.tiles.device, dtype=torch.int8)
        self.lib.liquid_decode(
            torch.npu.current_stream(result.device).npu_stream, weight.tiles.data_ptr(),
            weight.params.data_ptr(), result.data_ptr(), None if active_ends is None else active_ends.data_ptr(),
            weight.tiles.numel(), groups, experts,
        )
        return result

    def quantize_into(self, x, smooth, q, scale):
        import torch
        from .int4_runtime import _tensor

        rows, width = x.shape
        _tensor(x, "Gate input", x.device, (torch.bfloat16,), (rows, width))
        if x.device.type != "npu" or width > 4096:
            raise ValueError("Expected NPU BF16 Gate rows with up to 4096 columns")
        if smooth is not None:
            _tensor(smooth, "FC1 Smooth", x.device, (torch.float32,), (width,))
        _tensor(q, "Gate output codes", x.device, (torch.int8,), (rows,width))
        _tensor(scale, "Gate output scales", x.device, (torch.float32,), (rows,))
        quant = self.lib.liquid_static_quant if self.fused and width in (3840,4096) else self.lib.liquid_quant
        quant(torch.npu.current_stream(x.device).npu_stream, x.data_ptr(),
              None if smooth is None else smooth.data_ptr(), q.data_ptr(), scale.data_ptr(), rows, width)

    def matmul(self, q, weight, ends, *, small=False):
        import torch

        if self.fused:
            experts, nb, groups = weight.tiles.shape[:3]
            dot = torch.empty((q.size(0), nb * 256), device=q.device, dtype=torch.int32)
            self.lib.liquid_gmm(
                torch.npu.current_stream(q.device).npu_stream, q.data_ptr(), weight.tiles.data_ptr(),
                weight.params.data_ptr(), ends.data_ptr(), dot.data_ptr(), experts, nb * 256, groups * 256,
            )
            return dot

        import torch_npu

        matrix = self.decode(weight, ends if small else None)
        return torch_npu.npu_grouped_matmul(
            [q], [matrix.transpose(1, 2)], group_list=ends, split_item=3, group_type=0,
            output_dtype=torch.int32,
        )[0]

    def project(self, q, scale, weight, ends, row_experts, smooth=None, *, small=False, destinations=None):
        import torch

        dot = self.matmul(q, weight, ends, small=small)
        width = dot.size(1) // 2 if weight.gate_up else dot.size(1)
        codes = torch.empty((q.size(0), width), device=q.device, dtype=torch.int8)
        scales = torch.empty_like(scale)
        args = (
            torch.npu.current_stream(q.device).npu_stream, dot.data_ptr(), weight.scales.data_ptr(),
            scale.data_ptr(), row_experts.data_ptr(), ends.data_ptr(), None if smooth is None else smooth.data_ptr(),
            codes.data_ptr(), scales.data_ptr(),
        )
        if self.fused:
            mapping = None if destinations is None else destinations.data_ptr()
            self.lib.liquid_static_epilogue(*args, mapping, ends.numel(), width, int(not small))
        else:
            self.lib.liquid_epilogue(*args, ends.numel(), width, weight.gate_up)
        return codes, scales

    def experts(self, q, scale, counts, weights, *, small=False):
        import torch

        if not q.size(0):
            return q, scale
        ends = torch.tensor(counts, dtype=torch.int64).cumsum(0).to(q.device)
        row_experts = torch.arange(len(counts), dtype=torch.int32).repeat_interleave(torch.tensor(counts)).to(q.device)
        return self.grouped(q, scale, ends, row_experts, weights, small=small)

    def grouped(self, q, scale, ends, row_experts, weights, *, small=False, destinations=None):
        qa, sa = self.project(q, scale, weights.w1, ends, row_experts, weights.w2.smooth, small=small)
        return self.project(qa, sa, weights.w2, ends, row_experts, small=small, destinations=destinations)

    def reduce(self, q, scale, weights, y):
        import torch

        self.lib.liquid_reduce(
            torch.npu.current_stream(y.device).npu_stream, q.data_ptr(), scale.data_ptr(),
            weights.data_ptr(), y.data_ptr(), *y.shape,
        )
