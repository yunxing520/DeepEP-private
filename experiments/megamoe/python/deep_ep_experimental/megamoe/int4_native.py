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
             gmm_activation_prefetch=False,trace_scalar_only=False,fragment_overlap=False,fragment_trace=False,
             static_shape=None,dispatch_overlap=False,dispatch_trace=False,dispatch_gather_rows=1,
             dispatch_half_producer=False,dispatch_half_quantum=1,combine_prefetch=2,fragment_batch=4,
             fragment_phase_split=False,fragment_ready_cache=False,fragment_phase0_cores=19,
             fragment_route_adaptive=False,fragment_route_trace=False,fragment_route_shortcut=False,
             fragment_active_reset=False,fragment_bounded_reset=False,fragment_activation_prefetch=False):
    if type(fragment_activation_prefetch) is not bool or (fragment_activation_prefetch and
            (not (urma and fused and fragment_overlap and fragment_phase_split and fragment_ready_cache and
                  fragment_route_adaptive) or fragment_phase0_cores != 17 or fragment_batch != 4 or
             trace or trace_detail or dispatch_trace or fragment_trace or fragment_route_trace or
             dispatch_overlap or combine_mode != 'baseline')):
        raise ValueError('Activation prefetch requires isolated adaptive cached17/11 batch4 fragments without tracing')
    if type(fragment_bounded_reset) is not bool or (fragment_bounded_reset and
            (not fragment_active_reset or trace or dispatch_trace or fragment_trace or fragment_route_trace)):
        raise ValueError('Bounded reset requires active reset without tracing')
    import deep_ep

    if type(fragment_active_reset) is not bool or (fragment_active_reset and
            (not (urma and fused and fragment_overlap) or dispatch_overlap or fragment_trace or fragment_route_trace)):
        raise ValueError('Active reset requires isolated fused URMA fragments without dispatch or tracing')
    if type(fragment_route_shortcut) is not bool or (fragment_route_shortcut and not fragment_route_adaptive):
        raise ValueError('Route shortcut requires the isolated adaptive fragment')
    if type(fragment_route_trace) is not bool or (fragment_route_trace and
            (not fragment_route_adaptive or static_shape is not None)):
        raise ValueError('Route trace requires a separate dynamic adaptive fragment')
    if type(fragment_route_adaptive) is not bool or (fragment_route_adaptive and
            (not (urma and fused and fragment_overlap and fragment_phase_split and fragment_ready_cache) or
             fragment_phase0_cores != 17 or fragment_batch != 4 or dispatch_overlap or fragment_trace)):
        raise ValueError('Route adaptive requires isolated cached17/11 batch4 fragments')
    if type(fragment_phase0_cores) is not int or fragment_phase0_cores not in (17,19) or (
            fragment_phase0_cores != 19 and not fragment_phase_split):
        raise ValueError('Fragment phase-0 cores require 17 or 19; 17 requires phase split')
    if type(fragment_ready_cache) is not bool or (fragment_ready_cache and not fragment_phase_split):
        raise ValueError('Activation ready cache requires the isolated phase-split fragment')
    if type(fragment_phase_split) is not bool or (fragment_phase_split and
            (not (urma and fused and fragment_overlap) or trace or fragment_trace or dispatch_overlap or
             dispatch_trace or dispatch_half_producer or dispatch_gather_rows != 1 or dispatch_half_quantum != 1 or
             fragment_batch != 4 or combine_mode != 'baseline' or combine_prefetch != 2 or
             projection_mode != 'baseline' or gmm_stages != 3 or decode_unroll or gmm_prefetch or gmm_activation_prefetch)):
        raise ValueError('Phase split requires plain fused URMA batch4 fragment without other variants')
    if type(fragment_batch) is not int or fragment_batch not in (2,4) or (fragment_batch != 4 and
            (not (urma and fused and fragment_overlap) or trace or fragment_trace or dispatch_overlap or
             combine_mode != 'baseline')):
        raise ValueError('Two-fragment batch requires plain fused URMA fragment without tracing')
    if type(combine_prefetch) is not int or combine_prefetch not in (2,4) or (combine_prefetch == 4 and
            (combine_mode != 'simd4' or not (urma and fused) or fragment_overlap or trace)):
        raise ValueError('Four-row Combine prefetch requires plain fused URMA SIMD4 without tracing')
    if static_shape is not None:
        from .int4_static_source import validate_shape
        validate_shape(static_shape)
        if not (urma and fused) or any((trace,fragment_trace,gmm_prefetch,gmm_activation_prefetch,decode_unroll)) or \
                gmm_stages != 3 or projection_mode != 'baseline' or (combine_mode != 'baseline' and combine_mode != 'simd4'):
            raise ValueError('Fixed-shape kernels require plain fused URMA or fragment overlap')
    if type(fragment_trace) is not bool or (fragment_trace and not fragment_overlap):
        raise ValueError('Fragment tracing requires fragment overlap')
    if type(fragment_overlap) is not bool or (fragment_overlap and not (urma and fused)):
        raise ValueError('Fragment overlap requires fused URMA kernels')
    if type(dispatch_overlap) is not bool or (dispatch_overlap and (not fragment_overlap or fragment_trace)):
        raise ValueError('Streaming dispatch requires fragment overlap without fragment tracing')
    if type(dispatch_trace) is not bool or (dispatch_trace and (not dispatch_overlap or static_shape is not None)):
        raise ValueError('Dispatch tracing requires a separate dynamic streaming diagnostic')
    if type(dispatch_half_producer) is not bool or (dispatch_half_producer and
            (not dispatch_overlap or dispatch_trace or fragment_trace)):
        raise ValueError('Half producer requires streaming dispatch without scalar tracing')
    if type(dispatch_half_quantum) is not int or dispatch_half_quantum not in (1,4,16) or \
            (dispatch_half_quantum != 1 and not dispatch_half_producer):
        raise ValueError('Half quantum requires 1, 4 or 16 and a half producer for nondefault values')
    if type(dispatch_gather_rows) is not int or dispatch_gather_rows not in (1,8) or \
            (dispatch_gather_rows != 1 and (not dispatch_overlap or dispatch_trace)):
        raise ValueError('Gather rows requires 1 or 8 and streaming dispatch without scalar tracing')
    if fragment_overlap and (trace or gmm_prefetch or gmm_activation_prefetch or decode_unroll or gmm_stages != 3):
        raise ValueError('Fragment overlap uses its own producer and tracing path')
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
    if fragment_overlap:
        source_headers.append(header.with_name('liquid_fragment.hpp'))
        inputs.append(source_headers[-1])
        flags.append('-DDEEPEP_LIQUID_FRAGMENT_OVERLAP=1')
    if dispatch_overlap:
        source_headers.append(header.with_name('liquid_dispatch_fragment.hpp'))
        inputs.append(source_headers[-1])
        flags.append('-DDEEPEP_LIQUID_DISPATCH_OVERLAP=1')
        flags.append(f'-DDEEPEP_LIQUID_DISPATCH_GATHER_ROWS={dispatch_gather_rows}')
        flags.append(f'-DDEEPEP_LIQUID_DISPATCH_HALF_PRODUCER={int(dispatch_half_producer)}')
        flags.append(f'-DDEEPEP_LIQUID_DISPATCH_HALF_QUANTUM={dispatch_half_quantum}')
    generated = {}
    if fragment_batch != 4:
        from .int4_fragment_batch2_source import fragment_batch_variant
        inputs.append(Path(__file__).with_name('int4_fragment_batch2_source.py'))
        generated['liquid_fragment.hpp'] = fragment_batch_variant(header.with_name('liquid_fragment.hpp').read_text(),fragment_batch)
        flags.append(f'-DDEEPEP_LIQUID_FRAGMENT_BATCH={fragment_batch}')
    if fragment_phase_split:
        from .int4_fragment_phase_source import phase_variant
        inputs.append(Path(__file__).with_name('int4_fragment_phase_source.py'))
        generated['liquid_fragment.hpp'] = phase_variant(header.with_name('liquid_fragment.hpp').read_text(),True)
        flags.append('-DDEEPEP_LIQUID_FRAGMENT_PHASE_SPLIT=1')
    if fragment_phase0_cores != 19:
        from .int4_fragment_core_source import core_variant
        inputs.append(Path(__file__).with_name('int4_fragment_core_source.py'))
        generated['liquid_fragment.hpp'] = core_variant(generated['liquid_fragment.hpp'],fragment_phase0_cores)
        flags.append(f'-DDEEPEP_LIQUID_FRAGMENT_PHASE0_CORES={fragment_phase0_cores}')
    if fragment_ready_cache:
        from .int4_fragment_ready_source import ready_variant
        inputs.append(Path(__file__).with_name('int4_fragment_ready_source.py'))
        generated['liquid_fragment.hpp'] = ready_variant(generated['liquid_fragment.hpp'],True)
        flags.append('-DDEEPEP_LIQUID_FRAGMENT_READY_CACHE=1')
    if fragment_route_adaptive:
        from .int4_fragment_route_source import route_variant
        inputs.append(Path(__file__).with_name('int4_fragment_route_source.py'))
        generated['liquid_fragment.hpp'] = route_variant(header.with_name('liquid_fragment.hpp').read_text(),
                                                        generated['liquid_fragment.hpp'],True)
        flags.append('-DDEEPEP_LIQUID_FRAGMENT_ROUTE_ADAPTIVE=1')
    if fragment_route_shortcut:
        from .int4_fragment_route_source import route_shortcut_variant
        generated['liquid_fragment.hpp'] = route_shortcut_variant(generated['liquid_fragment.hpp'],True)
        flags.append('-DDEEPEP_LIQUID_FRAGMENT_ROUTE_SHORTCUT=1')
    if fragment_active_reset:
        from .int4_fragment_reset_source import active_reset_variant
        inputs.append(Path(__file__).with_name('int4_fragment_reset_source.py'))
        generated['liquid_fragment.hpp'] = active_reset_variant(
            generated.get('liquid_fragment.hpp',header.with_name('liquid_fragment.hpp').read_text()),True)
        flags.append('-DDEEPEP_LIQUID_FRAGMENT_ACTIVE_RESET=1')
    if fragment_bounded_reset:
        from .int4_fragment_bound_source import bounded_reset_variant
        inputs.append(Path(__file__).with_name('int4_fragment_bound_source.py'))
        generated['liquid_fragment.hpp'] = bounded_reset_variant(generated['liquid_fragment.hpp'],True)
        flags.append('-DDEEPEP_LIQUID_FRAGMENT_BOUNDED_RESET=1')
    if fragment_activation_prefetch:
        from .int4_fragment_activation_prefetch_source import fragment_activation_prefetch_variant
        inputs.append(Path(__file__).with_name('int4_fragment_activation_prefetch_source.py'))
        generated['liquid_fragment.hpp'] = fragment_activation_prefetch_variant(generated['liquid_fragment.hpp'],True)
        flags.append('-DDEEPEP_LIQUID_FRAGMENT_ACTIVATION_PREFETCH=1')
    if fragment_route_trace:
        from .int4_fragment_route_source import route_trace_source
        generated['liquid_fragment_route_trace.hpp'] = route_trace_source(generated['liquid_fragment.hpp'])
        source_headers.append(header.with_name('liquid_fragment_route_trace.hpp'))
        flags.append('-DDEEPEP_LIQUID_FRAGMENT_ROUTE_TRACE=1')
    if fragment_trace:
        from .int4_fragment_source import instrument as instrument_fragment
        inputs.extend((header.with_name('liquid_fragment_timer.hpp'),
                       Path(__file__).with_name('int4_fragment_source.py')))
        generated['liquid_fragment_trace.hpp'] = instrument_fragment(header.with_name('liquid_fragment.hpp').read_text())
        source_headers.append(header.with_name('liquid_fragment_trace.hpp'))
        flags.append('-DDEEPEP_LIQUID_FRAGMENT_TRACE=1')
    if dispatch_trace:
        from .int4_dispatch_trace_source import instrument as instrument_dispatch
        inputs.extend((Path(__file__).with_name('int4_dispatch_trace_source.py'),
                       Path(__file__).with_name('int4_fragment_source.py'),header.with_name('liquid_fragment_timer.hpp')))
        generated.update(instrument_dispatch({name:header.with_name(name).read_text()
            for name in ('liquid_fragment.hpp','liquid_dispatch_fragment.hpp')}))
        source_headers.extend(header.with_name(name) for name in ('liquid_dispatch_compute_trace.hpp','liquid_dispatch_trace.hpp'))
        flags.append('-DDEEPEP_LIQUID_DISPATCH_TRACE=1')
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
        flags.append(f'-DDEEPEP_LIQUID_COMBINE_PREFETCH={combine_prefetch}')
        if combine_prefetch == 4:
            from .int4_combine_prefetch_source import prefetch_variant
            inputs.append(Path(__file__).with_name('int4_combine_prefetch_source.py'))
            generated['exchange.hpp'] = prefetch_variant(generated['exchange.hpp'],combine_prefetch)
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
    if static_shape is not None:
        from .int4_static_source import static_sources
        inputs.append(Path(__file__).with_name('int4_static_source.py'))
        flags.append('-DDEEPEP_LIQUID_FIXED_SHAPE=1')
        generated = static_sources({item.name:generated.get(item.name,item.read_text()) for item in source_headers},static_shape)
    version = subprocess.check_output([compiler, "--version"])
    identity = (os.path.realpath(compiler), flags, os.getenv("ASCEND_HOME_PATH"))
    if fragment_batch != 4:
        identity += (fragment_batch,hashlib.sha256(repr(sorted(generated.items())).encode()).hexdigest())
    if fragment_phase_split:
        identity += (fragment_phase_split,hashlib.sha256(repr(sorted(generated.items())).encode()).hexdigest())
    if static_shape is not None:
        identity += (static_shape,hashlib.sha256(repr(sorted(generated.items())).encode()).hexdigest())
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
                    if static_shape is not None or fragment_ready_cache or fragment_phase0_cores != 19 or fragment_active_reset:
                        import json
                        saved = target.with_suffix('.sources')
                        saved.mkdir(exist_ok=True)
                        for item in Path(scratch).iterdir():
                            if item.is_file(): shutil.copy2(item,saved/item.name)
                        (saved/'manifest.json').write_text(json.dumps(dict(shape=static_shape,compiler=compiler,
                            flags=flags,headers={name:hashlib.sha256(content.encode()).hexdigest()
                                               for name,content in generated.items()}),indent=2)+'\n')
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
    if fragment_overlap:
        lib.liquid_fragment.argtypes = [ctypes.c_void_p] * 19 + [ctypes.c_int] * 3
        lib.liquid_fragment.restype = None
    if dispatch_overlap:
        for name,pointers,integers in (('reset',2,1),('metadata',3,4),('mix',23,5)):
            function = getattr(lib,'liquid_dispatch_'+name)
            function.argtypes = [ctypes.c_void_p]*pointers+[ctypes.c_int]*integers
            function.restype = None
    if dispatch_trace:
        lib.liquid_dispatch_mix_trace.argtypes = lib.liquid_dispatch_mix.argtypes+[ctypes.c_void_p]
        lib.liquid_dispatch_mix_trace.restype = None
    if fragment_trace:
        lib.liquid_fragment_trace.argtypes = lib.liquid_fragment.argtypes + [ctypes.c_void_p]
        lib.liquid_fragment_trace.restype = None
    if fragment_route_trace:
        lib.liquid_fragment_route_trace.argtypes = lib.liquid_fragment.argtypes + [ctypes.c_void_p]
        lib.liquid_fragment_route_trace.restype = None
    if static_shape is not None:
        from .int4_static_source import StaticLibrary
        return StaticLibrary(lib,static_shape)
    return lib


class LiquidKernels:
    """Launch on the caller's stream. Inputs have passed integer buffer preflight."""

    def __init__(self, urma=False, *, fused=False):
        self.fused = fused
        self.gmm_prefetch = False
        self.combine_mode = os.getenv('DEEPEP_MEGAMOE_COMBINE_MODE','baseline') if urma and fused else 'baseline'
        self.combine_prefetch = int(os.getenv('DEEPEP_MEGAMOE_COMBINE_PREFETCH','2')) if urma and fused else 2
        self.gmm_activation_prefetch = False
        self.projection_mode = os.getenv('DEEPEP_MEGAMOE_PROJECTION_MODE', 'baseline') if fused else 'baseline'
        self.fragment_overlap = urma and fused and os.getenv('DEEPEP_MEGAMOE_FRAGMENT_OVERLAP','0') == '1'
        self.fragment_batch = int(os.getenv('DEEPEP_MEGAMOE_FRAGMENT_BATCH','4')) if self.fragment_overlap else 4
        phase_split = os.getenv('DEEPEP_MEGAMOE_FRAGMENT_PHASE_SPLIT','0')
        if phase_split not in ('0','1'):
            raise ValueError('Phase split environment requires 0 or 1')
        self.fragment_phase_split = urma and fused and phase_split == '1'
        ready_cache = os.getenv('DEEPEP_MEGAMOE_FRAGMENT_READY_CACHE','0')
        if ready_cache not in ('0','1'):
            raise ValueError('Activation ready cache environment requires 0 or 1')
        self.fragment_ready_cache = ready_cache == '1'
        phase0_cores = os.getenv('DEEPEP_MEGAMOE_FRAGMENT_PHASE0_CORES','19')
        if phase0_cores not in ('17','19'):
            raise ValueError('Fragment phase-0 core environment requires 17 or 19')
        self.fragment_phase0_cores = int(phase0_cores)
        route_adaptive = os.getenv('DEEPEP_MEGAMOE_FRAGMENT_ROUTE_ADAPTIVE','0')
        if route_adaptive not in ('0','1'):
            raise ValueError('Route adaptive environment requires 0 or 1')
        self.fragment_route_adaptive = route_adaptive == '1'
        route_shortcut = os.getenv('DEEPEP_MEGAMOE_FRAGMENT_ROUTE_SHORTCUT','0')
        if route_shortcut not in ('0','1'):
            raise ValueError('Route shortcut environment requires 0 or 1')
        self.fragment_route_shortcut = route_shortcut == '1'
        active_reset = os.getenv('DEEPEP_MEGAMOE_FRAGMENT_ACTIVE_RESET','0')
        if active_reset not in ('0','1'):
            raise ValueError('Active reset environment requires 0 or 1')
        self.fragment_active_reset = active_reset == '1'
        bounded_reset = os.getenv('DEEPEP_MEGAMOE_FRAGMENT_BOUNDED_RESET','0')
        if bounded_reset not in ('0','1'):
            raise ValueError('Bounded reset environment requires 0 or 1')
        self.fragment_bounded_reset = bounded_reset == '1'
        activation_prefetch = os.getenv('DEEPEP_MEGAMOE_FRAGMENT_ACTIVATION_PREFETCH','0')
        if activation_prefetch not in ('0','1'):
            raise ValueError('Fragment activation prefetch environment requires 0 or 1')
        self.fragment_activation_prefetch = activation_prefetch == '1'
        self.dispatch_overlap = self.fragment_overlap and os.getenv('DEEPEP_MEGAMOE_DISPATCH_OVERLAP','0') == '1'
        self.dispatch_gather_rows = int(os.getenv('DEEPEP_MEGAMOE_DISPATCH_GATHER_ROWS','1')) if self.dispatch_overlap else 1
        self.dispatch_half_producer = self.dispatch_overlap and os.getenv('DEEPEP_MEGAMOE_DISPATCH_HALF_PRODUCER','0') == '1'
        self.dispatch_half_quantum = int(os.getenv('DEEPEP_MEGAMOE_DISPATCH_HALF_QUANTUM','1')) if self.dispatch_half_producer else 1
        self.lib = _compile(urma, fused=fused, projection_mode=self.projection_mode,
                            fragment_overlap=self.fragment_overlap,fragment_batch=self.fragment_batch,dispatch_overlap=self.dispatch_overlap,
                            fragment_phase_split=self.fragment_phase_split,
                            fragment_ready_cache=self.fragment_ready_cache,
                            fragment_phase0_cores=self.fragment_phase0_cores,
                            fragment_route_adaptive=self.fragment_route_adaptive,
                            fragment_route_shortcut=self.fragment_route_shortcut,
                            fragment_active_reset=self.fragment_active_reset,
                            fragment_bounded_reset=self.fragment_bounded_reset,
                            fragment_activation_prefetch=self.fragment_activation_prefetch,
                            dispatch_gather_rows=self.dispatch_gather_rows,dispatch_half_producer=self.dispatch_half_producer,
                            dispatch_half_quantum=self.dispatch_half_quantum,
                            combine_mode=self.combine_mode,combine_prefetch=self.combine_prefetch)

    def with_static_shape(self,shape):
        import copy
        kernels = copy.copy(self)
        kernels.lib = _compile(True,fused=self.fused,fragment_overlap=self.fragment_overlap,
                               static_shape=shape,fragment_batch=self.fragment_batch,dispatch_overlap=self.dispatch_overlap,
                               fragment_phase_split=self.fragment_phase_split,
                               fragment_ready_cache=self.fragment_ready_cache,
                               fragment_phase0_cores=self.fragment_phase0_cores,
                               fragment_route_adaptive=self.fragment_route_adaptive,
                               fragment_route_shortcut=self.fragment_route_shortcut,
                               fragment_active_reset=self.fragment_active_reset,
                               fragment_bounded_reset=self.fragment_bounded_reset,
                               fragment_activation_prefetch=self.fragment_activation_prefetch,
                               dispatch_gather_rows=self.dispatch_gather_rows,dispatch_half_producer=self.dispatch_half_producer,
                               dispatch_half_quantum=self.dispatch_half_quantum,
                               combine_mode=self.combine_mode,combine_prefetch=self.combine_prefetch)
        for name in ('barrier','route','smooth_dispatch','pack_dispatch','send','map','move','combine',
                     'gmm','static_epilogue','static_quant','quant','decode','reduce','fragment'):
            if name == 'fragment' and not self.fragment_overlap: continue
            old,new = getattr(self.lib,'liquid_'+name),getattr(kernels.lib,'liquid_'+name)
            new.argtypes,new.restype = old.argtypes,old.restype
        if self.dispatch_overlap:
            for name in ('reset','metadata','mix'):
                old,new = getattr(self.lib,'liquid_dispatch_'+name),getattr(kernels.lib,'liquid_dispatch_'+name)
                new.argtypes,new.restype = old.argtypes,old.restype
        return kernels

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
        if self.fragment_overlap:
            import torch

            rows, h = q.shape
            i = weights.w2.tiles.size(2) * 256
            if (h,i) not in ((4096,1536),(3840,1280)):
                raise ValueError('Fragment overlap supports case3/case4 fixed shapes')
            d1 = torch.empty((rows,2*i),device=q.device,dtype=torch.int32)
            d2 = torch.empty((rows,h),device=q.device,dtype=torch.int32)
            act = torch.empty((rows,i),device=q.device,dtype=torch.int8)
            act_scale = torch.empty_like(scale)
            codes = torch.empty_like(q)
            scales = torch.empty_like(scale)
            capacity = (rows+255)//256+ends.numel()
            flags = torch.empty(capacity*60*32,device=q.device,dtype=torch.int32)
            self.lib.liquid_fragment(
                torch.npu.current_stream(q.device).npu_stream,q.data_ptr(),scale.data_ptr(),ends.data_ptr(),
                weights.w1.tiles.data_ptr(),weights.w1.params.data_ptr(),weights.w1.scales.data_ptr(),
                weights.w2.tiles.data_ptr(),weights.w2.params.data_ptr(),weights.w2.scales.data_ptr(),
                weights.w2.smooth.data_ptr(),d1.data_ptr(),d2.data_ptr(),act.data_ptr(),act_scale.data_ptr(),
                codes.data_ptr(),scales.data_ptr(),None if destinations is None else destinations.data_ptr(),
                flags.data_ptr(),capacity,ends.numel(),h,
            )
            return codes,scales
        qa, sa = self.project(q, scale, weights.w1, ends, row_experts, weights.w2.smooth, small=small)
        return self.project(qa, sa, weights.w2, ends, row_experts, small=small, destinations=destinations)

    def reduce(self, q, scale, weights, y):
        import torch

        self.lib.liquid_reduce(
            torch.npu.current_stream(y.device).npu_stream, q.data_ptr(), scale.data_ptr(),
            weights.data_ptr(), y.data_ptr(), *y.shape,
        )
