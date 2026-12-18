import importlib.util
import ast
import os
from pathlib import Path
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'python/deep_ep_experimental/megamoe/int4_projection_source.py'
HEADER = ROOT / 'csrc/kernels/mega_moe_urma/int8_int4/liquid.hpp'


class ProjectionTests(unittest.TestCase):
    def variant(self, text, mode):
        self.assertTrue(SOURCE.is_file(), 'Projection source generator is missing')
        spec = importlib.util.spec_from_file_location('projection_source', SOURCE)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module.projection_variant(text, mode)

    def test_original_is_byte_identical(self):
        text = HEADER.read_text()
        self.assertEqual(self.variant(text, 'baseline'), text)

    def test_unknown_mode_and_changed_signature_fail_closed(self):
        text = HEADER.read_text()
        for mode in ('bad', None, 1):
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                self.variant(text, mode)
        for old in ('const int first = GetBlockIdx();', 'row + stride < rows',
                    'inputs.FreeTensor(data);'):
            with self.subTest(old=old), self.assertRaises(ValueError):
                self.variant(text.replace(old, old + ' /* changed */'), 'cache')

    def test_contiguous_rows_cover_every_row_once_with_bounded_prefetch(self):
        text = self.variant(HEADER.read_text(), 'contiguous')
        body = text.split('__global__ __aicore__ void LiquidProjection(', 1)[1].split('}  // namespace', 1)[0]
        self.assertIn('const int rowsPerCore = (rows + GetBlockNum() - 1) / GetBlockNum();', body)
        self.assertIn('const int first = GetBlockIdx() * rowsPerCore;', body)
        self.assertIn('const int stride = 1;', body)
        self.assertIn('row < limit', body)
        self.assertIn('row + stride < limit', body)
        for rows in (0, 1, 3, 55, 56, 57, 3584, 4096, 8001):
            step = (rows + 55) // 56
            visited = [row for core in range(56)
                       for row in range(core * step, min(rows, (core + 1) * step))]
            self.assertEqual(visited, list(range(rows)))

    def test_math_and_output_mapping_are_unchanged(self):
        original = HEADER.read_text()
        math = original[original.index('__simd_vf__'):original.index('__aicore__ inline void LoadProjection')]
        output_start = original.index('        inputs.FreeTensor(data);')
        output_end = original.index('        outputs.FreeTensor(ready);', output_start) + len('        outputs.FreeTensor(ready);')
        output = original[output_start:output_end]
        for mode in ('contiguous', 'cache'):
            candidate = self.variant(original, mode)
            self.assertIn(math, candidate)
            self.assertIn(output, candidate)
            self.assertIn('const int target = destinations == nullptr ? row : destinations[row];', candidate)

    def test_channel_bank_dma_precedes_queue_readiness(self):
        text = self.variant(HEADER.read_text(), 'cache')
        helper = text.split('__aicore__ inline void LoadCachedProjection(', 1)[1].split('\n}', 1)[0]
        self.assertLess(helper.index('inputs.AllocTensor'), helper.index('DataCopy(channelBank'))
        self.assertLess(helper.index('DataCopy(channelBank'), helper.index('inputs.EnQue(data)'))
        self.assertIn('pipe.InitBuffer(inputs, 2, inputWidth * 4);', text)
        self.assertIn('pipe.InitBuffer(channelScratch, 2 * inputWidth * 4);', text)
        self.assertIn('if (loadChannels)', helper)
        # 2*(dot+channel) queue == 2*dot queue + 2 channel banks.
        for width in (2560, 3072, 3840, 4096):
            self.assertEqual(2 * width * 8, 2 * width * 4 + 2 * width * 4)

    def test_prefetched_bank_cannot_overwrite_current_or_unfinished_prior_row(self):
        text = self.variant(HEADER.read_text(), 'cache')
        self.assertIn('nextBank = activeBank ^ (nextExpert != activeExpert);', text)
        self.assertIn('channelValues[activeBank * inputWidth]', text)
        for experts in ([], [0], [0]*80, list(range(80)), [0, 1]*40,
                        [0]*30+[7]*2+[0]*1+[9]*45):
            active, last_read, loads = 0, [-1, -1], int(bool(experts))
            for row, expert in enumerate(experts):
                if row+1 < len(experts):
                    changed = experts[row+1] != expert
                    next_bank = active ^ changed
                    if changed:
                        self.assertNotEqual(next_bank, active)
                        # Next dot allocation reuses a queue slot whose vector
                        # completion covers row-1. Inactive bank last read <=row-1.
                        self.assertLessEqual(last_read[next_bank], row-1)
                        loads += 1
                last_read[active] = row
                if row+1 < len(experts):
                    active = next_bank
            expected = int(bool(experts)) + sum(a != b for a, b in zip(experts, experts[1:]))
            self.assertEqual(loads, expected)

    def test_cache_and_trace_compose(self):
        path = ROOT / 'python/deep_ep_experimental/megamoe/int4_pipeline_source.py'
        spec = importlib.util.spec_from_file_location('pipeline_source', path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        text = module.instrument('liquid.hpp', self.variant(HEADER.read_text(), 'cache'))
        self.assertIn('LiquidProjection_pipeline', text)
        self.assertIn('LoadCachedProjection', text)

    def test_opt_in_keeps_original_default_and_records_actual_mode(self):
        path = ROOT / 'python/deep_ep_experimental/megamoe/int4_native.py'
        tree = ast.parse(path.read_text())
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'LiquidKernels')
        init = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == '__init__')
        calls = []
        # Bisheng and its NPU library are external to this CPU test. Execute
        # the actual constructor with only that boundary replaced.
        def compile_boundary(*args, **kwargs):
            calls.append((args, kwargs))
            return object()
        namespace = dict(os=os, _compile=compile_boundary)
        exec(compile(ast.Module(body=[init], type_ignores=[]), str(path), 'exec'), namespace)
        from types import SimpleNamespace
        for fused, mode, expected in ((True, None, 'baseline'), (False, 'cache', 'baseline'),
                                       (True, 'cache', 'cache'), (True, 'contiguous', 'contiguous')):
            with self.subTest(fused=fused, mode=mode), patch.dict(os.environ, {}, clear=True):
                if mode is not None:
                    os.environ['DEEPEP_MEGAMOE_PROJECTION_MODE'] = mode
                value = SimpleNamespace()
                namespace['__init__'](value, True, fused=fused)
                self.assertEqual(getattr(value, 'projection_mode', None), expected)
                self.assertEqual(calls[-1][1].get('projection_mode'), expected)

    def test_trace_factory_uses_selected_mode_and_benchmark_pins_original(self):
        path = ROOT / 'python/deep_ep_experimental/megamoe/int4_pipeline_trace.py'
        tree = ast.parse(path.read_text())
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'PipelineTrace')
        create = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == 'create')
        call = next(n for n in ast.walk(create) if isinstance(n, ast.Call)
                    and isinstance(n.func, ast.Name) and n.func.id == '_compile')
        self.assertIn('projection_mode', [k.arg for k in call.keywords])
        self.assertIn("'projection_mode'", ast.unparse(create))
        bench = (ROOT / 'scripts/bench_pipeline_trace.py').read_text()
        pin = "os.environ['DEEPEP_MEGAMOE_PROJECTION_MODE'] = 'baseline'"
        self.assertIn(pin, bench)
        self.assertLess(bench.index(pin), bench.index('buf = megamoe.SymmBuffer'))


if __name__ == '__main__':
    unittest.main()
