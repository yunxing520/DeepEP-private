"""Check input-bank ownership independently of Cube's L1 stages."""
import importlib.util
import ast
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'python/deep_ep_experimental/megamoe/int4_gmm_prefetch_source.py'
HEADERS = ROOT / 'csrc/kernels/mega_moe_urma/int8_int4'


class InputPrefetchTests(unittest.TestCase):
    def test_compile_opt_in_and_benchmark_exclusion(self):
        tree = ast.parse((ROOT / 'python/deep_ep_experimental/megamoe/int4_native.py').read_text())
        function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == '_compile')
        defaults = dict(zip((a.arg for a in function.args.kwonlyargs), function.args.kw_defaults))
        self.assertIn('gmm_prefetch', defaults, 'Missing isolated compile selector')
        self.assertIs(defaults['gmm_prefetch'].value, False)
        body = ast.unparse(function)
        self.assertIn('prefetch_variant', body)
        self.assertIn('liquid_gmm_pipeline.hpp', body)
        bench = (ROOT / 'scripts/bench_pipeline_trace.py').read_text()
        self.assertIn("'--gmm-prefetch'", bench)
        self.assertIn('gmm_prefetch=args.gmm_prefetch', bench)
        golden = (ROOT / 'tests/w4a8/liquid_ep16.py').read_text()
        self.assertIn('LIQUID_GMM_PREFETCH', golden)

    def variant(self, name, text=None, enabled=True):
        self.assertTrue(SOURCE.is_file(), 'GMM input prefetch generator is missing')
        spec = importlib.util.spec_from_file_location('input_prefetch', SOURCE)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module.prefetch_variant(name, (HEADERS / name).read_text() if text is None else text, enabled)

    def test_disabled_preserves_both_originals(self):
        for name in ('liquid_gmm.hpp', 'liquid_gmm_pipeline.hpp'):
            text = (HEADERS / name).read_text()
            self.assertEqual(self.variant(name, enabled=False), text)

    def test_changed_loop_or_load_anchor_fails_closed(self):
        text = (HEADERS / 'liquid_gmm.hpp').read_text()
        for old in ('for (uint32_t g = 0; g < groups; ++g, ++sequence) {',
                    'copy_gm_to_ubuf_align_v2(input, packed +',
                    'Produce(packed, params, (e * columns + col) * groups + g, sequence);'):
            with self.subTest(old=old), self.assertRaises(ValueError):
                self.variant('liquid_gmm.hpp', text.replace(old, old + ' /* changed */'))
        with self.assertRaises(ValueError):
            self.variant('unknown.hpp', text)

    def test_only_gm_input_moves_before_current_decode(self):
        text = (HEADERS / 'liquid_gmm.hpp').read_text()
        candidate = self.variant('liquid_gmm.hpp')
        for first, last in (('__simd_callee__ inline void ExpandPlane', '__aicore__ inline void Produce'),
                            ('__aicore__ inline void Consume', '#endif\n\nextern "C" __global__')):
            # The inserted helper may follow ExpandK128, so compare arithmetic separately.
            chunk = text[text.index(first):text.index(last)]
            if first.startswith('__simd'):
                chunk = chunk[:chunk.rfind('\n\n')]
            self.assertIn(chunk, candidate)
        helper = candidate.split('__aicore__ inline void PrefetchWeight(', 1)[1].split('\n}', 1)[0]
        produce = candidate.split('__aicore__ inline void Produce(', 1)[1].split('\n}', 1)[0]
        self.assertEqual(helper.count('copy_gm_to_ubuf_align_v2('), 2)
        self.assertIn('HardEvent::V_MTE2', helper)
        self.assertNotIn('HardEvent::MTE2_V>(bank);\n    AscendC::WaitFlag', helper)
        self.assertNotIn('copy_gm_to_ubuf_align_v2', produce)
        self.assertIn('WaitFlag<AscendC::HardEvent::MTE2_V>(bank)', produce)
        self.assertIn('constexpr uint32_t stages = 3;', candidate)
        self.assertEqual(text[text.index('    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(bank);'):text.index('\n}\n#endif')],
                         produce[produce.index('    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(bank);'):])

    def test_both_loops_have_bounded_prologue_lookahead_and_persistent_sequence(self):
        for name in ('liquid_gmm.hpp', 'liquid_gmm_pipeline.hpp'):
            candidate = self.variant(name)
            self.assertIn('if (groups) PrefetchWeight(packed, params, (e * columns + col) * groups, sequence);', candidate)
            self.assertIn('if (g + 1 < groups)', candidate)
            self.assertIn('(e * columns + col) * groups + g + 1, sequence + 1);', candidate)
            self.assertLess(candidate.index('if (g + 1 < groups)'), candidate.index('Produce(packed, params,'))
            self.assertEqual(candidate.count('uint32_t sequence = 0;'), 1)

    def test_bank_fsm_handles_odd_tasks_empty_experts_and_replay(self):
        self.variant('liquid_gmm.hpp')
        for groups in (1, 5, 15, 16, 17):
            for tasks in ((), (0, 0), (1, 0, 3, 0, 2), (3, 1, 0, 17)):
                for replay in range(3):
                    free, pending, sequence = [True, True], [None, None], 0
                    def load(index):
                        bank = index % 2
                        self.assertTrue(free[bank], (groups, tasks, replay, index))
                        self.assertIsNone(pending[bank])
                        free[bank], pending[bank] = False, index
                    for number in tasks:
                        for _ in range(number):
                            load(sequence)
                            for g in range(groups):
                                if g + 1 < groups:
                                    load(sequence + 1)
                                bank = sequence % 2
                                self.assertEqual(pending[bank], sequence)
                                pending[bank], free[bank] = None, True
                                sequence += 1
                    self.assertEqual(pending, [None, None])
                    self.assertEqual(free, [True, True])
                    self.assertEqual(sequence, sum(tasks) * groups)


if __name__ == '__main__':
    unittest.main()
