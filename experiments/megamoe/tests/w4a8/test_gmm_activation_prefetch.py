"""Check Cube activation issue order and existing L1 slot ownership."""
import ast
import importlib.util
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT/'python/deep_ep_experimental/megamoe/int4_gmm_activation_prefetch_source.py'
HEADERS = ROOT/'csrc/kernels/mega_moe_urma/int8_int4'


class ActivationPrefetchTests(unittest.TestCase):
    def variant(self, name, text=None, enabled=True):
        self.assertTrue(SOURCE.is_file(), 'Activation prefetch generator is missing')
        spec = importlib.util.spec_from_file_location('activation_prefetch',SOURCE)
        module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
        return module.activation_prefetch_variant(name,(HEADERS/name).read_text() if text is None else text,enabled)

    def test_disabled_and_unknown_sources_fail_closed(self):
        for name in ('liquid_gmm.hpp','liquid_gmm_pipeline.hpp'):
            text = (HEADERS/name).read_text()
            self.assertEqual(self.variant(name,enabled=False),text)
            for anchor in ('for (uint32_t g = 0; g < groups; ++g, ++sequence) {',
                           'Consume(x + row * k + g * tile, k, m, sequence, g == 0);'):
                with self.assertRaises(ValueError): self.variant(name,text.replace(anchor,anchor+' /* changed */'))
        for enabled in (None,1,'yes'):
            with self.assertRaises(ValueError): self.variant('liquid_gmm.hpp',enabled=enabled)
        with self.assertRaises(ValueError): self.variant('unknown.hpp','')

    def test_keeps_weight_expansion_and_cube_math_identical(self):
        text = (HEADERS/'liquid_gmm.hpp').read_text()
        candidate = self.variant('liquid_gmm.hpp')
        vector = text[text.index('#ifdef __DAV_C310_VEC__'):text.index('#ifdef __DAV_C310_CUBE__')]
        self.assertIn(vector,candidate)
        body = text.split('__aicore__ inline void Consume(',1)[1]
        math = body[body.index('    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>'):body.index('\n}\n#endif')]
        self.assertIn(math,candidate)
        consume = candidate.split('__aicore__ inline void Consume(',1)[1].split('\n}\n#endif',1)[0]
        self.assertNotIn('asc_copy_gm2l1_nd2nz',consume)
        self.assertNotIn('WaitFlag<AscendC::HardEvent::MTE1_MTE2>',consume)
        helper = candidate.split('__aicore__ inline void PrefetchActivation(',1)[1].split('\n}',1)[0]
        self.assertEqual(helper.count('asc_copy_gm2l1_nd2nz'),1)
        self.assertIn('WaitFlag<AscendC::HardEvent::MTE1_MTE2>',helper)
        self.assertIn('SetFlag<AscendC::HardEvent::MTE2_MTE1>',helper)
        self.assertNotIn('WaitFlag<AscendC::HardEvent::MTE2_MTE1>',helper)
        self.assertIn('(stages + slot) * tileBytes',helper)
        self.assertIn('constexpr uint32_t stages = 3;',candidate)

    def test_both_task_loops_preload_once_and_look_ahead_in_bounds(self):
        for name in ('liquid_gmm.hpp','liquid_gmm_pipeline.hpp'):
            text = self.variant(name)
            self.assertIn('if (groups) PrefetchActivation(x + row * k, k, m, sequence);',text)
            self.assertIn('if (g + 1 < groups)',text)
            call = 'PrefetchActivation(x + row * k + (g + 1) * tile, k, m, sequence + 1);'
            self.assertIn(call,text)
            self.assertLess(text.index(call),text.index('Consume(x + row * k'))
            self.assertEqual(text.count('uint32_t sequence = 0;'),1)

    def test_l1_slot_fsm_preserves_empty_tasks_odd_sequences_and_replays(self):
        self.variant('liquid_gmm.hpp')
        for groups in (1,5,10,15,16,17):
            for experts in ((),(0,0),(1,0,3,0,2),(3,1,0,17)):
                for replay in range(3):
                    free, pending, sequence = [True]*3,[None]*3,0
                    def load(index):
                        slot = index%3
                        self.assertTrue(free[slot],(groups,experts,replay,index))
                        self.assertIsNone(pending[slot])
                        free[slot],pending[slot] = False,index
                    for tasks in experts:
                        for _ in range(tasks):
                            load(sequence)
                            for g in range(groups):
                                if g+1<groups: load(sequence+1)
                                slot = sequence%3
                                self.assertEqual(pending[slot],sequence)
                                pending[slot],free[slot] = None,True
                                sequence += 1
                    self.assertEqual(pending,[None]*3)
                    self.assertEqual(free,[True]*3)
                    self.assertEqual(sequence,sum(experts)*groups)

    def test_compile_default_and_isolated_benchmark_hook(self):
        tree = ast.parse((ROOT/'python/deep_ep_experimental/megamoe/int4_native.py').read_text())
        fn = next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name == '_compile')
        defaults = dict(zip((a.arg for a in fn.args.kwonlyargs),fn.args.kw_defaults))
        self.assertIn('gmm_activation_prefetch',defaults,'Missing isolated activation selector')
        self.assertIs(defaults['gmm_activation_prefetch'].value,False)
        self.assertIn('activation_prefetch_variant(',ast.unparse(fn))
        bench = (ROOT/'scripts/bench_pipeline_trace.py').read_text()
        self.assertIn("'--gmm-activation-prefetch'",bench)
        self.assertIn('gmm_activation_prefetch=args.gmm_activation_prefetch',bench)
        self.assertIn('LIQUID_GMM_ACTIVATION_PREFETCH',(ROOT/'tests/w4a8/liquid_ep16.py').read_text())


if __name__ == '__main__': unittest.main()
