"""Compile-time shapes must not freeze replay routing or rank identity."""
import importlib.util
from pathlib import Path
import re
import unittest

ROOT = Path(__file__).resolve().parents[2]
MODULE = ROOT / 'python/deep_ep_experimental/megamoe/int4_static_source.py'
HEADERS = ROOT / 'csrc/kernels/mega_moe_urma/int8_int4'


class StaticShapeTests(unittest.TestCase):
    def module(self):
        self.assertTrue(MODULE.is_file(), 'Fixed-shape source generator is missing')
        spec = importlib.util.spec_from_file_location('static_source', MODULE)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def generate(self, shape):
        names = ('liquid.hpp','liquid_gmm.hpp','exchange.hpp','liquid_fragment.hpp')
        return self.module().static_sources({name:(HEADERS/name).read_text() for name in names}, shape)

    def signature(self, source, name):
        return re.search(r'void '+name+r'\((.*?)\)\s*\{', source, re.S).group(1)

    def test_wire_keeps_rank_dynamic_and_fixes_layout(self):
        for shape in ((3840,1280,24,1),(4096,1536,40,448)):
            text = self.generate(shape)['exchange.hpp']
            wire = re.search(r'struct Wire \{(.*?)\n\};',text,re.S).group(1)
            self.assertIn('int rank;',wire)
            for name,value in zip(('slots','width','local'),(shape[3]*8,shape[0],shape[2])):
                self.assertIn(f'static constexpr int {name} = {value};',wire)
            self.assertIn('Wire w{rank};',text)
            self.assertIn('ReadGmByPassDCache(ends',text)
            self.assertIn('PeerHandshake(base, w.rank, peer, signal)',text)

    def test_measured_communication_kernels_have_no_dimension_arguments(self):
        text = self.generate((4096,1536,40,448))['exchange.hpp']
        for name in ('LiquidRoute','LiquidPackDispatch','LiquidSmoothDispatch'):
            signature = self.signature(text,name)
            self.assertNotRegex(signature,r'\bint\s+(experts|slots|width)\b')
        for name in ('RouteSmall','RouteLarge','PackDispatch','BuildMap','MoveRows'):
            signature = self.signature(text,name)
            self.assertNotRegex(signature,r'\bint\s+(experts|slots|width|local|words)\b')
        self.assertIn('const uint64_t sequence = AscendC::ReadGmBypassDCache(epoch) + 1;',text)

    def test_gmm_binary_contains_separate_fixed_projections(self):
        text = self.generate((3840,1280,24,448))['liquid_gmm.hpp']
        for name,n,k in (('LiquidGmm1',2560,3840),('LiquidGmm2',3840,1280)):
            self.assertNotRegex(self.signature(text,name),r'\buint32_t\s+(experts|n|k)\b')
            self.assertIn(f'constexpr uint32_t n = {n};',text)
            self.assertIn(f'constexpr uint32_t k = {k};',text)
        self.assertIn('ReadGmBypassDCache(ends + e)',text)

    def test_quant_projection_and_fragment_have_fixed_counts(self):
        text = self.generate((4096,1536,40,1))
        for name in ('LiquidQuantRow','LiquidProjection'):
            signature = self.signature(text['liquid.hpp'],name)
            self.assertNotRegex(signature,r'\bint\s+(count|width)\b')
        signature = self.signature(text['liquid_fragment.hpp'],'LiquidFragment')
        self.assertNotRegex(signature,r'\buint32_t\s+(capacity|experts)\b')
        self.assertIn('constexpr uint32_t capacity = 41;',text['liquid_fragment.hpp'])
        self.assertIn('constexpr uint32_t experts = 40;',text['liquid_fragment.hpp'])
        self.assertIn('first.Next(ends, experts, b1)',text['liquid_fragment.hpp'])

    def test_shape_identity_changes_and_rejects_invalid_shapes(self):
        m = self.module()
        self.assertNotEqual(self.generate((4096,1536,40,1)),self.generate((4096,1536,40,448)))
        for shape in ((4096,1280,40,1),(4096,1536,24,1),(4096,1536,40,0),
                      (4096,1536,40,513),(4096,1536,40,True)):
            with self.assertRaises(ValueError):
                m.static_sources({},shape)

    def test_missing_source_anchor_is_rejected(self):
        m = self.module()
        names = ('liquid.hpp','liquid_gmm.hpp','exchange.hpp')
        headers = {name:(HEADERS/name).read_text() for name in names}
        headers['exchange.hpp'] = headers['exchange.hpp'].replace('void LiquidRoute','void ChangedRoute')
        with self.assertRaises(ValueError):
            m.static_sources(headers,(4096,1536,40,1))

    def test_launch_guards_reject_other_batch_or_projection(self):
        m = self.module()
        shape = (4096,1536,40,448)
        m.check_static_call('liquid_route',(0,0,0,0,640,3584,4),shape)
        m.check_static_call('liquid_gmm',(0,0,0,0,0,0,40,3072,4096),shape)
        m.check_static_call('liquid_gmm',(0,0,0,0,0,0,40,4096,1536),shape)
        for name,args in (('liquid_route',(0,0,0,0,640,8,4)),
                          ('liquid_gmm',(0,0,0,0,0,0,40,4096,4096)),
                          ('liquid_send',(0,0,0,0,0,16,3584,4096,40,0))):
            with self.assertRaises(ValueError):
                m.check_static_call(name,args,shape)


if __name__ == '__main__':
    unittest.main()
