"""Compile the actual generated SIMT body on CPU and check BF16 bits."""
import ctypes
import ast
import importlib.util
from pathlib import Path
import random
import struct
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'python/deep_ep_experimental/megamoe/int4_combine_source.py'
HEADER = ROOT / 'csrc/kernels/mega_moe_urma/int8_int4/exchange.hpp'


def f32(x):
    return struct.unpack('<f', struct.pack('<f', x))[0]


def bf16_bits(x):
    bits = struct.unpack('<I', struct.pack('<f', x))[0]
    return ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16) & 65535


def bf16_float(x):
    return struct.unpack('<f', struct.pack('<I', bf16_bits(x) << 16))[0]


class RegisterCombineTests(unittest.TestCase):
    def test_compile_opt_in_and_golden_hook(self):
        tree = ast.parse((ROOT / 'python/deep_ep_experimental/megamoe/int4_native.py').read_text())
        function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == '_compile')
        defaults = dict(zip((a.arg for a in function.args.kwonlyargs), function.args.kw_defaults))
        self.assertIn('combine_mode', defaults, 'Missing isolated compile selector')
        self.assertEqual(defaults['combine_mode'].value, 'baseline')
        body = ast.unparse(function)
        self.assertLess(body.index('combine_variant'), body.index('instrument('))
        bench = (ROOT / 'scripts/bench_pipeline_trace.py').read_text()
        self.assertIn("'--combine-mode'", bench)
        self.assertIn('combine_mode=args.combine_mode', bench)
        self.assertIn('LIQUID_COMBINE_MODE', (ROOT / 'tests/w4a8/liquid_ep16.py').read_text())

    def module(self):
        self.assertTrue(SOURCE.is_file(), 'Register Combine generator is missing')
        spec = importlib.util.spec_from_file_location('register_combine', SOURCE)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def test_original_and_invalid_modes(self):
        module, text = self.module(), HEADER.read_text()
        self.assertEqual(module.combine_variant(text, 'baseline'), text)
        for mode in ('bad', None, 1):
            with self.assertRaises(ValueError):
                module.combine_variant(text, mode)
        for anchor in ('TokenScales meta[2];', 'Duplicate(sum, 0.0f, width);',
                       'auto rounded = mid.ReinterpretCast<bfloat16_t>();'):
            with self.assertRaises(ValueError):
                module.combine_variant(text.replace(anchor, anchor + ' /* changed */'), 'simt')

    def test_dma_routing_and_output_lifetimes_preserved(self):
        text = HEADER.read_text()
        candidate = self.module().combine_variant(text, 'simt')
        load = text[text.index('__aicore__ inline void LoadContributions'):text.index('extern "C" __global__ __aicore__ void LiquidCombine')]
        self.assertIn(load, candidate)
        body = candidate.split('void LiquidCombine(', 1)[1]
        self.assertNotIn('scratch', body)
        self.assertIn('TokenScales meta[2]{};', body)
        self.assertLess(body.index('inputs.DeQue<int8_t>()'), body.index('Simt::VF_CALL<CombineRow>'))
        self.assertLess(body.index('Simt::VF_CALL<CombineRow>'), body.index('inputs.FreeTensor(codes)'))
        self.assertLess(body.index('inputs.FreeTensor(codes)'), body.index('outputs.EnQue(out)'))
        self.assertIn('DataCopy(dst[token * w.width + column], ready, width);', body)
        self.assertIn('if (token + stride < tokens) LoadContributions', body)

    def test_actual_helper_matches_independent_bf16_reference(self):
        helper = self.module().combine_helper()
        prefix = r'''
#include <cstdint>
#include <cstring>
#define __simt_vf__
#define __aicore__
#define __ubuf__
#define LAUNCH_BOUND(x)
struct bfloat16_t { uint16_t bits; operator float() const {
    uint32_t raw = uint32_t(bits) << 16; float value; memcpy(&value, &raw, 4); return value;
} };
enum class RoundMode { CAST_RINT };
namespace Simt {
int tid;
inline int GetThreadIdx() { return tid; }
template<class Out, class In, RoundMode R> Out Cast(In value) {
    uint32_t raw; float v = value; memcpy(&raw, &v, 4);
    return Out{uint16_t((raw + 0x7fffu + ((raw >> 16) & 1)) >> 16)};
}
}
'''
        suffix = r'''
extern "C" void run(int8_t* codes, uint16_t* out, int width, int count, float* s, float* w) {
    for (int t=0;t<256;++t) { Simt::tid=t;
        CombineRow(codes, reinterpret_cast<bfloat16_t*>(out), width, count,
            s[0],s[1],s[2],s[3],s[4],s[5],s[6],s[7],w[0],w[1],w[2],w[3],w[4],w[5],w[6],w[7]);
    }
}
'''
        with tempfile.TemporaryDirectory() as directory:
            cpp, so = Path(directory)/'helper.cpp', Path(directory)/'helper.so'
            cpp.write_text(prefix + helper + suffix)
            subprocess.run(['c++', '-std=c++17', '-O2', '-ffp-contract=off', '-shared', '-fPIC', str(cpp), '-o', str(so)], check=True, capture_output=True)
            run = ctypes.CDLL(str(so)).run
            run.argtypes = [ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_uint16), ctypes.c_int, ctypes.c_int,
                            ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float)]
            rng = random.Random(20261217)
            for width in (64, 256, 384, 4096):
                for count in range(9):
                    codes = [rng.randrange(-128,128) for _ in range(8 * width)]
                    scales = [f32(rng.choice((1/128,1/127,1.00390625,0.003,17.5,-0.25))) for _ in range(8)]
                    weights = [f32(rng.choice((-2.0,-0.1,0.0,0.125,1.01,3.75))) for _ in range(8)]
                    out = (ctypes.c_uint16 * width)()
                    run((ctypes.c_int8 * len(codes))(*codes), out, width, count,
                        (ctypes.c_float * 8)(*scales), (ctypes.c_float * 8)(*weights))
                    expected = []
                    for col in range(width):
                        total = 0.0
                        for s in range(count):
                            rounded = bf16_float(f32(codes[s * width + col] * scales[s]))
                            total = f32(total + f32(rounded * weights[s]))
                        expected.append(bf16_bits(total))
                    self.assertEqual(list(out), expected, (width, count))

    def test_materializes_fp32_product_before_ordered_sum(self):
        # Device CCE lowering contracted all 13 differing BF16 values despite
        # -ffp-contract=off; explicit materialization is a numerical requirement.
        self.assertEqual(self.module().combine_helper().count('volatile float weighted'), 8)

    def test_declares_full_dynamic_ub_for_mixed_simt(self):
        text = self.module().combine_variant(HEADER.read_text(), 'simt')
        self.assertIn('LiquidCombine<<<liquid256::blocks, 20 * width, stream>>>', text)
        for width in (64,128,3840,4096):
            footprint = 2 * 8 * width + 2 * width * 2
            self.assertEqual(footprint, 20 * width)
            self.assertLessEqual(footprint, (256-8-32)*1024)


if __name__ == '__main__':
    unittest.main()
