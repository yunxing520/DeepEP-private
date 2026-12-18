"""Check the SIMD alternative against the same independent BF16 oracle."""
import ast
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import unittest
import test_register_combine as combine_tests

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT/'python/deep_ep_experimental/megamoe/int4_combine_simd_source.py'
SIMT = ROOT/'python/deep_ep_experimental/megamoe/int4_combine_source.py'
HEADER = ROOT/'csrc/kernels/mega_moe_urma/int8_int4/exchange.hpp'


def load(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


class SimdCombineTests(unittest.TestCase):
    def test_four_vectors_share_contribution_guards_and_match_oracle(self):
        module = self.module()
        self.assertTrue(hasattr(module, 'simd4_helper'), 'Four-vector generator is missing')
        helper = module.simd4_helper()
        four = helper.split('inline void CombineFour(',1)[1].split('inline void CombineOne(',1)[0]
        self.assertEqual(four.count('if (count >'),8)
        self.assertEqual(four.count('DIST_UNPACK4_B8'),32)
        self.assertIn('sum3',four)
        self.test_actual_simd_helper_uses_same_bf16_oracle(helper)

    def test_public_trace_uses_selected_runtime_candidate(self):
        from contextlib import nullcontext
        tree = ast.parse((ROOT/'python/deep_ep_experimental/megamoe/int4_pipeline_trace.py').read_text())
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'PipelineTrace')
        create = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == 'create')
        class StripImports(ast.NodeTransformer):
            def visit_Import(self, node): return None
            def visit_ImportFrom(self, node): return None
        create = ast.fix_missing_locations(StripImports().visit(create))
        create.decorator_list = []
        calls = []
        class Buffer:
            mma_type, schedule, _plan_bs, _device = 'int8xint4', 'static', 448, 'npu:0'
            _lock = nullcontext()
            def _stream_is_capturing(self): return False
        class Trace:
            def __new__(cls, *args): return SimpleNamespace()
        scope = dict(torch=SimpleNamespace(npu=SimpleNamespace(stream=lambda _:nullcontext())),
                     SymmBuffer=Buffer, LARGE_BATCHES={448},
                     _compile=lambda *a,**k:calls.append(k))
        exec(compile(ast.Module(body=[create],type_ignores=[]), '<trace-create>', 'exec'), scope)
        buf = Buffer()
        for mode, prefetch in (('simd',False),('simt',False),('baseline',True),('baseline',False)):
            buf._runtime = SimpleNamespace(ensure_alive=lambda:None,stream=None,
                kernels=SimpleNamespace(projection_mode='baseline',combine_mode=mode,gmm_prefetch=prefetch))
            scope['create'](Trace,buf)
            self.assertEqual(calls[-1].get('combine_mode'), mode)
            self.assertEqual(calls[-1].get('gmm_prefetch'), prefetch)

    def test_isolated_compile_and_benchmark_accept_simd(self):
        tree = ast.parse((ROOT/'python/deep_ep_experimental/megamoe/int4_native.py').read_text())
        function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == '_compile')
        comparisons = [n for n in ast.walk(function) if isinstance(n, ast.Compare)
                       and isinstance(n.left, ast.Name) and n.left.id == 'combine_mode'
                       and isinstance(n.ops[0], ast.NotIn)]
        self.assertEqual(len(comparisons), 1)
        for mode in ('simd','simd4'):
            self.assertIn(mode, ast.literal_eval(comparisons[0].comparators[0]), 'SIMD selector rejected before compile')
        body = ast.unparse(function)
        self.assertIn('int4_combine_simd_source.py', body)
        self.assertIn('simd_variant(', body)
        self.assertLess(body.index('simd_variant('), body.index('instrument('))
        bench = ast.parse((ROOT/'scripts/bench_pipeline_trace.py').read_text())
        selector = next(n for n in ast.walk(bench) if isinstance(n, ast.Call)
                        and n.args and isinstance(n.args[0], ast.Constant) and n.args[0].value == '--combine-mode')
        choices = next(n.value for n in selector.keywords if n.arg == 'choices')
        for mode in ('simd','simd4'):
            self.assertIn(mode, ast.literal_eval(choices))

    def module(self):
        self.assertTrue(SOURCE.is_file(), 'SIMD Combine generator is missing')
        return load(SOURCE)

    def test_preserves_routing_and_rejects_changed_simt_anchor(self):
        module = self.module()
        simt = load(SIMT).combine_variant(HEADER.read_text(),'simt')
        text = module.simd_variant(simt)
        self.assertIn('LoadContributions(src, first, inputs, meta[0])', text)
        self.assertIn('CombineRow(reinterpret_cast<__ubuf__ int8_t*>', text)
        self.assertNotIn('Simt::VF_CALL<CombineRow>', text)
        self.assertIn('DIST_UNPACK4_B8', text)
        self.assertIn('DIST_PACK_B32', text)
        self.assertIn('#ifdef __DAV_C310_VEC__\n__simd_vf__ inline void CombineRow', text)
        self.assertIn('#endif\n\n__aicore__ inline void LoadContributions', text)
        self.assertNotIn('MulAdd', text.split('__simd_vf__ inline void CombineRow',1)[1].split('inline void LoadContributions',1)[0])
        with self.assertRaises(ValueError):
            module.simd_variant(simt.replace('Simt::VF_CALL<CombineRow>', 'ChangedCall'))

    def test_actual_simd_helper_uses_same_bf16_oracle(self, helper=None):
        helper = self.module().simd_helper() if helper is None else helper
        # Stub only the hardware register primitives; compile the actual loop
        # and all eight ordered terms through the existing independent oracle.
        shim = r'''
#include <type_traits>
#define __simd_vf__
#define __simd_callee__
namespace AscendC { namespace Reg {
struct MaskReg {};
enum class MaskPattern { ALL };
enum class LoadDist { DIST_UNPACK4_B8 };
enum class StoreDist { DIST_PACK_B32 };
struct CastTrait { int unused; };
template<class T> struct RegTensor { T v[64]; };
template<class T, MaskPattern M> MaskReg CreateMask() { return {}; }
template<class T> void Duplicate(RegTensor<T>& out, T value, MaskReg&) { for(int i=0;i<64;++i) out.v[i]=value; }
template<class T, LoadDist D> void LoadAlign(RegTensor<T>& out, T* ptr) { for(int i=0;i<64;++i) out.v[i]=ptr[i]; }
template<class Out, class In, const CastTrait& Trait> void Cast(RegTensor<Out>& out, RegTensor<In>& in, MaskReg&) {
    for(int i=0;i<64;++i) {
        if constexpr(std::is_same_v<Out,bfloat16_t>) out.v[i]=Simt::Cast<bfloat16_t,float,RoundMode::CAST_RINT>(float(in.v[i]));
        else out.v[i]=static_cast<Out>(in.v[i]);
    }
}
template<class T> void Muls(RegTensor<T>& out, RegTensor<T>& in, T scale, MaskReg&) { for(int i=0;i<64;++i) out.v[i]=in.v[i]*scale; }
template<class T> void Add(RegTensor<T>& out, RegTensor<T>& a, RegTensor<T>& b, MaskReg&) { for(int i=0;i<64;++i) out.v[i]=a.v[i]+b.v[i]; }
template<class T, StoreDist D> void StoreAlign(T* ptr, RegTensor<T>& in, MaskReg&) { for(int i=0;i<64;++i) ptr[i]=in.v[i]; }
} }
using half = float;
namespace row_quant {
using namespace AscendC::Reg;
constexpr CastTrait fromBf16{}, toBf16{};
inline void RoundBF16(RegTensor<float>& v, MaskReg&) {
    for(int i=0;i<64;++i) v.v[i]=float(Simt::Cast<bfloat16_t,float,RoundMode::CAST_RINT>(v.v[i]));
}
}
'''
        # The helper's half casts are exact for INT8, so FP32 is an exact CPU stand-in.
        probe = combine_tests.RegisterCombineTests('test_actual_helper_matches_independent_bf16_reference')
        probe.module = lambda: SimpleNamespace(combine_helper=lambda: shim + helper)
        probe.test_actual_helper_matches_independent_bf16_reference()


if __name__ == '__main__': unittest.main()
