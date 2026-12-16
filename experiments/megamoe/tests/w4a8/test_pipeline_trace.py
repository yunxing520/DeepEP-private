import importlib.util
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]


def load(name):
    path = ROOT / 'python/deep_ep_experimental/megamoe' / (name + '.py')
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class TraceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = load('int4_pipeline_trace')

    def lane(self, records, *, count=None, version=None):
        m = self.m
        data = [-1] * m.LANE_WORDS
        data[0] = m.VERSION if version is None else version
        data[1] = len(records) if count is None else count
        for i, record in enumerate(records):
            data[4 + 4*i:8 + 4*i] = record
        return data

    def test_preserves_absolute_local_cycle_and_issue_semantics(self):
        records = self.m.decode_lane(self.lane([[1000000, 1005000, 0, 0],
                                               [1001000, 1004000, 3, 0]]), 0, 0)
        self.assertEqual(records[1]['start_cycle'], 1001000)
        self.assertIn('observed', records[1]['event'])

    def test_unwritten_lane_is_absent(self):
        self.assertEqual(self.m.decode_lane([-1] * self.m.LANE_WORDS, 0, 0), [])

    def test_overflow_is_rejected_not_silently_truncated(self):
        with self.assertRaisesRegex(ValueError, 'overflow'):
            self.m.decode_lane(self.lane([], count=self.m.CAPACITY + 1), 0, 0)

    def test_bad_version_and_unwritten_record_rejected(self):
        for lane in (self.lane([], version=99), self.lane([], count=1)):
            with self.subTest(lane=lane[:8]), self.assertRaises(ValueError):
                self.m.decode_lane(lane, 0, 0)

    def test_reversed_interval_rejected(self):
        with self.assertRaises(ValueError):
            self.m.decode_lane(self.lane([[20, 10, 0, 0]]), 0, 0)

    def test_chrome_export_has_rank_local_origin(self):
        a = dict(rank=0, phase='route', lane=0, event='kernel_scalar_envelope',
                 start_cycle=1000000, end_cycle=1005000, tag=0)
        b = dict(a, rank=1, start_cycle=5000000, end_cycle=5006000)
        out = self.m.chrome_trace([a, b])
        events = [e for e in out['traceEvents'] if e['ph'] == 'X']
        self.assertEqual([e['ts'] for e in events], [0, 0])
        self.assertEqual([e['dur'] for e in events], [5, 6])
        self.assertFalse(out['cross_rank_clock_aligned'])

    def test_full_rank_max_paired_statistics_preserve_slow_samples(self):
        per_rank = {r: [[100, 100.5, 100.5, 100], [100, 100.5, 100.5, 100]] for r in range(16)}
        per_rank[15][1][2] = 140
        out = self.m.overhead(per_rank)
        self.assertEqual(len(out['rank_max_us']), 2)
        self.assertEqual(out['rank_max_us'][1][2], 140)
        self.assertFalse(out['passes_1pct'])

    def test_public_trace_api_is_exported_and_accepts_keyword(self):
        import ast
        path = ROOT / 'python/deep_ep_experimental/megamoe'
        tree = ast.parse((path / 'int4_runtime.py').read_text())
        fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'int8_int4_mega_moe')
        self.assertIn('pipeline_trace', [a.arg for a in fn.args.kwonlyargs])
        self.assertIn('"PipelineTrace"', (path / '__init__.py').read_text())
        self.assertTrue(callable(getattr(self.m.PipelineTrace, 'create', None)))

    def test_trace_binding_rejects_other_runtime_device_or_batch(self):
        from types import SimpleNamespace as NS
        runtime = NS(kernels=NS(fused=True))
        buf = NS(_runtime=runtime, _device='npu:0', _plan_bs=448, schedule='static')
        trace = self.m.PipelineTrace.__new__(self.m.PipelineTrace)
        trace.owner_runtime, trace.bs, trace.data = runtime, 448, NS(device='npu:0')
        trace.validate(buf)
        for change in ({'_runtime': NS(kernels=NS(fused=True))}, {'_device': 'npu:1'},
                       {'_plan_bs': 512}, {'schedule': 'urma'}):
            other = NS(**{**vars(buf), **change})
            with self.subTest(change=change), self.assertRaises(ValueError):
                trace.validate(other)

    def test_public_trace_binding_is_checked_under_buffer_lock(self):
        import ast
        from contextlib import nullcontext
        from types import SimpleNamespace as NS
        tree = ast.parse((ROOT/'python/deep_ep_experimental/megamoe/int4_runtime.py').read_text())
        fn = next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name == 'int8_int4_mega_moe')
        class StripImports(ast.NodeTransformer):
            def visit_Import(self, node): return None
            def visit_ImportFrom(self, node): return None
        fn = ast.fix_missing_locations(StripImports().visit(fn))
        calls = []
        class Lock:
            def __enter__(self): calls.append('enter')
            def __exit__(self, *args): calls.append('exit')
        class Buffer:
            mma_type, _session_backend, _lock = 'int8xint4', 'urma', Lock()
        class Trace:
            def validate(self, buf): calls.append('validate')
        scope = dict(torch=NS(no_grad=nullcontext),SymmBuffer=Buffer,PipelineTrace=Trace,
                     forward=lambda *a,**k:calls.append('forward'))
        exec(compile(ast.Module(body=[fn],type_ignores=[]), '<public-forward>', 'exec'), scope)
        scope['int8_int4_mega_moe'](None,None,Buffer(),pipeline_trace=Trace())
        self.assertEqual(calls, ['enter','validate','forward','exit'])

    def test_detailed_event_names_decode_without_changing_old_ids(self):
        out = self.m.decode_lane(self.lane([[100, 120, 9, 6], [120, 300, 10, 6]]), 2, 5)
        self.assertEqual([e['event'] for e in out], ['peer_publish_done', 'peer_wait_start'])
        self.assertEqual(self.m.EVENTS[7], 'peer_reuse_handshake')


class SourceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = load('int4_pipeline_source')

    def test_unknown_source_fails_loudly(self):
        with self.assertRaisesRegex(ValueError, 'signature|anchor'):
            self.m.instrument('exchange.hpp', 'unexpected header')

    def test_adds_arguments_only_to_traced_entrypoints(self):
        text = (ROOT / 'csrc/kernels/mega_moe_urma/int8_int4/exchange.hpp').read_text()
        out = self.m.instrument('exchange.hpp', text)
        self.assertIn('void liquid_send_pipeline(', out)
        self.assertIn('PipelineScope', out)
        self.assertIn('timer.record(5', out)
        self.assertIn('timer.record(6', out)
        self.assertEqual(out.count('MegaMoeUrma::Quiet(peer)'), text.count('MegaMoeUrma::Quiet(peer)'))
        self.assertEqual(out.count('PeerHandshake(base, w.rank, peer, signal)'),
                         text.count('PeerHandshake(base, w.rank, peer, signal)'))

    def test_prequantized_pack_dispatch_has_traced_entrypoint(self):
        text = (ROOT / 'csrc/kernels/mega_moe_urma/int8_int4/exchange.hpp').read_text()
        out = self.m.instrument('exchange.hpp', text)
        self.assertIn('void liquid_pack_dispatch_pipeline(', out)
        self.assertIn('LiquidPackDispatch_pipeline<<<', out)
        self.assertEqual(out.count('<<<'), text.count('<<<'))

    def test_epilogue_does_not_change_untraced_simt_fallback_abi(self):
        text = (ROOT / 'csrc/kernels/mega_moe_urma/int8_int4/liquid.hpp').read_text()
        out = self.m.instrument('liquid.hpp', text)
        self.assertIn('local, width, trace);', out)
        self.assertIn('q, s, local, nullptr);', out)

    def test_gmm_trace_reuses_helpers_and_existing_waits(self):
        path = ROOT / 'csrc/kernels/mega_moe_urma/int8_int4'
        traced = (path / 'liquid_gmm_pipeline.hpp').read_text()
        base = (path / 'liquid_gmm.hpp').read_text()
        a = base[base.index('void LiquidGmm('):base.index('}  // namespace')]
        b = traced[traced.index('void LiquidGmmPipeline('):traced.index('}  // namespace')]
        import re
        from collections import Counter
        pattern = r'(?:WaitFlag|SetFlag)<[^>]+>\([^;]+;|asc_sync_intra_(?:arrive|wait)\([^;]+;'
        self.assertEqual(Counter(re.findall(pattern,a)),Counter(re.findall(pattern,b)))
        self.assertIn('Produce(packed, params', b)
        self.assertIn('Consume(x + row * k', b)

    def test_preflight_uses_matched_host_control_group(self):
        import ast
        path = ROOT / 'python/deep_ep_experimental/megamoe/int4_runtime.py'
        tree = ast.parse(path.read_text())
        calls = [n for n in ast.walk(tree) if isinstance(n,ast.Call)
                 and isinstance(n.func,ast.Name) and n.func.id == 'collective_check']
        self.assertEqual(len(calls),1)
        self.assertEqual(calls[0].args[0].attr,'_control_group')

    def test_integer_runtime_bootstrap_uses_host_control_group(self):
        text = (ROOT/'python/deep_ep_experimental/megamoe/api.py').read_text()
        self.assertTrue('_MegaRuntime(self._control_group, capacity, timeout, backend="urma"' in text,
                        'integer bootstrap must use the matched host group')

    def test_closed_buffer_finalizer_survives_module_shutdown(self):
        import ast
        from types import SimpleNamespace
        tree = ast.parse((ROOT/'python/deep_ep_experimental/megamoe/api.py').read_text())
        cls = next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name == 'SymmBuffer')
        fn = next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name == '__del__')
        scope = {'warn_unclosed': None}
        exec(compile(ast.Module(body=[fn],type_ignores=[]), '<finalizer>', 'exec'), scope)
        scope['__del__'](SimpleNamespace(_runtime=SimpleNamespace(closed=True)))

    def test_detailed_handshake_preserves_transport_and_wait_count(self):
        text = (ROOT / 'csrc/kernels/mega_moe_urma/int8_int4/exchange.hpp').read_text()
        out = self.m.instrument('exchange.hpp', text, detail=True)
        for operation in ('MegaMoeUrma::PublishDone(', 'MegaMoeUrma::WaitStartAtLeast(',
                          'MegaMoeUrma::Quiet(peer)', '<<<'):
            self.assertEqual(out.count(operation), text.count(operation))
        self.assertIn('timer.record(9', out)
        self.assertIn('timer.record(10', out)
        self.assertIn('signal, scope.timer, peer)', out)
        self.assertIn('signal, scope.timer, (1U << 8) | peer)', out)

    def test_decode_variant_checks_source_and_supported_unroll(self):
        text = (ROOT / 'csrc/kernels/mega_moe_urma/int8_int4/liquid_gmm.hpp').read_text()
        self.assertEqual(self.m.decode_variant(text, 0), text)
        for unroll in (4, 8):
            out = self.m.decode_variant(text, unroll)
            self.assertIn(f'i < tile / (8 * {unroll}); ++i', out)
            self.assertEqual(out.count(f'CreateAddrReg<uint8_t>(i, 128 * {unroll})'), unroll)
            self.assertEqual(out.count('ExpandPlane<3>'), unroll)
            self.assertIn('ExpandPlane<3>', out)
        with self.assertRaises(ValueError):
            self.m.decode_variant(text, 3)
        with self.assertRaises(ValueError):
            self.m.decode_variant('unknown loop', 4)

    def test_four_stage_gmm_checks_capacity_and_preserves_waits(self):
        text = (ROOT / 'csrc/kernels/mega_moe_urma/int8_int4/liquid_gmm.hpp').read_text()
        self.assertEqual(self.m.stage_variant(text, 3), text)
        out = self.m.stage_variant(text, 4)
        self.assertIn('constexpr uint32_t stages = 4;', out)
        self.assertEqual(out.count('WaitFlag<'), text.count('WaitFlag<'))
        self.assertIn('2 * stages * tileBytes <= 512 * 1024', out)
        with self.assertRaises(ValueError): self.m.stage_variant(text, 5)
        with self.assertRaises(ValueError): self.m.stage_variant('unknown constant', 4)


if __name__ == '__main__':
    unittest.main()
