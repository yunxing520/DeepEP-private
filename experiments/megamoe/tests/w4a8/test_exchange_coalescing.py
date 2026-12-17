"""Execute generated LiquidSend against a CPU transport with byte sentinels."""
import ast
import importlib.util
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
MODULE = ROOT/'python/deep_ep_experimental/megamoe/int4_exchange_source.py'
HEADER = ROOT/'csrc/kernels/mega_moe_urma/int8_int4/exchange.hpp'


class ExchangeCoalescingTests(unittest.TestCase):
    def generate(self, text=None, enabled=True):
        self.assertTrue(MODULE.is_file(), 'Scale-coalescing generator is missing')
        spec = importlib.util.spec_from_file_location('exchange_coalescing', MODULE)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module.coalesced_scale_variant(HEADER.read_text() if text is None else text, enabled)

    def test_disabled_identity_and_unknown_layout_rejection(self):
        text = HEADER.read_text()
        self.assertEqual(self.generate(enabled=False), text)
        for value in (None, 0, 1, 'yes'):
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.generate(enabled=value)
        for anchor in ('    for (int i = 0; i < count; i += 128) {',
                       '    if (!returning || count) MegaMoeUrma::Quiet(peer);'):
            with self.subTest(anchor=anchor), self.assertRaises(ValueError):
                self.generate(text.replace(anchor, anchor+' /* changed */'))
        with self.assertRaises(ValueError):
            self.generate(text+text)

    def test_actual_send_preserves_payload_and_epochs(self):
        compiler = shutil.which('clang++') or shutil.which('g++')
        self.assertIsNotNone(compiler, 'C++ compiler required for transport verification')
        generated = self.generate()
        # Compile the actual source body, not a Python reimplementation.
        begin = generated.index('namespace liquid256 {')
        end = generated.index('}  // namespace liquid256', begin)
        actual = generated[begin:end]+'}\n'
        harness = (Path(__file__).with_name('exchange_transport_cpu.cpp')).read_text()
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            source = folder/'exchange.cpp'
            source.write_text(harness.replace('// INSERT_ACTUAL_LIQUID_SEND', actual))
            binary = folder/'exchange'
            result = subprocess.run([compiler, '-std=c++17', '-O2', '-Wall', '-Wextra',
                                     str(source), '-o', str(binary)], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stdout+result.stderr)
            result = subprocess.run([str(binary)], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stdout+result.stderr)
            self.assertIn('TRANSPORT PASS', result.stdout)

    def test_compile_selector_and_benchmark_are_isolated(self):
        native = (ROOT/'python/deep_ep_experimental/megamoe/int4_native.py').read_text()
        tree = ast.parse(native)
        compile_fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == '_compile')
        defaults = dict(zip((a.arg for a in compile_fn.args.kwonlyargs), compile_fn.args.kw_defaults))
        self.assertIn('coalesced_scales', defaults, 'Missing isolated exchange selector')
        self.assertIs(defaults['coalesced_scales'].value, False)
        self.assertIn('coalesced_scale_variant(', ast.unparse(compile_fn))
        bench = (ROOT/'scripts/bench_pipeline_trace.py').read_text()
        self.assertIn("'--coalesced-scales'", bench)
        self.assertIn('coalesced_scales=args.coalesced_scales', bench)
        golden = (ROOT/'tests/w4a8/liquid_ep16.py').read_text()
        self.assertIn('LIQUID_COALESCED_SCALES', golden)


if __name__ == '__main__':
    unittest.main()
