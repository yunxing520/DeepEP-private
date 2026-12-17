"""The EPLB benchmark must expose an isolated, explicitly hot workload."""
from pathlib import Path
import subprocess
import sys
import unittest
import importlib.util
from types import SimpleNamespace

SCRIPT = Path(__file__).resolve().parents[2]/'scripts/bench_pipeline_trace.py'


class EPLBBenchmarkOptionsTests(unittest.TestCase):
    def run_cli(self,*args):
        return subprocess.run([sys.executable,str(SCRIPT),*args],capture_output=True,text=True)

    def test_hot_placement_is_opt_in_and_cannot_mix_kernel_candidates(self):
        help_text = self.run_cli('--help').stdout
        self.assertIn('--eplb-static-placement',help_text)
        self.assertIn('--hot-multiplier-x2',help_text)
        for other in (('--combine-mode','simd4'),('--trace-detail',),('--gmm-prefetch',)):
            result = self.run_cli('--output','unused','--eplb-static-placement',*other)
            self.assertEqual(result.returncode,2)
            self.assertIn('one isolated candidate',result.stderr)

    def test_capture_binding_retains_two_routes_and_restores_on_failure(self):
        spec = importlib.util.spec_from_file_location('benchmark',SCRIPT)
        module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
        self.assertTrue(hasattr(module,'bind_routes'),'Single-runtime graph route binding is missing')
        original,mapped = object(),object()
        buf = SimpleNamespace(topk_idx=original)
        retained = []
        with module.bind_routes(buf,mapped):
            self.assertIs(buf.topk_idx,mapped)
            retained.append(buf.topk_idx)
        self.assertIs(buf.topk_idx,original)

        self.assertIs(retained[0],mapped)
        with self.assertRaisesRegex(RuntimeError,'capture failed'):
            with module.bind_routes(buf,mapped):
                raise RuntimeError('capture failed')
        self.assertIs(buf.topk_idx,original)

    def test_public_trace_of_placed_workload_is_separate_from_speedup(self):
        self.assertIn('--trace-static-placement',self.run_cli('--help').stdout)
        result = self.run_cli('--output','unused','--trace-static-placement','--eplb-static-placement')
        self.assertEqual(result.returncode,2)
        self.assertIn('one isolated candidate',result.stderr)

    def test_targeted_movement_requires_a_placement_workload(self):
        self.assertIn('--expert-movement',self.run_cli('--help').stdout)
        result = self.run_cli('--output','unused','--expert-movement','alltoall')
        self.assertEqual(result.returncode,2)
        self.assertIn('requires static placement',result.stderr)

    def test_scalar_diagnostics_cannot_be_mixed_into_candidate_timing(self):
        self.assertIn('--trace-scalar-only',self.run_cli('--help').stdout)
        result=self.run_cli('--output','unused','--eplb-static-placement','--trace-scalar-only')
        self.assertEqual(result.returncode,2)
        self.assertIn('one isolated candidate',result.stderr)


if __name__ == '__main__': unittest.main()
