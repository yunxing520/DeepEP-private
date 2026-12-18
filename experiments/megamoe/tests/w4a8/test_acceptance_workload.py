"""Acceptance workloads must preserve actual TopK and rank/replay semantics."""
import ast
import importlib.util
from pathlib import Path
import unittest

SOURCE = Path(__file__).resolve().parents[2] / 'python/deep_ep_experimental/megamoe/int4_acceptance.py'


class AcceptanceWorkloadTests(unittest.TestCase):
    def module(self):
        self.assertTrue(SOURCE.is_file(), 'Acceptance workload and sample summary implementation is missing')
        spec = importlib.util.spec_from_file_location('acceptance_workload', SOURCE)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def test_scan_has_all_78_standard_points(self):
        m = self.module()
        self.assertEqual(m.SCAN_BATCHES, tuple(range(1,17)) + tuple(range(24,513,8)))
        self.assertEqual(len(m.SCAN_BATCHES), 78)

    def test_runtime_accepts_every_standard_scan_point(self):
        source = SOURCE.with_name('int4_runtime.py')
        tree = ast.parse(source.read_text())
        selected = [node for node in tree.body if
                    isinstance(node,ast.FunctionDef) and node.name == 'check_batch' or
                    isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id in ('SMALL_BATCHES','LARGE_BATCHES') for t in node.targets)]
        namespace = {}
        exec(compile(ast.Module(body=selected,type_ignores=[]),str(source),'exec'),namespace)
        check = namespace['check_batch']
        for bs in self.module().SCAN_BATCHES:
            try:
                check(bs,512)
            except ValueError as error:
                self.fail(f'Acceptance scan point BS={bs} is rejected: {error}')
        for invalid in (None,True,1.0,0,513):
            with self.assertRaises(ValueError): check(invalid,512)
        with self.assertRaises(ValueError): check(448,447)

    def test_balanced_routes_have_unique_topk_and_equal_rank_load(self):
        m = self.module()
        for bs, local in ((1,24),(11,24),(448,40)):
            routes = m.make_routes(bs, local, 'balanced', seed=918)
            self.assertEqual(routes, m.make_routes(bs,local,'balanced',seed=918))
            self.assertEqual(len(routes),16)
            for rank in routes:
                self.assertEqual(len(rank),bs)
                for token in rank:
                    self.assertEqual(len(token),8)
                    self.assertEqual(len(set(token)),8)
                    self.assertTrue(all(0 <= e < 16*local for e in token))
            profile = m.route_profile(routes,local)
            self.assertEqual(profile['rank_rows'],[bs*8]*16)
            self.assertEqual(profile['peak_mean'],1.0)

    def test_p99_reports_three_actual_metrics_without_duplicate_experts(self):
        m = self.module()
        for local in (24,40):
            routes = m.make_routes(448,local,'p99',seed=20261217)
            profile = m.route_profile(routes,local)
            self.assertAlmostEqual(profile['peak_mean'],1.7,delta=0.001)
            self.assertAlmostEqual(profile['top20_share'],0.875,delta=0.001)
            self.assertAlmostEqual(profile['rank_hot_share'][0],0.514,delta=0.001)
            self.assertEqual(sum(profile['rank_rows']),16*448*8)
            self.assertTrue(all(len(set(token)) == 8 for rank in routes for token in rank))

    def test_discard_is_only_applied_to_summary_and_all_16_ranks_are_required(self):
        m = self.module()
        samples = [[1000+rank,2000+rank,3000+rank,1+rank,2+rank,3+rank,4+rank] for rank in range(16)]
        original = [row[:] for row in samples]
        report = m.summarize(samples)
        self.assertEqual(samples,original)
        self.assertEqual(report['discarded_indices'],[0,1,2])
        self.assertEqual(report['rank_max_us'],[1015,2015,3015,16,17,18,19])
        self.assertEqual(report['p50_us'],17.5)
        self.assertAlmostEqual(report['p95_us'],18.85)
        for invalid in (samples[:15], samples[:-1]+[[1]], [[float('nan')]*7]*16):
            with self.assertRaises(ValueError):
                m.summarize(invalid)


if __name__ == '__main__':
    unittest.main()
