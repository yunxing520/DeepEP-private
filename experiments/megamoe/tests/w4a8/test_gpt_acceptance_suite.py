"""The complete user scope must run through one persistent worker session."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ENTRY = Path(__file__).resolve().parents[2] / 'scripts/bench_gpt_acceptance.py'
spec = importlib.util.spec_from_file_location('suite', ENTRY)
suite = importlib.util.module_from_spec(spec)
spec.loader.exec_module(suite)


class SuiteTests(unittest.TestCase):
    def dry_run(self, *args):
        with tempfile.TemporaryDirectory() as output:
            result = subprocess.run([sys.executable, str(ENTRY), '--output', output + '/run',
                                     '--dry-run', '--replays', '1', *args], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        return json.loads(result.stdout)

    def test_default_measures_all_eight_cases_without_scalar(self):
        plan = self.dry_run()
        self.assertEqual(plan['performance_cases'], 8)
        self.assertEqual(plan['scalar_scenarios'], 0)
        self.assertEqual([(g['case'], g['kind']) for g in plan['groups']],
                         [('case3', 'performance'), ('case4', 'performance')])
        self.assertTrue(all(g['bs'] == [1, 448] and g['loads'] == ['balanced', 'p90'] for g in plan['groups']))
        self.assertEqual(plan['discard_first_calls_per_replay'], 3)

    def test_scalar_is_explicitly_optional_after_performance(self):
        plan = self.dry_run('--diagnostics', 'case3')
        self.assertEqual(plan['performance_cases'], 8)
        self.assertEqual(plan['scalar_scenarios'], 4)
        self.assertEqual(plan['groups'][-1]['kind'], 'scalar')

    def test_case4_subset_has_no_unrequested_scalar_scenarios(self):
        plan = self.dry_run('--cases', 'case4')
        self.assertEqual(plan['performance_cases'], 4)
        self.assertEqual(plan['scalar_scenarios'], 0)

    def test_groups_share_the_same_execution_context(self):
        self.assertTrue(hasattr(suite, 'execute_suite'), 'Missing persistent suite executor')
        state = {'visits': []}
        groups = [{'case': 'case3'}, {'case': 'case4'}, {'case': 'case3'}]
        def record(group, context):
            self.assertIs(context, state)
            context['visits'].append(group['case'])
        suite.execute_suite(groups, record, state)
        self.assertEqual(state['visits'], ['case3', 'case4', 'case3'])

    def test_failure_keeps_completed_groups_and_stops_the_session(self):
        self.assertTrue(hasattr(suite, 'execute_suite'), 'Missing persistent suite executor')
        state = []
        def record(group, context):
            if group == 2:
                raise RuntimeError('device failure')
            context.append(group)
        with self.assertRaisesRegex(RuntimeError, 'device failure'):
            suite.execute_suite([1, 2, 3], record, state)
        self.assertEqual(state, [1])


if __name__ == '__main__':
    unittest.main()
