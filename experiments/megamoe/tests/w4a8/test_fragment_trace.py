"""Validate recorded intervals independently of the fragment device scheduler."""
import importlib.util
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[2]
MODULE = ROOT / 'python/deep_ep_experimental/megamoe/int4_fragment_trace.py'
SOURCE = ROOT / 'python/deep_ep_experimental/megamoe/int4_fragment_source.py'


def load(path):
    if not path.is_file():
        raise AssertionError(f'Missing fragment trace implementation: {path.name}')
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class FragmentTraceTests(unittest.TestCase):
    def test_decode_rejects_overflow_and_wrong_lane_role(self):
        m = load(MODULE)
        data = [-1] * m.LANE_WORDS
        self.assertEqual(m.decode_lane(data, 0, 0), [])
        data[:2] = [1, 1]
        data[4:8] = [100, 120, 1, (1 << 56) | (3 << 32) | (2 << 16) | 4]
        record, = m.decode_lane(data, 0, 0)
        self.assertEqual((record['fragment'], record['expert'], record['column']), (3, 2, 4))
        self.assertEqual(record['event'], 'gmm1_observed')
        with self.assertRaisesRegex(ValueError, 'lane role'):
            m.decode_lane(data, 0, 1)
        data[1] = m.CAPACITY + 1
        with self.assertRaisesRegex(ValueError, 'overflow'):
            m.decode_lane(data, 0, 0)
        data[1], data[5] = 1, 99
        with self.assertRaisesRegex(ValueError, 'interval'):
            m.decode_lane(data, 0, 0)

    def test_overlap_requires_same_rank_and_distinct_fragments(self):
        m = load(MODULE)
        def event(rank, lane, name, fragment, start, end):
            return dict(rank=rank, lane=lane, event=name, fragment=fragment,
                        expert=0, column=0, phase=1, start_cycle=start, end_cycle=end)
        records = [event(0, 0, 'gmm1_observed', 1, 100, 200),
                   event(0, 3, 'gmm1_observed', 2, 180, 240),
                   event(0, 2, 'swiglu_observed', 0, 150, 220),
                   event(1, 2, 'swiglu_observed', 0, 100, 900),
                   event(0, 5, 'swiglu_observed', 1, 100, 140)]
        result = m.overlaps(records)
        # Union of [150,200] and [180,220]; same fragment [100,140] is excluded.
        self.assertEqual(result['per_rank']['0']['gmm1_swiglu_cycles'], 70)
        self.assertEqual(result['per_rank']['1']['gmm1_swiglu_cycles'], 0)
        self.assertFalse(result['cross_rank_clock_aligned'])
        self.assertIn('observation', result['semantics'])

    def test_chrome_trace_keeps_separate_rank_origins(self):
        m = load(MODULE)
        records = [dict(rank=r, lane=0, event='gmm1_observed', fragment=0,
                        expert=0, column=0, phase=1, start_cycle=s, end_cycle=s+2000)
                   for r,s in ((0, 100), (1, 10000))]
        result = m.chrome_trace(records)
        intervals = [e for e in result['traceEvents'] if e['ph'] == 'X']
        self.assertEqual([e['ts'] for e in intervals], [0, 0])
        self.assertEqual([e['dur'] for e in intervals], [2, 2])
        self.assertEqual(result['rank_origins_cycle'], {0: 100, 1: 10000})

    def test_generated_trace_is_a_separate_entry_with_unchanged_sync(self):
        m = load(SOURCE)
        source = (ROOT / 'csrc/kernels/mega_moe_urma/int8_int4/liquid_fragment.hpp').read_text()
        generated = m.instrument(source)
        self.assertIn('namespace liquid256::fragment_trace', generated)
        self.assertIn('extern "C" void liquid_fragment_trace(', generated)
        self.assertNotIn('extern "C" void liquid_fragment(', generated)
        for operation in ('WaitFlag<', 'SetFlag<', 'asc_sync_intra_wait(',
                          'asc_sync_intra_arrive(', 'SyncAll<'):
            self.assertEqual(source.count(operation), generated.count(operation), operation)
        with self.assertRaisesRegex(ValueError, 'anchor'):
            m.instrument(source.replace('PublishFix(pending);', 'PublishFix(nullptr);'))


if __name__ == '__main__':
    unittest.main()
