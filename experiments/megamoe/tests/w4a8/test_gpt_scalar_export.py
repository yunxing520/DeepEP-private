"""Select a retained call by the maximum latency across all sixteen ranks."""
import importlib.util
from pathlib import Path
import unittest

ENTRY = Path(__file__).resolve().parents[2] / 'scripts/export_gpt_scalar.py'
spec = importlib.util.spec_from_file_location('scalar_export', ENTRY)
export = importlib.util.module_from_spec(spec)
spec.loader.exec_module(export)


class ScalarSelectionTests(unittest.TestCase):
    def test_selection_discards_three_calls_and_uses_rank_maximum(self):
        rows = [dict(replay=0, call=call, rank=rank,
                     operator_span_us=1000 if call < 3 else (10, 100, 12, 14, 16)[call-3] - rank)
                for call in range(8) for rank in range(16)]
        selected = export.select_call(rows)
        self.assertEqual((selected['replay'], selected['call'], selected['rank']), (0, 6, 0))
        self.assertEqual(selected['operator_span_us'], 14)

    def test_missing_rank_is_rejected(self):
        rows = [dict(replay=0, call=call, rank=rank, operator_span_us=call + rank)
                for call in range(8) for rank in range(15)]
        with self.assertRaisesRegex(ValueError, '16 ranks'):
            export.select_call(rows)


if __name__ == '__main__':
    unittest.main()
