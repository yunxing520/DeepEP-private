"""Synthetic CANN rows verify true boundaries and replay completeness."""
import importlib.util
from pathlib import Path
import unittest

SOURCE = Path(__file__).resolve().parents[2]/'python/deep_ep_experimental/megamoe/int4_operator_span.py'


def row(name,start,duration,device='0'):
    return {'Device_id':device,'Op Name':name,'Task Start Time(us)':str(start),
            'Task Duration(us)':str(duration),'Task Type':'AI_VECTOR_CORE'}


class OperatorSpanTests(unittest.TestCase):
    def module(self):
        self.assertTrue(SOURCE.is_file(),'True operator span parser is missing')
        spec = importlib.util.spec_from_file_location('operator_span',SOURCE)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def test_span_excludes_l2_icache_alignment_and_finish(self):
        rows = [row('spot_l2_read_flush',0,30),row('FlushICache',35,8),row('SleepClock',50,200),
                row('LiquidRoute',260,3),row('LiquidSend',268,7),row('LiquidFragment',280,40),
                row('LiquidCombine',330,5),row('FinishClock',350,1)]
        result = self.module().operator_spans(rows,replays=1)
        self.assertEqual(result[0]['operator_span_us'],75)
        self.assertEqual(result[0]['first_task'],'LiquidRoute')
        self.assertEqual(result[0]['last_task'],'LiquidCombine')
        self.assertEqual(result[0]['preparation_tasks'],['spot_l2_read_flush','FlushICache','SleepClock'])

    def test_replay_order_uses_timestamps_and_retains_discarded_samples(self):
        rows = []
        for replay in range(5):
            rows.extend((row('LiquidRoute',1000*replay,3),row('LiquidCombine',1000*replay+20+replay,2)))
        result = self.module().operator_spans(list(reversed(rows)),replays=5)
        self.assertEqual([value['operator_span_us'] for value in result],[22,23,24,25,26])
        self.assertEqual([value['retained'] for value in result],[False,False,False,True,True])

    def test_large_timestamps_keep_sub_microsecond_precision(self):
        rows = [row('LiquidRoute','1234567890123456.123',1),
                row('LiquidCombine','1234567890123466.124','0.001')]
        result = self.module().operator_spans(rows,replays=1)
        self.assertAlmostEqual(result[0]['operator_span_us'],10.002,places=9)

    def test_missing_replay_combine_and_mixed_devices_are_rejected(self):
        m = self.module()
        for rows,replays in (([row('LiquidRoute',0,1)],1),
                             ([row('LiquidRoute',0,1),row('LiquidCombine',2,1)],2),
                             ([row('LiquidRoute',0,1),row('LiquidCombine',2,1,'1')],1),
                             ([row('LiquidRoute',0,1),row('LiquidCombine',2,-1)],1)):
            with self.assertRaises(ValueError): m.operator_spans(rows,replays=replays)


if __name__ == '__main__': unittest.main()
