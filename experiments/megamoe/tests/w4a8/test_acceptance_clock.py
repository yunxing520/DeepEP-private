"""Check reference/local time mapping and disjoint SHMEM calibration storage."""
import importlib.util
from pathlib import Path
import unittest

SOURCE = Path(__file__).resolve().parents[2] / 'python/deep_ep_experimental/megamoe/int4_acceptance_clock.py'


class AcceptanceClockTests(unittest.TestCase):
    def module(self):
        self.assertTrue(SOURCE.is_file(), 'Graph-safe A5 acceptance clock implementation is missing')
        spec = importlib.util.spec_from_file_location('acceptance_clock',SOURCE)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def test_offset_maps_local_clock_into_rank_zero_reference(self):
        m = self.module()
        self.assertEqual(m.estimate_offset([[1000,1035,1037,1022]]*64),(25,10))
        self.assertEqual(m.estimate_offset([[1000,984,986,1022]]*64),(-26,10))
        self.assertEqual(m.estimate_offset([[1000,1035,1037,1022]]*63+[[2000,2029,2031,2010]]),(25,4))

    def test_failed_or_insufficient_calibration_is_rejected(self):
        m = self.module()
        good = [[1000,1035,1037,1022]]
        self.assertIsNone(m.estimate_offset([]))
        self.assertIsNone(m.estimate_offset(good*47+[[0,0,0,0]]*17))
        self.assertIsNone(m.estimate_offset(good*63+[[0,0,0,0]]))
        self.assertIsNone(m.estimate_offset([[1000,1035,2037,1022]]*64))

    def test_clock_mailboxes_fit_after_maximum_active_dispatch_and_return(self):
        m = self.module()
        for capacity in (1,10,448,512):
            for width, experts in ((3840,384),(4096,640)):
                live = 4096+16*experts*4+17*capacity*8*(width+4)
                allocated = (live+(2<<20)-1)//(2<<20)*(2<<20)
                offset = m.clock_region(capacity,width,experts)
                self.assertGreaterEqual(offset,live)
                self.assertEqual(offset%128,0)
                self.assertLessEqual(offset+8192,allocated)


if __name__ == '__main__':
    unittest.main()
