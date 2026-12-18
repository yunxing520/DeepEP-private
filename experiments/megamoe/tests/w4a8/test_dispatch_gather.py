"""Contiguous gather stripes preserve unique writers and packet boundaries."""
import importlib.util
import inspect
from pathlib import Path
import random
import sys
import types
import unittest
from unittest.mock import patch

SOURCE=Path(__file__).resolve().parents[2]/'python/deep_ep_experimental/megamoe/int4_dispatch.py'


class DispatchGatherTests(unittest.TestCase):
    def module(self):
        spec=importlib.util.spec_from_file_location('dispatch_contract',SOURCE)
        module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
        return module

    def test_eight_row_stripes_cover_every_fragment_row_once(self):
        m=self.module()
        self.assertIn('quantum',inspect.signature(m.gather_rows).parameters,'Gather stripe quantum is missing')
        for rows in (0,1,7,8,9,27,28,90,224,225,256):
            workers=m.gather_rows(731,rows,quantum=8)
            self.assertEqual(sorted(row for work in workers for row in work),list(range(731,731+rows)))
            for worker,work in enumerate(workers):
                self.assertTrue(all((row-731)//8%28==worker for row in work))
            # Even empty stripe workers within min(rows,28) must publish ready.
            waited=list(range(min(rows,28)))
            self.assertTrue(all(worker in waited for worker,work in enumerate(workers) if work))

    def test_bulk_copies_never_cross_source_or_packet_and_keep_q_scale_aligned(self):
        m=self.module()
        self.assertTrue(hasattr(m,'gather_runs'),'Contiguous gather run planner is missing')
        rng=random.Random(20261218)
        inputs=[list(range(125,141)),[0,1,8,9,2048,2049,2050,2060],
                [source*4096+offset for source in range(16) for offset in range(rng.randrange(1,16))]]
        for mapped in inputs:
            covered=[]
            for worker in range(28):
                for row,source,count in m.gather_runs(mapped,worker,slots=4096,quantum=8):
                    self.assertGreater(count,0)
                    self.assertLessEqual(count,8)
                    self.assertEqual(source//4096,(source+count-1)//4096)
                    self.assertEqual((source%4096)//128,((source+count-1)%4096)//128)
                    self.assertEqual(mapped[row:row+count],list(range(source,source+count)))
                    self.assertEqual(row//8%28,worker)
                    covered.extend(range(row,row+count))
            self.assertEqual(sorted(covered),list(range(len(mapped))))

    def test_one_bank_fits_with_projection_and_future_half_k_producer(self):
        m=self.module()
        self.assertTrue(hasattr(m,'gather_workspace'),'Gather UB reservation is missing')
        self.assertEqual(m.gather_workspace(4096,8),32800)
        self.assertEqual(m.gather_workspace(3840,8),30752)
        self.assertLessEqual(m.gather_workspace(4096,8)+106560+99328,248*1024)

    def test_invalid_gather_variants_fail_before_compiler_or_npu_access(self):
        spec=importlib.util.spec_from_file_location('native_contract',SOURCE.with_name('int4_native.py'))
        native=importlib.util.module_from_spec(spec); spec.loader.exec_module(native)
        with patch.dict(sys.modules,{'deep_ep':types.ModuleType('deep_ep')}):
            for value in (0,2,True,'8'):
                with self.assertRaisesRegex(ValueError,'Gather'):
                    native._compile(True,fused=True,fragment_overlap=True,dispatch_overlap=True,
                                    dispatch_gather_rows=value)
            with self.assertRaisesRegex(ValueError,'Gather'):
                native._compile(True,fused=True,fragment_overlap=True,dispatch_gather_rows=8)
            with self.assertRaisesRegex(ValueError,'Gather'):
                native._compile(True,fused=True,fragment_overlap=True,dispatch_overlap=True,
                                dispatch_trace=True,dispatch_gather_rows=8)


if __name__=='__main__': unittest.main()
