"""Dispatch overlap must use actual expansion completion, not L1 stall time."""
import importlib.util
import contextlib
import io
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
HEADERS = ROOT/'csrc/kernels/mega_moe_urma/int8_int4'


class DispatchTraceTests(unittest.TestCase):
    def module(self,name):
        path = ROOT/f'python/deep_ep_experimental/megamoe/{name}.py'
        self.assertTrue(path.is_file(),'Dispatch trace module is missing')
        spec = importlib.util.spec_from_file_location(name,path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def test_expansion_timer_stops_before_l1_empty_slot_wait(self):
        generator = self.module('int4_dispatch_trace_source')
        texts = {name:(HEADERS/name).read_text() for name in ('liquid_fragment.hpp','liquid_dispatch_fragment.hpp')}
        generated = generator.instrument(texts)
        compute = generated['liquid_dispatch_compute_trace.hpp']
        begin = compute.index('const auto expandStart = timer.cycle();')
        expand = compute.index('ExpandK256(input, output);',begin)
        stop = compute.index('timer.record(10 + phase',expand)
        l1 = compute.index('asc_sync_intra_wait(PIPE_MTE3, gmm::emptyFlag + slot);',expand)
        self.assertLess(begin,expand)
        self.assertLess(stop,l1)
        self.assertIn('WaitFlag<AscendC::HardEvent::V_MTE3>(bank);',compute[expand:stop])
        dispatch = generated['liquid_dispatch_trace.hpp']
        self.assertIn('timer.record(12, dispatchStart',dispatch)
        self.assertIn('liquid_dispatch_mix_trace(',dispatch)

    def test_overlap_excludes_old_submit_envelope_and_other_rank_clocks(self):
        m = self.module('int4_dispatch_trace')
        def e(rank,event,start,end):
            return dict(rank=rank,event=event,start_cycle=start,end_cycle=end,fragment=0)
        records = [e(0,'dispatch_put_submit',10,20),e(0,'weight_gmm1_submit',1,99),
                   e(0,'decode_gmm1_complete',21,30),e(1,'decode_gmm1_complete',15,25)]
        self.assertEqual(m.dispatch_overlaps(records)['per_rank']['0']['dispatch_decode_cycles'],0)
        records.append(e(0,'decode_gmm2_complete',17,22))
        self.assertEqual(m.dispatch_overlaps(records)['per_rank']['0']['dispatch_decode_cycles'],3)

    def test_four_replays_are_rejected_before_npu_initialization(self):
        spec=importlib.util.spec_from_file_location('fragment_bench',ROOT/'scripts/bench_fragment_acceptance.py')
        bench=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(bench)
        with patch.object(sys,'argv',['bench','--case','case4','--output','/tmp/unused','--replays','4']), contextlib.redirect_stderr(io.StringIO()):
            try:
                bench.main()
            except BaseException as error:
                self.assertIsInstance(error,SystemExit,'Replay count must be rejected before importing NPU dependencies')
                self.assertEqual(error.code,2)
            else:
                self.fail('Four replays cannot produce two retained quantile samples')


if __name__=='__main__': unittest.main()
