"""Replay/window safety and progress contracts for streaming dispatch."""
import importlib.util
from pathlib import Path
import random
import unittest

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'python/deep_ep_experimental/megamoe/int4_dispatch.py'


class DispatchFragmentTests(unittest.TestCase):
    def module(self):
        self.assertTrue(SOURCE.is_file(), 'Streaming dispatch contract is missing')
        spec = importlib.util.spec_from_file_location('dispatch_contract', SOURCE)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def test_tail_survives_all_active_batch_layouts_and_avoids_a5(self):
        m = self.module()
        for h,experts in ((3840,384),(4096,640)):
            tail = m.tail_layout(512,h,experts)
            largest = 4096+16*experts*4+17*512*8*(h+4)
            allocation = (largest+(2<<20)-1)//(2<<20)*(2<<20)
            self.assertGreaterEqual(tail[0],largest)
            self.assertLessEqual(tail[-1]+16*128,allocation-8192)
            self.assertEqual(len(tail),6)
            self.assertEqual(len(set(tail)),6)
            self.assertTrue(all(offset%128 == 0 for offset in tail))
            for bs in (1,7,448,512):
                self.assertLessEqual(4096+16*experts*4+17*bs*8*(h+4),tail[0])
        for cap,h,experts in ((448,4096,640),(512,3840,640),(512,2048,384)):
            with self.assertRaises(ValueError): m.tail_layout(cap,h,experts)

    def test_packet_base_blocks_old_replay_even_when_new_batch_shrinks(self):
        m = self.module()
        base = 0
        for count in (4096,1,0,3584,129,128,7):
            chunks = (count+127)//128
            for row in range(count):
                threshold = m.packet_threshold(base,row)
                self.assertGreater(threshold,base)
                for received in range(chunks+1):
                    self.assertEqual(base+received >= threshold,row < received*128)
            base += chunks
        self.assertEqual(base,65)

    def test_cyclic_workers_cover_every_row_once_and_publish_only_after_copy(self):
        m = self.module()
        rng = random.Random(20261218)
        for rows in (0,1,27,28,29,256,*[rng.randrange(257) for _ in range(12)]):
            workers = m.gather_rows(711,rows)
            self.assertEqual(sorted(r for w in workers for r in w),list(range(711,711+rows)))
            self.assertEqual([w for w,r in enumerate(workers) if r],list(range(min(rows,28))))
            flags = [m.input_flag(19,7,w) for w in range(28)]
            self.assertEqual(len(set(flags)),28)
            self.assertTrue(all(f >= 19*60*32 and f < 19*88*32 and f%32 == 0 for f in flags))

    def test_unready_gather_or_projection_never_prevents_next_send(self):
        m = self.module()
        # All senders can make progress before any remote input or cube output.
        for send in range(33):
            order = m.progress_order(send,False,False,False)
            self.assertEqual(order[0], 'send' if send else 'poll')
            self.assertNotIn('wait',order)
        self.assertEqual(m.progress_order(1,True,True,True),('send','gather','activate','project'))

    def test_mix_fixed_shape_keeps_rank_and_packet_base_dynamic(self):
        spec = importlib.util.spec_from_file_location('static_source',
            ROOT / 'python/deep_ep_experimental/megamoe/int4_static_source.py')
        source = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(source)
        names = ('liquid.hpp','liquid_gmm.hpp','exchange.hpp','liquid_fragment.hpp','liquid_dispatch_fragment.hpp')
        headers = ROOT / 'csrc/kernels/mega_moe_urma/int8_int4'
        for shape in ((4096,1536,40,1),(3840,1280,24,448)):
            text = source.static_sources({name:(headers/name).read_text() for name in names},shape)['liquid_dispatch_fragment.hpp']
            self.assertIn(f'constexpr uint32_t capacity = {(shape[3]*128+255)//256+shape[2]};',text)
            self.assertIn(f'constexpr int slots = {shape[3]*8};',text)
            self.assertIn('Wire wire{rank};',text)
            self.assertIn('ReadGmBypassDCache(T::Flag(base, BaseRx, source))',text)
            with self.assertRaises(ValueError):
                source.check_static_call('liquid_dispatch_mix',(0,0,16,8,shape[0]),shape)


if __name__ == '__main__': unittest.main()
