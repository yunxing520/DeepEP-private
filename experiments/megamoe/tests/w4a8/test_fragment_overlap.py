"""Independent coverage and dependency checks for the fragment schedule."""
import importlib.util
from pathlib import Path
import random
import unittest

SOURCE = Path(__file__).resolve().parents[2] / 'python/deep_ep_experimental/megamoe/int4_fragment.py'


class FragmentOverlapTests(unittest.TestCase):
    def module(self):
        self.assertTrue(SOURCE.is_file(), 'Fragment scheduler is missing')
        spec = importlib.util.spec_from_file_location('fragment_model', SOURCE)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def test_fragment_rows_cover_each_expert_exactly_without_padding(self):
        m = self.module()
        rng = random.Random(20261217)
        for counts in ([0]*40, [1,0,257,512,3], *[[rng.randrange(800) for _ in range(24)] for _ in range(12)]):
            ends, total = [], 0
            for count in counts:
                total += count
                ends.append(total)
            fragments = m.fragments(ends)
            expected = [(e,row) for e,count in enumerate(counts) for row in range(sum(counts[:e]),sum(counts[:e+1]))]
            actual = [(e,row) for e,begin,end in fragments for row in range(begin,end)]
            self.assertEqual(actual,expected)
            self.assertTrue(all(0 < end-begin <= 256 for _,begin,end in fragments))

    def test_depth_two_has_no_gmm2_before_gmm1_and_has_one_batch_lookahead(self):
        m = self.module()
        for batches in range(18):
            order = m.task_order(batches)
            self.assertEqual(sorted(order),sorted((phase,batch) for phase in (1,2) for batch in range(batches)))
            for batch in range(batches):
                g1,g2 = order.index((1,batch)),order.index((2,batch))
                self.assertLess(g1,g2)
                if batch+1 < batches:
                    self.assertLess(order.index((1,batch+1)),g2)
                if batch+2 < batches:
                    self.assertLess(g2,order.index((1,batch+2)))

    def test_column_tasks_use_all_cores_with_global_phase_offset(self):
        m = self.module()
        for columns in (10,12,15,16):
            offset = 0
            counts = [0]*28
            for fragments in (4,4,4,3):
                assignments = m.column_tasks(fragments,columns,offset)
                flattened = [task for tasks in assignments for task in tasks]
                self.assertEqual(sorted(flattened),[(f,c) for f in range(fragments) for c in range(columns)])
                for core,tasks in enumerate(assignments):
                    self.assertTrue(all((offset+f*columns+c)%28 == core for f,c in tasks))
                    counts[core] += len(tasks)
                offset += fragments*columns
            self.assertLessEqual(max(counts)-min(counts),1)

    def test_flags_are_disjoint_and_every_consumer_has_all_row_producers(self):
        m = self.module()
        flags = []
        for f in range(13):
            for phase,columns in ((1,12),(2,16)):
                flags.extend(m.tile_flag(f,phase,c) for c in range(columns))
            flags.extend(m.activation_flag(13,f,worker) for worker in range(28))
        self.assertEqual(len(flags),len(set(flags)))
        self.assertTrue(all(f%32 == 0 for f in flags))
        self.assertEqual(m.activation_workers(1),[0])
        self.assertEqual(m.activation_workers(27),list(range(27)))
        self.assertEqual(m.activation_workers(256),list(range(28)))
        # A new replay must not acquire data on old completion flags.
        memory = dict.fromkeys(flags,1)
        m.reset_flags(memory)
        self.assertFalse(any(memory.values()))


if __name__ == '__main__':
    unittest.main()
