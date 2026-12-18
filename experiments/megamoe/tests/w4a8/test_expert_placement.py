"""Validate static EPLB placement without altering logical expert semantics."""
import importlib.util
from pathlib import Path
import unittest
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT/'python/deep_ep_experimental/megamoe/int4_expert_placement.py'


def oracle(samples, placement):
    ratios = []
    for sample in samples:
        ranks = [sum(float(sample[e]) for e in rank) for rank in placement]
        ratios.append(max(ranks)/(sum(ranks)/len(ranks)) if sum(ranks) else 1.0)
    return sum(ratios)/len(ratios),sorted(ratios)[max(0,int(np.ceil(.95*len(ratios)))-1)]


class ExpertPlacementTests(unittest.TestCase):
    def module(self):
        self.assertTrue(SOURCE.is_file(),'Static expert placement is missing')
        spec = importlib.util.spec_from_file_location('expert_placement',SOURCE)
        module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
        return module

    def test_balanced_and_zero_load_keep_original_slots(self):
        m = self.module()
        for values in (np.zeros((3,12)),np.ones((3,12)),np.array([[9,0,8,1],[0,9,1,8]])):
            world = 2 if values.shape[1] == 4 else 3
            original = np.arange(values.shape[1]).reshape(world,-1)
            np.testing.assert_array_equal(m.balanced_placement(values,world),original)

    def test_hot_rank_reduces_load_with_a_fixed_size_permutation(self):
        m = self.module()
        values = np.array([[100,100,100,100,10,10,10,10,10,10,10,10,10,10,10,10]])
        original = np.arange(16).reshape(4,4)
        mapped = m.balanced_placement(values,4)
        self.assertEqual(mapped.shape,(4,4))
        self.assertEqual(sorted(mapped.reshape(-1).tolist()),list(range(16)))
        self.assertLess(oracle(values,mapped)[0],oracle(values,original)[0])
        np.testing.assert_array_equal(mapped,m.balanced_placement(values,4))
        inverse = m.logical_to_physical(mapped)
        np.testing.assert_array_equal(mapped.reshape(-1)[inverse],np.arange(16))

    def test_mean_and_nearest_rank_p95_never_regress_across_windows(self):
        m = self.module(); rng = np.random.default_rng(20261217)
        for samples in (1,3,20,64):
            for world,slots in ((2,4),(4,4),(16,24)):
                values = rng.integers(0,100,(samples,world*slots))
                original = np.arange(world*slots).reshape(world,slots)
                mapped = m.balanced_placement(values,world)
                self.assertEqual(sorted(mapped.reshape(-1)),list(range(world*slots)))
                old,new = oracle(values,original),oracle(values,mapped)
                self.assertLessEqual(new[0],old[0]+1e-12)
                self.assertLessEqual(new[1],old[1]+1e-12)

    def test_bad_dimensions_nonfinite_and_nonpermutations_fail_closed(self):
        m = self.module()
        for values,world in (([],2),([1,2],2),([[1,2,3]],2),([[1,-1]],2),
                             ([[1,float('nan')]],2),([[1,float('inf')]],2),([[1,2]],True),([[1,2]],0)):
            with self.subTest(values=values,world=world),self.assertRaises(ValueError):
                m.balanced_placement(values,world)
        for placement in ([[0,0],[1,2]],[[0,-1],[1,2]],[[0,1],[2,4]]):
            with self.assertRaises(ValueError): m.logical_to_physical(placement)


if __name__ == '__main__': unittest.main()
