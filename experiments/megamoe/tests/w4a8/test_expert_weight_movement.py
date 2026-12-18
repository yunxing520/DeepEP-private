"""Real two-rank Gloo checks for coupled expert relocation, without NPU."""
from dataclasses import dataclass
import importlib.util
from pathlib import Path
import tempfile
import unittest
import numpy as np

SOURCE = Path(__file__).resolve().parents[2]/'python/deep_ep_experimental/megamoe/int4_expert_placement.py'


@dataclass(frozen=True)
class Projection:
    tiles: object
    scales: object
    zeros: object
    params: object
    smooth: object
    spec: str = 'signed_group'
    gate_up: bool = False
    smooth_hash: str = 'shared'


@dataclass(frozen=True)
class Weights:
    w1: Projection
    w2: Projection


def load():
    spec = importlib.util.spec_from_file_location('placement',SOURCE)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def worker(rank,path,method='allgather'):
    import torch
    import torch.distributed as dist
    torch.set_num_threads(1)
    dist.init_process_group('gloo',init_method='file://'+path,rank=rank,world_size=2)
    try:
        def projection(offset):
            ids = torch.arange(rank*3,rank*3+3).reshape(3,1,1)+offset
            return Projection(ids.expand(3,2,4).to(torch.uint8).contiguous(),
                              ids.expand(3,2,1).float().contiguous(),
                              ids.expand(3,2,1).short().contiguous(),
                              ids.expand(3,2,2).float().contiguous(),torch.ones(4))
        weights = Weights(projection(0),projection(50))
        mapped = np.array([[5,0,3],[2,4,1]])
        from functools import partial
        function = partial(load().relocate_weights,transport=method)
        changed = function(weights,mapped)
        for before,after,offset in ((weights.w1,changed.w1,0),(weights.w2,changed.w2,50)):
            for field in ('tiles','scales','zeros','params'):
                tensor = getattr(after,field)
                expect = torch.tensor(mapped[rank]+offset).reshape(3,1,1).expand(tensor.shape)
                assert torch.equal(tensor,expect.to(tensor.dtype)),field
                assert tensor.is_contiguous()
            assert after.smooth is before.smooth
            assert after.spec == before.spec and after.smooth_hash == before.smooth_hash
            assert torch.equal(before.tiles[:,0,0],torch.arange(rank*3,rank*3+3)+offset)
        # Applying the inverse distributed relocation restores every expert.
        inverse = np.argsort(mapped.reshape(-1)).reshape(2,3)
        restored = function(changed,inverse)
        for before,after in ((weights.w1,restored.w1),(weights.w2,restored.w2)):
            for field in ('tiles','scales','zeros','params'):
                assert torch.equal(getattr(before,field),getattr(after,field))
        assert function(weights,np.arange(6).reshape(2,3)) is weights
        exchanged = function(weights,np.array([[3,4,5],[0,1,2]]))
        for after,offset in ((exchanged.w1,0),(exchanged.w2,50)):
            assert torch.equal(after.tiles[:,0,0],torch.arange((1-rank)*3,(2-rank)*3)+offset)
        # Reject inconsistent shared quantization identities on ALL ranks.
        from dataclasses import replace
        bad = replace(weights,w1=replace(weights.w1,smooth_hash=str(rank)))
        try: function(bad,mapped)
        except ValueError: pass
        else: raise AssertionError('Mismatched Smooth identities accepted')
    finally:
        dist.destroy_process_group()


class ExpertWeightMovementTests(unittest.TestCase):
    def test_all_expert_tensors_move_together_and_roundtrip_exactly(self):
        self.assertTrue(hasattr(load(),'relocate_weights'),'Coupled weight relocation is missing')
        import torch.multiprocessing as mp
        with tempfile.TemporaryDirectory() as root:
            mp.spawn(worker,args=(str(Path(root)/'rendezvous'),),nprocs=2,join=True)

    def test_alltoall_moves_only_owned_experts_with_arbitrary_slot_order(self):
        import inspect
        self.assertIn('transport',inspect.signature(load().relocate_weights).parameters,
                      'Targeted weight exchange is missing')
        import torch.multiprocessing as mp
        with tempfile.TemporaryDirectory() as root:
            mp.spawn(worker,args=(str(Path(root)/'rendezvous'),'alltoall'),nprocs=2,join=True)


if __name__ == '__main__': unittest.main()
