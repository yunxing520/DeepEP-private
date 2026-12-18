import torch
from types import SimpleNamespace
from deep_ep_experimental import megamoe
from deep_ep_experimental.megamoe.int4_native import LiquidKernels


def test_migration_preserves_gate_public_interface():
    assert callable(getattr(megamoe,'int8_int4_mega_gate',None))
    assert callable(getattr(LiquidKernels,'quantize_into',None))
    assert 'static' in megamoe.api.URMA_SCHEDULES


def test_gate_views_keep_preallocated_storage():
    from deep_ep_experimental.megamoe.int4_gate import gate_outputs
    buf = SimpleNamespace(_plan_bs=3,_device=torch.device('cpu'),hidden=3840,num_max_tokens_per_rank=10,
                          x=torch.empty(10,3840,dtype=torch.int8),x_sf=torch.empty(10),
                          topk_idx=torch.empty(10,8,dtype=torch.int64),topk_weights=torch.empty(10,8))
    result = gate_outputs(torch.zeros(3,3840,dtype=torch.bfloat16),buf)
    for active,full in zip(result,(buf.x,buf.x_sf,buf.topk_idx,buf.topk_weights)):
        assert active.data_ptr()==full.data_ptr() and active.shape[0]==3
