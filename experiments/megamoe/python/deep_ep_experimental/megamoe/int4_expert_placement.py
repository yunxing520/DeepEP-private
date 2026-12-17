"""Opt-in static zero-redundancy placement inspired by vLLM Ascend STAIR.

Reference: vllm-project/vllm-ascend commit e70326f9a024fa516c54816ff35e5436537e4145,
distributed/eplb/policy/stair.py (Apache-2.0). This fixed-slot calibration uses
LPT and a mean-plus-deviation risk, with the same mean/p95 nonregression rule;
it does not implement STAIR's replica search or asynchronous weight movement.
"""
import numpy as np
from statistics import NormalDist
from dataclasses import replace


def logical_to_physical(placement):
    ids = np.asarray(placement)
    if (ids.ndim != 2 or not np.issubdtype(ids.dtype,np.integer)
            or ids.size == 0 or not np.array_equal(np.sort(ids.reshape(-1)),np.arange(ids.size))):
        raise ValueError('Placement must be a complete integer permutation in [ranks,slots]')
    return np.argsort(ids.reshape(-1)).astype(np.int64)


def _imbalance(values,placement):
    ranks = values[:,placement].sum(axis=2)
    average = ranks.mean(axis=1)
    ratios = np.ones(len(values),dtype=np.float64)
    np.divide(ranks.max(axis=1),average,out=ratios,where=average>0)
    return float(ratios.mean()),float(np.sort(ratios)[max(0,int(np.ceil(.95*len(ratios)))-1)])


def balanced_placement(load_samples,world):
    values = np.asarray(load_samples,dtype=np.float64)
    if (type(world) is not int or world < 1 or values.ndim != 2 or not all(values.shape)
            or values.shape[1]%world or not np.isfinite(values).all() or (values<0).any()):
        raise ValueError('Expected finite nonnegative [samples,experts] and a compatible positive world size')
    slots = values.shape[1]//world
    original = np.arange(values.shape[1],dtype=np.int64).reshape(world,slots)
    old_mean,old_p95 = _imbalance(values,original)
    if old_mean <= 1.0 or not values.any(): return original
    z = NormalDist().inv_cdf(.75)
    ddof = 1 if len(values)>1 else 0
    mean = values.mean(axis=0)
    risk = mean + z*values.std(axis=0,ddof=ddof)
    order = sorted(range(len(mean)),key=lambda e:(-risk[e],-mean[e],e))
    rank_samples = np.zeros((world,len(values)),dtype=np.float64)
    selected = [[] for _ in range(world)]
    for expert in order:
        def score(rank):
            combined = rank_samples[rank]+values[:,expert]
            return (float(combined.mean()+z*combined.std(ddof=ddof)),
                    rank != expert//slots,rank)
        rank = min((r for r in range(world) if len(selected[r])<slots),key=score)
        selected[rank].append(expert)
        rank_samples[rank] += values[:,expert]
    # Stable local order reduces needless slot churn for accepted placements.
    candidate = np.array([sorted(rank) for rank in selected],dtype=np.int64)
    new_mean,new_p95 = _imbalance(values,candidate)
    return candidate if new_mean < old_mean and new_p95 <= old_p95 else original


def relocate_weights(weights,placement,*,group=None,control_group=None,transport='allgather'):
    """Move both projections as one logical permutation, outside graph capture.

    Shared Smooth tensors stay local. Expert tensors move one field at a time.
    The optional alltoall transport sends each expert only to its new owner.
    The original weights are retained for an independent OFF graph.
    """
    import torch
    import torch.distributed as dist
    ids = np.asarray(placement)
    logical_to_physical(ids)
    world,rank = dist.get_world_size(group),dist.get_rank(group)
    error,metadata = None,None
    try:
        if transport not in ('allgather','alltoall'):
            raise ValueError('Expected allgather or alltoall weight transport')
        if ids.shape[0] != world:
            raise ValueError('Placement rank count must match weight process group')
        slots = ids.shape[1]
        metadata = dict(placement=ids.tolist(),transport=transport,projections=[])
        for projection in (weights.w1,weights.w2):
            tensors = []
            for field in ('tiles','scales','zeros','params'):
                tensor = getattr(projection,field)
                if tensor is not None:
                    if tensor.ndim < 1 or tensor.shape[0] != slots or not tensor.is_contiguous():
                        raise ValueError('Expert tensors require contiguous fixed local slots')
                    tensors.append((field,tuple(tensor.shape),str(tensor.dtype)))
            metadata['projections'].append((repr(projection.spec),projection.gate_up,
                                           projection.smooth_hash,tensors))
    except ValueError as exc:
        error = str(exc)
    identities = [None]*world
    dist.all_gather_object(identities,(error,metadata),group=control_group if control_group is not None else group)
    if any(row[0] is not None for row in identities) or any(row[1] != metadata for row in identities):
        raise ValueError('Expert layout, placement or shared quantization identity differs across ranks')
    if np.array_equal(ids,np.arange(ids.size).reshape(ids.shape)):
        return weights

    owners = logical_to_physical(ids)//slots
    local_ids = np.arange(rank*slots,(rank+1)*slots)
    send_order = np.argsort(owners[local_ids],kind='stable')
    send_counts = np.bincount(owners[local_ids],minlength=world).tolist()
    received_ids = np.flatnonzero(owners==rank)
    receive_counts = np.bincount(received_ids//slots,minlength=world).tolist()
    receive_order = np.searchsorted(received_ids,ids[rank])

    def move(projection):
        changes = {}
        for field in ('tiles','scales','zeros','params'):
            source = getattr(projection,field)
            if source is None:
                continue
            # Raw INT8 transport also preserves floating metadata bits and
            # avoids unsupported UINT8/INT16 collective scalar types.
            packed_bytes = source.view(torch.int8).reshape(slots,-1)
            if transport == 'alltoall':
                order = torch.as_tensor(send_order,dtype=torch.long,device=source.device)
                sent = packed_bytes.index_select(0,order).contiguous()
                joined = torch.empty_like(packed_bytes)
                size = packed_bytes.shape[1]
                dist.all_to_all_single(joined.reshape(-1),sent.reshape(-1),
                    output_split_sizes=[count*size for count in receive_counts],
                    input_split_sizes=[count*size for count in send_counts],group=group)
                joined = joined.view(source.dtype).reshape(slots,*source.shape[1:])
                index = torch.as_tensor(receive_order,dtype=torch.long,device=source.device)
            else:
                joined = torch.empty((world*slots,packed_bytes.shape[1]),dtype=torch.int8,device=source.device)
                dist.all_gather_into_tensor(joined,packed_bytes,group=group)
                joined = joined.view(source.dtype).reshape(world*slots,*source.shape[1:])
                index = torch.as_tensor(ids[rank],dtype=torch.long,device=source.device)
            changes[field] = joined.index_select(0,index).contiguous()
            del joined
        return replace(projection,**changes)

    return replace(weights,w1=move(weights.w1),w2=move(weights.w2))
