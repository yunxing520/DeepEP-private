"""Test-only EP16 adapter for the official W4A8 G64 primitives, run on NPU.

The input contract may be BF16 or caller-owned INT8 + FP32 row scales. The
latter are transported verbatim; they must never be reconstructed from BF16.
Raw weights match the case3 benchmark fixture. Packing, both GEMMs, activation
quantization, peer-local INT8 encoding and ordered FP32 fold are independent
of the optimized operator. No CPU golden or tolerance is used for the output.
"""

from functools import lru_cache

import torch
import torch.distributed as dist

from ep16_reference import WORLD, cpu_projection, load_g64


@lru_cache(maxsize=4)
def _weight(n, k, local, rank, seed, device_index):
    g = load_g64()
    (raw, step, bias), (_, channel) = cpu_projection(k, local, seed)
    device = torch.device('npu', device_index)
    # The fixture repeats eight independent channels; preserve full logical
    # dimensions and use the official nibble packer on the raw input bytes.
    packed = raw.T.repeat(1, n // 8).contiguous().view(torch.int8).unsqueeze(0)
    def across_experts(t):
        return t.to(device).expand(local, -1, -1)
    return g.G64Int4WeightPack(
        across_experts(g.prepare_g64_fused_weight(packed)),
        across_experts(step.T.repeat(1, n // 8).unsqueeze(0)),
        across_experts(bias.T.repeat(1, n // 8).unsqueeze(0)),
        channel[rank * local:(rank + 1) * local].repeat(1, n // 8).to(device),
    )


def _gather(t):
    peers = [torch.empty_like(t) for _ in range(WORLD)]
    dist.all_gather(peers, t.contiguous())
    return torch.stack(peers)


def independent_pack(raw):
    """Convert public [expert, output, K/2] bytes using the official packer."""
    q, channel, step, bias = raw
    g = load_g64()
    return g.G64Int4WeightPack(g.prepare_g64_fused_weight(q.transpose(1, 2).contiguous().view(torch.int8)),
                               step.transpose(1, 2).contiguous(), bias.transpose(1, 2).contiguous(), channel)


@torch.no_grad()
def reference_npu(x_bf16, local_ids, probs, m1, m2, *, local_experts, codes=None, scales=None, packs=None):
    """Return this source's BF16 output and this destination's expert histogram."""
    if x_bf16.device.type != 'npu' or (codes is None) != (scales is None):
        raise ValueError('NPU input required, with both or neither INT8 codes and FP32 scales')
    if dist.get_world_size() != WORLD:
        raise ValueError('Expected EP16')
    g = load_g64()
    rank, device = dist.get_rank(), x_bf16.device
    x = _gather(x_bf16)
    ids = _gather(local_ids.to(device))
    weights = _gather(probs.to(device))
    bs, h = x_bf16.shape
    i = m2.numel()
    shared = g.ep_dispatch_int8_golden(x, ids, m1.to(device), num_experts=WORLD*local_experts)
    counts = shared.expert_counts[rank]
    if codes is None:
        q, sf = shared.rank_buckets_q_int8[rank], shared.rank_buckets_scale_fp32[rank]
    else:
        if codes.dtype != torch.int8 or scales.dtype != torch.float32:
            raise TypeError('Expected INT8 + FP32 row scales')
        src = shared.rank_bucket_src_tokens[rank]
        q = _gather(codes).reshape(WORLD*bs, h)[src]
        sf = _gather(scales.reshape(bs, 1)).reshape(-1, 1)[src]
    if packs is None:
        packs = (_weight(2*i, h, local_experts, rank, 100, device.index),
                 _weight(h, i, local_experts, rank, 200, device.index))
    y1 = g.w4a8_g64_grouped_gemm_from_quantized(q, sf, counts, packs[0])
    gate, value = y1.float().chunk(2, dim=1)
    act = (gate * torch.sigmoid(gate) * value).bfloat16()
    qa, sa = g.quantize_per_token_int8(act, m2.to(device), mode='dispatch')
    y2 = g.w4a8_g64_grouped_gemm_from_quantized(qa, sa, counts, packs[1])
    # Preserve the official expert-major order across the reference collective.
    lengths = shared.expert_counts.sum(1).cpu().tolist()
    padded = torch.zeros((max(1, max(lengths)), h), dtype=torch.bfloat16, device=device)
    padded[:y2.size(0)].copy_(y2)
    all_rows = _gather(padded)
    routed = [all_rows[r, :lengths[r]] for r in range(WORLD)]
    out = g.ep_combine_fold_golden(routed, ids, weights, combine_mode='int8',
                                   num_experts=WORLD*local_experts).output[rank]
    if any(t.device != device for t in (q, sf, y1, qa, sa, y2, out)):
        raise RuntimeError('NPU golden unexpectedly crossed devices')
    return out, counts
