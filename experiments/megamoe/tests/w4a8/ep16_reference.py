"""CPU inputs and references for the EP16 benchmark's repeated eight-channel weights."""

from functools import cache
import hashlib
import importlib.util
import math
import os
from pathlib import Path
import sys

import torch

WORLD = 16
TOPK = 8
DEFAULT_GOLDEN = Path(__file__).resolve().parents[5] / 'improve' / 'w4a8_g64_op_golden.py'
G64_PATH = Path(os.environ.get('MEGA_G64_GOLDEN', DEFAULT_GOLDEN)).resolve()
TARGETS = {'p90': (1.475, 0.318, 0.794), 'p99': (1.7, 0.514, 0.875)}


def spread(rows, slots):
    count, extra = divmod(rows, slots)
    return [count + (i < extra) for i in range(slots)]


def quotas_for_load(bs, local, load):
    peak_ratio, hot_share, top_share = TARGETS[load]
    total = WORLD * bs * TOPK
    peak = round(peak_ratio * bs * TOPK)
    hottest = round(hot_share * peak)
    quotas = [hottest, *spread(peak - hottest, local - 1)]
    other_ranks = spread(total - peak, WORLD - 1)
    top = round(0.2 * WORLD * local)
    target = round(top_share * total)
    if bs == 1:
        # Each additional pair moves one row into the top fifth. With 640
        # experts the top 128 slots already cover all 128 rows.
        pairs = max(0, target - top - (hottest - 1))
        for rows, count in zip(other_ranks, spread(pairs, WORLD - 1), strict=True):
            quotas.extend([2] * count + spread(rows - 2 * count, local - count))
    else:
        slots = spread(top - 1, WORLD - 1)
        for rows, count, hot in zip(other_ranks, slots, spread(target - hottest, WORLD - 1), strict=True):
            quotas.extend(spread(hot, count) + spread(rows - hot, local - count))
    return quotas


def routes(bs, local, load):
    from moe_comm_bench.routing import RouteConfig, allocate_weighted_routes, make_ref_balanced_expert_ids

    experts = WORLD * local
    if load == 'balanced':
        ids = make_ref_balanced_expert_ids(bs, WORLD, experts, TOPK, seed=20261014)
    elif load == 'p99' and local == 24 and 2 <= bs <= 10:
        # Official short-batch skew fixtures fix the joint expert and wire
        # distribution; rerolling TopK from marginal counts changes traffic.
        import json
        fixture = json.loads((Path(__file__).with_name('fixtures') / f'case3-p99-bs{bs}.json').read_text())
        ids = torch.tensor(fixture['global_rows'], dtype=torch.int64).reshape(WORLD, bs, TOPK)
        if digest(ids) != fixture['route_sha256']:
            raise ValueError(f'Invalid pinned route for case3 BS{bs} P99')
    else:
        quotas = quotas_for_load(bs, local, load)
        config = RouteConfig(world_size=WORLD, num_logical_experts=experts, slots_per_rank=local,
                             topk=TOPK, placement=torch.arange(experts).view(WORLD, local).tolist(),
                             expert_weights=quotas, source_token_counts=[bs] * WORLD, seed=20261207 + bs)
        ids = allocate_weighted_routes(config)
        assert torch.bincount(ids.flatten(), minlength=experts).tolist() == quotas
    assert ids.shape == (WORLD, bs, TOPK) and (ids.sort().values.diff() > 0).all()
    counts = torch.bincount(ids.flatten(), minlength=experts).view(WORLD, local)
    rows = counts.sum(1)
    if load == 'balanced':
        assert rows.tolist() == [bs * TOPK] * WORLD
    profile = dict(rows=rows.tolist(), peak_mean=rows.max().item() / (bs * TOPK),
                   hot_share=(counts.amax(1).double() / rows).max().item(),
                   top_fifth_share=counts.flatten().topk(round(experts * 0.2)).values.sum().item() / ids.numel(),
                   route_sha256=digest(ids))
    return ids, profile


def digest(tensor):
    return hashlib.sha256(tensor.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def cpu_projection(k, local, seed, *, group_k=64):
    # Repeat eight distinct rows to keep the independent CPU integer products small.
    rng = torch.Generator().manual_seed(seed)
    packed = torch.randint(0, 256, (8, k // 2), generator=rng, dtype=torch.uint8)
    step = torch.randint(2, 14, (8, k // group_k), generator=rng, dtype=torch.uint8)
    offset = (128 - 7 * step).byte()
    codes = torch.stack([packed % 16, packed // 16], dim=-1).int().view(8, -1, group_k)
    restored = ((codes * step.int().unsqueeze(2) + offset.int().unsqueeze(2)) & 255) - 128
    scales = torch.randint(64, 129, (16 * local, 8), generator=rng).float() / 262144
    return (packed, step, offset), (restored.flatten(1), scales)


def quant(v):
    scale = v.abs().amax(1, keepdim=True).clamp_min(1e-12) / 127.0
    return torch.round(v / scale).clamp(-127, 127).int(), scale


def expert_outputs(x, ids, m1, m2, w1, w2):
    first, scale1 = w1
    second, scale2 = w2
    q, sx = quant(x.float() * m1)
    dot = (q @ first.T).float() * sx
    expert = ids.flatten().clamp_min(0)
    gate = (dot.repeat_interleave(8, dim=0) * scale1[expert]).bfloat16().float()
    act = (gate * torch.sigmoid(gate) * gate).bfloat16().float()
    qa, sa = quant(act.repeat(1, m2.numel() // 8) * m2)
    y2 = ((qa @ second.T).float() * sa * scale2[expert]).bfloat16()
    return y2


def reference(x, ids, probs, m1, m2, w1, w2):
    y2 = expert_outputs(x, ids, m1, m2, w1, w2)
    qr, sr = quant(y2.float())
    received = (qr.float() * sr).bfloat16().float().view(x.size(0), 8, 8)
    total = torch.zeros(x.size(0), 8)
    for slot in range(8):
        total += received[:, slot] * probs[:, slot, None]
    return total.bfloat16().repeat(1, x.size(1) // 8)


@cache
def load_g64():
    """Load the supplied reference without modifying its code or importing NPU libraries."""
    if not G64_PATH.is_file():
        raise FileNotFoundError(f'Set MEGA_G64_GOLDEN to w4a8_g64_op_golden.py (tried {G64_PATH})')
    spec = importlib.util.spec_from_file_location('w4a8_g64_op_golden', G64_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    module.sha256 = hashlib.sha256(G64_PATH.read_bytes()).hexdigest()
    return module


def g64_projection(golden, raw, scales):
    # The Golden packer requires 64 columns. Only eight are distinct in this benchmark.
    packed, step, offset = raw
    packed_kn = packed.T.repeat(1, 8).contiguous().view(torch.int8)
    fused = golden.prepare_g64_fused_weight(packed_kn.unsqueeze(0))
    decoded, _ = golden.dequant_w4_g64(fused[0], step.T.repeat(1, 8), offset.T.repeat(1, 8))
    return decoded[:, :8].T.contiguous(), scales


def g64_expert_outputs(golden, x, ids, m1, m2, w1, w2):
    """Evaluate the two G64 projections, with the benchmark's BF16 SwiGLU between them."""
    first, scale1 = w1
    second, scale2 = w2
    flat = ids.flatten().long()
    expert = flat.masked_fill((flat < 0) | (flat >= scale1.size(0)), 0)
    q, sx = golden.quantize_per_token_int8(x, m1, mode='dispatch')
    dot = (q.int() @ first.T).float().repeat_interleave(ids.size(1), dim=0)
    gate = ((dot * scale1[expert]) * sx.repeat_interleave(ids.size(1), dim=0)).bfloat16().float()
    # Both halves consist of the same repeated eight channels.
    act = (gate * torch.sigmoid(gate) * gate).bfloat16()
    qa, sa = golden.quantize_per_token_int8(act.repeat(1, m2.numel() // 8), m2, mode='dispatch')
    return (((qa.int() @ second.T).float() * scale2[expert]) * sa).bfloat16()


def g64_fold(golden, ids, probs, outputs, local, *, bf16=False):
    """Fold one source rank in the Golden's expert order, then in ascending peer order."""
    rows, topk = ids.shape
    values = outputs.view(rows, topk, -1).float() * probs.unsqueeze(-1)
    partial = torch.zeros(rows, WORLD, values.size(-1), dtype=torch.float32)
    tokens = torch.arange(rows)
    ordered, slots = ids.long().sort(dim=1, stable=True)
    for slot in range(topk):
        expert = ordered[:, slot]
        valid = (expert >= 0) & (expert < WORLD * local)
        source = tokens[valid]
        partial[source, expert[valid] // local] += values[source, slots[valid, slot]]
    if bf16:
        # Golden 的 BF16 基准在各卡完成 FP32 加权后舍入一次，再按卡号累加。
        peers = partial.bfloat16().float()
    else:
        codes, scales = golden.quantize_per_token_int8(partial, mode='combine')
        peers = golden.dequantize_per_token_int8(codes, scales)
    folded = torch.zeros_like(peers[:, 0])
    for peer in range(WORLD):
        folded += peers[:, peer]
    return folded.bfloat16()


def g64_reference(golden, x, ids, probs, m1, m2, w1, w2, *, bf16=False):
    outputs = g64_expert_outputs(golden, x, ids, m1, m2, w1, w2)
    local = w1[1].size(0) // WORLD
    folded = g64_fold(golden, ids, probs, outputs, local, bf16=bf16)
    return folded.repeat(1, x.size(1) // folded.size(1))


def check_fixpipe_quality(actual, expected):
    """按 Golden 门槛检查全局余弦相似度和信噪比，所有卡一起判定。"""
    import torch.distributed as dist

    a = actual.double().flatten()
    b = expected.double().flatten()
    local = (a.dot(b).item(), a.dot(a).item(), b.dot(b).item(), (a - b).square().sum().item())
    peers = [None] * WORLD
    dist.all_gather_object(peers, local)
    dot, aa, bb, error = map(sum, zip(*peers))
    cosine = dot / math.sqrt(aa * bb) if aa and bb else 0.0
    snr = 10.0 * math.log10(bb / max(error, 1e-24)) if bb else -100.0
    if not (cosine > 0.999 and snr > 35):
        raise AssertionError(f'Fixpipe precision failed, cosine={cosine}, SNR={snr} dB')
    return cosine, snr
