"""CPU inputs and references for the EP16 benchmark's repeated eight-channel weights."""

from functools import cache
import hashlib
import importlib.util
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


def case3_p99_quotas(bs, local):
    """Match DC/Mega rank skew, hot experts and group totals before TopK allocation."""
    weights = (1.70, 1.06, .64, .60, 1.32, 1.30, 1.20, 1.14, 1.12, 1.02, .78, .65, 1.10, .95, .79, .63)
    rows = [round(bs * TOPK * weight) for weight in weights]
    total = WORLD * bs * TOPK
    rows[-1] = total - sum(rows[:-1])
    sizes = spread(round(.2 * WORLD * local), WORLD)
    hot_fractions = [.514, .35, .35, .35, .505, .505] + [.35] * 10
    top = [round(n * (.90 if rank == 0 else .872)) for rank, n in enumerate(rows)]
    top[-1] += round(total * .875) - sum(top)
    quotas = []
    for n, size, fraction, head in zip(rows, sizes, hot_fractions, top, strict=True):
        hot = round(n * fraction)
        quotas.extend([hot, *spread(head - hot, size - 1), *spread(n - head, local - size)])
    return quotas


def quotas_for_load(bs, local, load):
    if load == 'p99' and local == 24:
        return case3_p99_quotas(bs, local)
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
    if load == 'p99' and local == 24:
        # Group four consecutive ranks. One link per source token and destination.
        links = torch.zeros((WORLD, bs, WORLD), dtype=torch.bool).scatter_(2, ids // local, True).sum(1)
        groups = links.reshape(4, 4, 4, 4).sum((1, 3))
        busiest = rows.argmax()
        hot = counts.amax(1)
        profile.update(
            hot_share=float(hot[busiest] / rows[busiest]),
            rank_cv=float(rows.double().std(correction=0) / rows.double().mean()),
            hot_rank_top=float(counts[busiest].topk(round(.2 * local)).values.sum() / rows[busiest]),
            heavy_fraction=float((hot * 2 >= rows).double().mean()),
            sum_hot=hot.sum().item() / ids.numel(),
            group_share=rows.view(4, 4).sum(1).max().item() / ids.numel(),
            remote_dedup=(links.sum() - links.trace()).item() / ids.numel(),
            remote_group=(groups.sum(0) - groups.diag()).max().item() / ids.numel(),
        )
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


def g64_fold(golden, ids, probs, outputs, local):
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
    codes, scales = golden.quantize_per_token_int8(partial, mode='combine')
    peers = golden.dequantize_per_token_int8(codes, scales)
    folded = torch.zeros_like(peers[:, 0])
    for peer in range(WORLD):
        folded += peers[:, peer]
    return folded.bfloat16()


def g64_bf16_fold(golden, ids, probs, outputs, local):
    """Call the supplied Combine/Fold on the benchmark's eight distinct channels."""
    # Each source token folds independently. Reshape the local tokens into
    # EP slices and mask padding so this CPU oracle needs no extra collective.
    rows, topk = ids.shape
    per_rank = (rows + WORLD - 1) // WORLD
    padded = WORLD * per_rank
    routing = torch.full((padded, topk), -1, dtype=torch.int32)
    routing[:rows] = ids
    weights = torch.zeros((padded, topk), dtype=torch.float32)
    weights[:rows] = probs
    flat = ids.flatten().long()
    valid = (flat >= 0) & (flat < WORLD * local)
    order = flat.argsort(stable=True)
    counts = torch.bincount(flat[valid] // local, minlength=WORLD)
    grouped = outputs[order[valid[order]]].split(counts.tolist())
    result = golden.ep_combine_fold_golden(
        grouped, routing.view(WORLD, per_rank, topk), weights.view(WORLD, per_rank, topk),
        combine_mode="bf16", num_experts=WORLD * local,
    )
    return result.output.flatten(0, 1)[:rows]


def g64_reference(golden, x, ids, probs, m1, m2, w1, w2, *, combine_mode="int8"):
    outputs = g64_expert_outputs(golden, x, ids, m1, m2, w1, w2)
    local = w1[1].size(0) // WORLD
    if combine_mode == "int8_g64":
        # Each 64-channel group repeats the same eight independent outputs.
        groups = outputs.repeat(1, 8)
        q, scales = golden.quantize_per_token_int8(groups, mode="combine")
        outputs = golden.dequantize_per_token_int8(q, scales)[:, :8].bfloat16()
    fold = g64_bf16_fold if combine_mode in ("bf16", "int8_g64") else g64_fold
    folded = fold(golden, ids, probs, outputs, local)
    return folded.repeat(1, x.size(1) // folded.size(1))
