"""Run with torchrun --standalone --nproc-per-node=16 tests/w4a8/liquid_ep16.py."""

import argparse
import hashlib
import json
import math
import os
import statistics

import torch
import torch.distributed as dist
import torch_npu  # noqa: F401

from deep_ep_experimental.megamoe import (
    IntWeightSpec,
    SymmBuffer,
    int8_int4_mega_moe,
    prepare_int8_int4_weights,
)
from deep_ep_experimental.megamoe.int4_runtime import Exchange, Routes, SHAPES


def digest(tensor):
    return hashlib.sha256(tensor.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def projection(n, k, local, rank, seed):
    # Repeat eight distinct rows to keep the independent CPU integer products small.
    rng = torch.Generator().manual_seed(seed)
    packed = torch.randint(0, 256, (8, k // 2), generator=rng, dtype=torch.uint8)
    step = torch.randint(2, 14, (8, k // 256), generator=rng, dtype=torch.uint8)
    offset = (128 - 7 * step).byte()
    codes = torch.stack([packed % 16, packed // 16], dim=-1).int().view(8, -1, 256)
    restored = codes * step.int().unsqueeze(2) + offset.int().unsqueeze(2) - 128
    scales = torch.randint(64, 129, (16 * local, 8), generator=rng).float() / 262144
    raw = []
    for value in (packed, step, offset):
        raw.append(value.npu().repeat(local, n // 8, 1))
    channel = scales.chunk(16)[rank].npu().repeat(1, n // 8)
    return (raw[0], channel, raw[1], raw[2]), (restored.flatten(1), scales)


def quant(v):
    scale = v.abs().amax(1, keepdim=True).clamp_min(1e-12) / 127.0
    return torch.round(v / scale).clamp(-127, 127).int(), scale


def reference(x, ids, probs, m1, m2, w1, w2):
    first, scale1 = w1
    second, scale2 = w2
    q, sx = quant(x.float() * m1)
    dot = (q @ first.T).float() * sx
    expert = ids.flatten().clamp_min(0)
    gate = (dot.repeat_interleave(8, dim=0) * scale1[expert]).bfloat16().float()
    act = (gate * torch.sigmoid(gate) * gate).bfloat16().float()
    qa, sa = quant(act.repeat(1, m2.numel() // 8) * m2)
    y2 = ((qa @ second.T).float() * sa * scale2[expert]).bfloat16()
    qr, sr = quant(y2.float())
    received = (qr.float() * sr).bfloat16().float().view(x.size(0), 8, 8)
    total = torch.zeros(x.size(0), 8)
    for slot in range(8):
        total += received[:, slot] * probs[:, slot, None]
    return total.bfloat16().repeat(1, x.size(1) // 8)


def check_tags(ids, rank, local, group):
    routes = Routes.build(ids, 16, local)
    exchange = Exchange.build(routes.counts, group, torch.device(f"npu:{rank}"))
    tags = routes.slots + rank * ids.numel()
    data = ((tags[:, None] >> torch.arange(0, 24, 8)) & 255).to(torch.int8).npu()
    scale = (tags.float() + 1).npu()
    for payload in (data, scale):
        rx = exchange.transfer(payload, group)
        returned = exchange.transfer(rx, group, returning=True)
        assert torch.equal(returned.cpu(), payload.cpu())


def balanced_routes(bs, rank, local):
    slots = torch.arange(bs * 8).view(bs, 8)
    dst = (slots + rank) % 16
    # Odd batches give one extra row to the first eight destinations of
    # each source. Include those rows in the prefix of earlier sources.
    prefix = rank * (bs // 2)
    if bs % 2:
        extra = (torch.arange(16)[:, None] - torch.arange(rank)) % 16 < 8
        prefix = prefix + extra.sum(1)[dst]
    return dst * local + (prefix + slots // 16) % local


def time_forward(buf, weights, device_x, y, expected, group, iters):
    """Warm-cache diagnostic. Time the complete graph without cumulative stats."""
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        int8_int4_mega_moe(y, weights, buf, x=device_x)
    events = [(torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)) for _ in range(iters)]
    for _ in range(3):
        graph.replay()
    torch.npu.synchronize()
    dist.barrier(group=group)
    for start, end in events:
        start.record()
        graph.replay()
        end.record()
    torch.npu.synchronize()
    samples = [start.elapsed_time(end) * 1000 for start, end in events]
    reports = [None] * group.size()
    dist.all_gather_object(reports, (torch.equal(y.cpu(), expected), samples), group=group)
    if len(reports) != 16 or not all(ok and len(values) == iters for ok, values in reports):
        raise AssertionError("Missing samples or incorrect timed graph result")
    per_rank = [values for _, values in reports]
    if not all(math.isfinite(t) and t > 0 for values in per_rank for t in values):
        raise ValueError("Invalid device event duration")
    maxima = list(map(max, zip(*per_rank, strict=True)))
    retained = maxima[iters // 2:]
    return {
        "metric": "warm_graph_forward_us", "backend": buf.last_launched_backend,
        "capacity": buf.num_max_tokens_per_rank, "per_rank_us": per_rank, "rank_max_us": maxima,
        "p50_us": statistics.median(retained),
        "p95_us": statistics.quantiles(retained, n=100, method="inclusive")[94],
    }


def run_case(name, rank, group, schedule, batches, capacity, iters=0, control_group=None):
    h, i, local = SHAPES[name]
    w1, ref1 = projection(2 * i, h, local, rank, 100)
    w2, ref2 = projection(h, i, local, rank, 200)
    m1 = 0.5 + torch.arange(h).remainder(13).float() / 16
    m2 = 0.5 + torch.arange(i).remainder(17).float() / 16
    weights = prepare_int8_int4_weights(
        w1, w2, spec1=IntWeightSpec.liquid256(0, "fc1"), spec2=IntWeightSpec.liquid256(0, "fc2"),
        smooth1=m1.npu(), smooth2=m2.npu(),
    )
    del w1, w2
    buf = SymmBuffer(
        group, 16 * local, capacity, 8, h, i, mma_type="int8xint4", quant_spec=weights.spec, schedule=schedule,
        control_group=control_group,
    )
    try:
        unroll = int(os.getenv('LIQUID_DECODE_UNROLL', '0'))
        stages = int(os.getenv('LIQUID_GMM_STAGES', '3'))
        projection_mode = os.getenv('LIQUID_EPILOGUE_MODE', buf._runtime.kernels.projection_mode)
        gmm_prefetch = os.getenv('LIQUID_GMM_PREFETCH', '0') == '1'
        gmm_activation_prefetch = os.getenv('LIQUID_GMM_ACTIVATION_PREFETCH', '0') == '1'
        coalesced_scales = os.getenv('LIQUID_COALESCED_SCALES', '0') == '1'
        combine_mode = os.getenv('LIQUID_COMBINE_MODE', 'baseline')
        if unroll or stages != 3 or projection_mode != 'baseline' or gmm_prefetch or gmm_activation_prefetch or combine_mode != 'baseline' or coalesced_scales:
            from deep_ep_experimental.megamoe.int4_native import _compile
            original = buf._runtime.kernels.lib
            library = _compile(True, fused=True, decode_unroll=unroll, gmm_stages=stages,
                               projection_mode=projection_mode,gmm_prefetch=gmm_prefetch,combine_mode=combine_mode,
                               gmm_activation_prefetch=gmm_activation_prefetch,coalesced_scales=coalesced_scales)
            for entry in ('route','smooth_dispatch','pack_dispatch','send','map','move','combine',
                         'gmm','static_epilogue','static_quant','quant','decode','reduce'):
                old = getattr(original, 'liquid_' + entry)
                function = getattr(library, 'liquid_' + entry)
                function.argtypes, function.restype = old.argtypes, old.restype
            buf._runtime.kernels.lib = library
            buf._runtime.kernels.projection_mode = projection_mode
            buf._runtime.kernels.gmm_prefetch, buf._runtime.kernels.combine_mode = gmm_prefetch, combine_mode
            buf._runtime.kernels.gmm_activation_prefetch = gmm_activation_prefetch
        for bs in batches:
            buf.prepare(bs)
            pipeline_trace = None
            if os.getenv('LIQUID_PIPELINE_TRACE') == '1' and bs >= 448:
                from deep_ep_experimental.megamoe import PipelineTrace
                pipeline_trace = PipelineTrace.create(buf, detail=os.getenv('LIQUID_PIPELINE_DETAIL') == '1')
            rng = torch.Generator().manual_seed(20261207 + rank + bs)
            x = torch.randn((bs, h), generator=rng).bfloat16()
            probs = torch.randn((bs, 8), generator=rng) / 8
            ids = balanced_routes(bs, rank, local)
            if control_group is None:
                check_tags(ids, rank, local, group)
            buf.topk_idx[:bs].copy_(ids)
            buf.topk_weights[:bs].copy_(probs)
            y = torch.empty_like(x, device=buf.x.device)
            stats = torch.ones(local, dtype=torch.int32, device=buf.x.device)
            device_x = x.npu()
            int8_int4_mega_moe(y, weights, buf, x=device_x, cumulative_local_expert_recv_stats=stats,
                               pipeline_trace=pipeline_trace)
            expected = reference(x, ids, probs, m1, m2, ref1, ref2)
            result = y.cpu()
            counts = torch.bincount(torch.arange(bs * 8) % local, minlength=local)
            assert torch.equal(stats.cpu().long(), counts + 1)
            assert torch.isfinite(result).all() and result.any()
            errors = (result != expected).sum().item()
            record = {
                "rank": rank, "case": name, "bs": bs, "backend": buf.last_launched_backend,
                "rows": int(counts.sum()), "mismatches": errors, "max_abs": (result.float() - expected).abs().max().item(),
                "input": digest(x), "route": digest(ids), "output": digest(result), "reference": digest(expected),
            }
            reports = [None] * 16
            dist.all_gather_object(reports, record, group=control_group or group)
            if rank == 0:
                print(json.dumps(reports), flush=True)
            assert all(r["mismatches"] == 0 for r in reports), "EP16 CPU Golden mismatch"

            if schedule in ("urma", "static"):
                graph = torch.npu.NPUGraph()
                with torch.npu.graph(graph):
                    int8_int4_mega_moe(y, weights, buf, x=device_x, cumulative_local_expert_recv_stats=stats)
                torch.npu.synchronize()
                for shift in (1, 5, 0):
                    replay_ids = ids.roll(shift, 1)
                    # Change the active experts as well as the order of the slots.
                    replay_ids = replay_ids // local * local + (replay_ids + shift) % local
                    buf.topk_idx[:bs].copy_(replay_ids)
                    buf.topk_weights[:bs].copy_(probs.roll(shift, 1))
                    y.fill_(float("nan"))
                    stats.zero_()
                    graph.replay()
                    target = reference(x, replay_ids, probs.roll(shift, 1), m1, m2, ref1, ref2)
                    assert torch.equal(y.cpu(), target)
                    assert torch.equal(stats.cpu().long(), counts.roll(shift))
                stats.add_(1)
                del graph
                if rank == 0:
                    print(f"ACLGraph {name} BS={bs} PASS", flush=True)
                if iters:
                    timing = time_forward(buf, weights, device_x, y, expected, control_group or group, iters)
                    if rank == 0:
                        print(json.dumps(dict(case=name, bs=bs, **timing)), flush=True)

            # Reuse the capacity and check masks, caller-quantized input and cumulative stats.
            ids[:2] = -1
            probs[:2] = 0
            buf.topk_idx[:bs].copy_(ids)
            buf.topk_weights[:bs].copy_(probs)
            q, sx = quant(x.float() * m1)
            buf.x[:bs].copy_(q.to(torch.int8))
            buf.x_sf[:bs].copy_(sx.flatten())
            int8_int4_mega_moe(y, weights, buf, cumulative_local_expert_recv_stats=stats)
            expected[:2] = 0
            assert torch.equal(y.cpu(), expected)
            assert (stats.cpu() - 1).sum() == 2 * bs * 8 - min(bs, 2) * 8
    finally:
        buf.destroy()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--capacity", type=int, default=512)
    parser.add_argument("--control-cpu", action="store_true", help="Use matched Gloo host checks; omit the unrelated HCCL tag probe")
    parser.add_argument("--case", choices=SHAPES)
    parser.add_argument("--iters", type=int, default=0, help="Time full URMA graph replays after correctness checks")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--bs", type=int, nargs="+")
    selection.add_argument("--full", action="store_true", help="Check every supported BS in capacity")
    args = parser.parse_args()
    schedule = os.environ.get("LIQUID_SCHEDULE", "grouped")
    if args.iters and (args.iters < 4 or schedule not in ("urma", "static")):
        parser.error("--iters requires at least four iterations with LIQUID_SCHEDULE=urma or static")
    batches = [*range(1, 11), *range(448, 513)] if args.full else [1, 3, 10, 448, 449, 480, 511, 512, 1]
    batches = args.bs or [bs for bs in batches if bs <= args.capacity]
    rank = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(rank)
    dist.init_process_group("hccl")
    control = dist.new_group(backend="gloo") if args.control_cpu else None
    try:
        for case in ([args.case] if args.case else SHAPES):
            run_case(case, rank, dist.group.WORLD, schedule, batches, args.capacity, args.iters, control)
        dist.barrier(group=control)
        if rank == 0:
            print("EP16 PASS", flush=True)
    finally:
        dist.destroy_process_group()
