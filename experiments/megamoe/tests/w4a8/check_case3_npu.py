"""Bitwise NPU-G64 case3 acceptance. Run under torchrun with 16 local NPUs.

MEGA_G64_GOLDEN must name the supplied w4a8_g64_op_golden.py. The optional
--routes JSON stores global_rows in source-major order and the SHA-256 of the
contiguous little-endian int64 IDs; its BS10 route is replayed on the same graph.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import socket

import torch
import torch.distributed as dist
import torch_npu  # noqa: F401

import deep_ep_experimental.megamoe as api
from deep_ep_experimental.megamoe.int4_urma import UrmaKernels
from ep16_reference import G64_PATH, WORLD, digest, load_g64, routes
from liquid_ep16 import projection
from npu_g64_reference import independent_pack, reference_npu


def fixture(path, bs=10):
    obj = json.loads(path.read_text())
    ids = torch.tensor(obj['global_rows'], dtype=torch.int64).reshape(WORLD, bs, 8)
    if (digest(ids) != obj['route_sha256'] or ids.min() < 0 or ids.max() >= 384
            or not (ids.sort(dim=-1).values.diff(dim=-1) > 0).all()):
        raise ValueError('Invalid case3 routing fixture')
    return ids


def evaluate(args):
    rank = dist.get_rank()
    dev = torch.device('npu', rank)
    h, i, local = 3840, 1280, 24
    packs = None
    if args.random_weights:
        rng = torch.Generator().manual_seed(40919 + rank*103)
        def random_projection(n, k):
            raw = torch.randint(256, (local,n,k//2), generator=rng, dtype=torch.uint8).to(dev)
            steps = torch.randint(2,14,(local,n,k//64), generator=rng, dtype=torch.uint8).to(dev)
            bias = (128-7*steps).byte()
            channel = (torch.randint(64,129,(local,n),generator=rng).float()/262144).to(dev)
            return raw, channel, steps, bias
        w1, w2 = random_projection(2*i,h), random_projection(h,i)
        packs = independent_pack(w1), independent_pack(w2)
    else:
        w1, _ = projection(2*i, h, local, rank, 100)
        w2, _ = projection(h, i, local, rank, 200)
    m1 = (.5 + torch.arange(h).remainder(13).float()/16).to(dev)
    m2 = (.5 + torch.arange(i).remainder(17).float()/16).to(dev)
    weights = api.prepare_int8_int4_weights(
        w1, w2, spec1=api.IntWeightSpec.liquid64(0, 'fc1'), spec2=api.IntWeightSpec.liquid64(0, 'fc2'),
        smooth1=m1, smooth2=m2)
    del w1, w2
    buf = api.SymmBuffer(dist.group.WORLD, 384, 512, 8, h, i, mma_type='int8xint4',
                         quant_spec=weights.spec, schedule='static')
    records = []
    try:
        so = hashlib.sha256(Path(buf._runtime.kernels.lib._name).read_bytes()).hexdigest()
        for bs in args.bs:
            buf.prepare(bs)
            gen = torch.Generator().manual_seed(20261207 + rank + bs)
            x = torch.randn((bs, h), generator=gen).bfloat16().to(dev)
            probs = (torch.randn((bs, 8), generator=gen)/8).to(dev)
            codes, scales = buf._runtime.kernels.quantize(x, m1)
            buf.x[:bs].copy_(codes)
            buf.x_sf[:bs].copy_(scales)
            buf.topk_weights[:bs].copy_(probs)
            y = torch.empty_like(x)
            counts = torch.zeros(local, dtype=torch.int32, device=dev)
            balanced, _ = routes(bs, local, 'balanced')
            cases = [('balanced', balanced)]
            if bs > 10:
                cases.append(('skew', routes(bs, local, 'p99')[0]))
            elif bs > 1:
                route_path = args.routes if bs == 10 else Path(__file__).with_name('fixtures')/f'case3-p99-bs{bs}.json'
                cases.append(('p99', fixture(route_path, bs)))
            if args.edge_replay:
                masked = cases[-1][1].clone()
                masked[::2, ::2] = -1
                masked[1::2, :, 1::2] = -1
                cases.extend([('masked', masked), ('all_empty', torch.full_like(masked, -1))])
                if bs >= 10:
                    # Keep BS * 8 hits per rank. Only the local expert histogram changes:
                    # half use 24 light experts and half have one hot expert.
                    token = torch.arange(WORLD * bs)[:, None]
                    slot = torch.arange(8)[None, :]
                    peer = (token + slot) % WORLD
                    light = (token // WORLD * 8 + slot) % local
                    mixed = (peer*local + torch.where(peer < WORLD//2, light, 0)).reshape(WORLD, bs, 8)
                    concentrated = (peer*local).reshape_as(mixed)
                    cases.extend([('mixed_ranks', mixed), ('equal_rank_totals_hot_expert', concentrated)])
                    # Each active expert gets 16 * BS rows, up to a full 256-row tile.
                    hot = (torch.arange(8) * local).expand(WORLD, bs, 8).contiguous()
                    cases.append(('full_expert', hot))
                cases.append(('balanced_again', balanced))
            buf.topk_idx[:bs].copy_(balanced[rank])
            kwargs = dict(cumulative_local_expert_recv_stats=counts, x=x if args.input_mode=='bf16' else None)
            api.int8_int4_mega_moe(y, weights, buf, **kwargs)
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph):
                api.int8_int4_mega_moe(y, weights, buf, **kwargs)
            for name, ids in cases:
                buf.topk_idx[:bs].copy_(ids[rank])
                if args.input_mode == 'int8':
                    ref, expert_counts = reference_npu(x, ids[rank], probs, m1, m2, local_experts=local,
                                                       codes=codes, scales=scales, packs=packs)
                else:
                    ref, expert_counts = reference_npu(x, ids[rank], probs, m1, m2, local_experts=local, packs=packs)
                counts.zero_()
                y.fill_(float('nan'))
                graph.replay()
                expected, got = ref.cpu(), y.cpu()
                diff = int((got.view(torch.int16) != expected.view(torch.int16)).sum())
                ct = int((counts.cpu() != expert_counts.cpu()).sum())
                assert torch.isfinite(got).all() and torch.isfinite(expected).all()
                per = [None]*WORLD
                dist.all_gather_object(per, [diff, ct, float((got.float()-expected.float()).abs().max())])
                records.append(dict(bs=bs, load=name, input_mode=args.input_mode, route_sha256=digest(ids),
                                    numel=WORLD*bs*h, rank_comparisons=per, different=sum(t[0] for t in per),
                                    count_different=sum(t[1] for t in per), max_abs=max(t[2] for t in per)))
                if not rank:
                    print('NPU_G64', json.dumps(records[-1]), flush=True)
            graph.reset()
    finally:
        buf.destroy()
    if not rank:
        args.output.write_text(json.dumps(dict(golden_file=str(G64_PATH), golden_sha256=load_g64().sha256,
                                device=torch.npu.get_device_name(0), random_weights=args.random_weights, native_sha256=so, comparisons=records),indent=2)+'\n')
    if any(r['different'] or r['count_different'] for r in records):
        raise AssertionError('Case3 output or expert counts differ from the NPU G64 reference')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    batches = UrmaKernels.packet_batch_sizes
    p.add_argument('--bs', type=int, choices=batches, nargs='+', default=list(batches))
    p.add_argument('--input-mode', choices=('int8','bf16'), default='int8')
    p.add_argument('--routes', type=Path, default=Path(__file__).with_name('fixtures')/'case3-p99-bs10.json')
    p.add_argument('--random-weights', action='store_true', help='Use independent bytes and scales for every output channel and expert')
    p.add_argument('--edge-replay', action='store_true', help='Replay masked, all-empty and restored routes on the same graph')
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    rank = int(os.environ['LOCAL_RANK'])
    torch.npu.set_device(rank)
    torch.npu.matmul.allow_hf32 = False
    dist.init_process_group('hccl')
    try:
        if dist.get_world_size() != WORLD or dist.get_rank() != rank:
            raise ValueError('Requires a single EP16 node')
        endpoint = [None]
        if not rank:
            with socket.socket() as sock:
                sock.bind(('127.0.0.1', 0))
                endpoint[0] = f'tcp://127.0.0.1:{sock.getsockname()[1]}'
        dist.broadcast_object_list(endpoint, src=0)
        os.environ['DEEPEP_SHMEM_ENDPOINT'] = endpoint[0]
        evaluate(args)
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
