"""CPU replay of EP16 inputs. Run with TORCH_DEVICE_BACKEND_AUTOLOAD=0 python3.11 weighted_return_check.py."""

import argparse
import csv
import os
from pathlib import Path
import random
import sys

import torch

DEFAULT_LAB = Path(__file__).resolve().parents[5] / 'improve' / 'DeepEP-gpt6.3'
LAB = Path(os.environ.get('MEGA_LAB', DEFAULT_LAB))
BENCH = Path(os.environ.get('MOE_COMM_BENCH', LAB / 'cache/moe-comm-bench'))
sys.path.insert(0, str(BENCH / 'src'))
from ep16_reference import (TOPK, WORLD, cpu_projection, g64_expert_outputs, g64_fold,
                            g64_projection, load_g64, reference, routes)


def permute_ranks(ids, local):
    rng = random.Random(20261222)
    lut = torch.tensor([rng.sample(range(WORLD), WORLD) for _ in range(local)])
    permuted = local * lut[ids % local, ids // local] + ids % local
    assert (permuted.sort().values.diff() > 0).all()
    assert torch.bincount(permuted.flatten() // local, minlength=WORLD).tolist() == [ids.size(1) * TOPK] * WORLD
    return permuted


def check(golden, case, bs, load, hashes):
    # case4 uses 640 experts, overriding the supplied H4096 preset's 384.
    h, intermediate, local = {'case3': (3840, 1280, 24), 'case4': (4096, 1536, 40)}[case]
    ids, profile = routes(bs, local, 'balanced' if load == 'permuted' else load)
    if load == 'permuted':
        ids = permute_ranks(ids, local)
    elif hashes is not None and hashes.get((case, bs, load)) != profile['route_sha256']:
        raise ValueError(f'Missing or different route for {case} BS={bs} {load}')
    ranks = ids // local
    hits = torch.zeros((WORLD, bs, WORLD), dtype=torch.long).scatter_add_(2, ranks, torch.ones_like(ranks))
    hits[torch.arange(WORLD), :, torch.arange(WORLD)] = 0
    edges = hits.sum(1)
    merged = (hits > 0).sum(1)
    raw1, w1 = cpu_projection(h, local, 100)
    raw2, w2 = cpu_projection(intermediate, local, 200)
    g1 = g64_projection(golden, raw1, w1[1])
    g2 = g64_projection(golden, raw2, w2[1])
    assert torch.equal(w1[0], g1[0]) and torch.equal(w2[0], g2[0])
    m1 = 0.5 + torch.arange(h).remainder(13).float() / 16
    m2 = 0.5 + torch.arange(intermediate).remainder(17).float() / 16
    inputs, weights, slots, calculated, legacy = [], [], [], [], []
    for rank in range(WORLD):
        rng = torch.Generator().manual_seed(20261207 + rank + bs)
        x = torch.randn((bs, h), generator=rng).bfloat16()
        probs = torch.randn((bs, TOPK), generator=rng) / TOPK
        outputs = g64_expert_outputs(golden, x, ids[rank], m1, m2, g1, g2)
        slots.append(outputs.view(bs, TOPK, 8))
        calculated.append(g64_fold(golden, ids[rank], probs, outputs, local))
        legacy.append(reference(x, ids[rank], probs, m1, m2, w1, w2)[:, :8])
        inputs.append(x)
        weights.append(probs)
    dispatch = golden.ep_dispatch_int8_golden(torch.stack(inputs), ids, smooth_scale=m1, num_experts=WORLD * local)
    by_slot = torch.cat(slots)
    buckets = [by_slot[token, slot] for token, slot in zip(dispatch.rank_bucket_src_tokens,
                                                           dispatch.rank_bucket_slots, strict=True)]
    result = golden.ep_combine_fold_golden(buckets, ids, torch.stack(weights), combine_mode='int8',
                                           num_experts=WORLD * local)
    assert torch.equal(result.output, torch.stack(calculated)), 'Optimized Fold disagrees with G64 Golden'
    assert dispatch.comm_stats['remote_dispatch_packets'] == result.comm_stats['remote_combine_packets'] == merged.sum().item()
    # Fold materializes eight unique channels. Account for the actual wire width, including alignment.
    diff = result.output.float() - torch.stack(legacy).float()
    current = 2 * int(edges.sum()) * (h + 4)
    packet = golden.combine_packet_bytes(h, 'int8')
    modeled = dispatch.comm_stats['total_remote_dispatch_bytes'] + int(merged.sum()) * packet
    print(case, bs, load, 'rows', int(edges.sum()), int(merged.sum()), 'peak_rank', int(edges.sum(0).max()),
          int(merged.sum(0).max()), 'peak_link', int(edges.max()), int(merged.max()),
          'bytes', current, modeled, 'saved_pct', round(100 * (1 - modeled / current), 3),
          'legacy_diff_pct', round(100 * (diff != 0).double().mean().item(), 3),
          'max_abs', diff.abs().max().item(), 'golden_fold_mismatches 0', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', nargs='+', choices=['case3', 'case4'], default=['case3', 'case4'])
    parser.add_argument('--bs', nargs='+', type=int, default=[384, 448])
    parser.add_argument('--load', nargs='+', choices=['balanced', 'p90', 'p99', 'permuted'],
                        default=['balanced', 'p90', 'p99', 'permuted'])
    parser.add_argument('--summary', type=Path, help='Verify route hashes against a previous EP16 summary.csv')
    args = parser.parse_args()
    if any(bs < 1 or bs > 512 for bs in args.bs):
        parser.error('BS must be in [1, 512]')
    torch.set_num_threads(1)
    golden = load_g64()
    hashes = None
    if args.summary:
        hashes = {}
        with args.summary.open() as stream:
            for entry in csv.DictReader(stream):
                key = entry['case'], int(entry['bs']), entry['load']
                if hashes.setdefault(key, entry['route_sha256']) != entry['route_sha256']:
                    raise ValueError(f'Conflicting routes for {key}')
    for case in args.case:
        for bs in args.bs:
            for load in args.load:
                check(golden, case, bs, load, hashes)


if __name__ == '__main__':
    main()
