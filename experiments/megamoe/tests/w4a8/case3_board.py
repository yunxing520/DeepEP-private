"""Pinned DC/Mega case3 board. Run via bash scripts/run_case3_board.sh."""

import hashlib
import json
import os
import tempfile
from functools import cache
from pathlib import Path

import numpy as np
import torch

from ep16_reference import TOPK, WORLD, digest, routes, spread

BATCHES = (*range(1, 17), *range(24, 513, 8))
LOADS = ('balanced', 'p99')
LOCAL = 24
EXPERTS = LOCAL * WORLD
# SHA256 over consecutive int64 tensors in BS, load, source, token, TopK order.
ROUTE_SHA256 = 'b53dcc1e5c52580e529c13e754fa5e38323bf603fb6677cec7320c2bfccd2655'
BOUNDS = {
    'peak_mean': (1.615, 1.785), 'hot_share': (.4883, .5397), 'top_fifth_share': (.83125, .91875),
    'cv': (.25, .31), 'busy_top5': (.88, .92), 'hot_ranks': (.125, .25), 'hot_total': (.37, .41),
    'group_peak': (.29, .33), 'remote': (.77, .81), 'group_remote_peak': (.175, .20),
}


def quotas(bs):
    if bs == 1:
        rows = [13, 11, 9, 7, 10, 9, 8, 6, 9, 8, 7, 5, 8, 8, 6, 4]
        hot = [7, 4, 3, 2, 5, 3, 3, 2, 5, 3, 2, 2, 3, 3, 2, 1]
        result = [7, 2, 1, 1, 1, 1] + [0] * 18
        for count, peak in zip(rows[1:], hot[1:], strict=True):
            result.extend([peak, *spread(count - peak, LOCAL - 1)])
        return result

    ratios = [1.70, 1.28, 1.10, .88, 1.28, 1.12, .97, .78, 1.12, 1.05, .85, .60, 1.02, .94, .76, .55]
    rows = [round(ratio * TOPK * bs) for ratio in ratios]
    rows[-1] += WORLD * TOPK * bs - sum(rows)
    result = []
    for rank, count in enumerate(rows):
        peak = round(count * (.514 if rank == 0 else .51 if rank in (4, 8) else .351))
        top = round(count * (.90 if rank == 0 else .872))
        width = 4 if rank in (7, 11, 15) else 5
        result.extend([peak, *spread(top - peak, width - 1), *spread(count - top, LOCAL - width)])
    return result


def seed_for(bs, load):
    if load == 'balanced':
        return 20261014
    if bs == 1:
        return 20263208
    if bs <= 10:
        fixture = Path(__file__).with_name('fixtures') / f'case3-p99-bs{bs}.json'
        return json.loads(fixture.read_text())['seed']
    return 20261207 + bs


def generate(bs, load):
    if load == 'balanced' or 2 <= bs <= 10:
        return routes(bs, LOCAL, load)[0]
    from moe_comm_bench.routing import RouteConfig, allocate_weighted_routes

    config = RouteConfig(world_size=WORLD, num_logical_experts=EXPERTS, slots_per_rank=LOCAL, topk=TOPK,
                         placement=torch.arange(EXPERTS).view(WORLD, LOCAL).tolist(), expert_weights=quotas(bs),
                         source_token_counts=[bs] * WORLD, seed=seed_for(bs, load))
    return allocate_weighted_routes(config)


def profile(ids, load):
    bs = ids.size(1)
    if ids.min() < 0 or ids.max() >= EXPERTS or not (ids.sort().values.diff() > 0).all():
        raise ValueError(f'Invalid TopK at BS{bs} {load}')
    counts = torch.bincount(ids.flatten(), minlength=EXPERTS).reshape(WORLD, LOCAL).numpy()
    rows = counts.sum(1)
    busy = int(rows.argmax())
    hot = counts.max(1)
    # A token can choose multiple experts on a rank. Count that destination once.
    tokens = ids.numpy().reshape(-1, TOPK)
    src = np.arange(len(tokens)) // bs
    hit = np.zeros((len(tokens), WORLD), dtype=bool)
    hit[np.arange(len(tokens))[:, None], tokens // LOCAL] = True
    hit[np.arange(len(src)), src] = False
    received = [int(hit[src // 4 != g, g * 4:(g + 1) * 4].sum()) for g in range(4)]
    size = ids.numel()
    stats = dict(peak_mean=rows.max() / rows.mean(), hot_share=hot[busy] / rows[busy],
                 top_fifth_share=np.sort(counts.ravel())[-77:].sum() / size, cv=rows.std() / rows.mean(),
                 busy_top5=np.sort(counts[busy])[-5:].sum() / rows[busy], hot_ranks=(hot * 2 >= rows).mean(),
                 hot_total=hot.sum() / size, group_peak=rows.reshape(4, 4).sum(1).max() / size,
                 remote=hit.sum() / size, group_remote_peak=max(received) / size)
    outside = [key for key, (lo, hi) in BOUNDS.items() if not lo <= stats[key] <= hi]
    if load == 'p99' and outside != (['busy_top5'] if bs == 1 else []):
        raise ValueError(f'Unexpected P99 distribution at BS{bs}: {outside}')
    if load == 'balanced' and not (rows == bs * TOPK).all():
        raise ValueError(f'Unbalanced reference at BS{bs}')
    stats.update(rows=rows.tolist(), busy=busy, group_received=received, route_sha256=digest(ids),
                 seed=seed_for(bs, load), outside=outside)
    return stats


@cache
def board_routes():
    cache_dir = Path(os.environ.get('DEEPEP_MEGAMOE_INT4_CACHE', Path.home() / '.cache' / 'ep16-static')).parent
    path = Path(os.environ.get('MEGA_CASE3_ROUTES', cache_dir / f'ep16-case3-{ROUTE_SHA256[:12]}.bin'))
    if not path.exists():
        # Build once on CPU. Publish only complete, byte-identical input sets.
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
            pending = Path(tmp) / path.name
            with pending.open('wb') as stream:
                for bs in BATCHES:
                    for load in LOADS:
                        generate(bs, load).numpy().tofile(stream)
            if hashlib.sha256(pending.read_bytes()).hexdigest() != ROUTE_SHA256:
                raise ValueError('Generated case3 routes differ from the pinned DC/Mega board')
            pending.replace(path)
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != ROUTE_SHA256:
        raise ValueError(f'Invalid route cache {path}')
    data = torch.frombuffer(bytearray(raw), dtype=torch.int64)
    keys = [(bs, load) for bs in BATCHES for load in LOADS]
    tensors = data.split([WORLD * bs * TOPK for bs, _ in keys])
    return dict(zip(keys, tensors, strict=True))


def replay(bs, local, load):
    if local != LOCAL:
        raise ValueError('The case3 board requires 24 experts per rank')
    ids = board_routes()[bs, load].view(WORLD, bs, TOPK)
    return ids, profile(ids, load)


if __name__ == '__main__':
    board_routes()
