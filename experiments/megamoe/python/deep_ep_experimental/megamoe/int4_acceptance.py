"""Reproducible acceptance routes and summaries, independent of NPU timing."""

import heapq
import math
import random
import statistics

SCAN_BATCHES = tuple(range(1,17)) + tuple(range(24,513,8))


def _apportion(weights, total):
    divisor = sum(weights)
    counts = [total*w//divisor for w in weights]
    order = sorted(range(len(weights)), key=lambda i: (-(total*weights[i] % divisor),i))
    for i in order[:total-sum(counts)]:
        counts[i] += 1
    return counts


def make_routes(bs, local, mode, *, seed=20261217):
    """Synthetic P90/P99 use integer quotas, with explicit small-BS rounding."""
    if type(bs) is not int or not 1 <= bs <= 512 or type(local) is not int or local < 8:
        raise ValueError('Expected BS 1..512 and at least eight experts per rank')
    if mode not in ('balanced','p90','p99') or type(seed) is not int:
        raise ValueError('Expected balanced/p90/p99 workload and an integer seed')
    world, topk = 16, 8
    rng = random.Random(seed)
    tokens = world*bs
    total = tokens*topk
    rank_weights = [1]*world if mode == 'balanced' else [885]+[581]*15 if mode == 'p90' else [255]+[143]*15
    rank_counts = _apportion(rank_weights,total)
    hot_slots = math.ceil(world*local/5)
    counts = []
    for rank, rows in enumerate(rank_counts):
        if mode == 'balanced':
            expert_counts = _apportion([1]*local,rows)
            rng.shuffle(expert_counts)
        else:
            hot = hot_slots//world + int(rank < hot_slots%world)
            cold = local-hot
            peak,other,tail = (318,476,206) if mode == 'p90' else (514,361,125)
            weights = [peak*(hot-1)*cold] + [other*cold]*(hot-1) + [tail*(hot-1)]*cold
            expert_counts = _apportion(weights,rows)
        counts.extend(expert_counts)
    if sum(counts) != total or max(counts) > tokens:
        raise ValueError('Expert degree cannot fit unique TopK token slots')
    # For each expert, choose different least-filled tokens before returning
    # them to the heap. This balances token degrees without duplicate experts.
    priorities = list(range(tokens))
    rng.shuffle(priorities)
    queue = [(0,priorities[t],t) for t in range(tokens)]
    heapq.heapify(queue)
    bins = [[] for _ in range(tokens)]
    experts = list(range(world*local))
    rng.shuffle(experts)
    experts.sort(key=lambda e:-counts[e])
    for expert in experts:
        selected = [heapq.heappop(queue) for _ in range(counts[expert])]
        for degree, priority, token in selected:
            bins[token].append(expert)
            heapq.heappush(queue,(degree+1,priority,token))
    if any(len(row) != topk for row in bins):
        raise RuntimeError('Synthetic routing did not fill all unique TopK slots')
    for row in bins:
        rng.shuffle(row)
    return [bins[rank*bs:(rank+1)*bs] for rank in range(world)]


def route_profile(routes, local):
    if len(routes) != 16 or type(local) is not int or local <= 0:
        raise ValueError('Expected sixteen ranks and positive expert count')
    counts = [0]*(16*local)
    for rank in routes:
        for token in rank:
            active = [e for e in token if e != -1]
            if len(token) != 8 or len(set(active)) != len(active):
                raise ValueError('Each token requires eight unique active expert slots')
            for expert in active:
                if type(expert) is not int or not 0 <= expert < len(counts):
                    raise ValueError('Expert ID is outside the EP16 domain')
                counts[expert] += 1
    rank_rows = [sum(counts[r*local:(r+1)*local]) for r in range(16)]
    total = sum(rank_rows)
    hottest = [max(counts[r*local:(r+1)*local])/rows if rows else 0.0
               for r,rows in enumerate(rank_rows)]
    top_slots = math.ceil(len(counts)/5)
    return dict(rank_rows=rank_rows,expert_rows=counts,rank_hot_share=hottest,
                peak_mean=max(rank_rows)*16/total if total else 0.0,
                top20_slots=top_slots,top20_share=sum(sorted(counts,reverse=True)[:top_slots])/total if total else 0.0,
                total_active_rows=total)


def summarize(per_rank_us, *, calls_per_replay=None, discard_first_calls=3):
    if len(per_rank_us) != 16 or not per_rank_us or len(per_rank_us[0]) < 5:
        raise ValueError('Require sixteen ranks and at least five replay samples')
    size = len(per_rank_us[0])
    if any(len(row) != size for row in per_rank_us):
        raise ValueError('Rank/replay sample matrix is incomplete')
    if any(type(t) not in (int,float) or not math.isfinite(t) or t <= 0 for row in per_rank_us for t in row):
        raise ValueError('Every replay duration must be positive and finite')
    maxima = [max(row[i] for row in per_rank_us) for i in range(size)]
    if calls_per_replay is None:
        discarded = [0,1,2]
    else:
        if type(calls_per_replay) is not int or calls_per_replay <= discard_first_calls or size % calls_per_replay:
            raise ValueError('Call samples must contain complete replays and retained calls')
        discarded = [index for index in range(size) if index % calls_per_replay < discard_first_calls]
    dropped = set(discarded)
    retained = [value for index,value in enumerate(maxima) if index not in dropped]
    return dict(discarded_indices=discarded,rank_max_us=maxima,retained_count=len(retained),
                p50_us=statistics.median(retained),
                p95_us=statistics.quantiles(retained,n=100,method='inclusive')[94] if len(retained)>1 else retained[0])
