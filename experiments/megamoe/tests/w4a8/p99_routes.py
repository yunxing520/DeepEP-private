"""Routing of the unbalanced load of the DC/Mega performance acceptance paradigm.

The paradigm asks for the online P99 slice: the busiest rank receives 1.7 times the average number
of rows, the hottest slot of that rank takes 51.4% of its rows, and a fifth of all slots take
87.5% of all rows. Rank 0 is the hot rank and its first slot the hottest one. Every other rank
keeps its first few slots as hot slots; the hottest slot and the hot slots of the fifteen other
ranks make up the top fifth of the slots.

The rows are counted first: every slot gets the number of rows that keeps the three ratios, as
far as whole rows allow. The tokens are then routed one after another; each takes its eight
experts from the slots with the most rows still to assign. The whole load of the sixteen ranks is
built by every rank from the same seed, because one rank alone has too few rows for the ratios to
show with small batches.
"""

import torch

P99 = {"peak_to_average": 1.7, "hottest_slot_share": 0.514, "top_fifth_share": 0.875}
# The P90 column of the same table of the paradigm.
P90 = {"peak_to_average": 1.475, "hottest_slot_share": 0.318, "top_fifth_share": 0.794}
PROFILES = {"unbalanced_p99": P99, "unbalanced_p90": P90}
TOPK = 8
RANKS = 16


def spread(total, count):
    """`total` rows over `count` slots: the first slots get one row more when the rows do not divide."""
    rows, extra = divmod(total, count)
    return torch.full((count,), rows, dtype=torch.long) if not extra else torch.tensor(
        [rows + (index < extra) for index in range(count)], dtype=torch.long)


def slot_targets(local, picks, profile=P99):
    """Row counts of the 16 * local slots for `picks` rows in all; they add up to `picks`."""
    grid = torch.arange(RANKS * local).view(RANKS, local)
    hot_slots = (int(round(0.2 * RANKS * local)) - 1) // (RANKS - 1)  # hot slots of every other rank
    rows = torch.zeros(RANKS, local, dtype=torch.long)
    # The hot rank and its hottest slot.
    hot = round(profile["peak_to_average"] * picks / RANKS)
    rows[0, 0] = round(profile["hottest_slot_share"] * hot)
    # The top fifth of the slots: the hottest slot and the hot slots of the other ranks. The rows
    # of the other ranks are shared out evenly between the ranks first.
    shared = round(profile["top_fifth_share"] * picks) - int(rows[0, 0])
    # The rows left go to the other slots of the fifteen ranks.
    rest = picks - hot - shared
    flat = rows.view(-1)
    per_group, extra = divmod(shared, RANKS - 1)
    rest_group, rest_extra = divmod(rest, RANKS - 1)
    for rank in range(1, RANKS):
        slots = grid[rank, :hot_slots]
        flat[slots] = spread(per_group + (rank <= extra), slots.numel())
        slots = grid[rank, hot_slots:]
        flat[slots] = spread(rest_group + (rank <= rest_extra), slots.numel())
    flat[grid[0, 1:]] = spread(hot - int(rows[0, 0]), local - 1)
    return flat


def profile_routes(bs, local, seed, profile, rank=0):
    """Expert ids of the `bs` tokens of `rank`, for one slice of the table of the paradigm.

    Every rank builds the whole load and keeps its own tokens, so all ranks agree without
    exchanging the routes. The seed only decides which rank owns which token; the row counts of
    the slots do not depend on it.
    """
    generator = torch.Generator().manual_seed(seed)
    tokens = RANKS * bs
    remaining = slot_targets(local, tokens * TOPK, profile)
    ids = torch.empty((tokens, TOPK), dtype=torch.int32)
    for token in torch.randperm(tokens, generator=generator).tolist():
        chosen = []
        for _ in range(TOPK):
            demand = remaining.clone()
            if chosen:
                demand[torch.tensor(chosen)] = -(10 ** 9)
            slot = int(demand.argmax())
            remaining[slot] -= 1
            chosen.append(slot)
        ids[token] = torch.tensor(chosen, dtype=torch.int32)
    return ids[rank * bs:(rank + 1) * bs]


def p99_routes(bs, local, seed, rank=0):
    """The P99 slice: peak-to-average 1.7."""
    return profile_routes(bs, local, seed, P99, rank)


def p90_routes(bs, local, seed, rank=0):
    """The P90 slice: peak-to-average 1.475."""
    return profile_routes(bs, local, seed, P90, rank)


def route_profile(ids, local):
    """The three ratios of the routes of every rank, `ids` shaped [ranks, tokens, 8]. A rank without
    rows has no hottest slot, so its share is left out instead of becoming a NaN."""
    counts = torch.bincount(ids.flatten().long().clamp_min(0), minlength=RANKS * local).double()
    per_rank = counts.view(RANKS, local).sum(1)
    top = int(round(0.2 * counts.numel()))
    ordered = counts.sort(descending=True).values
    hottest = counts.view(RANKS, local).max(1).values[per_rank > 0] / per_rank[per_rank > 0]
    return {
        "rows_per_rank": [int(rows) for rows in per_rank.tolist()],
        "peak_to_average": (per_rank.max() / per_rank.mean()).item(),
        "hottest_slot_share": hottest.max().item(),
        "top_fifth_share": (ordered[:top].sum() / counts.sum()).item(),
    }
