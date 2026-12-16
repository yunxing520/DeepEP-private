"""Event statistics for full EP16 forwards (phase one v10, section 11.2)."""

from math import isfinite
from statistics import median, quantiles

WORLD = 16
ROUNDS = 30


def summarize_arm(per_rank):
    if set(per_rank) != set(range(WORLD)):
        raise ValueError("Expected one sample sequence for each of the 16 ranks")
    if any(len(samples) != ROUNDS for samples in per_rank.values()):
        raise ValueError("Expected 30 samples per rank")
    if any(type(s) not in (int, float) or not isfinite(s) or s <= 0
           for samples in per_rank.values() for s in samples):
        raise ValueError("Expected positive finite event durations in microseconds")
    rounds = list(zip(*(per_rank[rank] for rank in range(WORLD)), strict=True))
    maxima = [max(samples) for samples in rounds]
    # Keep ties rather than attributing equal device timestamps to the first rank.
    slowest = [[r for r, value in enumerate(samples) if value == maximum]
               for samples, maximum in zip(rounds, maxima, strict=True)]
    first = ROUNDS // 2
    tail = maxima[first:]
    slowest_counts = [0] * WORLD
    for ranks in slowest[first:]:
        for rank in ranks:
            slowest_counts[rank] += 1
    return {
        "p50_us": median(tail),
        "p95_us": quantiles(tail, n=100, method="inclusive")[94],
        "per_round_rank_max_us": maxima,
        "per_round_slowest_ranks": slowest,
        "tail_slowest_rank_counts": slowest_counts,
        "first_selected_iteration": first,
    }


def summarize_abba(arms, *, target=0.98):
    a1, b1, b2, a2 = arms
    r50, r95 = (max(b1[m] / a1[m], b2[m] / a2[m]) for m in ("p50_us", "p95_us"))
    drift = abs(a1["p50_us"] - a2["p50_us"]) / min(a1["p50_us"], a2["p50_us"])
    return {
        "r50": r50,
        "r95": r95,
        "drift": drift,
        "p50_ratio_target": target,
        "passes_timing": r50 <= target and r95 <= 1.01 and 1.0 - r50 > drift,
    }


METRIC = "same_stream_complete_forward_event_us"
HISTORICAL_P50 = {("case3", 448): 291.42, ("case3", 512): 295.06,
                  ("case4", 448): 333.90, ("case4", 512): 348.27}
ABBA_SESSION = "single_torchrun_abba"
_PAIRS = {("fp", "urma"), ("fp", "urma_fused_reduce"), ("urma", "urma_fused_reduce")}
_GATE_PAIRS = {
    ("urma", "urma_gate_pack"), ("urma_gate_pack", "urma_gate_tile"),
    ("urma_gate_tile", "urma_gate_tile_prefetch"), ("urma_gate_tile", "urma_gate_tile_prefetch_a"),
    ("urma_gate_tile", "urma_gate_tile_rotate_k"), ("urma_gate_tile", "urma_gate_tile_cache_fc1"),
    ("urma_gate_tile", "urma_gate_small_route"), ("urma_gate_tile", "urma_gate_packet"),
    ("urma_gate_tile", "urma_gate_direct_return"), ("urma_gate_direct_return", "urma_gate_vector_return"),
    ("urma_gate_vector_return", "urma_gate_vector_return_cast"),
    ("urma_gate_vector_return", "urma_gate_vector_return_mte"),
    ("urma_gate_vector_return", "urma_gate_vector_roundtrip"),
    ("urma_gate_direct_return", "urma_gate_vector_combine"),
}


def valid_pair(a, b, *, gate):
    pair = (a, b)
    return pair in _PAIRS or (gate and pair in _GATE_PAIRS)


def compare_runs(paths):
    """Score a complete ABBA set with identical inputs and timing conditions."""
    import json
    from pathlib import Path

    def load(path):
        if not path.is_file():
            raise ValueError(f"Missing benchmark record: {path}")
        return json.loads(path.read_text())

    dirs = [Path(p).resolve() for p in paths]
    if len(dirs) != 4 or len(set(dirs)) != 4:
        raise ValueError("Supply four distinct directories in A1 B1 B2 A2 order")
    rows = [[path / f"rank_{rank:02d}" for rank in range(WORLD)] for path in dirs]
    manifests = [[load(p / "manifest.json") for p in arm] for arm in rows]
    expected = manifests[0][0]["compare"]
    if expected["metric"] != METRIC:
        raise ValueError("Expected events around the full forward")
    schedules = [arm[0]["schedule"] for arm in manifests]
    a, b, b2, a2 = schedules
    if not valid_pair(a, b, gate=expected.get("input_quantization") == "gate_in_graph") or (a2, b2) != (a, b):
        raise ValueError(f"Invalid ABBA schedule order: {schedules}")
    session = expected.get("launch_mode") == ABBA_SESSION
    session_id = manifests[0][0].get("session_id")
    if session and (a == "fp" or not session_id):
        raise ValueError("Expected a single integer ABBA session")
    endpoints = [arm[0].get("shmem_endpoint") for arm in manifests] if session else []
    if session and (None in endpoints or len(set(endpoints)) != 4):
        raise ValueError("Expected one distinct SHMEM endpoint per ABBA session arm")
    for index, (arm, arm_dir, schedule) in enumerate(zip(manifests, rows, schedules, strict=True), 1):
        for rank, (record, p) in enumerate(zip(arm, arm_dir, strict=True)):
            if load(p / "completed.json") != {"rank": rank, "success": True}:
                raise ValueError(f"Arm did not complete: {p}")
            if record["rank"] != rank or record["compare"] != expected or record["schedule"] != schedule:
                raise ValueError(f"Invalid or incomparable manifest: {p}")
            if session and (record.get("session_id") != session_id or record.get("session_arm") != index
                            or record.get("shmem_endpoint") != endpoints[index - 1]):
                raise ValueError(f"Invalid session identity or arm order: {p}")
    for i, j in ((0, 3), (1, 2)):
        if any((x["weight_sha256"], x["kernel_sha256"]) != (y["weight_sha256"], y["kernel_sha256"])
               for x, y in zip(manifests[i], manifests[j], strict=True)):
            raise ValueError("Weights or loaded kernel changed between repetitions")
    if a != "fp" and any(x["weight_sha256"] != y["weight_sha256"]
                         for x, y in zip(manifests[0], manifests[1], strict=True)):
        raise ValueError("Integer arms must use identical packed weight and Smooth data")

    points = []
    for bs in expected["batches"]:
        arms = [[load(p / f"bs_{bs}.json") for p in arm] for arm in rows]
        identity = ("input_sha256", "route_sha256", "route_weights_sha256")
        for rank, records in enumerate(zip(*arms, strict=True)):
            for record in records:
                if (record["rank"] != rank or record["bs"] != bs
                        or any(record[k] != records[0][k] for k in identity)):
                    raise ValueError(f"Invalid or incomparable samples at BS={bs} rank={rank}")
            outputs = [r["output_sha256"] for r in records]
            if outputs[0] != outputs[3] or outputs[1] != outputs[2] or (a != "fp" and len(set(outputs)) != 1):
                raise ValueError(f"Numerical mismatch at BS={bs} rank={rank}")
        summaries = [summarize_arm({r["rank"]: r["samples_us"] for r in arm}) for arm in arms]
        historical = HISTORICAL_P50.get((expected["case"], bs))
        paired = summarize_abba(summaries, target=0.50 if a == "fp" else 0.98)
        points.append(dict(
            bs=bs, arms=summaries, historical_p50_target_us=historical,
            within_historical_p50_target=None if historical is None else
            max(summaries[i]["p50_us"] for i in (1, 2)) <= historical,
            **paired,
        ))
    return {
        "configuration": expected,
        "arms": [{"directory": str(p), "schedule": s} for p, s in zip(dirs, schedules, strict=True)],
        "points": points,
        # A synthetic ABBA set cannot establish checkpoint acceptance.
        "phase1_accepted": False,
    }


def main():
    import argparse
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser(description="Read a complete EP16 ABBA set")
    parser.add_argument("arms", nargs=4, type=Path, metavar="ARM")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    report = compare_runs(args.arms)
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
