"""Opt-in EP16 device timeline. Raw ticks are local to their rank and core."""

from __future__ import annotations

from math import isfinite
from statistics import median

from .api import URMA_DIRECT_RETURN_SCHEDULES
from .int4_runtime import uses_vector_combine

WORLD = 16
QP_OWNERS = WORLD - 1
TRACE_METRIC = "diagnostic_device_phases_and_serial_graph_replay"
TRACE_ROUNDS = 8
TRANSFERS = ("dispatch", "returning")


def phase_names(schedule, *, gate, bs=None):
    unpack = schedule != "urma_fused_reduce" and not uses_vector_combine(schedule, bs)
    return (
        *(("gate_quant",) if gate else ()), "route",
        *(("input_quant",) if not gate else ()), "pack", "epoch_barrier",
        "dispatch_send", "dispatch_barrier", "map", "gather",
        "fc1_gmm", "fc1_epilogue", "fc2_gmm", "fc2_epilogue",
        *(("scatter",) if schedule not in URMA_DIRECT_RETURN_SCHEDULES else ()),
        "return_send", "return_barrier", *(("unpack",) if unpack else ()),
        "reduce",
    )


def _uint(value):
    return type(value) is int and value >= 0


def decode_round(phases, marks, peers):
    """Convert local ticks to durations before constructing per-rank records."""
    if len(marks) != len(phases) + 1 or any(not _uint(t) for t in marks):
        raise ValueError("Missing or invalid phase marks")
    cycles = [b - a for a, b in zip(marks[:-1], marks[1:], strict=True)]
    if any(c <= 0 for c in cycles):
        raise ValueError("Phase marks did not increase")
    if set(peers) != set(TRANSFERS) or any(len(rows) != QP_OWNERS for rows in peers.values()):
        raise ValueError("Missing QP records")
    qp = {}
    for direction, rows in peers.items():
        output = []
        for values in rows:
            if len(values) != 4 or any(not _uint(t) for t in values):
                raise ValueError("Missing or invalid QP marks")
            start, submitted, drained, count = values
            if not start <= submitted <= drained:
                raise ValueError("Reversed QP marks")
            output.append([count, submitted - start, drained - submitted])
        qp[direction] = output
    return {"phase_cycles": dict(zip(phases, cycles, strict=True)), "qp": qp}


class PhaseTrace:
    """Stable graph addresses; reset and read only outside the timed replay."""

    def __init__(self, torch, lib, stream, device, schedule, *, gate, bs):
        self.lib = lib
        self.phases = phase_names(schedule, gate=gate, bs=bs)
        self.offsets = {name: i for i, name in enumerate(("start", *self.phases))}
        self.stream = stream
        self.marks = torch.full((len(self.offsets),), -1, dtype=torch.int64, device=device)
        self.peers = torch.full((len(TRANSFERS), QP_OWNERS, 4), -1, dtype=torch.int64, device=device)

    def mark(self, phase):
        self.lib.liquid_trace_mark(self.stream.npu_stream, self.marks.data_ptr(), self.offsets[phase])

    def send(self, stream, base, ends, codes, scales, wire, returning, packet):
        self.lib.liquid_send_traced(stream, base, ends, codes, scales, self.peers.data_ptr(),
                                    *wire, returning, packet)

    def reset(self):
        self.marks.fill_(-1)
        self.peers.fill_(-1)

    def read(self):
        return decode_round(self.phases, self.marks.cpu().tolist(),
                            dict(zip(TRANSFERS, self.peers.cpu().tolist(), strict=True)))


def _longest_qp(rank, records, *, returning):
    candidates = [(owner, counts) for owner, counts in enumerate(records) if counts[0] or not returning]
    longest = max((s + q for _, (_, s, q) in candidates), default=None)
    return [dict(peer=owner + (owner >= rank), rows=rows, submit_cycles=submit, quiet_cycles=quiet)
            for owner, (rows, submit, quiet) in candidates if submit + quiet == longest]


def summarize(per_rank, phases):
    """Attribute phases to the slowest *whole forward* on each measured round."""
    if set(per_rank) != set(range(WORLD)):
        raise ValueError("Expected one profile for each EP16 rank")
    bs = per_rank[0]["bs"]
    rounds = len(per_rank[0]["rounds"])
    if not _uint(bs) or bs == 0 or not phases or rounds == 0:
        raise ValueError("Expected a positive batch and trace rounds")
    for rank, record in per_rank.items():
        if record["rank"] != rank or record["bs"] != bs or len(record["rounds"]) != rounds:
            raise ValueError("Inconsistent rank, batch, or round count")
        for row in record["rounds"]:
            if any(type(row[k]) not in (int, float) or not isfinite(row[k]) or row[k] <= 0
                   for k in ("plain_us", "traced_us")):
                raise ValueError("Elapsed times must be positive and finite")
            durations = row["phase_cycles"]
            if set(durations) != set(phases) or any(not _uint(t) or t == 0 for t in durations.values()):
                raise ValueError("Incomplete or invalid phase durations")
            qp = row["qp"]
            if set(qp) != set(TRANSFERS):
                raise ValueError("Missing QP direction")
            for direction, peers in qp.items():
                if len(peers) != QP_OWNERS or any(len(p) != 3 or not all(map(_uint, p)) or p[0] > bs * 8
                                                for p in peers):
                    raise ValueError("Invalid QP owner records")
                if direction == "returning" and any(count == 0 and quiet != 0 for count, _, quiet in peers):
                    raise ValueError("Quiet recorded for an inactive return owner")

    selected = []
    for i, rows in enumerate(zip(*(per_rank[r]["rounds"] for r in range(WORLD)), strict=True)):
        traced = max(r["traced_us"] for r in rows)
        plain = max(r["plain_us"] for r in rows)
        slowest = []
        for rank, row in enumerate(rows):
            if row["traced_us"] != traced:
                continue
            duration = row["phase_cycles"]
            slowest.append(dict(rank=rank, phase_cycles=duration, phase_total_cycles=sum(duration.values()),
                                longest_qp={d: _longest_qp(rank, row["qp"][d], returning=d == "returning")
                                            for d in TRANSFERS}))
        selected.append(dict(round=i, plain_rank_max_us=plain, traced_rank_max_us=traced, slowest=slowest))

    plain_p50 = median(row["plain_rank_max_us"] for row in selected)
    traced_p50 = median(row["traced_rank_max_us"] for row in selected)
    fractions = {phase: median(
        median(r["phase_cycles"][phase] / r["phase_total_cycles"] for r in row["slowest"])
        for row in selected
    ) for phase in phases}
    return dict(metric=TRACE_METRIC, bs=bs, plain_rank_max_p50_us=plain_p50, traced_rank_max_p50_us=traced_p50,
                marker_overhead_ratio_p50=traced_p50 / plain_p50, slowest_phase_fraction_p50=fractions,
                rounds=selected)


def main():
    import argparse
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    def load(path):
        return json.loads(path.read_text())

    dirs = [args.run / f"rank_{rank:02d}" for rank in range(WORLD)]
    reference = load(dirs[0] / "manifest.json")
    compare = reference["compare"]
    schedule = reference["schedule"]
    kernel_sha = reference["kernel_sha256"]
    trace_sha = reference["trace_kernel_sha256"]
    if compare["metric"] != TRACE_METRIC or compare["rounds"] != TRACE_ROUNDS:
        raise ValueError("Expected a phase trace run")
    for rank, folder in enumerate(dirs):
        manifest = load(folder / "manifest.json")
        if (load(folder / "completed.json") != {"rank": rank, "success": True}
                or manifest["rank"] != rank or manifest["compare"] != compare or manifest["schedule"] != schedule
                or manifest["kernel_sha256"] != kernel_sha or manifest["trace_kernel_sha256"] != trace_sha):
            raise ValueError(f"Incomplete or inconsistent rank {rank}")
    points = []
    for bs in compare["batches"]:
        phases = phase_names(schedule, gate=compare.get("input_quantization") == "gate_in_graph", bs=bs)
        ranks = {rank: load(p / f"bs_{bs}.json") for rank, p in enumerate(dirs)}
        if any(r["bs"] != bs or len(r["rounds"]) != TRACE_ROUNDS for r in ranks.values()):
            raise ValueError(f"Expected all trace rounds at BS{bs}")
        points.append(summarize(ranks, phases))
    with args.output.open("x") as output:
        json.dump(dict(schedule=schedule, compare=compare, kernel_sha256=kernel_sha,
                       trace_kernel_sha256=trace_sha, points=points), output, indent=2, allow_nan=False)
        output.write("\n")


if __name__ == "__main__":
    main()
