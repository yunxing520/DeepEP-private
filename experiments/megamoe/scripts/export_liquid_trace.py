"""Export an EP16 benchmark directory or a single int8_int4_mega_moe timer dump."""

import argparse
import csv
import json
from pathlib import Path
import statistics

import numpy as np


STAGES = (
    "Route", "Input quant", "Pack", "Dispatch", "Map", "Gather",
    "GMM1", "SwiGLU quant", "GMM2", "Return quant", "Return", "Combine",
)
TRANSFERS = ("Dispatch", "Return")
GMM = ("GMM1", "GMM2")
CYCLES_PER_US = 1000


def decode(path, case, bs, rank):
    """A standalone dump can contain arbitrary routes. The benchmark has known tile counts."""
    if path.stat().st_size != len(STAGES) * 84 * 192 * 8:
        raise ValueError(f"{path}: unexpected timer buffer size")
    raw = np.fromfile(path, dtype="<i8").reshape(len(STAGES), 84, 192)
    if case is not None:
        local, first, second = {"case3": (24, 10, 15), "case4": (40, 12, 16)}[case]
        tasks = {"GMM1": first * min(local, bs * 8), "GMM2": second * min(local, bs * 8)}
    else:
        # Actual device counts include split M tiles and skip empty experts.
        tasks = {stage: sum(map(int, raw[STAGES.index(stage), :28, 2])) for stage in GMM}
    events = []
    bounds = {}
    return_parts = raw[STAGES.index("Return"), :15, 5]
    pipelined = bool(return_parts.any())
    if pipelined and (return_parts[0] < 2 or not np.all(return_parts == return_parts[0])):
        raise ValueError(f"{path}: inconsistent return partition count")
    for stage, records in zip(STAGES, raw, strict=True):
        if stage == "Input quant":
            present = records.any()
            # Older short-batch graphs quantized before packing. Current
            # graphs fuse these operations for both supported batch ranges.
            if bs is not None and bs > 10 and present:
                raise ValueError(f"{path}: input quantization markers do not match the fixture")
            if not present:
                continue
        lanes = 15 if stage in TRANSFERS else 84 if stage in GMM else 56
        active = records[:lanes]
        if (active[:, 0] <= 0).any() or (active[:, 1] < active[:, 0]).any() or records[lanes:].any():
            raise ValueError(f"{path}: missing or invalid lanes in {stage}")
        bounds[stage] = (int(active[:, 0].min()), int(active[:, 1].max()))
        for lane, rec in enumerate(active):
            start, stop = map(int, rec[:2])
            if stage in TRANSFERS:
                peer = lane + int(lane >= rank)
                names = ("Reuse" if stage == "Dispatch" else "Setup", "Submit", "Quiet", "Handshake")
                if stage == "Return" and pipelined:
                    names = ("First cut", "Remaining cuts", "Quiet", "Handshake")
                    quant_start, quant_end = raw[STAGES.index("Return quant"), lane, :2]
                    if not quant_start <= start <= quant_end <= rec[3]:
                        raise ValueError(f"{path}: return cuts outside owner scope on peer {peer}")
                ticks = [start, *map(int, rec[2:5]), stop]
                if ticks != sorted(ticks):
                    raise ValueError(f"{path}: non-monotonic peer {peer} in {stage}")
                for i, name in enumerate(names):
                    events.append((stage, "Peer", peer, name, ticks[i], ticks[i + 1]))
            elif stage in GMM and lane < 28:
                count = int(rec[2])
                if not 0 <= count <= len(rec) - 3 or count != len(range(lane, tasks[stage], 28)):
                    raise ValueError(f"{path}: bad tile count in {stage} on Cube {lane}")
                ticks = [start, *map(int, rec[3:3 + count]), stop]
                if ticks != sorted(ticks):
                    raise ValueError(f"{path}: non-monotonic issue marks in {stage}")
                for i in range(count):
                    events.append((stage, "Cube", lane, f"Issue {lane + 28 * i}", ticks[i], ticks[i + 1]))
                events.append((stage, "Cube", lane, "Drain", ticks[-2], stop))
            else:
                vector = lane - 28 if stage in GMM else lane
                label = "Weight producer" if stage in GMM else "Scope"
                events.append((stage, "Vector", vector, label, start, stop))
    if pipelined:
        # Charge overlapped work to the producer once. The Return window
        # is the residual drain. Peer tracks retain the actual overlap.
        begin, end = bounds["Return quant"]
        drain = max(end, int(raw[STAGES.index("Return"), :15, 3].max()))
        bounds["Return quant"] = (begin, drain)
        bounds["Return"] = (drain, bounds["Return"][1])
    windows = {}
    stages = list(bounds)
    for index, stage in enumerate(stages):
        begin, last = bounds[stage]
        following = bounds[stages[index + 1]][0] if index + 1 < len(stages) else last
        if following < last:
            raise ValueError(f"{path}: inconsistent stage order at {stage}")
        windows[stage] = (begin, following)
    return windows, events


def perfetto(path, selected, first_rank=0):
    """Separate tracks for stage windows, tile issues, vector scopes and URMA owners."""
    records = []
    for rank, (windows, events) in enumerate(selected, start=first_rank):
        origin = windows["Route"][0]
        records.append(dict(ph="M", name="process_name", pid=rank + 1, tid=0,
                            args={"name": f"Rank {rank:02d} / local time"}))
        tracks = {}

        def add(name, track, number, begin, end, category):
            tid = {"Window": 1, "Cube": 2, "Vector": 30, "Peer": 86}[track] + number
            if tid not in tracks:
                tracks[tid] = "Stage windows" if track == "Window" else f"{track} {number:02d}"
                records.append(dict(ph="M", name="thread_name", pid=rank + 1,
                                    tid=tid, args={"name": tracks[tid]}))
            records.append(dict(ph="X", cat=category, name=name, pid=rank + 1, tid=tid,
                                ts=(begin - origin) / CYCLES_PER_US, dur=(end - begin) / CYCLES_PER_US))

        for stage, (start, stop) in windows.items():
            add(stage, "Window", 0, start, stop, "Stage including transition")
        for stage, track, lane, name, start, stop in events:
            add(f"{stage} / {name}", track, lane, start, stop, stage)
    metadata = dict(clock="Rank-local start, unsynchronized across ranks", cycles_per_us=CYCLES_PER_US,
                    issue="Intervals between scalar FIX submissions, including waits and control")
    path.write_text(json.dumps(dict(traceEvents=records, metadata=metadata), separators=(",", ":")) + "\n")


def validate_timings(data):
    """Derive paired overhead from device events, independently of the benchmark summary."""
    windows = data["windows"]
    if not windows or len(windows) % 4 or "".join(w["arm"] for w in windows) != "ABBA" * (len(windows) // 4):
        raise ValueError("Expected complete ABBA cycles")
    timings = np.asarray([w["per_rank_us"] for w in windows])
    if timings.shape != (len(windows), 16, data["rounds"]) or not np.isfinite(timings).all() or (timings <= 0).any():
        raise ValueError("Missing or invalid rank timings")
    maxima = timings.max(axis=1)
    if not np.array_equal(maxima, [w["rank_max_us"] for w in windows]):
        raise ValueError("Per-round rank maxima disagree with the recorded events")
    groups = maxima.reshape(-1, 4, data["rounds"])
    baseline = np.median(groups[:, [0, 3]], axis=(1, 2))
    traced = np.median(groups[:, [1, 2]], axis=(1, 2))
    return (100 * (traced / baseline - 1)).tolist()


def export(directory):
    data = json.loads((directory / "samples.json").read_text())
    if data["world"] != 16 or data["clocks_per_us"] != CYCLES_PER_US or data["shape"] != [12, 84, 192]:
        raise ValueError("Unsupported trace layout")
    overhead = validate_timings(data)
    last = []
    for index, window in enumerate(data["windows"]):
        if window["arm"] == "B":
            timings = [times[-1] for times in window["per_rank_us"]]
            last.append((index, int(np.argmax(timings)), max(timings)))
    median = data["statistics_us"]["B"]["p50"]
    chosen, slowest, elapsed = min(last, key=lambda row: abs(row[2] - median))
    longest = max(last, key=lambda row: row[2])[0]
    critical = []
    with (
        (directory / "cycles.csv").open("w", newline="") as csv_file,
        (directory / "snapshots.csv").open("w", newline="") as snapshot_file,
    ):
        writer = csv.writer(csv_file)
        writer.writerow(["window", "rank", "stage", "track", "lane", "event", "start_cycle", "end_cycle"])
        snapshots = csv.writer(snapshot_file)
        stages = None
        for index, slow_rank, _ in last:
            selected = []
            for rank in range(16):
                path = directory / f"window{index:02d}_rank{rank:02d}.bin"
                windows, events = decode(path, data["case"], data["bs"], rank)
                if stages is None:
                    stages = list(windows)
                    snapshots.writerow(["window", "rank", "event_us", "span_us", "outside_markers_us", *stages])
                elif list(windows) != stages:
                    raise ValueError(f"{path}: inconsistent stage layout within one capture")
                writer.writerows((index, rank, *event) for event in events)
                durations = {s: (end - start) / CYCLES_PER_US for s, (start, end) in windows.items()}
                span = (windows["Combine"][1] - windows["Route"][0]) / CYCLES_PER_US
                event = data["windows"][index]["per_rank_us"][rank][-1]
                snapshots.writerow([index, rank, event, span, event - span, *durations.values()])
                if rank == slow_rank:
                    critical.append(durations)
                if index in (chosen, longest):
                    selected.append((windows, events))
            if index == chosen:
                perfetto(directory / "pipeline.json", selected)
            elif index == longest:
                perfetto(directory / "longest-snapshot.json", selected)
    means = {name: statistics.mean(row[name] for row in critical) for name in critical[0]}
    summary = dict(window=chosen, rank=slowest, elapsed_us=elapsed, slowest_snapshots=last,
                   longest_snapshot_window=longest, abba_p50_overhead_percent=overhead,
                   stage_mean_us=means, stage_total_us=sum(means.values()), stage_samples_us=critical)
    (directory / "stages.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="ABBA directory or raw int64 timer file")
    parser.add_argument("--rank", type=int, choices=range(16), help="Local rank for a standalone timer file")
    args = parser.parse_args()
    if args.source.is_dir() and args.rank is None:
        export(args.source)
    elif args.source.is_file() and args.rank is not None:
        output = args.source.with_suffix(".trace.json")
        perfetto(output, [decode(args.source, None, None, args.rank)], first_rank=args.rank)
        print(output)
    else:
        parser.error("Pass a benchmark directory, or a timer file with --rank")
