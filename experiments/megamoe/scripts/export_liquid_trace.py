"""Export rank-local Perfetto and interactive HTML timelines from EP16 timer dumps."""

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


def decode_gmm(events, stage, lane, rec, tasks):
    """Split a scalar issue interval at the measured Cube wait, including empty experts."""
    start, stop, count = map(int, rec[:3])
    cube = lane < 28
    track = "Cube" if cube else "Vector"
    number = lane if cube else lane - 28
    block = lane if cube else number // 2
    if not cube and not rec[191]:
        events.append((stage, track, number, "Weight producer", start, stop))
        return
    if count != len(range(block, tasks, 28)) or not 0 <= count <= 185:
        raise ValueError(f"Bad tile count in {stage} on {track} {number}")
    waits = []
    if rec[190]:
        if stage != "GMM2" or rec[190] != 8:
            raise ValueError(f"Invalid activation count on {track} {number}")
        if cube:
            for part in range(8):
                wait, ready = map(int, rec[174 + 2 * part:176 + 2 * part])
                waits.append((wait, ready, f"Wait SwiGLU {part}"))
    elif rec[188] or rec[189]:
        if not cube or stage != "GMM1":
            raise ValueError(f"Unexpected gather wait in {stage} on {track} {number}")
        if rec[186]:
            waits.append((int(rec[186]), int(rec[187]), "Wait for middle gather"))
        waits.append((int(rec[188]), int(rec[189]), "Wait for tail gather"))
    pending = iter(waits)
    interval = next(pending, None)
    for i in range(count + 1):
        end = int(rec[3 + i]) if i < count else stop
        task = block + 28 * i
        label = f"Issue {task}" if cube else f"Dequant {task}"
        if i == count:
            label = "Drain" if count else "Empty block"
        while interval and (interval[0] < end or (i == count and interval[0] == end)):
            wait, ready, reason = interval
            if not start <= wait <= ready <= end:
                raise ValueError(f"{reason} crosses issue on Cube {number}")
            if start < wait:
                events.append((stage, track, number, label, start, wait))
            events.append((stage, track, number, reason, wait, ready))
            start = ready
            interval = next(pending, None)
        if not start <= end <= stop:
            raise ValueError(f"Non-monotonic marks in {stage} on {track} {number}")
        events.append((stage, track, number, label, start, end))
        start = end
    if interval:
        raise ValueError(f"Wait outside {stage} on Cube {number}")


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
    activation = raw[STAGES.index("SwiGLU quant")]
    parts = int(activation[0, 2])
    if parts and (parts != 8 or not np.all(activation[:28, 2] == parts)):
        raise ValueError(f"{path}: inconsistent activation partition count")
    split_dispatch = bool(raw[STAGES.index("Dispatch"), :15, 6].any())
    fused_down = bool(raw[STAGES.index("GMM2"), 0, 190])
    return_quant = raw[STAGES.index("Return quant")]
    return_parts = raw[STAGES.index("Return"), :15, 5]
    early_return = bool(return_quant[56:, 0].any())
    pipelined = bool(return_parts.any())
    # The launch after MIX takes one to four parts, by the rows the epilogue left.
    if early_return and (not fused_down or not 1 <= return_parts[0] <= 4):
        raise ValueError(f"{path}: invalid FC2 return pipeline")
    if pipelined and (return_parts[0] < 1 or not np.all(return_parts == return_parts[0])):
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
        if stage == "Gather" and not records[:, 0].any():
            # Short batches gather inside the map kernel, which carries no Gather markers.
            continue
        if stage == "Gather" and not records[28:, 0].any():
            # The map kernel gathers before MIX; only the AIV1 of MIX marks this stage.
            lanes = 28
        if early_return and stage == "Return quant":
            lanes = 84
        mask = np.arange(len(records)) < lanes
        if (parts and stage == "GMM1") or (fused_down and stage == "GMM2"):
            mask[29::2] = False  # AIV1 is the epilogue consumer.
        if parts and stage == "SwiGLU quant":
            mask[28:] = False
        active = records[mask]
        if (active[:, 0] <= 0).any() or (active[:, 1] < active[:, 0]).any() or records[~mask].any():
            raise ValueError(f"{path}: missing or invalid lanes in {stage}")
        bounds[stage] = (int(active[:, 0].min()), int(active[:, 1].max()))
        for lane in np.flatnonzero(mask).tolist():
            rec = records[lane]
            start, stop = map(int, rec[:2])
            if stage in TRANSFERS:
                peer = lane + int(lane >= rank)
                ticks = [start, *map(int, rec[2:5]), stop]
                names = ("Reuse" if stage == "Dispatch" else "Setup", "Submit", "Quiet", "Handshake")
                if stage == "Dispatch" and split_dispatch:
                    names = ("Reuse", "Submit", "Wait head", "Exit")
                    if rec[9]:
                        head_rows, tail_rows = map(int, rec[15:17])
                        ticks = [start, int(rec[2]), *map(int, rec[9:15]), *map(int, rec[3:5]), stop]
                        names = ("Epoch", "Read prefix", "Submit prefix", "Submit scales",
                                 f"Submit head ({head_rows} rows)", "Head signal", "Tail posted", "Tail signal",
                                 "Wait head", "Exit")
                        if rec[23]:
                            # 23: the middle cut and its signal are posted.
                            ticks = [*ticks[:7], int(rec[23]), *ticks[7:]]
                            names = (*names[:6], "Middle posted", *names[6:])
                        if rec[14] > stop:
                            # The tails leave in the launch after the dispatch launch.
                            ticks = [*ticks[:8], ticks[9], ticks[10], ticks[11], int(rec[14])]
                            names = (*names[:8], "Wait head", "Exit", "Tail posted (next launch)")
                    # The AIV1 owner of this peer waits for the middle cut (6 -> 8) and the
                    # tail (19 -> 21), then drains the queue (17 -> 18).
                    waits = []
                    if rec[6] and rec[8] > rec[6]:
                        waits.append(("Wait middle", int(rec[6]), int(rec[8])))
                    if rec[17] and rec[18] > rec[17]:
                        waits.append(("Quiet", int(rec[17]), int(rec[18])))
                    ends = [right for _, _, right in waits]
                    if any(right < left for _, left, right in waits) or ends != sorted(ends):
                        raise ValueError(f"{path}: invalid waits on peer {peer}: {waits}")
                    for label, left, right in waits:
                        events.append((stage, "Peer", peer, label, left, right))
                        events.append((stage, "Vector", 2 * lane + 1, f"{label} · peer {peer}", left, right))
                if stage == "Return" and pipelined:
                    names = ("First cut", "Remaining cuts", "Quiet", "Handshake")
                    if rec[8]:
                        ticks.insert(3, int(rec[8]))
                        names = ("First cut", "Remaining cuts", "Submit return signal", "Quiet", "Wait return")
                    quant_start, quant_end = return_quant[lane, :2]
                    if not quant_start <= start <= quant_end <= rec[3]:
                        raise ValueError(f"{path}: return cuts outside owner scope on peer {peer}")
                if ticks != sorted(ticks):
                    raise ValueError(f"{path}: non-monotonic peer {peer} in {stage}")
                for label, left, right in zip(names, ticks[:-1], ticks[1:], strict=True):
                    if stage == "Return" and label == "Quiet" and return_quant[lane, 2] and not rec[8]:
                        submitted = int(rec[6]) or right
                        if not left <= submitted <= right:
                            raise ValueError(f"{path}: invalid scale submission on peer {peer}")
                        for track, number in (("Peer", peer), ("Vector", lane)):
                            name = "Submit scales" if rec[6] else "Empty transfer"
                            events.append((stage, track, number, name, left, submitted))
                        left = submitted
                    events.append((stage, "Peer", peer, label, left, right))
                    # Cut submission interleaves with quantization on the same AIV.
                    # Its coarse peer envelope would double-count those intervals.
                    if label not in ("First cut", "Remaining cuts"):
                        events.append((stage, "Vector", lane, f"{label} · peer {peer}", left, right))
            elif stage in GMM:
                decode_gmm(events, stage, lane, rec, tasks[stage])
            elif stage == "SwiGLU quant" and parts:
                vector = 2 * lane + 1
                for part in range(parts):
                    begin, end = map(int, rec[3 + 2 * part:5 + 2 * part])
                    fix = int(rec[20 + part])
                    if not start <= (fix or begin) <= begin <= end <= stop:
                        raise ValueError(f"{path}: invalid activation part {part} on AIV1 {lane}")
                    if fix:
                        events.append((stage, "Vector", vector, "Wait FIX", start, fix))
                        events.append((stage, "Vector", vector, "Wait all blocks", fix, begin))
                    else:
                        events.append((stage, "Vector", vector, "Wait FIX + sync", start, begin))
                    label = f"Part {part}" if not fix or rec[28 + part] else "Empty part"
                    events.append((stage, "Vector", vector, label, begin, end))
                    start = end
            elif stage == "Return quant" and lane >= 56:
                worker = lane - 56
                vector = worker * 2 + 1
                ready, done, send, rows = map(int, rec[2:6])
                if rows == 0 and done == 0:
                    # The epilogue stopped at its first decision because the
                    # Cube was already idle; the launch after MIX returns all
                    # rows. Only the wait for the FC2 FIX flags is marked.
                    if not start <= ready <= stop:
                        raise ValueError(f"{path}: invalid FC2 head on AIV1 {worker}")
                    events.append((stage, "Vector", vector, "Wait FC2 FIX + sync", start, ready))
                    events.append((stage, "Vector", vector, "Empty epilogue", ready, stop))
                    continue
                if not start <= ready <= done <= stop or rows < 0:
                    raise ValueError(f"{path}: invalid FC2 head on AIV1 {worker}")
                events.append((stage, "Vector", vector, "Wait FC2 FIX + sync", start, ready))
                label = "Part 0" if rows else "Empty part"
                events.append((stage, "Vector", vector, label, ready, done))
                if worker < 15:
                    if not done <= send <= stop:
                        raise ValueError(f"{path}: invalid early PUT on AIV1 {worker}")
                    peer = worker + int(worker >= rank)
                    events.append((stage, "Vector", vector, "Wait head quant", done, send))
                    events.append(("Return", "Vector", vector, f"Submit cut 0 · peer {peer}", send, stop))
                    events.append(("Return", "Peer", peer, "Submit cut 0", send, stop))
            elif stage == "Return quant" and rec[2]:
                if rec[2] != return_parts[0] or not 1 <= rec[2] <= 8:
                    raise ValueError(f"{path}: invalid quantization cuts on AIV {lane}")
                for part in range(int(rec[2])):
                    mark = 3 + 5 * part
                    cut = part + int(early_return)
                    begin, end, ready, sent, rows = map(int, rec[mark:mark + 5])
                    if not start <= begin <= end <= ready <= sent <= stop or rows < 0:
                        raise ValueError(f"{path}: invalid return part {part} on AIV {lane}")
                    label = f"Part {cut}" if rows else "Empty part"
                    events.append((stage, "Vector", lane, label, begin, end))
                    events.append((stage, "Vector", lane, "Wait SyncAll", end, ready))
                    start = sent
                    if lane < 15:
                        peer = lane + int(lane >= rank)
                        scale_end, scale_start = map(int, raw[STAGES.index("Return"), lane, 6:8])
                        if scale_start and ready <= scale_start <= sent:
                            if not scale_start <= scale_end <= sent:
                                raise ValueError(f"{path}: invalid scale submission on peer {peer}")
                            events.append(("Return", "Vector", lane, f"Submit scales · peer {peer}",
                                           scale_start, scale_end))
                            events.append(("Return", "Vector", lane, "Exit", scale_end, sent))
                            sent = scale_start
                        events.append(("Return", "Vector", lane, f"Submit cut {cut} · peer {peer}", ready, sent))
            else:
                events.append((stage, "Vector", lane, "Scope", start, stop))
                if stage == "Gather" and split_dispatch and lane < 28:
                    begin, end, entered = map(int, rec[2:5])
                    if not stop <= begin <= end <= activation[lane, 0]:
                        raise ValueError(f"{path}: invalid tail gather on AIV1 {lane}")
                    vector = 2 * lane + 1
                    if entered:
                        waiting = int(raw[STAGES.index("Dispatch"), lane, 8]) if lane < 15 else entered
                        if not entered <= waiting <= begin:
                            raise ValueError(f"{path}: invalid peer wait on AIV1 {lane}")
                        events.append((stage, "Vector", vector, "Wait peers", waiting, begin))
                    if rec[5]:
                        middle = int(rec[5])
                        if not begin <= middle <= end:
                            raise ValueError(f"{path}: invalid middle gather on AIV1 {lane}")
                        events.append((stage, "Vector", vector, "Middle", begin, middle))
                        begin = middle
                    # With the middle cut, the tail signal is awaited between the two gathers.
                    waiting = [int(raw[STAGES.index("Dispatch"), lane, k]) for k in (19, 21)] if lane < 15 else [0, 0]
                    if waiting[0] and begin <= waiting[0] <= waiting[1] <= end:
                        events.append((stage, "Vector", vector, "Wait tail", waiting[0], waiting[1]))
                        begin = waiting[1]
                    events.append((stage, "Vector", vector, "Tail", begin, end))
    if fused_down:
        # Attribute the overlap to FC2 from its first Cube entry. Per-lane
        # records preserve the earlier dequant and any unfinished FC1 work.
        boundary = int(raw[STAGES.index("GMM2"), :28, 0].min())
        up_end = bounds["GMM1"][1]
        down_end = max(bounds["GMM2"][1], up_end, int(activation[:, 1].max()))
        bounds["GMM1"] = (bounds["GMM1"][0], boundary)
        bounds["SwiGLU quant"] = (boundary, boundary)
        bounds["GMM2"] = (boundary, down_end)
    elif parts:
        # The additive summary counts only the exposed epilogue tail.
        # Vector tracks retain each part's actual timestamps including overlap.
        begin, end = bounds["SwiGLU quant"]
        bounds["SwiGLU quant"] = (max(begin, bounds["GMM1"][1]), max(end, bounds["GMM1"][1]))
    if pipelined:
        # Charge overlapped work to the producer once. The Return window
        # is the residual drain. Peer tracks retain the actual overlap.
        begin, end = bounds["Return quant"]
        if early_return:
            # The head runs inside MIX. Only the three remaining cuts
            # contribute to the standalone Return quant window.
            begin = int(return_quant[:56, 0].min())
            if int(return_quant[56:, 1].max()) > begin:
                raise ValueError(f"{path}: return head crosses the MIX boundary")
        drain = max(end, int(raw[STAGES.index("Return"), :15, 3].max()))
        bounds["Return quant"] = (begin, drain)
        bounds["Return"] = (drain, max(drain, bounds["Return"][1]))
    if bounds["Dispatch"][0] < bounds["Pack"][1]:
        # One launch routes, quantizes and dispatches a batch of one token per
        # rank. The three windows tile the launch: routing ends at the first
        # quantization, the quantization at the median handshake start, and
        # the rest is the wait for the peers. Lanes keep their actual scopes.
        pack = raw[STAGES.index("Pack"), :16]
        dispatch = raw[STAGES.index("Dispatch"), :15]
        routing = int(pack[pack[:, 1] > pack[:, 0], 0].min())
        sending = max(routing, int(np.median(dispatch[:, 0])))
        bounds["Route"] = (bounds["Route"][0], routing)
        bounds["Pack"] = (routing, sending)
        bounds["Dispatch"] = (sending, max(sending, bounds["Dispatch"][1]))
    windows = {}
    stages = list(bounds)
    for index, stage in enumerate(stages):
        begin, last = bounds[stage]
        following = bounds[stages[index + 1]][0] if index + 1 < len(stages) else last
        if following < last:
            raise ValueError(f"{path}: inconsistent stage order at {stage}")
        windows[stage] = (begin, following)
    return windows, events


ENGINE_KINDS = ("AIC", "AIV0", "AIV1")
COLORS = {
    "compute": "good", "dequant": "rail_animation", "transfer": "rail_response",
    "wait": "thread_state_iowait", "drain": "thread_state_runnable", "gap": "thread_state_uninterruptible",
    "scope": "generic_work", "empty": "grey", "window": "generic_work",
}


def activity(stage, label):
    if label.startswith("Empty"):
        return "empty"
    if label.startswith(("Wait", "Quiet", "Reuse", "Handshake")):
        return "wait"
    if label == "Drain":
        return "drain"
    if label.startswith("Dequant") or label == "Weight producer":
        return "dequant"
    if label.startswith(("Issue", "Part")):
        return "compute"
    if label.startswith("Submit") or stage == "Gather":
        return "transfer"
    return "scope"


def engine_lanes(windows, events):
    """Match native MegaMoE block order, filling gaps only outside observed intervals."""
    lanes = [[] for _ in range(84)]
    for stage, track, lane, label, start, stop in events:
        if track == "Peer":
            continue
        engine = lane * 3 if track == "Cube" else (lane // 2) * 3 + 1 + lane % 2
        lanes[engine].append((start, stop, stage, label, activity(stage, label)))
    for engine, intervals in enumerate(lanes):
        cursor = windows["Route"][0]
        last = windows["Combine"][1]
        for start, stop, stage, label, state in sorted(intervals):
            if not windows["Route"][0] <= stop <= last:
                raise ValueError(f"Out-of-order interval on engine {engine} at {stage} / {label}")
            if stop <= cursor:
                # The helper blocks of the one-token dispatch close their empty
                # Pack scope inside the Route scope; it adds nothing to the lane.
                continue
            start = max(start, cursor)
            if start > cursor:
                yield engine, cursor, start, "Gap", "Idle / unmarked", "gap"
            if stop > start:
                yield engine, start, stop, stage, label, state
            cursor = stop
        if cursor < last:
            yield engine, cursor, last, "Gap", "Idle / unmarked", "gap"


def core_breakdown(windows, events):
    """Partition each wall-clock window by observed activity, even when stages overlap."""
    totals = {(stage, engine): dict.fromkeys(COLORS, 0) for stage in windows for engine in range(84)}
    for engine, start, end, _, _, state in engine_lanes(windows, events):
        for stage, (left, right) in windows.items():
            overlap = min(end, right) - max(start, left)
            if overlap > 0:
                totals[stage, engine][state] += overlap
    for (stage, engine), times in totals.items():
        block, kind = divmod(engine, 3)
        yield stage, block, ENGINE_KINDS[kind], *(times[key] / CYCLES_PER_US for key in COLORS if key != "window")


def perfetto(path, selected, first_rank=0):
    """Emit separate logical engine and peer tracks using rank-local clocks."""
    records = []
    for rank, (windows, events) in enumerate(selected, start=first_rank):
        origin = windows["Route"][0]
        pid = rank + 1
        records.append(dict(ph="M", name="process_name", pid=pid, tid=0,
                            args={"name": f"Rank {rank:02d} / local time"}))

        def track(tid, name):
            records.append(dict(ph="M", name="thread_name", pid=pid, tid=tid, args={"name": name}))
            records.append(dict(ph="M", name="thread_sort_index", pid=pid, tid=tid, args={"sort_index": tid}))

        def add(tid, stage, label, begin, end, state):
            name = label if state == "gap" else f"{stage} / {label}"
            records.append(dict(ph="X", cat=state, cname=COLORS[state], name=name, pid=pid, tid=tid,
                                ts=(begin - origin) / CYCLES_PER_US, dur=(end - begin) / CYCLES_PER_US,
                                args=dict(stage=stage, start_tick=str(begin), end_tick=str(end))))

        track(1, "Stage windows / exposed tail only")
        for stage, (start, stop) in windows.items():
            add(1, stage, "Window", start, stop, "window")
        for engine in range(84):
            block, kind = divmod(engine, 3)
            track(2 + engine, f"block {block:02d} {ENGINE_KINDS[kind]}")
        for engine, start, stop, stage, label, state in engine_lanes(windows, events):
            add(2 + engine, stage, label, start, stop, state)
        for peer in range(16):
            if peer != rank:
                track(86 + peer, f"Peer {peer:02d}")
        for stage, kind, lane, label, start, stop in events:
            if kind == "Peer":
                add(86 + lane, stage, label, start, stop, activity(stage, label))
    metadata = dict(clock="Rank-local start, unsynchronized across ranks", cycles_per_us=CYCLES_PER_US,
                    engines="Logical block lanes. AIV-only launches use lane // 2 and lane % 2.",
                    gap="No recorded work on this logical lane. Hardware may still be executing queued work.",
                    issue="Scalar submission intervals can include pipeline stalls. Scopes can contain internal waits.")
    path.write_text(json.dumps(dict(traceEvents=records, displayTimeUnit="ns", metadata=metadata),
                               separators=(",", ":")) + "\n")


def snapshot(title, selected, critical, first_rank=0, timings=None):
    labels = {}
    ranks = []
    for rank, (windows, events) in enumerate(selected, start=first_rank):
        origin = windows["Route"][0]

        def us(cycle):
            return (cycle - origin) / CYCLES_PER_US

        lanes = [[] for _ in range(84)]
        for engine, start, end, stage, label, state in engine_lanes(windows, events):
            index = labels.setdefault((stage, label, state), len(labels))
            lanes[engine].append((us(start), us(end), index))
        stages = [(stage, us(a), us(b)) for stage, (a, b) in windows.items()]
        span = us(windows["Combine"][1])
        row = dict(rank=rank, lanes=lanes, windows=stages, span=span)
        if timings is not None:
            row["event"] = timings[rank]
        ranks.append(row)
    return dict(title=title, ranks=ranks, labels=list(labels), critical=critical)


def write_html(path, views):
    template = Path(__file__).with_name("liquid_trace.html").read_text(encoding="utf-8")
    encoded = json.dumps(views, separators=(",", ":")).replace("<", "\\u003c")
    path.write_text(template.replace("/*TRACE_DATA*/", encoded), encoding="utf-8")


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
    views = []
    with (
        (directory / "cycles.csv").open("w", newline="") as csv_file,
        (directory / "snapshots.csv").open("w", newline="") as snapshot_file,
        (directory / "core_windows.csv").open("w", newline="") as core_file,
    ):
        writer = csv.writer(csv_file)
        writer.writerow(["window", "rank", "stage", "track", "lane", "event", "start_cycle", "end_cycle"])
        snapshots = csv.writer(snapshot_file)
        cores = csv.writer(core_file)
        cores.writerow(["window", "rank", "stage_window", "block", "engine",
                        *(f"{key}_us" for key in COLORS if key != "window")])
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
                cores.writerows((index, rank, *row) for row in core_breakdown(windows, events))
                durations = {s: (end - start) / CYCLES_PER_US for s, (start, end) in windows.items()}
                span = (windows["Combine"][1] - windows["Route"][0]) / CYCLES_PER_US
                event = data["windows"][index]["per_rank_us"][rank][-1]
                snapshots.writerow([index, rank, event, span, event - span, *durations.values()])
                if rank == slow_rank:
                    critical.append(durations)
                selected.append((windows, events))
            window_us = data["windows"][index]["rank_max_us"][-1]
            title = f"{data['case']} · BS{data['bs']} · W{index:02d} · {window_us:.1f} µs"
            timings = [times[-1] for times in data["windows"][index]["per_rank_us"]]
            views.append(snapshot(title, selected, slow_rank, timings=timings))
            if index == chosen:
                perfetto(directory / "pipeline.json", selected)
            elif index == longest:
                perfetto(directory / "longest-snapshot.json", selected)
    write_html(directory / "pipeline.html", views)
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
        selected = [decode(args.source, None, None, args.rank)]
        perfetto(output, selected, first_rank=args.rank)
        view = snapshot(args.source.stem, selected, args.rank, first_rank=args.rank)
        write_html(output.with_suffix(".html"), [view])
        print(output)
    else:
        parser.error("Pass a benchmark directory, or a timer file with --rank")
