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


def decode_wave_gmm(events, stage, track, number, rec, mix_gather, owner, starts):
    # Words 3..172 hold issue ticks. Each of four waves adds start, ready,
    # end and cumulative count. FC1 can pause inside wave 0 for the gather.
    block = number if track == "Cube" else number // 2
    issued = 0
    previous = 0
    for wave in range(4):
        offset = 173 + 4 * wave
        start, ready, end, count = map(int, rec[offset:offset + 4])
        if not previous <= start <= ready <= end or not issued <= count <= rec[2]:
            raise ValueError(f"Invalid {stage} wave {wave} on {track} {number}")
        if track == "Cube" and wave == 0 and stage == "GMM1" and mix_gather:
            events.append((stage, track, number, "Wait head gather", start, ready))
            start = ready
        elif track == "Cube" and (stage == "GMM2" or wave in (1, 2)):
            reason = "SwiGLU" if stage == "GMM2" else "gather"
            events.append((stage, track, number, f"Wait {reason} {wave}", start, ready))
            start = ready
        wait = int(rec[189]) if wave == 0 and stage == "GMM1" and track == "Cube" else 0
        for i in range(issued, count):
            finish = int(rec[3 + i])
            if stage == "GMM1" and owner is None:
                # A sparse FC1 round can split its final tile across two
                # Cubes. Only per-lane issue order survives in this trace.
                task = f"wave {wave} · local tile {i - issued}"
            elif starts is None:
                task = owner + 28 * i
            else:
                task = int(starts[block, wave]) + i - issued
            label = f"Issue {task}" if track == "Cube" else f"Dequant {task}"
            if wait and wait <= finish:
                resume = int(rec[190])
                if not start <= wait <= resume <= finish:
                    raise ValueError(f"Invalid gather wait on Cube {block}")
                events.append((stage, track, number, label, start, wait))
                events.append((stage, track, number, "Wait gather 0", wait, resume))
                start = resume
                wait = 0
            if not start <= finish <= end:
                raise ValueError(f"Invalid {stage} tile {task} on {track} {number}")
            events.append((stage, track, number, label, start, finish))
            start = finish
        if wait:
            raise ValueError(f"Unmatched gather wait on Cube {block}")
        events.append((stage, track, number, "Drain" if count > issued else "Empty wave", start, end))
        previous, issued = end, count
    if issued != rec[2]:
        raise ValueError(f"Missing {stage} tiles on {track} {number}")


def decode_gmm(events, stage, lane, rec, tasks, mix_gather=False, short_mix=False, rotation=0, starts=None):
    """Split a scalar issue interval at the measured Cube wait, including empty experts."""
    start, stop, count = map(int, rec[:3])
    cube = lane < 28
    track = "Cube" if cube else "Vector"
    number = lane if cube else lane - 28
    block = lane if cube else number // 2
    if not cube and not rec[191]:
        events.append((stage, track, number, "Weight producer", start, stop))
        return
    owner = (block * 15 + 14) % 28 if rotation == 15 else (block + rotation) % 28
    if rec[191] == 4 and stage == "GMM1":
        owner = None
    expected = len(range(owner, tasks, 28)) if owner is not None and starts is None else rec[188]
    if count != expected or not 0 <= count <= 185:
        raise ValueError(f"Bad tile count in {stage} on {track} {number}")
    if rec[191] == 4:
        decode_wave_gmm(events, stage, track, number, rec, mix_gather, owner, starts)
        return
    waits = []
    if rec[190]:
        if stage != "GMM2" or rec[190] != 8:
            raise ValueError(f"Invalid activation count on {track} {number}")
        if cube:
            for part in range(8):
                wait, ready = map(int, rec[174 + 2 * part:176 + 2 * part])
                waits.append((wait, ready, f"Wait SwiGLU {part}"))
    elif short_mix and cube and stage == "GMM2":
        waiting = int(rec[189])
        if not 0 < waiting <= start:
            raise ValueError(f"Invalid activation wait on Cube {number}")
        events.append((stage, track, number, "Wait SwiGLU", waiting, start))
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


def split_vector_samples(events, activation, returns, down):
    """Replace only device-fenced samples. Keep the rest as mixed pipeline time."""
    samples = {}

    def add(stage, vector, ticks, names):
        times = list(map(int, ticks))
        if not times[0]:
            return
        if times != sorted(times) or len(times) != len(names) + 1:
            raise ValueError(f"Invalid {stage} sample on AIV {vector}")
        samples.setdefault((stage, vector), []).append((times, names))

    def row(stage, vector, record, offset):
        add(stage, vector, record[offset:offset + 2], ("Wait FIX completion",))
        add(stage, vector, record[offset + 2:offset + 5], ("Wait row inputs / output bank", "VF row sample"))

    for block in range(28):
        vector = 2 * block + 1
        for expert in range(0, 24, 2):
            offset = 96 + (expert // 2) * 8
            row("SwiGLU quant", vector, activation[block], offset)
            row("Return quant", vector, returns[56 + block], offset)
            drain = int(returns[56 + block, offset + 5])
            if drain:
                finish = int(returns[56 + block, 5 + 4 * expert])
                add("Return quant", vector, (drain, finish), ("Drain return stores",))
        for step in range(28):
            offset = 3 + step * 6
            up = step < 24 and (block - 10 * step) % 28 < 10
            stage = "GMM1" if up else "GMM2"
            add(stage, vector - 1, down[28 + vector - 1, offset:offset + 6],
                ("Wait weight input / UB bank", "VF INT4 expand sample", "Drain to MTE3",
                 "Wait L1 credit", "Copy UB to L1"))
    for vector in range(56):
        row("Return quant", vector, returns[vector], 32)
    if not samples:
        return events

    result = []
    for stage, track, vector, label, start, end in events:
        spans = samples.get((stage, vector)) if track == "Vector" else None
        if not spans or not label.startswith(("Part", "Dequant")):
            result.append((stage, track, vector, label, start, end))
            continue
        for times, names in sorted(spans):
            if not start <= times[0] < end:
                continue
            if times[-1] > end:
                raise ValueError(f"Sample crosses {stage} / {label} on AIV {vector}")
            if start < times[0]:
                result.append((stage, track, vector, label, start, times[0]))
            for name, a, b in zip(names, times[:-1], times[1:], strict=True):
                result.append((stage, track, vector, name, a, b))
            start = times[-1]
            spans.remove((times, names))
        if start < end:
            result.append((stage, track, vector, label, start, end))
    if any(samples.values()):
        raise ValueError("Unmatched vector sample outside its producer interval")
    return result


def decode_expert_stream(events, stage, lane, rec, rank, inline_return=False):
    """Expand the W=4 stream. Each core issues at most one column per step."""
    if stage in GMM:
        if stage == "GMM2":
            return  # Both projections share one issue timeline in the GMM1 record.
        cube = lane < 28
        core = lane if cube else (lane - 28) // 2
        track = "Cube" if cube else "Vector"
        number = core if cube else 2 * core
        logical = (core - int(rec[178])) % 28
        verb = "Issue" if cube else "Dequant"
        cursor = int(rec[0])
        for step in range(28):
            start, ready, middle, encoded, end = map(int, rec[3 + 5 * step:8 + 5 * step])
            if not cube and rec[190] == 1:
                # The matching Cube carries column ownership. Vector
                # records only include the bounds of active columns.
                if not middle:
                    if encoded or (step < 24 and (logical - 10 * step) % 28 < 10):
                        raise ValueError(f"Missing vector work at step {step} on block {core}")
                    continue
                start = ready = ready or middle
                end = end or middle
            if not cursor <= start <= ready <= middle <= end <= rec[1]:
                raise ValueError(f"Invalid stream step {step} on {track} {number}")
            issued = middle
            if cube and rec[144 + step]:
                issued = int(rec[144 + step])
                if not ready <= issued <= middle:
                    raise ValueError(f"Invalid stream wait E{step} on core {core}")
                gates = (0, 3, int(rec[177]) or 6, 11, 16, 21) if inline_return else (0, 3, 6, 9, 14, 19)
                label = f"Wait input E{step}" if step in gates else "Schedule"
                events.append(("GMM1", track, number, label, start, ready))
                if step >= 4 and (encoded or rec[191] != 8):
                    events.append(("GMM2", track, number, f"Wait MTE2 + SwiGLU E{step - 4}", issued, middle))
            elif cube:
                if step in (0, 3, 8, 14):
                    label = f"Wait gather at E{step}"
                    if step >= 4:
                        label += f" + SwiGLU E{step - 4}"
                elif step >= 4:
                    label = f"Wait SwiGLU E{step - 4}"
                else:
                    label = "Schedule"
                events.append(("GMM1" if step < 4 else "GMM2", track, number, label, start, ready))
            column = (logical - 10 * step) % 28
            if step < 24 and column < 10:
                if cube and step == logical // 10 and rec[174]:
                    if not ready <= rec[174] <= issued:
                        raise ValueError(f"Invalid M start tick on core {core}")
                    events.append(("GMM1", track, number, f"Wait first operands E{step}", ready, int(rec[174])))
                    ready = int(rec[174])
                events.append(("GMM1", track, number, f"{verb} {10 * step + column} · E{step}", ready, issued))
            if encoded:
                expert = step - 4
                if expert < 0 or encoded > 15 or (step < 24 and column < 10):
                    raise ValueError(f"Invalid FC2 ownership on core {core}, step {step}")
                task = 15 * expert + encoded - 1
                events.append(("GMM2", track, number, f"{verb} {task} · E{expert}", middle, end))
            cursor = end
        if cube and rec[175]:
            events.append(("GMM2", track, number, "Drain M", cursor, int(rec[175])))
            events.append(("GMM2", track, number, "Drain FIX", int(rec[175]), int(rec[176])))
        return
    returning = stage == "Return quant"
    worker = lane - 56 if returning else lane
    vector = 2 * worker + 1
    stride = 4 if returning else 3
    for expert in range(23 if returning and not inline_return else 24):
        mark = 3 + stride * expert
        start, ready, end = map(int, rec[mark:mark + 3])
        if returning and rec[108] and expert == 22:
            continue
        skipped = not returning and rec[191] == 12 and worker < 16 and expert >= 4
        if not start and (skipped or (returning and worker >= 16)):
            continue
        if not end and (skipped or (returning and worker >= 16)):
            end = ready
        if not 0 < start <= ready <= end <= rec[1]:
            raise ValueError(f"Invalid {stage} E{expert} on AIV {vector}")
        dependency = "Wait FIX" if returning or skipped else "Queue FIX dependency"
        events.append((stage, "Vector", vector, f"{dependency} E{expert}", start, ready))
        if skipped:
            events.append((stage, "Vector", vector, f"Release E{expert}", ready, end))
        elif returning and expert == 23 and rec[100]:
            writers = "E22–23" if rec[108] else "E23"
            events.append((stage, "Vector", vector, f"Wait {writers} row writers", ready, end))
        elif not returning or worker < 16:
            events.append((stage, "Vector", vector, f"Part E{expert}", ready, end))
        if returning and worker < 15:
            posted = int(rec[mark + 3])
            if not posted:
                continue
            peer = worker + int(worker >= rank)
            label = "Submit E22–23" if rec[108] and expert == 23 else f"Submit E{expert}"
            events.append(("Return", "Vector", vector, f"{label} · peer {peer}", end, posted))
            events.append(("Return", "Peer", peer, label, end, posted))

    if returning and rec[100]:
        for subblock in range(1 + int(worker >= 16)):
            lane_id = 2 * worker + subblock
            offset = 100 + subblock * 4
            ticks = list(map(int, rec[offset:offset + 4]))
            if not ticks[0] or ticks != sorted(ticks):
                raise ValueError(f"Invalid E23 writers on AIV {lane_id}")
            tail_lane = (worker - int(rec[109])) % 28
            expert = 22 if not subblock and tail_lane < rec[108] else 23
            for i, label in enumerate((f"Wait FIX E{expert}", f"Part E{expert}", f"Wait E{expert} row writers")):
                events.append((stage, "Vector", lane_id, label, ticks[i], ticks[i + 1]))


def issue_pair(word, origin):
    """Recover two modulo-2**32 ticks relative to this kernel launch."""
    mask = (1 << 32) - 1
    first = origin + ((int(word) - origin) & mask)
    last = first + (((int(word) >> 32) - first) & mask)
    return first, last


def split_stream_detail(events, records, maps):
    """Split scalar issue, queue dependencies and blocking completion events."""
    result = []
    pending = [[] for _ in range(28)]
    offsets = [0] * 28

    def span(stage, vector, name, left, right):
        if left > right:
            raise ValueError(f"Reversed {stage} / {name} on AIV {vector}")
        if left < right:
            result.append((stage, "Vector", vector, name, left, right))

    def weights(block, jobs, start, stop):
        vector = block * 2
        cursor = start
        for layer, expert, half in jobs:
            pos = offsets[block]
            begin, end = issue_pair(records[block, pos], start)
            label = f"{expert} · K{half}"
            queued = int(records[block, 400 + pos // 10]) if half == 0 else 0
            span(layer, vector, f"Weight DMA / dependencies {label}", cursor, queued or begin)
            if queued:
                span(layer, vector, f"Wait weight inputs / prior vector {label}", queued, begin)
            name = "VF INT4 expand sample" if queued else "Enqueue INT4"
            span(layer, vector, f"{name} {label}", begin, end)
            cursor = end
            offsets[block] += 1
        span(layer, vector, f"Publish L1 {expert}", cursor, stop)

    for stage, track, vector, label, start, stop in events:
        if track != "Vector" or not label.startswith(("Part E", "Dequant ")):
            result.append((stage, track, vector, label, start, stop))
            continue
        block = vector // 2
        expert = label.split()[-1]
        if stage in GMM:
            # Four input banks. The next column services the preceding
            # column's final three K128 halves before consuming its own.
            jobs = pending[block]
            count = 30 if stage == "GMM1" else 10
            jobs.extend((stage, expert, half) for half in range(count))
            if not offsets[block] and maps[vector, 6] in (8, 10) and not maps[vector, 5]:
                warm = int(maps[vector, 6])
                left, right = map(int, maps[vector, :2])
                submitted = int(maps[vector, 23]) or int(maps[vector, 10]) or right
                weights(block, jobs[:warm], left, submitted)
                jobs = jobs[warm:]
            weights(block, jobs[:-3], start, stop)
            pending[block] = jobs[-3:]
            continue
        index = int(expert[1:])
        if stage == "SwiGLU quant":
            offset, capacity = 512 + 24 * index, 24
        elif index == 23 and records.shape[1] == 4928:
            offset, capacity = 4864 + 8 * (vector % 2), 8
        else:
            # E23 is striped over 28 AIV0s and 12 AIV1s in the shared tail.
            # The latter use their otherwise free E22 detail slot.
            slot = index
            if index == 23 and vector % 2 and block >= 16:
                slot = 22
            elif index == 22 and not vector % 2 and records.shape[1] >= 5056:
                slot = 23
            capacity = 192 if records.shape[1] == 5824 else 160
            offset = 1152 + capacity * slot
        rec = records[block, offset:offset + capacity]
        fix, ready, count, drain = map(int, rec[:4])
        if not 0 <= count <= len(rec) - 5:
            raise ValueError(f"Invalid row count {count} for {stage} {expert} on AIV {vector}")
        cursor = start
        if stage == "SwiGLU quant" and count:
            span(stage, vector, f"Prefetch {expert}", start, fix)
            span(stage, vector, f"Wait FIX completion {expert}", fix, ready)
            cursor = ready
        for row, word in enumerate(rec[4:4 + count]):
            begin, end = issue_pair(word, start)
            queued = int(rec[-1]) if row == 0 else 0
            span(stage, vector, f"Row DMA / dependencies {expert}", cursor, queued or begin)
            if queued:
                span(stage, vector, f"Wait row inputs / prior vector {expert}", queued, begin)
            name = "VF row sample" if queued else "Enqueue VF"
            span(stage, vector, f"{name} {expert} · row {row}", begin, end)
            cursor = end
        span(stage, vector, f"Publish rows {expert}", cursor, drain or stop)
        if drain:
            name = "Drain return stores" if stage == "Return quant" else "Release activation"
            span(stage, vector, f"{name} {expert}", drain, stop)
    for block, jobs in enumerate(pending):
        offset = offsets[block]
        if len(jobs) != 3 or offset + 3 not in (380, 390):
            raise ValueError(f"Incomplete weight queue for block {block}")
        finish = int(records[block, offset + 3])
        first, _ = issue_pair(records[block, offset], finish - (1 << 31))
        weights(block, jobs, first, finish)
    return result


def decode_wave_reads(events, owner, gather, vector, rank):
    """Return the completion intervals to split out of the three Gather spans."""
    peer = vector // 2 + int(vector // 2 >= rank)
    exact = owner[90] == 2
    waits = {}
    groups = (f"E{owner[92] or 6}–10", "E11–15", "E16–20", "E21–23")
    head = int(owner[91])
    settled = 0
    submitted = 0
    for cut in range(3):
        offset = 96 + 4 * cut
        target, begin, end, published = map(int, owner[offset:offset + 4])
        if not gather[2 + cut * 2] <= published <= gather[3 + cut * 2]:
            raise ValueError(f"Invalid GET publication on AIV {vector}, cut {cut}")
        if target > settled:
            if not gather[2 + cut * 2] <= begin <= end <= published:
                raise ValueError(f"Invalid GET completion on AIV {vector}, cut {cut}")
            waits[cut + 1] = (begin, end)
            if not exact:
                settled = target
        if exact and not target:
            continue
        if exact:
            label = f"FC1 rows [{target >> 32}, {target & 0xffffffff})"
            indexes = (cut + 1,)
        else:
            # A long first expert allows two groups up front and all
            # remaining groups after the first publication.
            next_target = int(owner[offset + 4]) if cut < 2 else target
            if owner[93] == 2:
                next_target = len(groups)
            indexes = range(submitted + 1, max(1, target, next_target) + 1)
        for index in indexes:
            left, right = map(int, owner[80 + 2 * index:82 + 2 * index])
            if not gather[1] <= left <= right:
                raise ValueError(f"Invalid GET submission on AIV {vector}, group {index}")
            if not submitted:
                if not gather[1] <= head <= left:
                    raise ValueError(f"Invalid GET header dependency on AIV {vector}")
                events.append(("Gather", "Vector", vector, "Wait head + GET setup", head, left))
            submitted = index
            name = "Submit GET " + (label if exact else groups[index - 1])
            events.append(("Gather", "Vector", vector, f"{name} · peer {peer}", left, right))
            events.append(("Gather", "Peer", peer, name, left, right))
    return waits


def decode(path, case, bs, rank):
    """A standalone dump can contain arbitrary routes. The benchmark has known tile counts."""
    size = len(STAGES) * 84 * 192
    if path.stat().st_size not in (size * 8, size * 16):
        raise ValueError(f"{path}: unexpected timer buffer size")
    words = np.fromfile(path, dtype="<i8")
    raw = words[:size].reshape(len(STAGES), 84, 192)
    if case is not None:
        local, first, second = {"case3": (24, 10, 15), "case4": (40, 12, 16)}[case]
        tasks = {"GMM1": first * min(local, bs * 8), "GMM2": second * min(local, bs * 8)}
    else:
        # Actual device counts include split M tiles and skip empty experts.
        tasks = {stage: sum(map(int, raw[STAGES.index(stage), :28, 2])) for stage in GMM}
    events = []
    bounds = {}
    activation = raw[STAGES.index("SwiGLU quant")]
    # One short MIX uses both lanes for weights. Only AIV1 runs SwiGLU,
    # concurrently with AIV0 priming the next projection.
    short_mix = activation[0, 2] == 1
    parts = 0 if short_mix else int(activation[0, 2])
    if short_mix and not np.all(activation[:28, 2] == 1):
        raise ValueError(f"{path}: inconsistent short MIX markers")
    stream = parts == 24
    waves = parts == 4 or stream
    if parts and (parts not in (4, 8, 24) or not np.all(activation[:28, 2] == parts)):
        raise ValueError(f"{path}: inconsistent activation partition count")
    split_dispatch = bool(raw[STAGES.index("Dispatch"), :15, 6].any())
    source_waits = waves and bool(raw[STAGES.index("Dispatch"), 0, 29])
    mix_gather = source_waits or (waves and bool(raw[STAGES.index("Dispatch"), 0, 26]))
    direct = waves and not split_dispatch
    fused_return = waves and bool(raw[STAGES.index("Combine"), 0, 8])
    fused_down = waves or bool(raw[STAGES.index("GMM2"), 0, 190])
    return_quant = raw[STAGES.index("Return quant")]
    inline_return = stream and bool(return_quant[56, 95])
    read_start = int(raw[STAGES.index("GMM1"), 0, 177]) if inline_return else 0
    return_parts = raw[STAGES.index("Return"), :15, 5]
    early_return = bool(return_quant[56:, 0].any())
    pipelined = bool(return_parts.any())
    if early_return and not waves and (not fused_down or return_parts[0] != 3):
        raise ValueError(f"{path}: invalid FC2 return pipeline")
    if pipelined and (return_parts[0] < 2 or not np.all(return_parts == return_parts[0])):
        raise ValueError(f"{path}: inconsistent return partition count")
    map_flags = raw[STAGES.index("Map"), :56, 2]
    fused_gather = bool(map_flags.any())
    if fused_gather and (not np.all(map_flags == 1) or waves or raw[STAGES.index("Gather")].any()):
        raise ValueError(f"{path}: inconsistent fused map and gather markers")
    packet_route = bool(raw[STAGES.index("Route"), 0, 191] == 261224)
    if packet_route and not np.all(raw[STAGES.index("Route"), :56, 191] == 261224):
        raise ValueError(f"{path}: inconsistent short packet trace markers")
    order = ("Input quant", "Route", *STAGES[2:]) if packet_route else STAGES
    for stage in order:
        records = raw[STAGES.index(stage)]
        if packet_route and stage in ("Pack", "Dispatch"):
            if records.any():
                raise ValueError(f"{path}: unexpected standalone {stage} in short packet trace")
            continue
        if packet_route and stage == "Route":
            stage = "Route + Dispatch"
        if fused_gather:
            if stage == "Gather":
                continue
            if stage == "Map":
                stage = "Map + Gather"
        if stage == "Input quant":
            present = records.any()
            # Older short-batch graphs quantized before packing. Current
            # graphs fuse these operations for both supported batch ranges.
            if bs is not None and bs > 10 and present:
                raise ValueError(f"{path}: input quantization markers do not match the fixture")
            if not present:
                continue
        lanes = 15 if stage in TRANSFERS else 84 if stage in GMM else 56
        if stage == "Gather" and mix_gather:
            lanes = 28
        if early_return and stage == "Return quant":
            lanes = 84
        mask = np.arange(len(records)) < lanes
        if (parts and stage == "GMM1") or (fused_down and stage == "GMM2"):
            mask[29::2] = False  # AIV1 is the epilogue consumer.
        if (parts or short_mix) and stage == "SwiGLU quant":
            mask[28:] = False
        rotation = 0
        starts = None
        if parts == 4 and stage == "GMM1":
            counts = records[:28, 176:189:4]
            if not np.array_equal(counts, records[28::2, 176:189:4]):
                raise ValueError(f"{path}: FC1 producer and consumer wave counts disagree")
        if waves and not stream and stage == "GMM2":
            # New traces store a layout marker. Older rotated traces can
            # be recognized when the last round has fewer than 28 columns.
            counts = records[:28, 2]
            original = np.array([len(range(core, tasks[stage], 28)) for core in range(28)])
            layout = records[:28, 189]
            if np.all(layout == 1):
                # Contiguous FC2 stripes are assigned in physical block
                # order. Reconstruct each stripe from the actual wave ends.
                totals = records[:28, 176:189:4]
                per_wave = np.diff(totals, axis=1, prepend=0)
                if (not np.array_equal(totals, records[28::2, 176:189:4]) or
                        not np.array_equal(per_wave.sum(axis=0), [120, 90, 75, 75])):
                    raise ValueError(f"{path}: inconsistent FC2 wave counts")
                prior = totals.sum(axis=0)
                starts = np.cumsum(per_wave, axis=0) - per_wave + np.r_[0, prior[:-1]]
            elif np.all(layout == 15):
                # Local FC1 uses a strided permutation for the FC2 task owners.
                owners = (np.arange(28) * 15 + 14) % 28
                if not np.array_equal(counts, original[owners]):
                    raise ValueError(f"{path}: inconsistent FC2 ownership")
                rotation = 15
            elif np.all(layout == 8) or (not np.array_equal(counts, original) and
                                        np.array_equal(counts, np.roll(original, -8))):
                rotation = 8
        active = records[mask]
        if (active[:, 0] <= 0).any() or (active[:, 1] < active[:, 0]).any() or records[~mask].any():
            raise ValueError(f"{path}: missing or invalid lanes in {stage}")
        bounds[stage] = (int(active[:, 0].min()), int(active[:, 1].max()))
        for lane in np.flatnonzero(mask).tolist():
            rec = records[lane]
            start, stop = map(int, rec[:2])
            if fused_return and stage == "Combine" and (rec[12] or (rec[3] and rec[6] and not (rec[4] or rec[5]))):
                ticks = [start, *map(int, rec[[2, 3, 6, 7, 11, 8]]), stop]
                if ticks != sorted(ticks):
                    raise ValueError(f"{path}: inconsistent row-driven reduction on AIV {lane}")
                events.append((stage, "Vector", lane, "Read routing", ticks[0], ticks[1]))
                events.append((stage, "Vector", lane, "Initialize row frontiers", ticks[1], ticks[2]))
                previous = ticks[2]
                count = int(rec[13]) if rec[12] else 0
                labels = ("TopK prefix · first 3", "TopK · all 8", "TopK suffix · last 5")
                for pos in range(16, 16 + 3 * count, 3):
                    kind, begin, end = map(int, rec[pos:pos + 3])
                    if not 1 <= kind <= len(labels) or not previous <= begin <= end <= ticks[3]:
                        raise ValueError(f"{path}: invalid row-driven sample on AIV {lane}")
                    events.append((stage, "Vector", lane, "Check peers / wait rows", previous, begin))
                    events.append((stage, "Vector", lane, labels[kind - 1], begin, end))
                    previous = end
                label = "Check peers / wait rows" if count else "Row readiness + ordered TopK"
                events.append((stage, "Vector", lane, label, previous, ticks[3]))
                suffix = ("Drain stores", "Wait remaining peer", "Quiet", "Exit")
                for label, left, right in zip(suffix, ticks[3:-1], ticks[4:], strict=True):
                    if lane >= 15 and label in ("Wait remaining peer", "Quiet"):
                        label = "Exit"
                    events.append((stage, "Vector", lane, label, left, right))
                    if lane < 15 and label in ("Wait remaining peer", "Quiet"):
                        peer = lane + int(lane >= rank)
                        events.append(("Return", "Peer", peer, label, left, right))
            elif fused_return and stage == "Combine":
                ticks = [start, *map(int, rec[2:9]), stop]
                if ticks != sorted(ticks):
                    raise ValueError(f"{path}: inconsistent fused reduction on AIV {lane}")
                slots, rows = map(int, rec[9:11])
                prefix = f"TopK prefix · {rows} rows × {slots} slots" if rows else "Empty prefix"
                labels = ("Read routing", "Wait prefix", prefix, "Wait return", "TopK remainder",
                          "Drain stores", "Quiet" if lane < 15 else "Exit", "Exit")
                if rec[11]:
                    ticks.insert(7, int(rec[11]))
                    if ticks != sorted(ticks):
                        raise ValueError(f"{path}: invalid return drain on AIV {lane}")
                    labels = (*labels[:3], "TopK ready rows", "TopK late rows", "Drain stores",
                              "Wait remaining peer" if lane < 15 else "Exit", *labels[6:])
                for label, left, right in zip(labels, ticks[:-1], ticks[1:], strict=True):
                    if label == "TopK late rows":
                        for pos in range(16, 46, 3):
                            peer_mask, entered, ready = map(int, rec[pos:pos + 3])
                            if not peer_mask:
                                break
                            if not left <= entered <= ready <= right:
                                raise ValueError(f"{path}: invalid per-row return wait on AIV {lane}")
                            peers = ",".join(str(p) for p in range(16) if peer_mask & (1 << p))
                            events.append((stage, "Vector", lane, label, left, entered))
                            events.append((stage, "Vector", lane, f"Wait return peers {peers}", entered, ready))
                            left = ready
                    events.append((stage, "Vector", lane, label, left, right))
                    if lane < 15 and label in ("Wait prefix", "Wait return", "Wait remaining peer", "Quiet"):
                        peer = lane + int(lane >= rank)
                        events.append(("Return", "Peer", peer, label, left, right))
            elif waves and stage == "Map" and rec[22] and lane % 2:
                if rec[8]:
                    peer = lane // 2 + int(lane // 2 >= rank)
                    events.append(("Dispatch", "Vector", lane, f"Wait prefix · peer {peer}", int(rec[8]), int(rec[9])))
                    pushed = raw[STAGES.index("Dispatch"), lane // 2, 33]
                    label = "Check middle signal" if 0 < pushed <= 3 else "Check / submit E3–5"
                    for kind, track in (("Peer", peer), ("Vector", lane)):
                        events.append(("Dispatch", kind, track, label, int(rec[10]), int(rec[11])))
                events.append((stage, "Vector", lane, "Wait AIV1 headers", int(rec[22]), start))
                events.append((stage, "Vector", lane, "Build row map", start, int(rec[23])))
                events.append((stage, "Vector", lane, "Wait row writers", int(rec[23]), stop))
            elif waves and stage == "Map" and rec[23] and lane % 2 == 0:
                if rec[6] and (len(words) == size or not stream):
                    events.append(("GMM1", "Vector", lane, "Dequant preload to L1", start, int(rec[23])))
                events.append((stage, "Vector", lane, "Wait paired Cube", int(rec[23]), stop))
            elif waves and stage == "Map" and rec[8] and not rec[5]:
                peer = lane // 2 + int(lane // 2 >= rank)
                events.append(("Dispatch", "Vector", lane, f"Wait prefix · peer {peer}", int(rec[8]), int(rec[9])))
                events.append((stage, "Vector", lane, "Build row map", start, stop))
            elif waves and stage == "Map" and rec[6] and not rec[5]:
                if len(words) == size or not stream:
                    events.append(("GMM1", "Vector", lane, "Dequant preload to L1", start, int(rec[10]) or stop))
                if rec[10]:
                    peer = lane // 2 + int(lane // 2 >= rank)
                    label = f"Submit E3–{read_start - 1 if read_start else 5} + signal"
                    for kind, track in (("Peer", peer), ("Vector", lane)):
                        events.append(("Dispatch", kind, track, label, int(rec[10]), int(rec[11])))
            elif waves and stage == "Map" and rec[5]:
                peer = int(rec[5]) - 1
                ticks = [start, int(rec[3]), int(rec[4]), stop]
                labels = ["Read plan", "Wait head", "Submit GET"]
                if rec[6] and not rec[10]:
                    labels[-1] = "Submit GET E3–5"
                if rec[10]:
                    ticks[3:3] = map(int, rec[6:11])
                    labels[2:] = ["Submit GET E3–5", "Submit GET E6–8", "Submit GET E9–13",
                                  "Submit GET E14–18", "Submit GET E19–23", "Exit"]
                for label, left, right in zip(labels, ticks[:-1], ticks[1:], strict=True):
                    events.append((stage, "Vector", lane, f"{label} · peer {peer}", left, right))
                    events.append((stage, "Peer", peer, label, left, right))
            elif waves and stage == "Return":
                peer = lane + int(lane >= rank)
                ticks = [start, int(rec[2]), stop] if direct else [start, int(rec[2]), int(rec[3]), stop]
                names = ("Setup", "Handshake") if direct else ("Submit cut 3", "Quiet", "Wait return")
                if fused_return:
                    ticks = [start, int(rec[2]), stop]
                    names = ("Setup" if inline_return else "Submit E23" if stream else "Submit cut 3", "Exit")
                    if inline_return:
                        names = ("After E23", "Exit")
                for label, left, right in zip(names, ticks[:-1], ticks[1:], strict=True):
                    events.append((stage, "Peer", peer, label, left, right))
                    events.append((stage, "Vector", lane, f"{label} · peer {peer}", left, right))
            elif packet_route and stage == "Return":
                peer = lane + int(lane >= rank)
                events.append((stage, "Peer", peer, "Return-slot handshake", start, stop))
                events.append((stage, "Vector", lane, f"Return-slot handshake · peer {peer}", start, stop))
            elif stage in TRANSFERS:
                peer = lane + int(lane >= rank)
                ticks = [start, *map(int, rec[2:5]), stop]
                names = ("Reuse" if stage == "Dispatch" else "Setup", "Submit", "Quiet", "Handshake")
                if rec[19]:
                    names = (names[0], "MTE copy", "Wait MTE3", "Handshake")
                if rec[19] == 2:
                    names = ("Setup", "Submit prefix", "Wait MTE3", "Handshake")
                if stage == "Dispatch" and split_dispatch:
                    names = ("Reuse", "Submit", "Wait head", "Exit")
                    if rec[9]:
                        head_rows, tail_rows = map(int, rec[15:17])
                        ticks = [start, int(rec[2]), *map(int, rec[9:15]), *map(int, rec[3:5]), stop]
                        names = ("Epoch", "Read prefix", "Submit prefix", "Submit scales",
                                 f"Submit head ({head_rows} rows)", "Submit head signal",
                                 f"Submit tail ({tail_rows} rows)", "Submit tail signal", "Wait head", "Exit")
                        if rec[20]:
                            ticks.insert(7, int(rec[20]))
                            names = (*names[:6], "Submit middle + signal", "Submit tail", *names[7:])
                            if mix_gather:
                                names = (*names[:-2], "Wait prefix", "Exit")
                                if rec[30]:
                                    ticks.insert(8, int(rec[30]))
                                    names = (*names[:7], "Submit second + signal", *names[7:])
                            elif rec[25]:
                                ticks.insert(7, int(rec[24]))
                                ticks.pop(-2)
                                names = (*names[:6], "Wait head", *names[6:-2], "Exit")
                    if rec[32]:
                        # Payload and epoch share a single write. When the receiver
                        # pulls a range there is no matching sender-side write.
                        names = list(names)
                        names[2:4] = ["Submit prefix + scales", "Wait pack"]
                        if raw[STAGES.index("Map"), 0, 10] and raw[STAGES.index("Map"), 0, 6]:
                            names[6:10] = ["Exit"] * 4
                        elif read_start:
                            stop = int(rec[33]) or read_start
                            post = "Middle signal" if stop <= 3 else f"Submit E3–{stop - 1} + signal"
                            names[6:10] = [post, "Peer GET", "Exit", "Exit"]
                        elif 0 < rec[33] <= 3:
                            names[6:10] = ["Peer GET", "Exit", "Wait prefix", "Exit"]
                        else:
                            names[8:10] = ["Submit tail + signal", "Exit"]
                        if not read_start and rec[33] > 3:
                            names[8] = "Peer GET"
                            if rec[33] == 8:
                                names[7] = "Peer GET"
                    resume, quiet, done = map(int, rec[6:9])
                    if rec[17]:
                        draining, drained = map(int, rec[17:19])
                        if waves:
                            valid = stop <= resume <= done <= draining <= drained <= activation[lane, 3]
                        else:
                            valid = stop <= resume <= done <= activation[lane, 1] <= draining <= drained
                        if not valid:
                            raise ValueError(f"{path}: invalid deferred drain on peer {peer}")
                        tail = (("Wait tail", resume, done), ("Quiet", draining, drained))
                        if waves and rec[21]:
                            entered, ready = int(rec[21]), int(rec[23])
                            if not stop <= entered <= ready <= resume:
                                raise ValueError(f"{path}: invalid middle arrival on peer {peer}")
                            tail = (("Wait middle", entered, ready), *tail)
                        if mix_gather and not source_waits:
                            entered, ready = int(rec[26]), int(rec[28])
                            if not stop <= entered <= ready <= tail[0][1]:
                                raise ValueError(f"{path}: invalid head arrival on peer {peer}")
                            tail = (("Wait head", entered, ready), *tail)
                    elif rec[32]:
                        tail = (("Wait pushed rows", resume, done),)
                        if rec[34]:
                            events.append((stage, "Peer", peer, "Quiet GET", int(rec[34]), int(rec[35])))
                    else:
                        if not stop <= resume <= quiet <= done:
                            raise ValueError(f"{path}: invalid tail completion on peer {peer}")
                        tail = (("Quiet", resume, quiet), ("Wait tail", quiet, done))
                    for label, left, right in tail:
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
                        vector = int(rec[31]) - 1 if stage == "Dispatch" and rec[32] else lane
                        events.append((stage, "Vector", vector, f"{label} · peer {peer}", left, right))
            elif short_mix and stage == "SwiGLU quant":
                events.append((stage, "Vector", 2 * lane + 1, "Part 0", start, stop))
            elif stream and (stage in GMM or stage == "SwiGLU quant" or (stage == "Return quant" and lane >= 56)):
                if stage == "GMM1" and lane >= 28 and rec[190] == 1:
                    rec = rec.copy()
                    rec[6:143:5] = records[(lane - 28) // 2, 6:143:5]
                decode_expert_stream(events, stage, lane, rec, rank, inline_return)
            elif stage in GMM:
                decode_gmm(events, stage, lane, rec, tasks[stage], mix_gather, short_mix, rotation, starts)
            elif waves and (stage == "SwiGLU quant" or (stage == "Return quant" and lane >= 56)):
                returning = stage == "Return quant"
                vector = 2 * (lane - 56 if returning else lane) + 1
                if returning and rec[18]:
                    wait, ready, done = map(int, rec[18:21])
                    if not 0 < wait <= ready <= done <= return_quant[:56, 0].min():
                        raise ValueError(f"{path}: invalid shared return on AIV {vector - 1}")
                    events.append((stage, "Vector", vector - 1, "Wait FIX + sync", wait, ready))
                    events.append((stage, "Vector", vector - 1, "Part 2 (shared)", ready, done))
                for wave in range(parts - int(returning)):
                    mark = 3 + 3 * wave
                    wait, ready, end = map(int, rec[mark:mark + 3])
                    if not 0 < wait <= ready <= end <= stop:
                        raise ValueError(f"{path}: invalid {stage} wave {wave} on AIV {vector}")
                    events.append((stage, "Vector", vector, "Wait FIX + sync", wait, ready))
                    label = "Part + MTE return" if returning and direct else "Part"
                    if returning and wave == 1 and rec[21]:
                        prefix, released, posted = map(int, rec[21:24])
                        if not ready <= prefix <= released <= (posted or released) <= end:
                            raise ValueError(f"{path}: invalid partial return on AIV {vector}")
                        events.append((stage, "Vector", vector, "Part 1a", ready, prefix))
                        events.append((stage, "Vector", vector, "Wait quant", prefix, released))
                        if posted:
                            peer = lane - 56 + int(lane - 56 >= rank)
                            events.append(("Return", "Vector", vector, f"Submit cut 1a · peer {peer}", released, posted))
                            events.append(("Return", "Peer", peer, "Submit cut 1a", released, posted))
                        ready = posted or released
                        label = "Part 1b"
                    else:
                        label = f"{label} {wave}"
                    events.append((stage, "Vector", vector, label, ready, end))
                    if returning and not direct and lane - 56 < 15:
                        owner = lane - 56
                        peer = owner + int(owner >= rank)
                        submitted, sent = map(int, rec[12 + 2 * wave:14 + 2 * wave])
                        events.append((stage, "Vector", vector, "Wait quant", end, submitted))
                        events.append(("Return", "Vector", vector, f"Submit cut {wave} · peer {peer}", submitted, sent))
                        events.append(("Return", "Peer", peer, f"Submit cut {wave}", submitted, sent))
                if returning and rec[24]:
                    # The final FC2 prefix can finish while the Cube runs the suffix.
                    wait, ready, end, submit, sent = map(int, rec[24:29])
                    if not 0 < wait <= ready <= end:
                        raise ValueError(f"{path}: invalid early last-wave return on AIV {vector}")
                    events.append((stage, "Vector", vector, "Wait FIX, final-wave prefix", wait, ready))
                    events.append((stage, "Vector", vector, "Part 3a", ready, end))
                    if submit:
                        owner = lane - 56
                        peer = owner + int(owner >= rank)
                        if not end <= submit <= sent:
                            raise ValueError(f"{path}: invalid early last-wave submit on AIV {vector}")
                        events.append((stage, "Vector", vector, "Wait quant", end, submit))
                        events.append(("Return", "Vector", vector, f"Submit cut 3a · peer {peer}", submit, sent))
                        events.append(("Return", "Peer", peer, "Submit cut 3a", submit, sent))
            elif waves and stage == "Return quant":
                label = "Part E23" if stream else ("Part + MTE return 3" if direct else "Part 3")
                if inline_return:
                    label = "Final owner setup"
                events.append((stage, "Vector", lane, label, start, int(rec[2])))
                barrier = "Owner ready" if inline_return else ("Wait return writers" if raw[STAGES.index("Dispatch"), 0, 30] else "Wait SyncAll")
                events.append((stage, "Vector", lane, barrier, int(rec[2]), stop))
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
                if rec[2] != (3 if early_return else 8) or rec[2] != return_parts[0]:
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
            elif stage == "Gather" and source_waits:
                # A worker may acquire multiple sources while the DMA queue
                # handles earlier runs. Show the scalar wait on that worker.
                vector = 2 * lane + 1
                owner = raw[STAGES.index("Map"), vector]
                dynamic = not stream and lane < 15 and owner[90] in (1, 2)
                cq_waits = decode_wave_reads(events, owner, rec, vector, rank) if dynamic else {}
                head_wait = 0 if dynamic else int(owner[24])
                # Older traces placed submissions on the Gather track.
                submissions = owner if head_wait else rec
                if head_wait:
                    events.append((stage, "Vector", vector, "Wait head before GET", head_wait, int(submissions[82])))
                legacy_get = (not owner[22] and lane < 15 and rec[82]
                              and (read_start or rec[80] or raw[STAGES.index("Map"), 41, 6])
                              and not raw[STAGES.index("Map"), 41, 10])
                if head_wait or legacy_get:
                    peer = lane + int(lane >= rank)
                    groups = ("E3–5", f"E{owner[92] or read_start or 6}–10", "E11–15", "E16–20", "E21–23")
                    if not inline_return and not head_wait:
                        groups = ("E3–5", "E6–8", "E9–13", "E14–18", "E19–23")
                    first = 0 if submissions[80] else 1
                    for group, name in enumerate(groups[first:], start=first):
                        left, right = map(int, submissions[80 + 2 * group:82 + 2 * group])
                        on_weight_lane = not head_wait and (group == 0 or (read_start and group == 1))
                        if not (0 if on_weight_lane else start) <= left <= right:
                            raise ValueError(f"{path}: invalid read submission on AIV {vector}")
                        label = f"Submit GET {name}"
                        events.append((stage, "Peer", peer, label, left, right))
                        events.append((stage, "Vector", vector - int(on_weight_lane), f"{label} · peer {peer}", left, right))
                rolling = stream and (rec[60] or read_start)
                if rolling:
                    events.append((stage, "Vector", vector, "Copy local tail", int(rec[2]), int(rec[3])))
                    cuts = (3, read_start or 6, 11, 16, 21) if inline_return else (3, 6, 9, 14, 19)
                    for group, first in enumerate(cuts):
                        if read_start and group == 0:
                            continue
                        left, right = map(int, rec[60 + 2 * group:62 + 2 * group])
                        label = f"Wait GET E{first}" if lane < 15 else f"Queue GET dependency E{first}"
                        if lane < 15:
                            peer = lane + int(lane >= rank)
                            events.append((stage, "Peer", peer, label, left, right))
                        events.append((stage, "Vector", vector, label, left, right))
                segments = [(0, "head")] if rolling else list(enumerate(("head", "0", "1", "2")))
                if read_start:
                    segments.append((3, f"E3–{read_start - 1}"))
                for segment, label in segments:
                    timing = 4 if read_start and segment == 3 else 2 * segment
                    cursor, end = map(int, rec[timing:timing + 2])
                    if dynamic and segment:
                        end = int(owner[99 + 4 * (segment - 1)])
                    offset = 8 + segment * 46
                    count = int(rec[offset])
                    if not 0 <= count <= 15 or not 0 < cursor <= end:
                        raise ValueError(f"{path}: invalid gather segment {label} on AIV {vector}")
                    for i in range(count):
                        pos = offset + 1 + 3 * i
                        peer, entered, ready = map(int, rec[pos:pos + 3])
                        if not cursor <= entered <= ready <= end or not 0 <= peer < 16 or peer == rank:
                            raise ValueError(f"{path}: invalid source wait on AIV {vector}")
                        events.append((stage, "Vector", vector, f"Gather {label}", cursor, entered))
                        events.append((stage, "Vector", vector, f"Wait source {peer} · {label}", entered, ready))
                        cursor = ready
                    if segment in cq_waits:
                        wait, ready = cq_waits[segment]
                        if wait < cursor:
                            raise ValueError(f"{path}: GET completion overlaps source wait on AIV {vector}")
                        events.append((stage, "Vector", vector, f"Gather {label}", cursor, wait))
                        events.append((stage, "Vector", vector, f"Wait GET CQE {label}", wait, ready))
                        cursor = ready
                    elif lane < 15 and not dynamic:
                        wait, ready = map(int, raw[STAGES.index("Dispatch"), lane, 34:36])
                        if cursor <= wait <= ready <= end:
                            events.append((stage, "Vector", vector, f"Gather {label}", cursor, wait))
                            events.append((stage, "Vector", vector, "Quiet GET", wait, ready))
                            cursor = ready
                    events.append((stage, "Vector", vector, f"Gather {label}", cursor, end))
            else:
                if stage == "Gather" and mix_gather:
                    events.append((stage, "Vector", 2 * lane + 1, "Gather head", start, stop))
                else:
                    events.append((stage, "Vector", lane, "Scope", start, stop))
                if stage == "Gather" and waves and lane < 28:
                    for cut in range(3):
                        begin, end = map(int, rec[2 + 2 * cut:4 + 2 * cut])
                        label = "Pull" if direct else "Gather"
                        events.append((stage, "Vector", 2 * lane + 1, f"{label} {cut}", begin, end))
                elif stage == "Gather" and split_dispatch and lane < 28:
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
                    events.append((stage, "Vector", vector, "Tail", begin, end))
    if short_mix:
        # AIV0 can expand FC2 before the first SwiGLU lane starts.
        begin = bounds["GMM1"][0]
        end = bounds["GMM2"][1]
        del bounds["SwiGLU quant"], bounds["GMM2"]
        bounds["GMM1"] = (begin, end)
        bounds = {"GMM waves" if k == "GMM1" else k: v for k, v in bounds.items()}
    elif waves:
        # Show the interleaved MIX as one window. Individual engine lanes
        # identify each projection and all concurrent epilogues.
        start = int(raw[STAGES.index("GMM1"), :28, 173].min())
        if mix_gather:
            gather_start = bounds.pop("Gather")[0]
            if not source_waits:
                gather_start = int(raw[STAGES.index("Dispatch"), :15, 26].min())
            start = min(start, int(raw[STAGES.index("GMM1"), 28::2, 173].min()), gather_start)
        end = int(return_quant[:56, 0].min())
        for stage in (*GMM, "SwiGLU quant"):
            del bounds[stage]
        tail = int(raw[STAGES.index("Return"), :15, 0].min())
        finish = bounds.pop("Return")[1]
        combine = bounds.pop("Combine")
        if fused_return:
            # Charge the shared fence once. The vector lanes retain the actual
            # routing work performed in parallel with the incoming return.
            finish = int(raw[STAGES.index("Combine"), :56, 3].min())
            combine = (finish, combine[1])
        del bounds["Return quant"]
        bounds.update({"GMM waves": (start, end), "Return quant": (end, tail),
                       "Return": (tail, finish), "Combine": combine})
    elif fused_down:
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
    if raw[STAGES.index("Route"), 0, 3] in (8, 32, 64, 80):
        # Each AIV starts packing as soon as its own stripe is ready. Keep
        # individual intervals in the lanes and count the overlap only once.
        route = raw[STAGES.index("Route"), :56]
        pack = raw[STAGES.index("Pack"), :56]
        if (route[:, 1] > pack[:, 0]).any():
            raise ValueError(f"{path}: packing started before the lane's route was ready")
        _, route_end = bounds["Route"]
        pack_start, pack_end = bounds["Pack"]
        bounds["Pack"] = (max(route_end, pack_start), pack_end)
        # Prefix exchange may overlap other lanes' pack stores. Only the
        # exposed dispatch interval contributes to the additive summary.
        dispatch_start, dispatch_end = bounds["Dispatch"]
        if dispatch_start < pack_end:
            owners = raw[STAGES.index("Dispatch"), :15]
            indices = np.where(owners[:, 32] != 0, owners[:, 31] - 1, np.arange(15))
            if (owners[:, 0] < pack[indices, 1]).any() or dispatch_end < pack_end:
                raise ValueError(f"{path}: inconsistent fused dispatch markers")
            bounds["Dispatch"] = (pack_end, dispatch_end)
    if waves and (raw[STAGES.index("Map"), 0, 6] or raw[STAGES.index("Map"), 1, 22]):
        # AIV0 is already feeding L1 while AIV1 dispatches the head.
        maps = raw[STAGES.index("Map"), 1:56:2]
        map_end = min(int(maps[:, 1].max()), bounds["GMM waves"][0])
        bounds["Map"] = (int(maps[:, 0].min()), map_end)
    windows = {}
    stages = list(bounds)
    for index, stage in enumerate(stages):
        begin, last = bounds[stage]
        following = bounds[stages[index + 1]][0] if index + 1 < len(stages) else last
        if following < last:
            raise ValueError(f"{path}: inconsistent stage order at {stage}")
        windows[stage] = (begin, following)
    if stream and raw[STAGES.index("GMM1"), 0, 191] == 8:
        if len(words) > size:
            stride = (5824 if return_quant[56, 110] == 5824 else 5056) if inline_return else 4928
            details = words[size:size + 28 * stride].reshape(28, stride)
            events = split_stream_detail(events, details, raw[STAGES.index("Map")])
        elif not return_quant[56, 108]:
            # Old in-band samples predate tail-lane metadata in words 108–110.
            events = split_vector_samples(events, activation, return_quant, raw[STAGES.index("GMM2")])
    if waves and raw[STAGES.index("Map"), 1, 22]:
        for block in range(28):
            record = raw[STAGES.index("Map"), 2 * block]
            if not record[15]:
                continue
            begin, first, finish, rows, expand, _, done, vector_rows = map(int, record[12:20])
            expert = int(record[31])
            if rows != vector_rows or not (begin <= (first or begin) <= finish and expand <= done):
                raise ValueError(f"Invalid local E{expert} work on core {block}")
            events.append(("GMM1", "Vector", 2 * block, f"Local E{expert} weight expansion + DMA", expand, done))
            if first:
                events.append(("GMM1", "Cube", block, f"Wait local E{expert} operands", begin, first))
            posted, ready = map(int, record[33:35])
            if posted:
                if not (first <= posted <= ready <= finish):
                    raise ValueError(f"Invalid local E{expert} map dependency on core {block}")
                events.append(("GMM1", "Cube", block, f"Issue local E{expert} · {rows} rows", first, posted))
                events.append(("GMM1", "Cube", block, "Wait Map for FIX address", posted, ready))
                events.append(("GMM1", "Cube", block, f"Issue local E{expert} FIX", ready, finish))
            else:
                events.append(("GMM1", "Cube", block, f"Issue local E{expert} · {rows} rows + FIX", first or begin, finish))
    return windows, events


ENGINE_KINDS = ("AIC", "AIV0", "AIV1")
COLORS = {
    "enqueue": "rail_animation", "queue": "rail_response",
    "vf": "good", "mixed": "generic_work",
    "compute": "good", "dequant": "rail_animation", "transfer": "rail_response",
    "wait": "thread_state_iowait", "drain": "thread_state_runnable", "gap": "thread_state_uninterruptible",
    "scope": "generic_work", "empty": "grey", "window": "generic_work",
}


def activity(stage, label):
    if label.startswith("Enqueue "):
        return "enqueue"
    if label.startswith(("Queue ", "Row DMA", "Weight DMA", "Publish ", "Prefetch ")):
        return "queue"
    if label.startswith("Empty"):
        return "empty"
    if label.startswith(("Wait", "Quiet", "Reuse", "Handshake")):
        return "wait"
    if label.startswith("VF INT4 expand sample"):
        return "dequant"
    if label.startswith("VF "):
        return "vf"
    if label.startswith("Copy "):
        return "transfer"
    if label.startswith("Drain"):
        return "drain"
    if label.startswith("Dequant") or label == "Weight producer":
        return "mixed"
    if stage in ("SwiGLU quant", "Return quant") and label.startswith("Part"):
        return "mixed"
    if label.startswith(("Issue", "Part", "TopK")):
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
            if not cursor <= start <= stop <= last:
                raise ValueError(f"Out-of-order interval on engine {engine} at {stage} / {label}")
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
    if data["world"] != 16 or data["clocks_per_us"] != CYCLES_PER_US or data["shape"] not in ([12, 84, 192], [24, 84, 192]):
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
