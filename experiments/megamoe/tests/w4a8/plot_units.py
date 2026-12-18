"""Per-unit pipeline picture of the phase-one INT8xINT4 liquid EP16 forward (DeepEP-glm).

Usage: python3 plot_units.py <directory with rank0000.pt> <output directory> [--rank 0] [--iteration N]

rank0000.pt holds the pipeline timer of every timed iteration: int64[iterations][16 launches][96 rows][20 words]
(see pipeline_timer.hpp). The first four words of a row are the marks (kernel start, kernel end and
two points inside the launch); the other twelve exist in the fine mode (DEEPEP_MEGAMOE_TRACE=2):
compute cycles of the unit, start and end of its compute, the number of compute sections and six task
ticks.

The picture has one lane per execution unit (28 Cube units, then the two vector units of each of the
28 cores) and time on the horizontal axis. A lane shows, for every launch the unit takes part in:
  - a light bar over the whole launch: the unit is inside the kernel;
  - dark bars over its compute: the compute cycles the unit accounted, spread over its compute window
    (their density is the share of the window in which the unit computed);
  - for the send kernels the phases of the launch: waiting for the peer, the transfers and the closing
    handshake.
A second panel gives, per stage, the compute and idle time summed over its units.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

CLOCK = 1000.0  # 1 GHz system cycles
LAUNCHES, ROWS, POINTS, WORDS = 16, 96, 4, 16
STAGES = [(0, "quant 量化"), (3, "send dispatch 分发发送"), (5, "map 建索引"), (6, "move gather 搬移"),
          (7, "gmm1 矩阵乘 1"), (8, "epilogue1 激活量化"), (9, "gmm2 矩阵乘 2"), (10, "epilogue2 回传量化"),
          (11, "send return 回传发送"), (13, "reduce 归约")]
# Stages whose kernels have no compute accounting: their whole span counts as compute.
WHOLE = {0, 5, 6}
COLORS = {"quant": "#4c72b0", "send": "#dd8452", "map": "#55a868", "move": "#c44e52", "gmm1": "#8172b3",
          "epilogue1": "#937860", "gmm2": "#da8bc3", "epilogue2": "#8c8c8c", "return": "#ccb974",
          "reduce": "#64b5cd"}
WAIT_PEER, TRANSFER = "#7b3fa0", "#e8a33d"
TEXT = dict(title="DeepEP-glm 阶段一 INT8×INT4，case3，TokenPerRank {bs}，{load}，rank {rank}（细粒度打点）",
            sub="每行一个执行单元：浅色条为内核内的全部时间，深色条为计算时间（密度即计算占比），白色为没有内核",
            compute="计算", idle="空闲/等待", peer="等待对端", transfer="传输与下发", util="计算占比",
            stage="阶段", core_us="核·µs", xlabel="时间（µs，从量化内核起算）", lanes="执行单元",
            bs=448, load="均衡")


def pick_font():
    names = {font.name for font in font_manager.fontManager.ttflist}
    for name in ("PingFang SC", "Heiti TC", "Hiragino Sans GB", "Arial Unicode MS", "STHeiti"):
        if name in names:
            matplotlib.rcParams["font.sans-serif"] = [name]
            matplotlib.rcParams["axes.unicode_minus"] = False
            return True
    return False


def unit(row):
    if row < 28:
        return row, f"AIC{row}"
    if 32 <= row < 60:
        return 28 + row - 32, f"AIV0.{row - 32}"
    if 64 <= row < 92:
        return 56 + row - 64, f"AIV1.{row - 64}"
    return None, None


def load(directory, rank, iteration):
    import torch

    marks = torch.load(Path(directory) / f"rank{rank:04d}.pt", map_location="cpu").numpy().reshape(-1)
    points_only = LAUNCHES * ROWS * POINTS
    per = LAUNCHES * ROWS * (POINTS + WORDS)
    # A coarse trace (DEEPEP_MEGAMOE_TRACE=1) holds only the points of every iteration. Told apart by
    # content: in the full layout the section counts (word 3) are small numbers.
    full = marks.size % per == 0 and marks.size >= per and marks.reshape(-1, per)[:, points_only::WORDS].max() < 1_000_000
    if not full:
        assert marks.size % points_only == 0, marks.size
        marks = np.concatenate([marks.reshape(-1, points_only),
                                np.zeros((marks.size // points_only, LAUNCHES * ROWS * WORDS), dtype=marks.dtype)], axis=1)
    marks = marks.reshape(-1, per)
    # The iteration with the median forward time: the latest kernel end over the earliest start.
    totals = []
    for block in marks:
        points = block[: LAUNCHES * ROWS * POINTS].reshape(LAUNCHES, ROWS, POINTS)
        starts = points[:, :, 0]
        ends = points[:, :, 1]
        totals.append(int(ends.max() - starts[starts > 0].min()))
    order = np.argsort(totals)
    index = len(order) // 2 if iteration < 0 else iteration
    block = marks[index]
    points = block[: LAUNCHES * ROWS * POINTS].reshape(LAUNCHES, ROWS, POINTS)
    words = block[LAUNCHES * ROWS * POINTS:].reshape(LAUNCHES, ROWS, WORDS)
    return points, words, index


def segments(points, words, origin):
    """(unit row, start, end, kind, stage key, compute cycles or None) for every launch and unit.

    Rows that a launch did not update in this iteration keep the marks of an earlier one; a mark
    more than one millisecond from the quantization is such a leftover and is left out.
    """
    out = []
    for slot, name in STAGES:
        key = name.split()[0]
        for row in range(ROWS):
            start, end = int(points[slot, row, 0]), int(points[slot, row, 1])
            if start <= 0 or end < start or abs(start - origin) > 1_500_000:
                continue
            lane, _ = unit(row)
            if lane is None:
                continue
            w = words[slot, row]
            busy = int(w[0]) if slot not in WHOLE else end - start
            first, last = int(w[1]), int(w[2])
            if slot in WHOLE or busy <= 0:
                first, last, busy = start, end, end - start
            out.append(dict(lane=lane, row=row, start=start, end=end, slot=slot, key=key, busy=busy, first=first,
                            last=last, sections=int(w[3]),
                            phases=(start, int(points[slot, row, 2]), int(points[slot, row, 3]), end)))
    return out


def draw(segs, origin, rank, bs, load, out_dir, fine):
    lanes = 84
    fig = plt.figure(figsize=(18, 17))
    grid = fig.add_gridspec(3, 1, height_ratios=[2.2, 9, 2.6], hspace=0.1)
    top = fig.add_subplot(grid[0])
    bottom = fig.add_subplot(grid[1], sharex=top)
    # Stage envelopes.
    for slot, name in STAGES:
        key = name.split()[0]
        rows = [s for s in segs if s["slot"] == slot]
        if not rows:
            continue
        first = min(s["start"] for s in rows) - origin
        last = max(s["end"] for s in rows) - origin
        y = [i for i, (s, _) in enumerate(STAGES) if s == slot][0]
        top.broken_barh([(first / CLOCK, (last - first) / CLOCK)], (y, 0.7), facecolors=[COLORS[key]],
                        edgecolors="black", linewidth=0.4)
        busy = sum(s["busy"] for s in rows) / CLOCK
        capacity = sum(s["end"] - s["start"] for s in rows) / CLOCK
        top.text(0.995, y + 0.35, f"{(last - first) / CLOCK:.1f} µs，计算占比 {100 * busy / max(capacity, 1):.0f}%",
                transform=top.get_yaxis_transform(), ha="right", va="center", fontsize=8)
    top.set_yticks(np.arange(len(STAGES)) + 0.35)
    top.set_yticklabels([name for _, name in STAGES], fontsize=8)
    top.set_ylim(0, len(STAGES))
    top.invert_yaxis()
    top.grid(axis="x", alpha=0.3)
    top.set_title(TEXT["title"].format(bs=bs, load=load, rank=rank) + "\n" + TEXT["sub"], fontsize=11)
    top.set_ylabel(TEXT["stage"], fontsize=9)
    # Unit lanes.
    for lane in range(lanes):
        bottom.axhline(lane, color="#e6e6e6", linewidth=0.3)
    bottom.axhline(28, color="black", linewidth=0.8)
    bottom.axhline(56, color="black", linewidth=0.8)
    for s in segs:
        color = COLORS[s["key"]]
        start, end = (s["start"] - origin) / CLOCK, (s["end"] - origin) / CLOCK
        if s["key"] == "send":
            p0, p2, p3, p1 = [(p - origin) / CLOCK for p in s["phases"]]
            bottom.broken_barh([(p0, p2 - p0)], (s["lane"], 0.8), facecolors=[WAIT_PEER], linewidth=0)
            bottom.broken_barh([(p2, p3 - p2)], (s["lane"], 0.8), facecolors=[TRANSFER], linewidth=0)
            if fine and s["last"] > s["first"]:
                a, b = (s["first"] - origin) / CLOCK, (s["last"] - origin) / CLOCK
                bottom.broken_barh([(a, b - a)], (s["lane"] + 0.25, 0.3), facecolors=["#5a3d1b"], linewidth=0)
            bottom.broken_barh([(p3, p1 - p3)], (s["lane"], 0.8), facecolors=[WAIT_PEER], alpha=0.55, linewidth=0)
            continue
        bottom.broken_barh([(start, end - start)], (s["lane"], 0.8), facecolors=[color], alpha=0.28, linewidth=0)
        if not fine or s["slot"] in WHOLE:
            continue
        window = s["last"] - s["first"]
        if window <= 0 or s["busy"] <= 0:
            continue
        count = max(1, min(s["sections"], 64))
        width = min(s["busy"] / count, window / count)
        step = window / count
        bars = [((s["first"] + k * step + (step - width) / 2 - origin) / CLOCK, width / CLOCK) for k in range(count)]
        bottom.broken_barh(bars, (s["lane"] + 0.15, 0.5), facecolors=[color], linewidth=0)
    bottom.set_ylim(0, lanes)
    bottom.invert_yaxis()
    ticks = [13.5, 41.5, 69.5]
    bottom.set_yticks(ticks)
    bottom.set_yticklabels(["28 个 Cube 单元（AIC0～27）", "28 个向量单元 AIV0（每核第一个）", "28 个向量单元 AIV1（每核第二个）"],
                          fontsize=9)
    bottom.set_ylabel(TEXT["lanes"], fontsize=9)
    bottom.grid(axis="x", alpha=0.3)
    # Compute and idle per stage.
    summary = []
    left = np.zeros(len(STAGES))
    for i, (slot, name) in enumerate(STAGES):
        rows = [s for s in segs if s["slot"] == slot]
        if not rows:
            continue
        busy = sum(s["busy"] for s in rows) / CLOCK
        envelope = (max(s["end"] for s in rows) - min(s["start"] for s in rows)) / CLOCK
        capacity = sum(s["end"] - s["start"] for s in rows) / CLOCK
        summary.append(dict(stage=name, units=len(rows), envelope_us=round(envelope, 1),
                            compute_core_us=round(busy, 1), idle_core_us=round(capacity - busy, 1),
                            compute_share=round(busy / max(capacity, 1), 3)))
    compute = [item["compute_core_us"] for item in summary]
    idle = [item["idle_core_us"] for item in summary]
    idx = np.arange(len(summary))
    colors = [COLORS[item["stage"].split()[0]] for item in summary]
    ax = fig.add_subplot(grid[2])
    ax.barh(idx, compute, color=colors, label=TEXT["compute"])
    ax.barh(idx, idle, left=compute, color="#d9d9d9", label=TEXT["idle"])
    for i, item in enumerate(summary):
        ax.text(compute[i] + idle[i] + 40, i, f"{item['compute_core_us']:.0f} / {item['idle_core_us']:.0f} 核·µs，"
                f"{item['units']} 个单元，计算占比 {100 * item['compute_share']:.0f}%", va="center", fontsize=8)
    ax.set_yticks(idx)
    ax.set_yticklabels([item["stage"] for item in summary], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel(f"每个阶段的计算与空闲（{TEXT['core_us']}，各执行单元之和）", fontsize=9)
    ax.grid(axis="x", alpha=0.3)
    ax.legend(fontsize=8, loc="lower right")
    handles = [Patch(color=TRANSFER, label=TEXT["transfer"]), Patch(color=WAIT_PEER, label=TEXT["peer"]),
               Patch(color="#d9d9d9", label=TEXT["idle"])]
    bottom.legend(handles=handles, fontsize=8, loc="upper right", ncol=3)
    bottom.set_xlim(left=-5, right=(max(s["end"] for s in segs) - origin) / CLOCK * 1.02)
    bottom.set_xlabel(TEXT["xlabel"], fontsize=10)
    fig.subplots_adjust(left=0.2, right=0.985, top=0.95, bottom=0.04)
    path = Path(out_dir) / f"pipeline_units_rank{rank}.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return summary, path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory")
    parser.add_argument("output")
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--iteration", type=int, default=-1)
    parser.add_argument("--bs", type=int, default=TEXT["bs"])
    parser.add_argument("--load", default=TEXT["load"])
    args = parser.parse_args()
    if not pick_font():
        print("no CJK font found", file=sys.stderr)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    points, words, index = load(args.directory, args.rank, args.iteration)
    fine = bool(words[:, :, 3].max() > 0)
    quant = points[0, :, 0]
    origin = int(quant[quant > 0].min())
    segs = segments(points, words, origin)
    summary, path = draw(segs, origin, args.rank, args.bs, args.load, out, fine)
    result = dict(rank=args.rank, iteration=int(index), fine=fine, stages=summary,
                  forward_us=round((max(s["end"] for s in segs) - origin) / CLOCK, 1))
    (out / f"units_rank{args.rank}.json").write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=1))
    print(path)


if __name__ == "__main__":
    main()
