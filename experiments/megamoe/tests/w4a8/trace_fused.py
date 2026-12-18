"""Stage table of one iteration of the pipeline timer with the fused dispatch kernel.

python3 tests/w4a8/trace_fused.py <directory with rank*.pt> [--ranks 0] [--iterations -1] [--fresh-first]

Every stage is listed relative to the first kernel of the forward (the quantization). Rows whose
marks are not within one millisecond of that kernel are marks of an earlier batch size and are
left out, so a run that went from BS 1 to BS 448 decodes correctly.
"""

import argparse

import numpy
import torch

ROWS, POINTS = 96, 4
STAGES = {0: "quant", 3: "send/return", 5: "map", 6: "move", 7: "gmm", 8: "epilogue1", 9: "gmm2",
          10: "epilogue2", 11: "return", 13: "reduce", 14: "dispatch+gmm1"}


def clusters(rows):
    """Groups of rows whose first mark lies within one millisecond."""
    out = []
    for row in rows:
        for group in out:
            if abs(row[0] - group[0][0]) < 1_000_000:
                group.append(row)
                break
        else:
            out.append([row])
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory")
    parser.add_argument("--ranks", type=int, nargs="+", default=[0])
    parser.add_argument("--iterations", type=int, nargs="+", default=[-1])
    args = parser.parse_args()
    for rank in args.ranks:
        marks = torch.load(f"{args.directory}/rank{rank}.pt", map_location="cpu").numpy()
        iterations = marks.reshape(-1, 16, ROWS, POINTS).shape[0]
        for index in args.iterations:
            block = marks.reshape(-1, 16, ROWS, POINTS)[index]
            # The quantization is the first kernel; its latest cluster is this iteration's.
            quant = block[0][block[0][:, 0] > 0]
            if len(quant) == 0:
                print(f"rank {rank} iteration {index}: no quantization marks")
                continue
            first = max(group[0][0] for group in clusters(quant))
            print(f"rank {rank} iteration {index}")
            previous = None
            for slot in sorted(STAGES):
                rows = block[slot]
                rows = rows[rows[:, 0] > 0]
                rows = numpy.array([row for row in rows if abs(row[0] - first) < 1_000_000]) if len(rows) else rows
                if len(rows) == 0:
                    continue
                start, end = rows[:, 0].min(), rows[:, 1].max()
                gap = "     -" if previous is None else f"{(start - previous) / 1e3:6.1f}"
                note = ""
                if slot == 14:
                    print(f"  {'dispatch+gmm1':14} start {(start - first) / 1e3:7.1f}  end {(end - first) / 1e3:7.1f}"
                          f"  duration {(end - start) / 1e3:6.1f}  rows {len(rows):2d}  gap {gap}")
                    previous = end
                    continue
                print(f"  {STAGES[slot]:14} start {(start - first) / 1e3:7.1f}  end {(end - first) / 1e3:7.1f}"
                      f"  duration {(end - start) / 1e3:6.1f}  gap {gap}{note}")
                previous = end
            print(f"  {'total':14} {(previous - first) / 1e3:7.1f}")
            fused = block[14]
            cube = fused[:28]
            senders = fused[64:79]
            workers = numpy.concatenate((fused[32:60], fused[79:92]))
            for name, rows in (("Cube", cube), ("sender", senders), ("worker", workers)):
                rows = rows[(rows[:, 0] > 0) & (abs(rows[:, 0] - first) < 1e7)]
                if len(rows) == 0:
                    continue
                points = [(rows[:, p].max() - first) / 1e3 for p in (0, 1, 2, 3)]
                print(f"    {name:6} start {points[0]:7.1f} end {points[1]:7.1f} mark2 {points[2]:9.1f} mark3 {points[3]:9.1f}")


if __name__ == "__main__":
    main()
