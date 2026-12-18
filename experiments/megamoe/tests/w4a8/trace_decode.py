"""Stage table of the pipeline timer that bench_liquid_ep16_paradigm.py saves with --trace.

python3 tests/w4a8/trace_decode.py <directory with rank*.pt> [--ranks 0 5] [--iterations 3 8 19]

Every row is one iteration of one rank, in microseconds from the first kernel start. The send
kernels are split into the start handshake, the transfer and what follows it; the map kernel shows
when the readiness words of all sources were seen. With the counters of the matmul kernel present
(slots 14 and 15) the cycles a Cube block waited are listed for both matmuls.
"""

import argparse

import numpy
import torch

ROWS, POINTS = 96, 4
STAGES = {0: "quant", 3: "send", 5: "map", 6: "move", 7: "gmm1", 8: "epilogue1", 9: "gmm2", 10: "epilogue2",
          11: "return", 13: "reduce"}


def spans(block):
    """Slot -> (start, end, marks): the first and last cycle a block of the slot marked."""
    out = {}
    for slot in sorted(STAGES):
        rows = block[slot]
        rows = rows[(rows[:, 0] > 0) & (rows[:, 1] > 0)]
        if len(rows) == 0:
            continue
        # A block that did not run in this launch keeps the marks of an earlier one.
        rows = rows[numpy.abs(rows[:, 0] - numpy.median(rows[:, 0])) < 1_000_000]
        out[slot] = (rows[:, 0].min(), rows[:, 1].max(), rows)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory")
    parser.add_argument("--ranks", type=int, nargs="+", default=[0])
    parser.add_argument("--iterations", type=int, nargs="+", default=[-1])
    parser.add_argument("--gmm-counters", action="store_true",
                        help="Read the wait counters of the matmul kernel from slots 14 and 15")
    args = parser.parse_args()
    for rank in args.ranks:
        marks = torch.load(f"{args.directory}/rank{rank}.pt", map_location="cpu").numpy()
        iterations = marks.reshape(-1, 16, ROWS, POINTS).shape[0]
        for index in args.iterations:
            block = marks.reshape(-1, 16, ROWS, POINTS)[index]
            found = spans(block)
            first = min(start for start, _, _ in found.values())
            print(f"rank {rank} iteration {index}")
            previous = None
            for slot in sorted(found):
                start, end, rows = found[slot]
                gap = "     -" if previous is None else f"{(start - previous) / 1e3:6.1f}"
                note = ""
                if slot in (3, 11):
                    handshake, transfer = rows[:, 2].max(), rows[:, 3].max()
                    if transfer > 0:
                        note = (f"  start handshake {(handshake - start) / 1e3:6.1f}, transfer "
                                f"{(transfer - handshake) / 1e3:6.1f}, after {(end - transfer) / 1e3:6.1f}")
                if slot == 5 and rows[:, 2].max() > 0:
                    note = f"  sources ready {(rows[:, 2].max() - start) / 1e3:6.1f} after the start"
                if slot == 7 and 5 not in found:
                    # The fused dispatch kernel: the Cube rows mark the map, the sender rows the
                    # handshake and the Quiet, the worker rows the last chunk they gathered.
                    note = (f"  map ready {(rows[:28, 2].max() - start) / 1e3:6.1f}, last sender quiet "
                            f"{(rows[64:79, 3].max() - start) / 1e3:6.1f}, last worker gather "
                            f"{(max(rows[32:60, 3].max(), rows[79:92, 3].max()) - start) / 1e3:6.1f}")
                name = "dispatch+gmm1" if slot == 7 and 5 not in found else STAGES[slot]
                print(f"  {name:14} start {(start - first) / 1e3:7.1f}  end {(end - first) / 1e3:7.1f}"
                      f"  duration {(end - start) / 1e3:6.1f}  gap {gap}{note}")
                previous = end
            print(f"  {'total':10} {(previous - first) / 1e3:7.1f}")
            if args.gmm_counters:
                for slot, name in ((14, "gmm1"), (15, "gmm2")):
                    rows = block[slot][:28]
                    if (rows[:, 0] <= 0).all():
                        continue
                    cycles = rows.sum(0) / 28 / 1e3
                    print(f"  {name} Cube block means (us): waited for the product before it {cycles[0]:7.1f}, "
                          f"for weights and L1->L0 {cycles[1]:7.1f}, for the store of the task before {cycles[2]:7.1f}")


if __name__ == "__main__":
    main()
