"""Switch for the pipeline timer of the phase-one kernels; see pipeline_timer.hpp.

With DEEPEP_MEGAMOE_TRACE=1 every traced launch gets the timer buffer and its slot number, so a
captured graph replays unchanged and the buffer holds the marks of the last replay. The slot is
chosen from the entry name and its occurrence inside one forward, in the order of plan.run.

DEEPEP_MEGAMOE_TRACE=2 adds the fine mode: every unit also records its compute cycles, the start
and end of its compute, and the spans of its first tasks. A captured graph keeps the mode it was
captured in.
"""

from __future__ import annotations

import ctypes
import os

# entry name -> slots by occurrence inside one forward
SLOTS = {
    "liquid_smooth_dispatch": (0,),
    "liquid_quant": (1,),
    "liquid_static_quant": (1,),
    "liquid_barrier": (2, 14, 15),
    "liquid_send": (3, 11),
    "liquid_map": (5,),
    "liquid_move": (6,),
    "liquid_gmm": (7, 9),
    "liquid_expand": (12,),
    "liquid_gmm_epilogue": (9,),
    # Slot 7 belongs to the first matmul_onchip call, which the fused kernel replaces only in
    # large batches; its own slot keeps the marks apart when both run in one process.
    "liquid_dispatch_gmm": (14,),
    "liquid_epilogue": (8, 10),
    "liquid_static_epilogue": (8, 10),
    "liquid_reduce_urma": (13,),
}
LAUNCHES, ROWS, POINTS, WORDS = 16, 96, 4, 16
INTS = LAUNCHES * ROWS * POINTS
TOTAL = LAUNCHES * ROWS * (POINTS + WORDS)


class Trace:
    """Passes the two timer arguments of every traced entry. With tracing off they are null and
    zero, which turns every mark in the kernels into a no-op."""

    def __init__(self, kernels, enabled):
        import torch

        self.enabled = enabled
        # Bit 8 of the slot switches the fine mode of the kernels (compute accounting per unit).
        self.level = 1 if int(os.getenv("DEEPEP_MEGAMOE_TRACE", "0")) >= 2 else 0
        device = torch.device("npu", torch.npu.current_device()) if enabled else None
        self.buffer = torch.zeros(TOTAL, dtype=torch.int64, device=device) if enabled else None
        self.counts = {}
        for name, slots in SLOTS.items():
            func = getattr(kernels.lib, name, None)
            if func is None:
                continue
            func.argtypes = list(func.argtypes or []) + [ctypes.c_void_p, ctypes.c_int]
            setattr(kernels.lib, name, self._wrap(func, name, slots))

    def _wrap(self, func, name, slots):
        def call(*args):
            if not self.enabled:
                func(*args, None, 0)
                return
            index = self.counts.get(name, 0)
            self.counts[name] = index + 1
            slot = slots[index] if index < len(slots) else LAUNCHES - 1
            func(*args, self.buffer.data_ptr(), slot | (self.level << 8))
        return call

    def begin(self):
        """Call at the start of a forward so that occurrence numbers start from zero."""
        self.counts = {}

    def save(self, path, rank):
        import numpy as np

        # The point buffer keeps its file name; the words of the fine mode go to a second file.
        buffer = self.buffer.cpu().numpy()
        np.save(f"{path}/rank{rank:04d}_trace.npy", buffer[:INTS])
        if self.level:
            np.save(f"{path}/rank{rank:04d}_words.npy", buffer[INTS:])


def enabled():
    return int(os.getenv("DEEPEP_MEGAMOE_TRACE", "0")) != 0
