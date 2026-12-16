"""Switch for the pipeline timer of the phase-one kernels; see pipeline_timer.hpp.

With DEEPEP_MEGAMOE_TRACE=1 every traced launch gets the timer buffer and its slot number, so a
captured graph replays unchanged and the buffer holds the marks of the last replay. The slot is
chosen from the entry name and its occurrence inside one forward, in the order of plan.run.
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
    "liquid_epilogue": (8, 10),
    "liquid_static_epilogue": (8, 10),
    "liquid_reduce_urma": (13,),
}
LAUNCHES, ROWS, POINTS = 16, 96, 4
INTS = LAUNCHES * ROWS * POINTS


class Trace:
    """Passes the two timer arguments of every traced entry. With tracing off they are null and
    zero, which turns every mark in the kernels into a no-op."""

    def __init__(self, kernels, enabled):
        import torch

        self.enabled = enabled
        device = torch.device("npu", torch.npu.current_device()) if enabled else None
        self.buffer = torch.zeros(INTS, dtype=torch.int64, device=device) if enabled else None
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
            func(*args, self.buffer.data_ptr(), slot)
        return call

    def begin(self):
        """Call at the start of a forward so that occurrence numbers start from zero."""
        self.counts = {}

    def save(self, path, rank):
        import numpy as np

        np.save(f"{path}/rank{rank:04d}_trace.npy", self.buffer.cpu().numpy())


def enabled():
    return int(os.getenv("DEEPEP_MEGAMOE_TRACE", "0")) != 0
