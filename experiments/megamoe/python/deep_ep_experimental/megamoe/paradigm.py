"""Measurement helpers of the DC/Mega performance acceptance paradigm.

The kernels and the alignment protocol follow the reference implementation of the paradigm
(gitcode.com/LiuZonggu/moe-comm-bench: ``kernels/cache_flush/cache_control.asc`` and
``moe_comm_bench/clock_align.py``, which itself follows the clock alignment scheme of
DeepGEMM-Ascend). They are kept here so that a measurement does not depend on another checkout.

- L2 refresh: fill the cache with unrelated data. All Cube cores read an L2-sized buffer once,
  the buffer is copied to a second one, and a third one is prefetched. Then only the inputs of
  the operator under test are prefetched back.
- ICache refresh: a 64 KiB stream of NOPs.
- Rank alignment: calibrate the system cycle offset of every rank against rank 0, then spin on
  the device until a common deadline right before the operator is launched.

Every step is an ordinary task on the caller's ACL stream and can be captured in an ACL graph.
"""

from __future__ import annotations

import ctypes
import hashlib
import os
from contextlib import contextmanager

ACL_RT_CMO_TYPE_PREFETCH = 0  # acl_rt.h: ACL_RT_CMO_TYPE_PREFETCH
ACL_MEMCPY_DEVICE_TO_DEVICE = 3  # acl_rt.h: ACL_MEMCPY_DEVICE_TO_DEVICE
# Ascend 950PR has 28 Cube cores and a 128 MiB L2; used when the device properties lack them.
FALLBACK_AIC_COUNT = 28
FALLBACK_L2_BYTES = 128 * 1024 * 1024
L2_CACHE_LINE_BYTES = 512


def flush_library():
    """Compile the refresh and alignment kernels once and return the shared library."""
    import fcntl
    import subprocess
    import tempfile
    from pathlib import Path

    source = Path(__file__).resolve().parents[3] / "csrc" / "kernels" / "paradigm" / "cache_control.asc"
    if not source.is_file():
        raise FileNotFoundError(source)
    compiler = os.environ.get("BISHENG") or "bisheng"
    flags = ["--npu-arch=dav-3510", "-O2", "-fPIC", "-shared"]
    version = subprocess.check_output([compiler, "--version"])
    key = hashlib.sha256(source.read_bytes() + version + repr(flags).encode()).hexdigest()
    cache = Path(os.getenv("DEEPEP_MEGAMOE_INT4_CACHE", "~/.cache/deep_ep/int4")).expanduser().resolve()
    cache.mkdir(parents=True, exist_ok=True)
    target = cache / f"paradigm-{key[:16]}.so"
    if not target.is_file():
        # Several local ranks may prepare the same library. Publish only a complete one.
        with (cache / f"paradigm-{key[:16]}.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not target.is_file():
                with tempfile.TemporaryDirectory(dir=cache) as scratch:
                    library = Path(scratch) / "paradigm.so"
                    subprocess.run([compiler, *flags, str(source), "-o", str(library)], check=True)
                    library.replace(target)
    return str(target)


def load_acl_runtime():
    """libascendcl, which provides aclrtCmoAsync and aclrtMemcpyAsync."""
    import glob

    candidates = ["libascendcl.so"]
    home = os.environ.get("ASCEND_HOME_PATH")
    if home:
        candidates.append(os.path.join(home, "lib64", "libascendcl.so"))
    candidates += sorted(glob.glob("/usr/local/Ascend/ascend-toolkit/latest/lib64/libascendcl.so"))
    errors = []
    for candidate in candidates:
        try:
            library = ctypes.CDLL(candidate)
            _ = library.aclrtCmoAsync
            return library
        except (OSError, AttributeError) as error:
            errors.append(f"{candidate}: {error}")
    raise RuntimeError("libascendcl with aclrtCmoAsync was not found: " + "; ".join(errors))


class CacheControl:
    """L2 refresh, input prefetch and ICache refresh, each as tasks on the caller's stream."""

    def __init__(self, device, l2_bytes=0, aic_count=0):
        import torch
        import torch_npu

        self.lib_path = flush_library()
        self.library = ctypes.CDLL(self.lib_path)
        with open(self.lib_path, "rb") as stream:
            self.library_sha256 = hashlib.sha256(stream.read()).hexdigest()
        index = getattr(device, "index", None)
        if index is None:
            index = torch_npu.npu.current_device()
        properties = torch_npu.npu.get_device_properties(index)
        self.aic_count = int(aic_count or getattr(properties, "cube_core_num", 0) or FALLBACK_AIC_COUNT)
        self.l2_bytes = int(l2_bytes or getattr(properties, "L2_cache_size", 0) or FALLBACK_L2_BYTES)
        # Every core reads its own stripe, aligned to the cache line size; the buffers cover one L2.
        per_core = (self.l2_bytes + self.aic_count - 1) // self.aic_count
        per_core = (per_core + L2_CACHE_LINE_BYTES - 1) // L2_CACHE_LINE_BYTES * L2_CACHE_LINE_BYTES
        self.buffer_bytes = per_core * self.aic_count
        self.source = torch.empty(self.buffer_bytes, dtype=torch.uint8, device=device)
        self.destination = torch.empty_like(self.source)
        self.cmo = torch.empty_like(self.source)
        self.sink = torch.empty(32, dtype=torch.uint8, device=device)
        self.acl = load_acl_runtime()
        self.library.spot_l2_read_flush.argtypes = [ctypes.c_uint64] * 3 + [ctypes.c_int32]
        self.library.spot_l2_read_flush.restype = ctypes.c_int32
        self.library.spot_icache_flush.argtypes = [ctypes.c_uint64] * 2 + [ctypes.c_int32]
        self.library.spot_icache_flush.restype = ctypes.c_int32
        self.acl.aclrtMemcpyAsync.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t,
                                             ctypes.c_int32, ctypes.c_void_p]
        self.acl.aclrtMemcpyAsync.restype = ctypes.c_int32
        self.acl.aclrtCmoAsync.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int32, ctypes.c_void_p]
        self.acl.aclrtCmoAsync.restype = ctypes.c_int32

    @staticmethod
    def _stream():
        import torch_npu

        return int(torch_npu.npu.current_stream().npu_stream)

    def _prefetch(self, address, count):
        rc = self.acl.aclrtCmoAsync(ctypes.c_void_p(address), ctypes.c_size_t(count), ACL_RT_CMO_TYPE_PREFETCH,
                                   ctypes.c_void_p(self._stream()))
        if rc != 0:
            raise RuntimeError(f"aclrtCmoAsync(PREFETCH) returned {rc}")

    def refresh_l2(self):
        """Fill L2 with unrelated data: a read of one L2 by all cores, a copy and a prefetch."""
        stream = self._stream()
        rc = self.library.spot_l2_read_flush(int(self.source.data_ptr()), self.buffer_bytes, stream, self.aic_count)
        if rc != 0:
            raise RuntimeError(f"spot_l2_read_flush returned {rc}")
        rc = self.acl.aclrtMemcpyAsync(ctypes.c_void_p(int(self.destination.data_ptr())),
                                       ctypes.c_size_t(self.buffer_bytes),
                                       ctypes.c_void_p(int(self.source.data_ptr())),
                                       ctypes.c_size_t(self.buffer_bytes), ACL_MEMCPY_DEVICE_TO_DEVICE,
                                       ctypes.c_void_p(stream))
        if rc != 0:
            raise RuntimeError(f"aclrtMemcpyAsync(D2D) returned {rc}")
        self._prefetch(int(self.cmo.data_ptr()), self.buffer_bytes)

    def prefetch_inputs(self, tensors):
        """Bring the inputs of the operator back into L2, like the output of the preceding layer."""
        for tensor in tensors:
            if tensor is not None:
                self._prefetch(int(tensor.data_ptr()), tensor.numel() * tensor.element_size())

    def refresh_icache(self):
        """A 64 KiB stream of NOPs replaces the instructions the operator left in the ICache."""
        rc = self.library.spot_icache_flush(int(self.sink.data_ptr()), self._stream(), self.aic_count)
        if rc != 0:
            raise RuntimeError(f"spot_icache_flush returned {rc}")

    def metadata(self):
        return {
            "library_sha256": self.library_sha256,
            "l2_refresh": {"mode": "l2_fill_flush", "steps": ["aic_512b_read", "d2d_copy", "cmo_prefetch"],
                           "l2_cache_bytes": self.l2_bytes, "buffer_bytes": self.buffer_bytes,
                           "aic_count": self.aic_count},
            "input_prefetch": {"mode": "cmo_prefetch_input"},
            "icache_refresh": {"mode": "nop_64k_icache_flush", "nop_bytes": 64 * 1024,
                               "block_dim": self.aic_count},
        }


# The alignment protocol keeps the constants of the reference: 8 warm-up and 64 timed round trips,
# a common deadline rounded to a 1 ms tick of rank 0, and a timeout above the largest lead.
WARMUP_SAMPLES = 8
SAMPLES = 64
TIMEOUT_SECONDS = 15
TICK_US = 1000
STD_CYCLES_PER_US = (50, 1000)  # Atlas A2/A3, Ascend 950


def _valid_sample(row):
    t0, t1, t2, t3 = row
    if min(t0, t1, t2, t3) <= 0 or t3 < t0 or t2 < t1:
        return False
    return (t3 - t0) - (t2 - t1) >= 0


def estimate_offset(rows):
    """Of the valid four-timestamp samples, use the one with the shortest round trip.

    Each row is (t0, t1, t2, t3): t0 the local request, t1 and t2 the reply of rank 0, t3 its
    arrival here. Returns (offset to rank 0, error bound) or None when too few samples are valid.
    """
    candidates = []
    for row in rows:
        if not _valid_sample(row):
            continue
        t0, t1, t2, t3 = row
        candidates.append(((t3 - t0) - (t2 - t1), (t1 - t0) + (t2 - t3)))
    if not rows or not _valid_sample(rows[-1]) or len(candidates) * 4 < len(rows) * 3:
        return None
    rtt, offset = min(candidates, key=lambda sample: sample[0])
    rounded = offset // 2 if offset >= 0 else -(-offset // 2)
    return rounded, (rtt + 1) // 2


def snap_cycles_per_us(rate):
    for known in STD_CYCLES_PER_US:
        if abs(rate - known) <= known * 0.2:
            return int(known)
    return max(1, int(round(rate)))


def compute_reference_cycle(rank0_cycle, lead_us, cycles_per_us):
    tick = TICK_US * int(cycles_per_us)
    target = int(rank0_cycle) + int(lead_us) * int(cycles_per_us)
    return ((target + tick - 1) // tick) * tick


class ClockAlign:
    """Release the operator on every rank at the same instant of the clock of rank 0.

    ``calibrate`` measures the offset of the local system cycle against rank 0. Every
    ``launch`` then queues a kernel that spins on the device until the common deadline; the
    operator follows it on the same stream. All ranks must call both in the same order.
    """

    def __init__(self, device, group=None, lead_us=200_000, cycles_per_us=0):
        import torch
        import torch.distributed as dist

        self.group = group
        self.rank = dist.get_rank(group)
        self.world = dist.get_world_size(group)
        self.device = device
        self.lead_us = int(lead_us)
        self.library = ctypes.CDLL(flush_library())
        self.library.spot_clock_read.argtypes = [ctypes.c_uint64, ctypes.c_int32, ctypes.c_uint64]
        self.library.spot_clock_read.restype = ctypes.c_int32
        self.library.spot_clock_sleep_until.argtypes = [ctypes.c_uint64] * 4
        self.library.spot_clock_sleep_until.restype = ctypes.c_int32
        rounds = WARMUP_SAMPLES + SAMPLES
        self.ts_pre = torch.empty(rounds, dtype=torch.int64, device=device)
        self.ts_post = torch.empty(rounds, dtype=torch.int64, device=device)
        self.reply_rows = torch.empty((rounds, 2), dtype=torch.int64, device=device)
        self.stamp = torch.empty(1, dtype=torch.int64, device=device)
        self.release = torch.empty(2, dtype=torch.int64, device=device)
        if int(cycles_per_us) > 0:
            self.cycles_per_us = int(cycles_per_us)
        else:
            self.cycles_per_us = int(self._gather((self._probe_cycles_per_us(),))[0][0])
        self.timeout_cycles = TIMEOUT_SECONDS * 1_000_000 * self.cycles_per_us
        self.offset_cycles = None
        self.error_bound_cycles = None
        self.calibrated = False
        self.last_info = {}

    def _stream(self):
        import torch_npu

        return int(torch_npu.npu.current_stream().npu_stream)

    def _read(self, tensor, count):
        rc = self.library.spot_clock_read(int(tensor.data_ptr()), int(count), self._stream())
        if rc != 0:
            raise RuntimeError(f"spot_clock_read returned {rc}")

    def _sleep_until(self, deadline):
        rc = self.library.spot_clock_sleep_until(int(deadline), int(self.release.data_ptr()),
                                                 int(self.timeout_cycles), self._stream())
        if rc != 0:
            raise RuntimeError(f"spot_clock_sleep_until returned {rc}")

    def _barrier(self):
        import torch.distributed as dist

        dist.barrier(group=self.group)

    def _gather(self, values):
        import torch
        import torch.distributed as dist

        local = torch.tensor(list(values), dtype=torch.int64, device=self.device)
        peers = torch.empty((self.world * len(values),), dtype=local.dtype, device=self.device)
        dist.all_gather_into_tensor(peers, local, group=self.group)
        return peers.view(self.world, len(values)).cpu().tolist()

    def _probe_cycles_per_us(self):
        import time

        self._read(self.stamp, 1)
        cycle0 = int(self.stamp.item())
        host0 = time.monotonic_ns()
        time.sleep(0.1)
        host1 = time.monotonic_ns()
        self._read(self.stamp, 1)
        return snap_cycles_per_us((int(self.stamp.item()) - cycle0) / (max(1.0, (host1 - host0) / 1000.0)))

    def calibrate(self):
        """Eight warm-up and 64 timed round trips to rank 0 give the cycle offset of this rank."""
        import torch
        import torch.distributed as dist

        root = 0 if self.group is None else dist.get_global_rank(self.group, 0)
        rounds = WARMUP_SAMPLES + SAMPLES
        for index in range(rounds):
            self._read(self.ts_pre[index:index + 1], 1)
            self._barrier()
            if self.rank == 0:
                self._read(self.reply_rows[index], 2)
            dist.broadcast(self.reply_rows[index], src=root, group=self.group)
            self._read(self.ts_post[index:index + 1], 1)
        torch.npu.synchronize()
        self.calibrated = True
        if self.rank == 0:
            self.offset_cycles, self.error_bound_cycles = 0, 0
            return True
        pre, post, replies = self.ts_pre.cpu().tolist(), self.ts_post.cpu().tolist(), self.reply_rows.cpu().tolist()
        model = estimate_offset([(pre[i], replies[i][0], replies[i][1], post[i]) for i in range(WARMUP_SAMPLES, rounds)])
        if model is None:
            self.offset_cycles = self.error_bound_cycles = None
            return False
        self.offset_cycles, self.error_bound_cycles = int(model[0]), int(model[1])
        return True

    @contextmanager
    def launch(self, operation):
        """Yield ``before_launch``. Call it right before the operator is queued: it queues the
        release kernel so that the operator starts at the common deadline. On exit the release
        instants of all ranks are checked."""
        import torch

        info, launched = {}, False

        def before_launch():
            nonlocal launched
            if launched:
                raise RuntimeError("one launch context holds exactly one aligned launch")
            launched = True
            torch.npu.current_stream().synchronize()
            self._barrier()
            # A failed calibration is reported by the gather below as a rank without an offset.
            if not self.calibrated:
                self.calibrate()
            self._read(self.stamp, 1)
            ranks = self._gather((int(self.offset_cycles is not None), int(self.stamp.item()),
                                  int(self.error_bound_cycles or 0)))
            failed = [rank for rank, row in enumerate(ranks) if not row[0]]
            if failed:
                raise RuntimeError(f"{operation}: clock calibration failed on ranks {failed}")
            reference = compute_reference_cycle(ranks[0][1], self.lead_us, self.cycles_per_us)
            info.update(reference_cycle=int(reference), offset_cycles=int(self.offset_cycles),
                        error_bound_cycles=int(self.error_bound_cycles),
                        max_error_bound_cycles=max(int(row[2]) for row in ranks),
                        tick_cycles=TICK_US * self.cycles_per_us, cycles_per_us=self.cycles_per_us,
                        lead_us=self.lead_us)
            deadline = int(reference) - int(self.offset_cycles)
            if deadline <= 0:
                raise RuntimeError(f"{operation}: invalid deadline {deadline}")
            self._sleep_until(deadline)

        yield info, before_launch
        if not launched:
            raise RuntimeError("the aligned launch did not happen")
        offset = int(info["offset_cycles"])
        entered, released = self.release.cpu().tolist()
        observed = self._gather((entered + offset, released + offset))
        missed = [rank for rank, (start, end) in enumerate(observed) if not start < info["reference_cycle"] <= end]
        if missed:
            raise RuntimeError(f"{operation}: ranks {missed} missed the deadline")
        instants = [row[1] for row in observed]
        info["release_skew_us"] = (max(instants) - min(instants)) / self.cycles_per_us
        self.last_info = dict(info)

    def metadata(self):
        return dict(self.last_info)
