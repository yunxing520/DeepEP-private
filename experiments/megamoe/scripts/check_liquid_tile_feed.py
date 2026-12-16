"""Validate standalone LiquidQuant UB recovery and optional Cube consumption."""

import argparse
import ctypes
import fcntl
from pathlib import Path
import re
import subprocess

from bench_int8_int4 import sha, write, WORLD


def first_difference(expected, actual):
    if len(expected) != len(actual):
        raise ValueError(f"Different byte counts: {len(expected)} vs {len(actual)}")
    return next(((i, a, b) for i, (a, b) in enumerate(zip(expected, actual)) if a != b), None)


def make_tiles():
    import numpy as np
    import torch
    from deep_ep_experimental.megamoe.int4_weights import IntWeightSpec, _pack

    rng = np.random.default_rng(20261216)
    for gate in (True, False):
        # Force distinct metadata for both K groups and signed output on both sides of zero.
        codes = rng.integers(0, 16, (512, 512), dtype=np.uint8)
        step = rng.integers(9, 15, (512, 2), dtype=np.uint8)
        offset = rng.integers(9, 29, (512, 2), dtype=np.uint8)
        source = (codes[:, ::2] | codes[:, 1::2] << 4, np.ones(512, np.float32), step, offset)
        raw = tuple(torch.from_numpy(x[None]) for x in source)
        layer = "fc1" if gate else "fc2"
        weights = _pack(raw, IntWeightSpec.liquid256(0, layer), gate_up=gate, smooth=torch.ones(512))
        # Independent logical channel list and wide-integer decode; do not use packed tiles
        # or their reordered metadata as the source of the expected output.
        wide = (codes.astype(np.int16) * np.repeat(step, 256, axis=1)
                + np.repeat(offset, 256, axis=1) - 128)
        order = np.r_[0:128, 256:384, 128:256, 384:512] if gate else np.arange(512)
        for n in range(2):
            for k in range(2):
                rows = order[n * 256:(n + 1) * 256]
                expected = wide[rows, k * 256:(k + 1) * 256].astype(np.int8)
                expected = expected.reshape(256, 8, 32).transpose(1, 0, 2).tobytes()
                yield (layer, n, k), weights.tiles[0, n, k], weights.params[0, n, k], expected


def cube_input():
    import numpy as np

    rng = np.random.default_rng(3510)
    return rng.integers(-3, 4, (16, 256), dtype=np.int8)


def cube_reference(activation, expected):
    import numpy as np

    weights = np.frombuffer(expected, dtype=np.int8).reshape(8, 256, 32)
    weights = weights.transpose(1, 0, 2).reshape(256, 256)
    return activation.astype(np.int32) @ weights.T.astype(np.int32)


def verify_tiles(output, launch_tile, dma_only=False, cube=False):
    report = []
    for (layer, n, k), packed, params, expected in make_tiles():
        if dma_only:
            expected = packed.numpy().tobytes() + params.numpy().tobytes() + bytes([128]) * 32256
        if cube:
            import numpy as np

            activation = cube_input()
            actual, dots = launch_tile(packed, params, activation)
        else:
            actual = launch_tile(packed, params)
        diff = first_difference(expected, actual)
        record = dict(layer=layer, n_tile=n, k_tile=k, checked_bytes=len(expected))
        if diff is not None:
            index, a, b = diff
            if dma_only:
                region, offset = ("packed", index) if index < 32768 else (
                    ("params", index - 32768) if index < 33280 else ("sentinel", index - 33280))
                record["first_mismatch"] = dict(region=region, offset=offset, expected=a, actual=b)
                write(output / "failure.json", record)
                raise RuntimeError(f"DMA round-trip mismatch: {record}")
            stripe, within = divmod(index, 256 * 32)
            physical_n, ki = divmod(within, 32)
            step, offset = params[physical_n].tolist()
            byte = packed.reshape(-1)[index // 2].item()
            record["first_mismatch"] = dict(byte_index=index, expected_unsigned=a, actual_unsigned=b,
                                            physical_n=n * 256 + physical_n, logical_k=k * 256 + stripe * 32 + ki,
                                            packed_byte=byte, step=step, offset=offset)
            write(output / "failure.json", record)
            raise RuntimeError(f"Mirror mismatch: {record}")
        if cube:
            if dots.shape != (16, 256) or dots.dtype != np.int32:
                raise ValueError(f"Expected 16×256 INT32 Cube output, got {dots.shape} {dots.dtype}")
            expected_dots = cube_reference(activation, expected)
            bad = np.argwhere(expected_dots != dots)
            if bad.size:
                row, col = map(int, bad[0])
                record = dict(layer=layer, n_tile=n, k_tile=k, row=row, channel=col,
                              expected=int(expected_dots[row, col]), actual=int(dots[row, col]))
                write(output / "failure.json", record)
                raise RuntimeError(f"Cube INT32 mismatch: {record}")
            record["checked_int32"] = dots.size
        report.append(record)
    return report


def cpu_mirror(packed, params):
    import numpy as np

    src = packed.numpy().reshape(8, 256, 16)
    pairs = np.stack((src & 15, src >> 4), axis=-1).reshape(8, 256, 32).astype(np.int16)
    step, offset = params.numpy().T
    return (pairs * step[None, :, None] + offset[None, :, None] - 128).astype(np.int8).tobytes()


def cpu_dma_roundtrip(packed, params):
    src = packed.numpy().reshape(8, 4096)
    result = bytearray([128]) * 65536
    for half in range(2):
        span = src[:, half * 2048:(half + 1) * 2048].copy()
        for k32 in range(8):
            pos = k32 * 4096 + half * 2048
            result[pos:pos + 2048] = span[k32].tobytes()
        pos = 32768 + half * 256
        result[pos:pos + 256] = params[half * 128:(half + 1) * 128].numpy().tobytes()
    return result


def device_launcher(library, rank):
    import torch
    import torch_npu  # noqa: F401

    torch.npu.set_device(rank)
    device = torch.device(f"npu:{rank}")
    lib = ctypes.CDLL(str(library))
    call = lib.liquid_tile_feed
    call.argtypes = [ctypes.c_void_p] * 4
    call.restype = None

    def launch(packed, params, activation=None):
        data = packed.to(device)
        meta = params.to(device)
        # 0x80 is outside the valid recovered S8 range, so missed writes fail deterministically.
        extra = (4096 + 16384) if activation is not None else 0
        mirror = torch.full((65536 + extra,), 128, dtype=torch.uint8, device=device)
        if activation is not None:
            nz = activation.reshape(16, 8, 32).transpose(1, 0, 2).copy()
            mirror[65536:69632].copy_(torch.from_numpy(nz.view("uint8").reshape(-1)))
        stream = torch.npu.current_stream(device)
        call(stream.npu_stream, data.data_ptr(), meta.data_ptr(), mirror.data_ptr())
        stream.synchronize()
        result = mirror.cpu().numpy()
        if activation is not None:
            return result[:65536].tobytes(), result[69632:].view("<i4").reshape(16, 256)
        return result.tobytes()

    return launch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--library", type=Path)
    parser.add_argument("--dma-only", action="store_true", help="Check the DMA-only build")
    parser.add_argument("--cube", action="store_true", help="Check the mixed Cube probe")
    parser.add_argument("--lock", type=Path)
    parser.add_argument("--rank", type=int, choices=range(WORLD), default=0)
    args = parser.parse_args()
    if bool(args.library) != bool(args.lock):
        parser.error("The shared lock and compiled library are both required for a device launch")

    if args.cube and (args.dma_only or not args.library):
        parser.error("--cube requires a device library and cannot be combined with --dma-only")

    def verify(mode, launch, **identity):
        report = verify_tiles(args.output, launch, dma_only=args.dma_only, cube=args.cube)
        write(args.output / "result.json", dict(scope=mode, tiles=report, **identity))
        print(f"{mode}: {len(report)} tiles, {sum(r['checked_bytes'] for r in report)} bytes PASS")

    if not args.library:
        args.output.mkdir(parents=True, exist_ok=False)
        if args.dma_only:
            verify("CPU DMA-only layout model", cpu_dma_roundtrip)
        else:
            verify("CPU layout model", cpu_mirror)
        return 0

    with args.lock.open("r+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("Active phase1-v10 EP16 run")
            return 75
        args.output.mkdir(parents=True, exist_ok=False)
        smi = subprocess.check_output(["npu-smi", "info"], text=True)
        (args.output / "npu-before.log").write_text(smi)
        if (len(re.findall(r"No running processes found in NPU [0-9]+", smi)) != WORLD
                or len(re.findall(r"Ascend950PR +\| OK", smi)) != WORLD):
            print(f"EP16 unavailable; see {args.output / 'npu-before.log'}")
            return 75
        mode = "NPU Cube INT32 + UB mirror" if args.cube else ("NPU DMA round-trip" if args.dma_only else "NPU UB mirror")
        verify(mode, device_launcher(args.library.resolve(), args.rank),
               rank=args.rank, library_sha256=sha(args.library), checker_sha256=sha(__file__))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
