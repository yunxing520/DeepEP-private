# Copyright (c) 2026, Lu Lu
# Modified by liuzonggu 2026

"""Pure NumPy golden/reference for the MXFP4 + LiquidGEMM (INT8xINT4, group64) MegaMoE recipe.

The module deliberately has no Torch/Torch-NPU import so it can run in CPU-only CI.
Every numerical rule follows ``mxfp4_int8_int4_liquid_plan.md``:

* rotatequant: rotate in FP32 first (Hadamard block), then MXFP4 (E2M1 + E8M0 / 32).
* GMM1: MXFP4 x MXFP4 -> BF16 planar [gate | up], FP32 accumulation contract.
* SwigluQuant: BF16 activation, smooth2 multiply, per expanded row INT8 / FP32 scale.
* GMM2: INT8 per-token x LQQ INT4 per-group64, exact INT32 dot, FP32 scale epilogue.
* Combine: per expanded row INT8 + FP32 scale wire, FP32 slot-order reduction.
"""

from __future__ import annotations

import hashlib

import numpy as np

MX_BLOCK = 32
LQQ_GROUP_K = 64
E2M1_CODES = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=np.float32,
)
E2M1_MAG_DECODE = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float32)
E2M1_MIDPOINTS = np.array([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], dtype=np.float32)
SUPPORTED_ROTATE_BLOCKS = (32, 128)


def bf16_round(x: np.ndarray) -> np.ndarray:
    """Round float32 values to BF16 (RNE) and return them as float32 bit patterns."""
    arr = np.ascontiguousarray(x, dtype=np.float32)
    bits = arr.view(np.uint32)
    rounded = (bits + np.uint32(0x7FFF) + ((bits >> np.uint32(16)) & np.uint32(1))) & np.uint32(0xFFFF0000)
    return rounded.view(np.float32)


def round_rne(x: np.ndarray) -> np.ndarray:
    """Round-half-to-even on float32/float64 arrays, returning float32."""
    return np.rint(np.asarray(x, dtype=np.float32)).astype(np.float32)


def hadamard_matrix(block: int) -> np.ndarray:
    """Normalized Sylvester Hadamard matrix ``R`` with ``R @ R.T == I``."""
    if type(block) is not int or block not in SUPPORTED_ROTATE_BLOCKS:
        raise ValueError(f"rotate_block must be one of {SUPPORTED_ROTATE_BLOCKS}, got {block!r}")
    h = np.array([[1.0]], dtype=np.float32)
    while h.shape[0] < block:
        h = np.block([[h, h], [h, -h]]).astype(np.float32)
    return (h / np.float32(np.sqrt(block))).astype(np.float32)


def default_rotate_matrix_id(block: int) -> str:
    return f"hadamard{block}"


def resolve_rotate_matrix(block: int, matrix_id: str | None) -> tuple[str, np.ndarray]:
    if type(block) is not int or block not in SUPPORTED_ROTATE_BLOCKS:
        raise ValueError(f"rotate_block must be one of {SUPPORTED_ROTATE_BLOCKS}, got {block!r}")
    expected = default_rotate_matrix_id(block)
    if matrix_id is None:
        matrix_id = expected
    if not isinstance(matrix_id, str) or matrix_id != expected:
        raise ValueError(f"rotate_matrix_id must be {expected!r} for rotate_block={block}")
    return matrix_id, hadamard_matrix(block)


def rotation_hash(matrix: np.ndarray, matrix_id: str) -> str:
    payload = np.ascontiguousarray(matrix, dtype=np.float32).tobytes()
    return hashlib.sha256(matrix_id.encode("utf-8") + b":" + payload).hexdigest()


def smooth_hash(smooth2: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(smooth2, dtype=np.float32).tobytes()).hexdigest()


def rotate_last_dim(x: np.ndarray, block: int, matrix: np.ndarray | None = None) -> np.ndarray:
    """Apply block-diagonal Hadamard rotation along the last dimension in FP32."""
    arr = np.asarray(x, dtype=np.float32)
    if arr.ndim < 1 or arr.shape[-1] % block:
        raise ValueError(f"last dimension {arr.shape[-1] if arr.ndim else None} must be divisible by {block}")
    if matrix is None:
        matrix = hadamard_matrix(block)
    matrix = np.asarray(matrix, dtype=np.float32)
    if matrix.shape != (block, block):
        raise ValueError(f"rotation matrix must be [{block},{block}]")
    shaped = arr.reshape(*arr.shape[:-1], arr.shape[-1] // block, block)
    # Row-vector convention: x_rot[b, :] = x[b, :] @ R_block.
    return np.matmul(shaped, matrix).reshape(arr.shape).astype(np.float32)


def _e8m0_bytes_from_amax(amax: np.ndarray) -> np.ndarray:
    """E8M0 byte matching the Ascend BF16 exponent-window rule (scale = 2^(byte-127))."""
    amax = np.asarray(amax, dtype=np.float32)
    _, exponent = np.frexp(amax)  # amax = mantissa * 2**exponent, 0.5 <= mantissa < 1
    floor_log2 = exponent - 1  # floor(log2(amax)); -1 for zero
    byte = floor_log2.astype(np.int32) - 2 + 127
    byte = np.where(amax == 0.0, 0, byte)
    return np.clip(byte, 0, 254).astype(np.uint8)


def _e8m0_scale(sf: np.ndarray) -> np.ndarray:
    sf = np.asarray(sf, dtype=np.uint8)
    # E8M0 0 means 2^-127 (the device/OCP convention); 255 is NaN and rejected above.
    scale = np.zeros(sf.shape, dtype=np.float32)
    nonzero = sf != 0
    scale[nonzero] = np.exp2(sf[nonzero].astype(np.float32) - np.float32(127.0)).astype(np.float32)
    if not np.all(nonzero):  # 2^-127 is a float32 subnormal, construct by bits to avoid FTZ differences.
        scale[~nonzero] = np.array(0x00400000, dtype=np.uint32).view(np.float32)
    return scale


def _e2m1_encode_scaled(scaled: np.ndarray) -> np.ndarray:
    value = np.asarray(scaled, dtype=np.float32)
    magnitude = np.abs(value)
    # Nearest representable magnitude with ties to the even integer code.
    distances = np.abs(magnitude[..., None] - E2M1_MAG_DECODE)
    min_dist = distances.min(axis=-1, keepdims=True)
    candidates = distances == min_dist
    codes = np.arange(8, dtype=np.uint8)
    even_mask = (codes & 1) == 0
    even_candidates = candidates & even_mask
    has_even = even_candidates.any(axis=-1)
    even_code = np.argmax(even_candidates, axis=-1).astype(np.uint8)
    any_code = np.argmax(candidates, axis=-1).astype(np.uint8)
    mag_code = np.where(has_even, even_code, any_code)
    sign = np.signbit(value).astype(np.uint8) << 3
    return (mag_code | sign).astype(np.uint8)


def mxfp4_quantize(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Quantize FP32 ``[..., K]`` to packed E2M1 (low nibble even K) and E8M0/32."""
    arr = np.asarray(x, dtype=np.float32)
    if arr.ndim < 1 or arr.shape[-1] % MX_BLOCK:
        raise ValueError(f"MXFP4 requires last dimension divisible by {MX_BLOCK}")
    if not np.isfinite(arr).all():
        raise ValueError("MXFP4 quantization requires finite values")
    blocks = arr.reshape(*arr.shape[:-1], arr.shape[-1] // MX_BLOCK, MX_BLOCK)
    amax = np.abs(blocks).max(axis=-1)
    sf = _e8m0_bytes_from_amax(amax)
    scale = _e8m0_scale(sf)
    scaled = (blocks / scale[..., None]).reshape(arr.shape).astype(np.float32)
    codes = _e2m1_encode_scaled(scaled).reshape(arr.shape)
    packed = (codes[..., 0::2] | (codes[..., 1::2] << np.uint8(4))).astype(np.uint8)
    return packed, sf


def unpack_nibbles(packed: np.ndarray) -> np.ndarray:
    arr = np.asarray(packed, dtype=np.uint8)
    out = np.empty((*arr.shape[:-1], arr.shape[-1] * 2), dtype=np.uint8)
    out[..., 0::2] = arr & np.uint8(0x0F)
    out[..., 1::2] = (arr >> np.uint8(4)) & np.uint8(0x0F)
    return out


def pack_nibbles(codes: np.ndarray) -> np.ndarray:
    arr = np.asarray(codes, dtype=np.uint8)
    if arr.shape[-1] % 2:
        raise ValueError("nibble packing requires an even final dimension")
    return (arr[..., 0::2] | (arr[..., 1::2] << np.uint8(4))).astype(np.uint8)


def mxfp4_dequantize(packed: np.ndarray, sf: np.ndarray) -> np.ndarray:
    """Decode packed MXFP4 and E8M0 scales to FP32."""
    packed = np.asarray(packed, dtype=np.uint8)
    codes = unpack_nibbles(packed)
    values = E2M1_CODES[codes]
    sf = np.asarray(sf, dtype=np.uint8)
    expected = (*packed.shape[:-1], codes.shape[-1] // MX_BLOCK)
    if sf.shape != expected:
        raise ValueError(f"scale shape {sf.shape} does not match packed shape {packed.shape} (expected {expected})")
    scale = _e8m0_scale(sf).repeat(MX_BLOCK, axis=-1)
    return (values * scale).astype(np.float32)


def lqq_quantize_w2(w2_folded: np.ndarray, *, group_k: int = LQQ_GROUP_K) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """LiquidQuant two-level quantization: per-channel INT8 [-119,119] + per-group64 UINT4."""
    if group_k != LQQ_GROUP_K:
        raise ValueError(f"Only group_k={LQQ_GROUP_K} is part of the LQQ group64 recipe")
    w = np.asarray(w2_folded, dtype=np.float32)
    if w.ndim < 1 or w.shape[-1] % group_k:
        raise ValueError(f"W2 last dimension must be divisible by {group_k}")
    if not np.isfinite(w).all():
        raise ValueError("W2 must be finite")
    amax = np.abs(w).max(axis=-1)
    s1 = (np.maximum(amax, np.float32(1e-12)) / np.float32(119.0)).astype(np.float32)
    q8 = np.clip(round_rne(w / s1[..., None]), -119, 119).astype(np.int32)
    groups = w.shape[-1] // group_k
    qg = q8.reshape(*w.shape[:-1], groups, group_k)
    gmin = qg.min(axis=-1)
    gmax = qg.max(axis=-1)
    step = np.clip((gmax - gmin + 14) // 15, 1, 16).astype(np.uint8)
    step_f = step.astype(np.float32)
    q4 = np.clip(round_rne((qg - gmin[..., None]).astype(np.float32) / step_f[..., None]), 0, 15).astype(np.uint8)
    offset = (gmin + 128).astype(np.uint8)
    # Byte-carry invariant: q4*step + offset must stay in one byte.
    restored = q4.astype(np.int32) * step[..., None].astype(np.int32) + offset[..., None].astype(np.int32)
    if restored.min() < 0 or restored.max() > 255:
        raise ValueError("LiquidQuant q4*step+offset would overflow a byte")
    if (offset < 9).any() or (offset > 247).any():
        raise ValueError("LiquidQuant offset must stay in [9,247]")
    if (step < 1).any() or (step > 16).any():
        raise ValueError("LiquidQuant step must stay in [1,16]")
    packed = pack_nibbles(q4.reshape(*w.shape[:-1], w.shape[-1]))
    return packed, step, offset, s1


def decode_lqq_w2(q4_packed: np.ndarray, step: np.ndarray, offset: np.ndarray, *, group_k: int = LQQ_GROUP_K) -> np.ndarray:
    """Decode LQQ UINT4 group64 weights to signed INT8 via (q4*step+offset) XOR 0x80."""
    if group_k != LQQ_GROUP_K:
        raise ValueError(f"Only group_k={LQQ_GROUP_K} is supported")
    codes = unpack_nibbles(q4_packed)
    groups = codes.shape[-1] // group_k
    step = np.asarray(step, dtype=np.uint8)
    offset = np.asarray(offset, dtype=np.uint8)
    expected = (*codes.shape[:-1], groups)
    if step.shape != expected or offset.shape != expected:
        raise ValueError(f"step/offset shape mismatch: expected {expected}")
    u = (
        codes.reshape(*codes.shape[:-1], groups, group_k).astype(np.int32)
        * step[..., None].astype(np.int32)
        + offset[..., None].astype(np.int32)
    )
    if u.min() < 0 or u.max() > 255:
        raise ValueError("LiquidQuant byte overflow")
    biased = (u.astype(np.uint8) ^ np.uint8(0x80)).reshape(*codes.shape)
    return biased.view(np.int8).astype(np.int8, copy=False)


def swiglu_quant(y1_bf16: np.ndarray, smooth2: np.ndarray, hidden: int, intermediate: int) -> tuple[np.ndarray, np.ndarray]:
    """BF16 GMM1 output -> SwiGLU -> smooth2 -> per expanded row INT8 + FP32 scale."""
    y1 = np.asarray(y1_bf16, dtype=np.float32)
    if y1.ndim != 2 or y1.shape[1] != 2 * intermediate:
        raise ValueError(f"Y1 must be [R,{2 * intermediate}] BF16 values")
    gate = y1[:, :intermediate]
    up = y1[:, intermediate:]
    sigmoid = np.float32(1.0) / (np.float32(1.0) + np.exp(np.clip(-gate, np.float32(-80.0), np.float32(80.0))).astype(np.float32))
    act = bf16_round((gate * sigmoid * up).astype(np.float32))
    v = (act * np.asarray(smooth2, dtype=np.float32)[None, :]).astype(np.float32)
    amax = np.abs(v).max(axis=1) if v.shape[0] else np.zeros((0,), np.float32)
    s2 = np.maximum(amax, np.float32(1e-12)) / np.float32(127.0)
    if v.shape[0]:
        q2 = np.clip(round_rne(v / s2[:, None]), -127, 127).astype(np.int8)
    else:
        q2 = np.zeros(v.shape, dtype=np.int8)
    return q2, s2.astype(np.float32)


def combine_quant(y2_bf16: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per expanded row INT8 combine quantization + FP32 scale."""
    y2 = np.asarray(y2_bf16, dtype=np.float32)
    if y2.ndim != 2:
        raise ValueError("Y2 must be 2D [R,H]")
    amax = np.abs(y2).max(axis=1) if y2.shape[0] else np.zeros((0,), np.float32)
    scale = np.maximum(amax, np.float32(1e-12)) / np.float32(127.0)
    if y2.shape[0]:
        qc = np.clip(round_rne(y2 / scale[:, None]), -127, 127).astype(np.int8)
    else:
        qc = np.zeros(y2.shape, dtype=np.int8)
    return qc, scale.astype(np.float32)


# ---------------------------------------------------------------------------
# Physical layouts (all pure NumPy, reversible with unpack)
# ---------------------------------------------------------------------------

def pack_w1_nz(q1: np.ndarray) -> np.ndarray:
    """Standard NZ for packed FP4 uint8: [L, N/16, K/32, 16, 16]."""
    q1 = np.asarray(q1, dtype=np.uint8)
    if q1.ndim != 3:
        raise ValueError("q1 must be [L,N,K/2]")
    experts, n, half_k = q1.shape
    if n % 16 or half_k % 16:
        raise ValueError("FP4 NZ layout requires N%16==0 and (K/2)%16==0")
    return q1.reshape(experts, n // 16, 16, half_k // 16, 16).transpose(0, 1, 3, 2, 4).copy()


def unpack_w1_nz(q_nz: np.ndarray, experts: int, n: int, k: int) -> np.ndarray:
    arr = np.asarray(q_nz, dtype=np.uint8)
    if arr.ndim != 5 or arr.shape[0] != experts or arr.shape[3:] != (16, 16):
        raise ValueError("Invalid W1 NZ layout")
    if n % 16 or (k // 2) % 16 or arr.shape[1] != n // 16 or arr.shape[2] != k // 32:
        raise ValueError("W1 NZ shape does not match logical dimensions")
    return arr.transpose(0, 1, 3, 2, 4).reshape(experts, n, k // 2).copy()


def pack_w1_sf_blocked(sf1: np.ndarray) -> np.ndarray:
    """Blocked E8M0 scale layout matching ``_pack_weight_scale_blocks`` (N256 blocks)."""
    sf = np.asarray(sf1, dtype=np.uint8)
    if sf.ndim != 3:
        raise ValueError("sf1 must be [L,N,K/32]")
    experts, n, groups = sf.shape
    if n % 256 or groups % 2:
        raise ValueError("blocked FP4 scales require N%256==0 and K%64==0")
    pairs = groups // 2
    raw = sf.reshape(experts, n // 256, 256, pairs, 2)
    return raw.transpose(0, 1, 3, 2, 4).copy()


def unpack_w1_sf_blocked(sf_nz: np.ndarray, experts: int, n: int, k: int) -> np.ndarray:
    arr = np.asarray(sf_nz, dtype=np.uint8)
    if arr.ndim != 5 or arr.shape[0] != experts or arr.shape[3] != 256 or arr.shape[4] != 2:
        raise ValueError("Invalid W1 blocked scale layout")
    if n % 256 or (k // 32) % 2 or arr.shape[1] != n // 256 or arr.shape[2] != k // 64:
        raise ValueError("W1 scale NZ shape does not match logical dimensions")
    return arr.transpose(0, 1, 3, 2, 4).reshape(experts, n, k // 32).copy()


def pack_w2_nz(q4: np.ndarray, step: np.ndarray, offset: np.ndarray, s1: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """N256 x K64-group NZ layout for LQQ group64 weights.

    q4_nz   : [L, ceil(H/256), I/64, 256, 32] uint8 (one K64 group == 32 packed bytes)
    meta_nz : [L, ceil(H/256), I/64, 256, 2] uint8 (step, offset)
    s1_nz   : [L, ceil(H/256), 256] FP32
    """
    q4 = np.asarray(q4, dtype=np.uint8)
    step = np.asarray(step, dtype=np.uint8)
    offset = np.asarray(offset, dtype=np.uint8)
    s1 = np.asarray(s1, dtype=np.float32)
    if q4.ndim != 3 or step.ndim != 3 or offset.ndim != 3 or s1.ndim not in (2, 3):
        raise ValueError("Expected q4/step/offset [L,H,I/2 or I/64] and s1 [L,H]")
    if s1.ndim == 3 and s1.shape[0] == 1 and q4.shape[0] == 1:
        s1 = s1[0]
    if s1.ndim != 2:
        raise ValueError("s1 must be [L,H]")
    experts, n, half_k = q4.shape
    groups = half_k // 32
    if half_k % 32 or groups != step.shape[2] or step.shape[:2] != (experts, n) or offset.shape != step.shape:
        raise ValueError("LQQ group64 shapes do not match")
    if s1.shape != (experts, n):
        raise ValueError("s1 shape must be [L,H]")
    n1 = (n + 255) // 256
    padded = n1 * 256
    q_pad = np.zeros((experts, padded, half_k), dtype=np.uint8)
    q_pad[:, :n] = q4
    q_nz = q_pad.reshape(experts, n1, 256, groups, 32).transpose(0, 1, 3, 2, 4).copy()
    meta = np.stack((step, offset), axis=-1)
    meta_pad = np.zeros((experts, padded, groups, 2), dtype=np.uint8)
    meta_pad[:, :n] = meta
    meta_nz = meta_pad.reshape(experts, n1, 256, groups, 2).transpose(0, 1, 3, 2, 4).copy()
    s1_pad = np.zeros((experts, padded), dtype=np.float32)
    s1_pad[:, :n] = s1
    s1_nz = s1_pad.reshape(experts, n1, 256).copy()
    return q_nz, meta_nz, s1_nz


def unpack_w2_nz(q4_nz: np.ndarray, meta_nz: np.ndarray, s1_nz: np.ndarray, experts: int, n: int, k: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    q_nz = np.asarray(q4_nz, dtype=np.uint8)
    meta_nz = np.asarray(meta_nz, dtype=np.uint8)
    s1_nz = np.asarray(s1_nz, dtype=np.float32)
    if q_nz.ndim != 5 or q_nz.shape[0] != experts or q_nz.shape[3] != 256 or q_nz.shape[4] != 32:
        raise ValueError("Invalid W2 q4 NZ layout")
    if q_nz.shape[1] != (n + 255) // 256 or q_nz.shape[2] != k // 64:
        raise ValueError("W2 q4 NZ shape does not match logical dimensions")
    if meta_nz.shape != (*q_nz.shape[:4], 2) or s1_nz.shape != (experts, q_nz.shape[1], 256):
        raise ValueError("W2 meta/s1 NZ shape mismatch")
    n1, groups = q_nz.shape[1], q_nz.shape[2]
    q = q_nz.transpose(0, 1, 3, 2, 4).reshape(experts, n1 * 256, groups * 32)[:, :n].copy()
    meta = meta_nz.transpose(0, 1, 3, 2, 4).reshape(experts, n1 * 256, groups, 2)[:, :n].copy()
    step = meta[..., 0].copy()
    offset = meta[..., 1].copy()
    s1 = s1_nz.reshape(experts, n1 * 256)[:, :n].copy()
    return q, step, offset, s1


# ---------------------------------------------------------------------------
# Reference forward stages
# ---------------------------------------------------------------------------

def expert_forward_stages(
    a1_packed: np.ndarray,
    a1_sf: np.ndarray,
    w1_q: np.ndarray,
    w1_sf: np.ndarray,
    w2_q4: np.ndarray,
    w2_step: np.ndarray,
    w2_offset: np.ndarray,
    w2_s1: np.ndarray,
    smooth2: np.ndarray,
    *,
    hidden: int,
    intermediate: int,
) -> dict[str, np.ndarray]:
    """Run one local expert's expanded rows and return every stage for diagnostics."""
    a_deq = mxfp4_dequantize(a1_packed, a1_sf)
    if a_deq.shape[1] != hidden:
        raise ValueError("Activation hidden mismatch")
    w1_deq = mxfp4_dequantize(w1_q, w1_sf)
    if w1_deq.shape != (2 * intermediate, hidden):
        raise ValueError("W1 shape mismatch")
    rows = a_deq.shape[0]
    if rows == 0:
        empty_f = np.zeros((0, 2 * intermediate), np.float32)
        return {
            "a_deq": a_deq,
            "y1": empty_f,
            "q2": np.zeros((0, intermediate), np.int8),
            "s2": np.zeros((0,), np.float32),
            "y2": np.zeros((0, hidden), np.float32),
            "qc": np.zeros((0, hidden), np.int8),
            "sc": np.zeros((0,), np.float32),
        }
    y1 = bf16_round((a_deq @ w1_deq.T).astype(np.float32))
    q2, s2 = swiglu_quant(y1, smooth2, hidden, intermediate)
    w2_i8 = decode_lqq_w2(w2_q4, w2_step, w2_offset)
    if w2_i8.shape != (hidden, intermediate):
        raise ValueError("W2 decoded shape mismatch")
    dot64 = q2.astype(np.int64) @ w2_i8.T.astype(np.int64)
    if dot64.size and (dot64.min() < -(1 << 31) or dot64.max() > (1 << 31) - 1):
        raise OverflowError("GMM2 INT32 accumulator overflow")
    dot = dot64.astype(np.int32)
    y2 = bf16_round((dot.astype(np.float32) * s2[:, None] * w2_s1[None, :]).astype(np.float32))
    qc, sc = combine_quant(y2)
    return {"a_deq": a_deq, "y1": y1, "q2": q2, "s2": s2, "y2": y2, "qc": qc, "sc": sc}


def _weight_np_fields(weights) -> dict[str, np.ndarray]:
    if hasattr(weights, "_np"):
        return weights._np
    if isinstance(weights, dict):
        return weights
    fields = {}
    for name in (
        "w1_q",
        "w1_sf",
        "w2_q4",
        "w2_step",
        "w2_offset",
        "w2_s1",
        "smooth2",
    ):
        value = getattr(weights, name)
        if hasattr(value, "detach"):
            value = value.detach().cpu().numpy()
        fields[name] = np.ascontiguousarray(value)
    return fields


def full_reference(
    ranks_x,
    ranks_idx,
    ranks_probs,
    ranks_weights,
    *,
    rotate_block: int = 128,
    rotate_matrix_id: str | None = None,
    return_stages: bool = False,
):
    """Full EP reference. Each rank input is ``[B_s,H]`` BF16-valued FP32 / IDs / probs.

    ``ranks_weights`` is a list (one per rank) of prepared weight objects/dicts holding
    that rank's local experts. Returns ``(outputs, counts, stages)`` where outputs are
    per-rank BF16-valued FP32 arrays and counts are per-rank local expert counts.
    """
    world = len(ranks_x)
    if not (len(ranks_idx) == len(ranks_probs) == len(ranks_weights) == world) or world == 0:
        raise ValueError("All per-rank inputs and weights lists must have the same non-empty length")
    _, matrix = resolve_rotate_matrix(rotate_block, rotate_matrix_id)
    hidden = np.asarray(ranks_x[0]).shape[1]
    first_fields = _weight_np_fields(ranks_weights[0])
    # W1 shape is [L, 2I, H/2], so I = N / 2.
    local_experts = first_fields["w1_q"].shape[0]
    intermediate = first_fields["w1_q"].shape[1] // 2
    total_experts = world * local_experts
    for rank in range(world):
        fields = _weight_np_fields(ranks_weights[rank])
        if fields["w1_q"].shape[0] != local_experts or fields["w2_q4"].shape[0] != local_experts:
            raise ValueError("All ranks must own the same number of local experts")
        if fields["w1_q"].shape[1:] != (2 * intermediate, hidden // 2):
            raise ValueError("W1 shape mismatch across ranks")
        if fields["w2_q4"].shape[1:] != (hidden, intermediate // 2):
            raise ValueError("W2 shape mismatch across ranks")

    # Dispatch quantization: each source token is rotated+quantized exactly once.
    q_x = []
    sf_x = []
    for rank in range(world):
        x = np.asarray(ranks_x[rank], dtype=np.float32)
        x_rot = rotate_last_dim(x, rotate_block, matrix)
        q, sf = mxfp4_quantize(x_rot)
        q_x.append(q)
        sf_x.append(sf)

    outputs = []
    stats = []
    stages_out = {}
    # Accumulate slot results per source token.
    slot_qc = []
    slot_sc = []
    for rank in range(world):
        ids = np.asarray(ranks_idx[rank], dtype=np.int64)
        bs, topk = ids.shape
        slot_qc.append(np.zeros((bs, topk, hidden), dtype=np.int8))
        slot_sc.append(np.zeros((bs, topk), dtype=np.float32))

    for dst_rank in range(world):
        fields = _weight_np_fields(ranks_weights[dst_rank])
        counts = np.zeros(local_experts, dtype=np.int64)
        # Expanded row order: local expert -> source rank -> source token -> topk slot.
        for le in range(local_experts):
            rows = []
            for src_rank in range(world):
                ids = np.asarray(ranks_idx[src_rank], dtype=np.int64)
                tokens, slots = np.where(ids == dst_rank * local_experts + le)
                if tokens.size:
                    for tok, slot in zip(tokens.tolist(), slots.tolist(), strict=True):
                        rows.append((src_rank, tok, slot))
            counts[le] = len(rows)
            if not rows:
                # Still validate empty expert quantization contract is a no-op.
                continue
            a1_packed = np.stack([q_x[src][tok] for src, tok, _ in rows]).astype(np.uint8)
            a1_sf = np.stack([sf_x[src][tok] for src, tok, _ in rows]).astype(np.uint8)
            stages = expert_forward_stages(
                a1_packed,
                a1_sf,
                fields["w1_q"][le],
                fields["w1_sf"][le],
                fields["w2_q4"][le],
                fields["w2_step"][le],
                fields["w2_offset"][le],
                fields["w2_s1"][le],
                fields["smooth2"],
                hidden=hidden,
                intermediate=intermediate,
            )
            for row_idx, (src, tok, slot) in enumerate(rows):
                slot_qc[src][tok, slot] = stages["qc"][row_idx]
                slot_sc[src][tok, slot] = stages["sc"][row_idx]
            if return_stages:
                stages_out[(dst_rank, le)] = {"rows": rows, **stages}
        stats.append(counts)

    for rank in range(world):
        bs, topk = np.asarray(ranks_idx[rank]).shape
        probs = np.asarray(ranks_probs[rank], dtype=np.float32)
        acc = np.zeros((bs, hidden), dtype=np.float32)
        for slot in range(topk):
            contribution = slot_qc[rank][:, slot].astype(np.float32) * slot_sc[rank][:, slot, None]
            acc = (acc + contribution * probs[:, slot, None]).astype(np.float32)
        outputs.append(bf16_round(acc))
    if return_stages:
        return outputs, stats, stages_out
    return outputs, stats
