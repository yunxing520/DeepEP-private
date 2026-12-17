# Copyright (c) 2026, Lu Lu
# Modified by liuzonggu 2026

"""MXFP4 GMM1 + LiquidGEMM (INT8xINT4, group64) GMM2 MegaMoE recipe.

This module implements the public weight-preparation and forward API described in
``mxfp4_int8_int4_liquid_plan.md``.  Weight preparation follows the exact offline math
(rotatequant -> MXFP4; smooth fold -> LQQ group64) and materializes the logical and
physical NZ layouts.  The forward path is a correctness-first eager bring-up backend:
it uses device matmuls on Ascend NPU and ``torch.distributed`` collectives, while the
bit-exact CPU golden lives in :mod:`mxfp4_liquid_reference`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .mxfp4_liquid_reference import (
    LQQ_GROUP_K,
    MX_BLOCK,
    E2M1_CODES,
    bf16_round,
    combine_quant,
    decode_lqq_w2,
    default_rotate_matrix_id,
    full_reference,
    hadamard_matrix,
    lqq_quantize_w2,
    mxfp4_dequantize,
    mxfp4_quantize,
    pack_w1_nz,
    pack_w1_sf_blocked,
    pack_w2_nz,
    resolve_rotate_matrix,
    rotate_last_dim,
    rotation_hash,
    smooth_hash,
    swiglu_quant,
    unpack_w1_nz,
    unpack_w1_sf_blocked,
    unpack_w2_nz,
)

PACKING_VERSION = 1


def _is_torch_tensor(value) -> bool:
    return hasattr(value, "detach") and hasattr(value, "device") and hasattr(value, "dtype")


def _expert_to_numpy_f32(value, index: int, name: str) -> np.ndarray:
    """Read one expert slice into a contiguous FP32 NumPy array without a full-tensor copy."""
    if _is_torch_tensor(value):
        import torch

        if value.ndim != 3:
            raise ValueError(f"{name} must be a 3D tensor [experts, N, K]")
        if value.dtype not in (torch.float32, torch.bfloat16, torch.float16):
            raise TypeError(f"{name} must be floating point FP32/BF16/FP16, got {value.dtype}")
        slice_f32 = value[index].detach().to(torch.float32).cpu().contiguous()
        array = slice_f32.numpy().astype(np.float32, copy=True)
    else:
        array = np.asarray(value)
        if array.ndim != 3:
            raise ValueError(f"{name} must have shape [experts, N, K]")
        if not np.issubdtype(array.dtype, np.floating):
            raise TypeError(f"{name} must be floating point")
        array = np.ascontiguousarray(array[index], dtype=np.float32).copy()
    if not np.isfinite(array).all():
        raise ValueError(f"{name}[{index}] contains non-finite values")
    return array


def _to_numpy_f32(value, name: str) -> np.ndarray:
    if _is_torch_tensor(value):
        import torch

        if value.dtype not in (torch.float32, torch.bfloat16, torch.float16):
            raise TypeError(f"{name} must be floating point FP32/BF16/FP16, got {value.dtype}")
        array = value.detach().to(torch.float32).cpu().contiguous().numpy().astype(np.float32, copy=True)
    else:
        array = np.asarray(value)
        if not np.issubdtype(array.dtype, np.floating):
            raise TypeError(f"{name} must be floating point")
        array = np.ascontiguousarray(array, dtype=np.float32).copy()
    if not np.isfinite(array).all():
        raise ValueError(f"{name} contains non-finite values")
    return array


def _shape3(value) -> tuple[int, int, int]:
    if _is_torch_tensor(value):
        shape = tuple(value.shape)
    else:
        shape = np.asarray(value).shape
    if len(shape) != 3:
        raise ValueError("weights must be 3D [experts, N, K]")
    return int(shape[0]), int(shape[1]), int(shape[2])


class _WeightWrapper:
    def __init__(self, source):
        self.use_torch = _is_torch_tensor(source)
        self.device = getattr(source, "device", None) if self.use_torch else None

    def wrap(self, array):
        array = np.ascontiguousarray(array)
        if not self.use_torch:
            return array
        import torch

        tensor = torch.from_numpy(array)
        if self.device is not None and str(self.device) != "cpu":
            tensor = tensor.to(self.device)
        return tensor.contiguous()


class Mxfp4LiquidW1View:
    """Convenience view keeping both flat weight fields and ``unpack()``."""

    def __init__(self, owner: "Mxfp4LiquidWeights"):
        self._owner = owner

    @property
    def q(self):
        return self._owner.w1_q

    @property
    def sf(self):
        return self._owner.w1_sf

    @property
    def q_nz(self):
        return self._owner.w1_q_nz

    @property
    def sf_nz(self):
        return self._owner.w1_sf_nz

    def unpack(self):
        return self._owner.unpack_w1()


class Mxfp4LiquidW2View:
    """Convenience view for the LiquidGEMM LQQ group64 projection."""

    def __init__(self, owner: "Mxfp4LiquidWeights"):
        self._owner = owner

    @property
    def q4(self):
        return self._owner.w2_q4

    @property
    def step(self):
        return self._owner.w2_step

    @property
    def offset(self):
        return self._owner.w2_offset

    @property
    def s1(self):
        return self._owner.w2_s1

    @property
    def q4_nz(self):
        return self._owner.w2_q4_nz

    @property
    def meta_nz(self):
        return self._owner.w2_meta_nz

    @property
    def s1_nz(self):
        return self._owner.w2_s1_nz

    def unpack(self):
        return self._owner.unpack_w2()


@dataclass
class Mxfp4LiquidWeights:
    """Immutable prepared weights for the MXFP4 + LiquidGEMM MegaMoE recipe."""

    w1_q: object
    w1_sf: object
    w1_q_nz: object
    w1_sf_nz: object
    w2_q4: object
    w2_step: object
    w2_offset: object
    w2_s1: object
    w2_q4_nz: object
    w2_meta_nz: object
    w2_s1_nz: object
    smooth2: object
    w1_rotate_block: int
    w1_rotate_matrix_id: str
    w1_rotate_hash: str
    smooth2_hash: str
    w2_folded: bool
    num_experts: int
    hidden: int
    intermediate_hidden: int
    packing_version: int = PACKING_VERSION
    group_k: int = LQQ_GROUP_K
    mx_block: int = MX_BLOCK

    def __post_init__(self):
        self._np = {}
        self._rotation_matrix = None
        self._device_caches = {}
        self.w1 = Mxfp4LiquidW1View(self)
        self.w2 = Mxfp4LiquidW2View(self)

    @property
    def version(self) -> int:
        return self.packing_version

    @property
    def w1_sf_pairs(self):
        """E8M0 scales viewed as ``[L, N, ceil(H/64), 2]``."""
        import numpy as np

        pairs = self.hidden // 64
        if _is_torch_tensor(self.w1_sf):
            return self.w1_sf.reshape(self.num_experts, 2 * self.intermediate_hidden, pairs, 2)
        return np.asarray(self.w1_sf).reshape(self.num_experts, 2 * self.intermediate_hidden, pairs, 2)

    @property
    def w2_step_nz(self):
        if _is_torch_tensor(self.w2_meta_nz):
            return self.w2_meta_nz[..., 0]
        import numpy as np

        return np.asarray(self.w2_meta_nz)[..., 0]

    @property
    def w2_offset_nz(self):
        if _is_torch_tensor(self.w2_meta_nz):
            return self.w2_meta_nz[..., 1]
        import numpy as np

        return np.asarray(self.w2_meta_nz)[..., 1]

    def _set_numpy_fields(self, fields: dict[str, np.ndarray], matrix: np.ndarray):
        self._np = fields
        self._rotation_matrix = matrix

    def numpy_fields(self) -> dict[str, np.ndarray]:
        if self._np:
            return self._np
        fields = {}
        for name in ("w1_q", "w1_sf", "w2_q4", "w2_step", "w2_offset", "w2_s1", "smooth2"):
            value = getattr(self, name)
            if _is_torch_tensor(value):
                value = value.detach().cpu().numpy()
            fields[name] = np.ascontiguousarray(value)
        self._np = fields
        return fields

    def unpack_w1(self):
        return self.w1_q, self.w1_sf

    def unpack_w2(self):
        return self.w2_q4, self.w2_step, self.w2_offset, self.w2_s1

    def unpack(self):
        return (*self.unpack_w1(), *self.unpack_w2())

    def unpack_physical(self) -> dict[str, np.ndarray]:
        """Reconstruct logical packed arrays from the physical NZ fields (NumPy)."""
        fields = self.numpy_fields()
        q1 = unpack_w1_nz(fields["w1_q_nz"], self.num_experts, 2 * self.intermediate_hidden, self.hidden)
        sf1 = unpack_w1_sf_blocked(fields["w1_sf_nz"], self.num_experts, 2 * self.intermediate_hidden, self.hidden)
        q4, step, offset, s1 = unpack_w2_nz(
            fields["w2_q4_nz"],
            fields["w2_meta_nz"],
            fields["w2_s1_nz"],
            self.num_experts,
            self.hidden,
            self.intermediate_hidden,
        )
        return {"w1_q": q1, "w1_sf": sf1, "w2_q4": q4, "w2_step": step, "w2_offset": offset, "w2_s1": s1}

    def verify_layout_roundtrip(self) -> bool:
        """Validate every physical NZ layout round-trips to the logical arrays."""
        fields = self.numpy_fields()
        restored = self.unpack_physical()
        for name, value in restored.items():
            if not np.array_equal(value, fields[name]):
                raise ValueError(f"Physical layout round-trip mismatch for {name}")
        if not np.array_equal(self.numpy_fields()["smooth2"], _to_numpy_f32(self.smooth2, "smooth2")):
            raise ValueError("smooth2 cache mismatch")
        return True

    def rotation_matrix(self) -> np.ndarray:
        if self._rotation_matrix is None:
            _, matrix = resolve_rotate_matrix(self.w1_rotate_block, self.w1_rotate_matrix_id)
            self._rotation_matrix = matrix
        return self._rotation_matrix

    def _cache(self, device):
        key = str(device)
        cache = self._device_caches.get(key)
        if cache is None:
            cache = {
                "w1_bf16": [None] * self.num_experts,
                "w2_i8": [None] * self.num_experts,
                "s1": None,
                "smooth2": None,
            }
            self._device_caches[key] = cache
        return cache

    def device_smooth2(self, device):
        import torch

        cache = self._cache(device)
        if cache["smooth2"] is None:
            cache["smooth2"] = torch.from_numpy(self.numpy_fields()["smooth2"]).to(device=device, dtype=torch.float32)
        return cache["smooth2"]

    def device_s1(self, device):
        import torch

        cache = self._cache(device)
        if cache["s1"] is None:
            cache["s1"] = torch.from_numpy(self.numpy_fields()["w2_s1"]).to(device=device, dtype=torch.float32)
        return cache["s1"]

    def device_w1_bf16(self, expert: int, device):
        import torch

        cache = self._cache(device)
        tensor = cache["w1_bf16"][expert]
        if tensor is None:
            fields = self.numpy_fields()
            deq = mxfp4_dequantize(fields["w1_q"][expert], fields["w1_sf"][expert])
            tensor = torch.from_numpy(deq).to(device=device, dtype=torch.bfloat16).contiguous()
            cache["w1_bf16"][expert] = tensor
        return tensor

    def device_w2_i8(self, expert: int, device):
        import torch

        cache = self._cache(device)
        tensor = cache["w2_i8"][expert]
        if tensor is None:
            fields = self.numpy_fields()
            decoded = decode_lqq_w2(fields["w2_q4"][expert], fields["w2_step"][expert], fields["w2_offset"][expert])
            tensor = torch.from_numpy(np.ascontiguousarray(decoded)).to(device=device, dtype=torch.int8).contiguous()
            cache["w2_i8"][expert] = tensor
        return tensor


def prepare_mxfp4_liquid_weights(
    w1,
    w2,
    smooth2,
    *,
    rotate_block: int = 128,
    rotate_matrix_id: str | None = None,
    w2_folded: bool = False,
) -> Mxfp4LiquidWeights:
    """Prepare immutable MXFP4 W1 (rotatequant) and LQQ group64 W2 weights.

    Parameters
    ----------
    w1 : [L, 2I, H] FP32/BF16 tensor or ndarray in planar ``[gate | up]`` order.
    w2 : [L, H, I] FP32/BF16 tensor or ndarray.
    smooth2 : [I] FP32 tensor or ndarray with finite positive values.
    rotate_block : 128 or 32; Hadamard block size, applied before MXFP4 quantization.
    rotate_matrix_id : optional fixed matrix identity (defaults to ``hadamard{block}``).
    w2_folded : if True, W2 is already divided by smooth2.
    """
    if type(rotate_block) is not int or rotate_block not in (32, 128):
        raise ValueError("rotate_block must be 32 or 128")
    if type(w2_folded) is not bool:
        raise TypeError("w2_folded must be bool")
    _, matrix = resolve_rotate_matrix(rotate_block, rotate_matrix_id)
    matrix_id = rotate_matrix_id or default_rotate_matrix_id(rotate_block)

    experts, two_i, hidden = _shape3(w1)
    w2_experts, hidden2, intermediate = _shape3(w2)
    if experts <= 0 or hidden <= 0 or intermediate <= 0 or two_i != 2 * intermediate:
        raise ValueError("W1 must be [L,2I,H] with positive dimensions")
    if w2_experts != experts or hidden2 != hidden:
        raise ValueError("W1 and W2 expert/hidden dimensions must match")
    if hidden % 128 or intermediate % 128:
        raise ValueError("Baseline recipe requires H%128==0 and I%128==0")
    if hidden % rotate_block:
        raise ValueError(f"H={hidden} must be divisible by rotate_block={rotate_block}")

    if _is_torch_tensor(w1) or _is_torch_tensor(w2) or _is_torch_tensor(smooth2):
        if not (_is_torch_tensor(w1) and _is_torch_tensor(w2) and _is_torch_tensor(smooth2)):
            raise TypeError("Pass either all Torch tensors or all NumPy arrays")
        if w1.device != w2.device or smooth2.device != w1.device:
            raise ValueError("W1, W2 and smooth2 must reside on the same device")
        wrapper = _WeightWrapper(w1)
    else:
        wrapper = _WeightWrapper(None)

    smooth2_np = _to_numpy_f32(smooth2, "smooth2")
    if smooth2_np.ndim == 2 and smooth2_np.shape[0] == 1:
        smooth2_np = smooth2_np[0]
    if smooth2_np.ndim != 1 or smooth2_np.shape[0] != intermediate:
        raise ValueError(f"smooth2 must be FP32 [I={intermediate}]")
    if not (smooth2_np > 0).all():
        raise ValueError("smooth2 must be finite and strictly positive")

    w1_q = np.empty((experts, two_i, hidden // 2), dtype=np.uint8)
    w1_sf = np.empty((experts, two_i, hidden // MX_BLOCK), dtype=np.uint8)
    w2_q4 = np.empty((experts, hidden, intermediate // 2), dtype=np.uint8)
    w2_step = np.empty((experts, hidden, intermediate // LQQ_GROUP_K), dtype=np.uint8)
    w2_offset = np.empty((experts, hidden, intermediate // LQQ_GROUP_K), dtype=np.uint8)
    w2_s1 = np.empty((experts, hidden), dtype=np.float32)

    for expert in range(experts):
        w1_e = _expert_to_numpy_f32(w1, expert, "w1")
        w1_rot = rotate_last_dim(w1_e, rotate_block, matrix)
        q, sf = mxfp4_quantize(w1_rot)
        w1_q[expert] = q
        w1_sf[expert] = sf
        del w1_e, w1_rot

        w2_e = _expert_to_numpy_f32(w2, expert, "w2")
        if w2_e.shape != (hidden, intermediate):
            raise ValueError("W2 expert slice shape mismatch")
        if not w2_folded:
            w2_e = (w2_e / smooth2_np[None, :]).astype(np.float32)
        packed, step, offset, s1 = lqq_quantize_w2(w2_e)
        w2_q4[expert] = packed
        w2_step[expert] = step
        w2_offset[expert] = offset
        w2_s1[expert] = s1
        del w2_e

    w1_q_nz = pack_w1_nz(w1_q)
    w1_sf_nz = pack_w1_sf_blocked(w1_sf)
    w2_q4_nz, w2_meta_nz, w2_s1_nz = pack_w2_nz(w2_q4, w2_step, w2_offset, w2_s1)

    rot_hash = rotation_hash(matrix, matrix_id)
    s2_hash = smooth_hash(smooth2_np)

    wrapped = {
        "w1_q": wrapper.wrap(w1_q),
        "w1_sf": wrapper.wrap(w1_sf),
        "w1_q_nz": wrapper.wrap(w1_q_nz),
        "w1_sf_nz": wrapper.wrap(w1_sf_nz),
        "w2_q4": wrapper.wrap(w2_q4),
        "w2_step": wrapper.wrap(w2_step),
        "w2_offset": wrapper.wrap(w2_offset),
        "w2_s1": wrapper.wrap(w2_s1),
        "w2_q4_nz": wrapper.wrap(w2_q4_nz),
        "w2_meta_nz": wrapper.wrap(w2_meta_nz),
        "w2_s1_nz": wrapper.wrap(w2_s1_nz),
        "smooth2": wrapper.wrap(smooth2_np),
    }
    weights = Mxfp4LiquidWeights(
        **wrapped,
        w1_rotate_block=rotate_block,
        w1_rotate_matrix_id=matrix_id,
        w1_rotate_hash=rot_hash,
        smooth2_hash=s2_hash,
        w2_folded=w2_folded,
        num_experts=experts,
        hidden=hidden,
        intermediate_hidden=intermediate,
        packing_version=PACKING_VERSION,
        group_k=LQQ_GROUP_K,
        mx_block=MX_BLOCK,
    )
    weights._set_numpy_fields(
        {
            "w1_q": w1_q,
            "w1_sf": w1_sf,
            "w1_q_nz": w1_q_nz,
            "w1_sf_nz": w1_sf_nz,
            "w2_q4": w2_q4,
            "w2_step": w2_step,
            "w2_offset": w2_offset,
            "w2_s1": w2_s1,
            "w2_q4_nz": w2_q4_nz,
            "w2_meta_nz": w2_meta_nz,
            "w2_s1_nz": w2_s1_nz,
            "smooth2": smooth2_np,
        },
        matrix,
    )
    return weights


def workspace_layout(max_rows: int, hidden: int, intermediate: int) -> dict[str, tuple[int, int]]:
    """Return logical ``(offset_bytes, size_bytes)`` of the plan's workspace regions.

    Offsets follow the alignments in plan section 4.2 (256B row alignment); A1 and sfA
    remain separate blocks so GMM1 loaders do not interleave scales with packed data.
    """
    if max_rows <= 0 or hidden <= 0 or intermediate <= 0 or hidden % 32 or intermediate % 64:
        raise ValueError("Invalid workspace dimensions")

    def align256(n: int) -> int:
        return (n + 255) // 256 * 256

    regions = {}
    offset = 0
    for name, row_bytes in (
        ("expandedA1", align256(hidden // 2)),
        ("expandedSfA", align256(hidden // 32)),
        ("gmm1Out", align256(2 * intermediate * 2)),
        ("actQ", align256(intermediate)),
        ("actScale", align256(4)),
        ("gmm2Out", align256(hidden * 2)),
        ("combineQ", align256(hidden)),
        ("combineScale", align256(4)),
    ):
        size = align256(max_rows * row_bytes)
        regions[name] = (offset, size)
        offset += size
    return regions


# Eager runtime helpers are kept in a separate module to keep the weight schema here small.
from .mxfp4_liquid_runtime import run_liquid_mega_moe, mxfp4_liquid_mega_moe  # noqa: E402

__all__ = [
    "Mxfp4LiquidWeights",
    "Mxfp4LiquidW1View",
    "Mxfp4LiquidW2View",
    "prepare_mxfp4_liquid_weights",
    "mxfp4_liquid_mega_moe",
    "workspace_layout",
    "PACKING_VERSION",
    "bf16_round",
    "combine_quant",
    "full_reference",
    "hadamard_matrix",
    "lqq_quantize_w2",
    "mxfp4_dequantize",
    "mxfp4_quantize",
    "rotate_last_dim",
    "swiglu_quant",
]
