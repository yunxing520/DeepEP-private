"""Lossless checkpoint conversion for integer MegaMoE: 256x256 tiles, Group256 scales for the
integer encodings and one LiquidQuant step and offset per 64 weights along K."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from typing import TYPE_CHECKING

from .api import _deinterleave_gate_up_128, _interleave_gate_up_128

if TYPE_CHECKING:
    from torch import Tensor


@dataclass(frozen=True)
class IntWeightSpec:
    """Explicit checkpoint format. liquid256 uses folded K-packed weights in 256x256 tiles, one
    UINT8 step and offset per 64 weights along K, and shared activation multipliers."""

    encoding: str = "signed_group"
    group_k: int = 256
    nibble_order: str = "low_first"
    zero_mode: str = "none"
    layer_id: int = 0
    smooth_id: str = ""
    folded: bool = False

    @classmethod
    def liquid256(cls, layer_id: int, smooth_id: str, *, nibble_order="low_first"):
        """Bind a projection to the layer and Smooth identity from its checkpoint."""
        return cls(
            "liquid256", group_k=64, nibble_order=nibble_order, layer_id=layer_id, smooth_id=smooth_id, folded=True
        )

    def __post_init__(self):
        if self.encoding not in ("signed_group", "unsigned_group", "liquid256"):
            raise ValueError(f"Unsupported INT4 encoding {self.encoding!r}")
        if type(self.group_k) is not int:
            raise ValueError(f"group_k must be an integer, got {self.group_k!r}")
        if self.encoding == "liquid256":
            if type(self.layer_id) is not int or self.layer_id < 0:
                raise ValueError("LiquidQuant requires a nonnegative layer_id")
            if not isinstance(self.smooth_id, str) or not self.smooth_id or self.folded is not True:
                raise ValueError("LiquidQuant requires folded weights with a smooth_id")
            if self.zero_mode != "none":
                raise ValueError("LiquidQuant uses step and offset instead of zero points")
            if self.group_k != 64:
                raise ValueError(f"LiquidQuant takes group_k 64, got {self.group_k}")
        else:
            if self.folded or self.smooth_id:
                raise ValueError("Smooth metadata requires liquid256")
            if self.group_k != 256:
                raise ValueError(f"group_k must be 256, got {self.group_k}")
        if self.nibble_order not in ("low_first", "high_first"):
            raise ValueError(f"Unsupported nibble_order {self.nibble_order!r}")
        if self.zero_mode not in ("none", "integer"):
            raise ValueError(f"Unsupported zero_mode {self.zero_mode!r}")


@dataclass(frozen=True)
class Int4Projection:
    tiles: Tensor
    scales: Tensor
    zeros: Tensor | None
    spec: IntWeightSpec
    gate_up: bool
    params: Tensor | None = None
    smooth: Tensor | None = None
    smooth_hash: str = ""

    def tensors(self):
        if self.params is not None:
            return self.tiles, self.scales, self.params, self.smooth
        return (self.tiles, self.scales) if self.zeros is None else (self.tiles, self.scales, self.zeros)

    def merged(self):
        """[E, N256, K256, 34816]: the packed bytes of every tile followed by its
        2 KiB of metadata; the MIX kernel reads a tile with one command."""
        import torch

        cached = getattr(self, "_merged", None)
        if cached is None:
            if self.params is None:
                raise ValueError("Only liquid256 tiles carry metadata")
            experts, nb, groups = self.tiles.shape[:3]
            packed, meta = 256 * 256 // 2, 256 * 4 * 2
            cached = torch.empty((experts, nb, groups, packed + meta), dtype=torch.uint8, device=self.tiles.device)
            cached[..., :packed] = self.tiles.reshape(experts, nb, groups, packed)
            cached[..., packed:] = self.params.reshape(experts, nb, groups, meta)
            object.__setattr__(self, "_merged", cached)
        return cached

    def unpack(self):
        """Recover the exact checkpoint bytes and logical metadata, including nibble order."""
        experts, nb, groups = self.tiles.shape[:3]
        packed = self.tiles.permute(0, 1, 4, 5, 2, 3, 6).reshape(experts, nb * 256, groups * 128)
        if self.spec.nibble_order == "high_first":
            packed = _swap_nibbles(packed)
        values = [packed]
        if self.params is not None:
            # [E, N256, K256, 4, 256]: four K64 groups per tile, each with 256 rows.
            values.append(self.scales.reshape(experts, nb * 256))
            for tensor in self.params.unbind(-1):
                values.append(tensor.permute(0, 1, 4, 2, 3).reshape(experts, nb * 256, groups * 4))
        else:
            for tensor in self.tensors()[1:]:
                values.append(tensor.transpose(2, 3).reshape(experts, nb * 256, groups))
        if self.gate_up:
            values = [_deinterleave_gate_up_128(value) for value in values]
        return tuple(value.contiguous() for value in values)


@dataclass(frozen=True)
class Int4Weights:
    w1: Int4Projection
    w2: Int4Projection

    @property
    def spec(self):
        return self.w1.spec, self.w2.spec


def _swap_nibbles(packed):
    return (packed >> 4) | ((packed & 15) << 4)


def _validate_liquid(packed, step, offset, name):
    """Check actual nibble maxima in bounded chunks before using byte arithmetic."""
    import torch

    valid = (step >= 1) & (step <= 16) & (offset >= 9) & (offset <= 247)
    if not valid.all().item():
        raise ValueError(f"{name} requires LiquidQuant step in [1,16] and offset in [9,247]")
    # A legal group need not use code 15. Only the highest *present* code matters.
    # 32 bytes are the 64 weights of one K64 group.
    pairs = packed.view(-1, 32)
    checks = []
    for start in range(0, pairs.size(0), 65536):
        block = pairs[start : start + 65536]
        maximum = torch.maximum(block & 15, block >> 4).amax(1).int()
        span = slice(start, start + block.size(0))
        value = maximum * step.view(-1)[span].int() + offset.view(-1)[span].int()
        checks.append((value <= 255).all())
    if not torch.stack(checks).all().item():
        raise ValueError(f"{name} LiquidQuant code would overflow a byte")


def _pack(raw, spec, *, gate_up, smooth):
    import torch

    name = "W1" if gate_up else "W2"
    liquid = spec.encoding == "liquid256"
    if not liquid and smooth is not None:
        raise ValueError("Smooth requires liquid256")
    expected = 4 if liquid else (3 if spec.zero_mode == "integer" else 2)
    if not isinstance(raw, tuple) or len(raw) != expected or not all(isinstance(t, torch.Tensor) for t in raw):
        raise TypeError(f"{name} requires a tuple of {expected} tensors for {spec.encoding}")
    packed, scales = raw[:2]
    if packed.ndim != 3 or packed.dtype != torch.uint8:
        raise ValueError(f"{name} requires uint8 [E,N,K/2]")
    experts, n, half_k = packed.shape
    if min(packed.shape) <= 0 or n % 256 or half_k % 128:
        raise ValueError(f"{name} requires positive dimensions and N,K divisible by 256, got {packed.shape}")
    groups = half_k // 128
    meta_shape = (experts, n, groups)
    if any(t.device != packed.device or not t.is_contiguous() for t in raw):
        raise ValueError(f"{name} tensors must be contiguous and on one device")
    scale_shape = (experts, n) if liquid else meta_shape
    if scales.shape != scale_shape or scales.dtype != torch.float32:
        raise ValueError(f"{name} expected FP32 scales {scale_shape}, got {scales.dtype} {scales.shape}")
    if not (torch.isfinite(scales) & (scales > 0)).all().item():
        raise ValueError(f"{name} scales must be finite and positive")
    if liquid:
        step, offset = raw[2:]
        liquid_shape = (experts, n, half_k * 2 // spec.group_k)
        if any(t.dtype != torch.uint8 or t.shape != liquid_shape for t in (step, offset)):
            raise ValueError(f"{name} requires UINT8 step and offset {liquid_shape}")
        _validate_liquid(packed, step, offset, name)
        if not isinstance(smooth, torch.Tensor) or smooth.shape != (half_k * 2,) or smooth.dtype != torch.float32:
            raise ValueError(f"{name} requires a shared FP32 Smooth multiplier [{half_k * 2}]")
        if smooth.device != packed.device or not smooth.is_contiguous():
            raise ValueError(f"{name} Smooth must be contiguous on {packed.device}")
        smooth = smooth.detach().clone()
        host = smooth.cpu()
        if not (torch.isfinite(host) & (host > 0)).all().item():
            raise ValueError(f"{name} Smooth must be finite and positive")
        digest = hashlib.sha256(host.numpy().tobytes()).hexdigest()
    elif expected == 3:
        zeros = raw[2]
        signed = spec.encoding == "signed_group"
        dtype = torch.int8 if signed else torch.uint8
        low, high = (-8, 7) if signed else (0, 15)
        if zeros.dtype != dtype or zeros.shape != meta_shape:
            raise ValueError(f"{name} expected {dtype} zero points {meta_shape}")
        if not ((zeros >= low) & (zeros <= high)).all().item():
            raise ValueError(f"{name} zero points must be in [{low},{high}]")

    def physical(tensor):
        return _interleave_gate_up_128(tensor) if gate_up else tensor

    def metadata(tensor):
        return physical(tensor).reshape(experts, n // 256, 256, groups).transpose(2, 3).contiguous()

    def liquid_metadata(tensor):
        # [E, N, K/64] -> [E, N256, K256, 4, 256]: a tile holds its four K64 groups in a row.
        sub = 256 // spec.group_k
        return physical(tensor).reshape(experts, n // 256, 256, groups, sub).permute(0, 1, 3, 4, 2).contiguous()

    if spec.nibble_order == "high_first":
        packed = _swap_nibbles(packed)
    # [E,N256,N16,ni,K256,K32,byte] -> [E,N256,K256,K32,N16,ni,byte].
    tiles = physical(packed).reshape(experts, n // 256, 16, 16, groups, 8, 16)
    tiles = tiles.permute(0, 1, 4, 5, 2, 3, 6).contiguous()
    if liquid:
        params = torch.stack((liquid_metadata(step), liquid_metadata(offset)), dim=-1)
        channel = physical(scales).reshape(experts, n // 256, 256).contiguous()
        return Int4Projection(tiles, channel, None, spec, gate_up, params, smooth, digest)
    return Int4Projection(tiles, metadata(scales), metadata(zeros) if expected == 3 else None, spec, gate_up)


def prepare_int8_int4_weights(
    w1, w2, *, spec1: IntWeightSpec, spec2: IntWeightSpec, smooth1=None, smooth2=None
) -> Int4Weights:
    """Pack planar [gate | up] and down. liquid256 takes (q4, channel_scale, step, offset)
    for each already-folded projection and FP32 activation multipliers [H] and [I]. Step and
    offset are UINT8 [E,N,K/64]: one pair per 64 weights along K.
    """
    if not isinstance(spec1, IntWeightSpec) or not isinstance(spec2, IntWeightSpec):
        raise TypeError("Both projections require explicit IntWeightSpec values")
    if (spec1.encoding == "liquid256") != (spec2.encoding == "liquid256") or spec1.layer_id != spec2.layer_id:
        raise ValueError("Both projections must belong to the same layer and LiquidQuant mode")
    first = _pack(w1, spec1, gate_up=True, smooth=smooth1)
    second = _pack(w2, spec2, gate_up=False, smooth=smooth2)
    experts, double_i, hidden = first.tiles.shape[:3]
    if second.tiles.shape[:3] != (experts, hidden, double_i // 2) or double_i % 2:
        raise ValueError("W1 and W2 must represent [E,2I,H] and [E,H,I]")
    if first.tiles.device != second.tiles.device:
        raise ValueError("W1 and W2 must be on the same device")
    return Int4Weights(first, second)
