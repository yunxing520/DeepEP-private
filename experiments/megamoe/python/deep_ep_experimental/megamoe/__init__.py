# Copyright (c) 2026, Lu Lu
# Modified by SimpleBright_Man 2026

"""Ascend MegaMoE Beta. No framework import or device initialization on import."""

from .api import SymmBuffer, bf16_mega_moe, fp8_fp4_mega_moe, mega_moe, transform_weights_for_mega_moe
from .mxfp4_liquid import (
    Mxfp4LiquidWeights,
    mxfp4_liquid_mega_moe,
    prepare_mxfp4_liquid_weights,
)
from .weights import prepare_weights_for_mega_moe
from deep_ep._store import StoreGroup

__all__ = [
    "SymmBuffer",
    "Mxfp4LiquidWeights",
    "prepare_mxfp4_liquid_weights",
    "mxfp4_liquid_mega_moe",
    "bf16_mega_moe",
    "StoreGroup",
    "mega_moe",
    "fp8_fp4_mega_moe",
    "transform_weights_for_mega_moe",
    "prepare_weights_for_mega_moe",
]
