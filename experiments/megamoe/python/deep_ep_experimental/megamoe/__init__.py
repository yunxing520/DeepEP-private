# Copyright (c) 2026, Lu Lu
# Modified by SimpleBright_Man 2026

"""Ascend MegaMoE Beta. No framework import or device initialization on import."""

from .api import SymmBuffer, bf16_mega_moe, fp8_fp4_mega_moe, mega_moe, transform_weights_for_mega_moe
from .int4_runtime import int8_int4_mega_moe
from .int4_pipeline_trace import PipelineTrace
from .int4_gate import Int4GateOutput, int8_int4_mega_gate
from .int4_weights import IntWeightSpec, prepare_int8_int4_weights
from .weights import prepare_weights_for_mega_moe
from deep_ep._store import StoreGroup

__all__ = [
    "SymmBuffer",
    "IntWeightSpec",
    "prepare_int8_int4_weights",
    "int8_int4_mega_moe",
    "PipelineTrace",
    "int8_int4_mega_gate",
    "Int4GateOutput",
    "bf16_mega_moe",
    "StoreGroup",
    "mega_moe",
    "fp8_fp4_mega_moe",
    "transform_weights_for_mega_moe",
    "prepare_weights_for_mega_moe",
]
