"""Single-card check of the post-processing ported from DeepEP-gpt6.3 against this repository's kernels.

python tests/w4a8/test_static_port.py case4 [rows per expert]   (any free NPU; sets device 0)

The vector epilogue and the row quantization must reproduce the existing codes and scales bitwise.
"""

import json
import sys

import torch
import torch_npu

from deep_ep_experimental.megamoe import IntWeightSpec, prepare_int8_int4_weights
from deep_ep_experimental.megamoe.int4_native import LiquidKernels
from deep_ep_experimental.megamoe.int4_runtime import SHAPES
from liquid_ep16 import projection


def timed(call, iterations=20, warmup=5):
    for _ in range(warmup):
        call()
    torch.npu.synchronize()
    start, end = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
    start.record()
    for _ in range(iterations):
        call()
    end.record()
    torch.npu.synchronize()
    return start.elapsed_time(end) * 1000.0 / iterations


def mismatches(a, b):
    if a.dtype == torch.float32:
        return int((a.view(torch.int32) != b.view(torch.int32)).sum())
    return int((a.view(torch.uint8) != b.view(torch.uint8)).sum())


def main():
    case = sys.argv[1] if len(sys.argv) > 1 else "case4"
    per_expert = int(sys.argv[2]) if len(sys.argv) > 2 else 100
    torch.npu.set_device(0)
    h, i, local = SHAPES[case]
    w1, _ = projection(2 * i, h, local, 0, 100)
    w2, _ = projection(h, i, local, 0, 200)
    m1 = (0.5 + torch.arange(h).remainder(13).float() / 16).npu()
    m2 = (0.5 + torch.arange(i).remainder(17).float() / 16).npu()
    weights = prepare_int8_int4_weights(
        w1, w2, spec1=IntWeightSpec.liquid256(0, "fc1"), spec2=IntWeightSpec.liquid256(0, "fc2"), smooth1=m1, smooth2=m2
    )
    kernels = LiquidKernels()
    report = {"case": case, "per_expert": per_expert}
    x = torch.randn(512, h, device="npu").bfloat16()
    kernels.static_quant = False
    q1, s1 = kernels.quantize(x, m1)
    torch.npu.synchronize()
    t1 = timed(lambda: kernels.quantize(x, m1))
    kernels.static_quant = True
    q2, s2 = kernels.quantize(x, m1)
    torch.npu.synchronize()
    t2 = timed(lambda: kernels.quantize(x, m1))
    report["quant"] = {"q_mismatches": mismatches(q1, q2), "s_mismatches": mismatches(s1, s2),
                       "legacy_us": round(t1, 1), "static_us": round(t2, 1)}

    counts = torch.full((local,), per_expert, dtype=torch.int64)
    groups = counts.cumsum(0).npu()
    rows = int(counts.sum())
    q = torch.randint(-127, 127, (rows, h), dtype=torch.int8, device="npu")
    scale = torch.rand(rows, device="npu") + 0.5
    row_experts = torch.arange(local).repeat_interleave(counts).int().npu()
    store = torch.randperm(rows, device="npu").int()
    # Fused dispatch packing against quantize plus two index_selects.
    # Identity mapping: slot s carries token s // 8, like the balanced route of every token to eight experts.
    identity = torch.arange(512 * 8, device="npu", dtype=torch.int32)
    valid = torch.tensor([4096], dtype=torch.int32, device="npu")
    packed_q, packed_s = kernels.dispatch_pack(x, m1, identity, valid, 1, 4096)
    reference_q, reference_s = kernels.quantize(x, m1)
    reference_q = reference_q.index_select(0, torch.arange(4096, device="npu") // 8)
    reference_s = reference_s.index_select(0, torch.arange(4096, device="npu") // 8)
    torch.npu.synchronize()
    def separate():
        q, s = kernels.quantize(x, m1)
        return q.index_select(0, torch.arange(4096, device="npu") // 8), s.index_select(0, torch.arange(4096, device="npu") // 8)
    report["dispatch"] = {"q_mismatches": mismatches(packed_q, reference_q), "s_mismatches": mismatches(packed_s, reference_s),
                          "separate_us": round(timed(separate), 1),
                          "fused_us": round(timed(lambda: kernels.dispatch_pack(x, m1, identity, valid, 1, 4096)), 1)}
    variants = {"legacy": {}, "gmm": {"static_gmm": True}, "epilogue": {"static_epilogue": True},
                "both": {"static_gmm": True, "static_epilogue": True}}
    outs = {name: (torch.empty((rows, h), dtype=torch.int8, device="npu"), torch.empty(rows, device="npu"))
            for name in variants}
    report["grouped"], passed = {}, not (report["quant"]["q_mismatches"] or report["quant"]["s_mismatches"]
                                           or report["dispatch"]["q_mismatches"] or report["dispatch"]["s_mismatches"])
    for name, flags in variants.items():
        kernels.static_epilogue = kernels.static_gmm = False
        for key, value in flags.items():
            setattr(kernels, key, value)
        seconds = timed(lambda: kernels.grouped(
            q, scale, groups, row_experts, weights, small=False, out=outs[name], store_index=store
        ))
        torch.npu.synchronize()
        bad = mismatches(outs["legacy"][0], outs[name][0]) + mismatches(outs["legacy"][1], outs[name][1])
        report["grouped"][name] = {"us": round(seconds, 1), "mismatches": bad}
        passed = passed and bad == 0
    print(json.dumps(report), flush=True)
    print("STATIC_PORT_PASS" if passed else "STATIC_PORT_FAIL", flush=True)
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
