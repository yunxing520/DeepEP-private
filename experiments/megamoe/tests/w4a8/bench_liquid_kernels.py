"""Single-card timing of the Liquid256 compute stages, without communication.

python tests/w4a8/bench_liquid_kernels.py --case case4 --bs 512
"""

import argparse
import json

import torch
import torch_npu
from liquid_ep16 import projection

from deep_ep_experimental.megamoe import IntWeightSpec, prepare_int8_int4_weights
from deep_ep_experimental.megamoe.int4_native import LiquidKernels
from deep_ep_experimental.megamoe.int4_runtime import SHAPES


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
    return round(start.elapsed_time(end) * 1000.0 / iterations, 1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", default="case4", choices=list(SHAPES))
    parser.add_argument("--bs", type=int, default=512)
    args = parser.parse_args()
    torch.npu.set_device(0)
    h, i, local = SHAPES[args.case]
    w1, _ = projection(2 * i, h, local, 0, 100)
    w2, _ = projection(h, i, local, 0, 200)
    m1 = (0.5 + torch.arange(h).remainder(13).float() / 16).npu()
    m2 = (0.5 + torch.arange(i).remainder(17).float() / 16).npu()
    weights = prepare_int8_int4_weights(
        w1, w2, spec1=IntWeightSpec.liquid256(0, "fc1"), spec2=IntWeightSpec.liquid256(0, "fc2"), smooth1=m1, smooth2=m2
    )
    kernels = LiquidKernels()
    stream = torch.npu.current_stream().npu_stream
    rows = args.bs * 8
    per_expert = rows // local
    ends = torch.arange(1, local + 1, device="npu", dtype=torch.int64) * per_expert
    row_experts = torch.arange(local, dtype=torch.int32, device="npu").repeat_interleave(per_expert)
    q = torch.randint(-127, 127, (rows, h), device="npu", dtype=torch.int8)
    scales = torch.rand(rows, device="npu") + 0.5
    report = {"case": args.case, "bs": args.bs, "rows": rows}

    def decode(weight):
        experts, nb, groups = weight.tiles.shape[:3]
        result = torch.empty((experts, nb * 256, groups * 256), device="npu", dtype=torch.int8)
        kernels.lib.liquid_decode(
            stream, weight.tiles.data_ptr(), weight.params.data_ptr(), result.data_ptr(), None,
            weight.tiles.numel(), groups, experts,
        )
        return result

    report["decode_fc1_us"] = timed(lambda: decode(weights.w1))
    report["decode_fc2_us"] = timed(lambda: decode(weights.w2))
    matrix1, matrix2 = kernels.decode(weights.w1), kernels.decode(weights.w2)
    report["decoded_int8_mb"] = round((matrix1.nbytes + matrix2.nbytes) / 2**20, 1)

    def gmm(x, matrix):
        return torch_npu.npu_grouped_matmul(
            [x], [matrix.transpose(1, 2)], group_list=ends, split_item=3, group_type=0, output_dtype=torch.int32
        )[0]

    report["gmm_fc1_us"] = timed(lambda: gmm(q, matrix1))
    dot1 = gmm(q, matrix1)
    width1 = dot1.size(1) // 2
    codes1 = torch.empty((rows, width1), device="npu", dtype=torch.int8)
    scales1 = torch.empty_like(scales)
    report["epilogue_fc1_us"] = timed(lambda: kernels.lib.liquid_epilogue(
        stream, dot1.data_ptr(), weights.w1.scales.data_ptr(), scales.data_ptr(), row_experts.data_ptr(),
        ends.data_ptr(), m2.data_ptr(), codes1.data_ptr(), scales1.data_ptr(), None, local, width1, 1,
    ))
    report["gmm_fc2_us"] = timed(lambda: gmm(codes1, matrix2))
    dot2 = gmm(codes1, matrix2)
    codes2 = torch.empty((rows, h), device="npu", dtype=torch.int8)
    scales2 = torch.empty_like(scales)
    report["epilogue_fc2_us"] = timed(lambda: kernels.lib.liquid_epilogue(
        stream, dot2.data_ptr(), weights.w2.scales.data_ptr(), scales1.data_ptr(), row_experts.data_ptr(),
        ends.data_ptr(), None, codes2.data_ptr(), scales2.data_ptr(), None, local, h, 0,
    ))
    x = torch.randn((args.bs, h), device="npu").bfloat16()
    report["quant_input_us"] = timed(lambda: kernels.quantize(x, m1))
    probs = torch.rand(args.bs, 8, device="npu") / 8
    y = torch.empty_like(x)
    report["reduce_us"] = timed(lambda: kernels.reduce(codes2, scales2, probs, y))
    ids = torch.arange(rows, device="npu", dtype=torch.int32).remainder(local * 16)
    row_ids = torch.arange(rows, device="npu", dtype=torch.int32)
    dest = torch.where((ids >= 0) & (ids < local * 16), ids, torch.full_like(ids, local * 16))
    report["route_argsort_us"] = timed(lambda: (dest * rows + row_ids).float().argsort().int())
    tokens = (dest * rows + row_ids).float().argsort().int() // 8
    report["route_index_select_us"] = timed(lambda: q.index_select(0, tokens.long()))
    counts = torch.zeros(local * 16 + 1, dtype=torch.int32, device="npu")
    report["route_counts_us"] = timed(lambda: counts.scatter_add_(0, dest.long(), torch.ones_like(dest)))
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
