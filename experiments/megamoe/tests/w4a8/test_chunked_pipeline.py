"""Single-card check of the chunked two-stream projection against the single-stream one.

python tests/w4a8/test_chunked_pipeline.py case3 2   (any free NPU; sets device 0)

Uneven expert row counts, including experts without rows, are laid out for both paths from the same
rows. The chunked path must reproduce the single-stream codes and scales bitwise, eagerly and
inside a captured graph.
"""

import json
import sys

import torch
import torch_npu

from deep_ep_experimental.megamoe import IntWeightSpec, prepare_int8_int4_weights
from deep_ep_experimental.megamoe.int4_native import LiquidKernels
from deep_ep_experimental.megamoe.int4_runtime import SHAPES
from deep_ep_experimental.megamoe.int4_urma import expert_chunks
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


def main():
    case = sys.argv[1] if len(sys.argv) > 1 else "case3"
    chunks = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    rows_per_expert = int(sys.argv[3]) if len(sys.argv) > 3 else 0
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
    generator = torch.Generator().manual_seed(7)
    if rows_per_expert:
        counts = torch.full((local,), rows_per_expert, dtype=torch.int64)
    else:
        counts = torch.randint(1, 200, (local,), generator=generator, dtype=torch.int64)
        counts[3] = 0
    rows = int(counts.sum())
    groups = counts.cumsum(0).npu()
    q = torch.randint(-127, 127, (rows, h), dtype=torch.int8, device="npu")
    scale = torch.rand(rows, device="npu") + 0.5
    row_experts = torch.arange(local).repeat_interleave(counts).int().npu()
    store = torch.randperm(rows, device="npu").int()
    out1 = (torch.empty((rows, h), dtype=torch.int8, device="npu"), torch.empty(rows, device="npu"))

    def single():
        return kernels.grouped(
            q, scale, groups, row_experts, weights, small=False, out=out1, store_index=store
        )

    single()
    torch.npu.synchronize()
    per_chunk, count = expert_chunks(local, -(-local // chunks))
    stride = rows
    q_c = torch.full((stride * count, h), -3, dtype=torch.int8, device="npu")
    s_c = torch.zeros(stride * count, device="npu")
    re_c = torch.full((stride * count,), -1, dtype=torch.int32, device="npu")
    st_c = torch.full((stride * count,), -1, dtype=torch.int32, device="npu")
    rel = torch.empty(local, dtype=torch.int64, device="npu")
    windows = []
    for c in range(count):
        e0, e1 = c * per_chunk, min(local, (c + 1) * per_chunk)
        begin, end = int(counts[:e0].sum()), int(counts[:e1].sum())
        n = end - begin
        q_c[c * stride:c * stride + n] = q[begin:end]
        s_c[c * stride:c * stride + n] = scale[begin:end]
        re_c[c * stride:c * stride + n] = row_experts[begin:end]
        st_c[c * stride:c * stride + n] = store[begin:end]
        rel[e0:e1] = groups[e0:e1] - begin
        windows.append((e0, e1, c * stride, stride))
    out2 = (torch.empty_like(out1[0]), torch.empty_like(out1[1]))
    streams = (torch.npu.Stream(), torch.npu.Stream())

    def chunked():
        return kernels.grouped_chunked(q_c, s_c, rel, re_c, st_c, weights, windows, streams, out=out2)

    chunked()
    torch.npu.synchronize()
    eager_mismatches = int((out2[0] != out1[0]).sum()) + int(
        (out2[1].view(torch.int32) != out1[1].view(torch.int32)).sum()
    )

    report = {
        "case": case, "rows": rows, "chunks": count, "per_chunk": per_chunk, "eager_mismatches": eager_mismatches,
        "single_stream_us": round(timed(single), 1), "chunked_eager_us": round(timed(chunked), 1),
    }
    print(json.dumps(report), flush=True)
    # A captured graph of the two-stream pipeline, replayed onto fresh outputs.
    captured_mismatches = replay_mismatches = "not run"
    error = None
    try:
        out2[0].fill_(-3)
        out2[1].fill_(0)
        graph = torch.npu.NPUGraph()
        torch.npu.synchronize()
        with torch.npu.graph(graph):
            chunked()
        torch.npu.synchronize()
        captured_mismatches = int((out2[0] != out1[0]).sum()) + int(
            (out2[1].view(torch.int32) != out1[1].view(torch.int32)).sum()
        )
        out2[0].fill_(-3)
        graph.replay()
        torch.npu.synchronize()
        replay_mismatches = int((out2[0] != out1[0]).sum()) + int(
            (out2[1].view(torch.int32) != out1[1].view(torch.int32)).sum()
        )
        report["graph_us"] = round(timed(graph.replay), 1)
    except RuntimeError as failure:
        error = str(failure).splitlines()[0][:160]
    report.update({"replay_mismatches": replay_mismatches, "error": error})
    print(json.dumps(report), flush=True)
    # Capturing a graph runs no kernel, so only the eager result and the replayed graph are checked.
    passed = not eager_mismatches and replay_mismatches == 0
    print("CHUNKED_PIPELINE_PASS" if passed else "CHUNKED_PIPELINE_FAIL", flush=True)
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
