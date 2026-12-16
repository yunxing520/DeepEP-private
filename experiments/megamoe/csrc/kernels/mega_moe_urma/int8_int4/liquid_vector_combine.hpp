#pragma once

#include "exchange.hpp"

namespace liquid256 {
constexpr int kCombineTopK = 8;

struct CombineRows {
    __gm__ const int8_t* wireQ;
    __gm__ const float* wireS;
    __gm__ const int8_t* ownQ;
    __gm__ const float* ownS;
    __gm__ const int32_t* inverse;
    __gm__ const float* weights;
    int ownBegin;
    int ownEnd;
    int valid;
    int ownOffset;
    int width;
};

struct CombineMeta {
    int count;
    float scale[kCombineTopK];
    float weight[kCombineTopK];
};

using CombineInput = TQue<QuePosition::VECIN, 2>;

// Compact only the invalid (zero-weight) slots. The order of contributing
// rows is unchanged, even though the inbox is sorted by expert.
__aicore__ inline void LoadCombineRows(const CombineRows& src, int token, CombineInput& in, CombineMeta& meta)
{
    auto codes = in.AllocTensor<int8_t>();
    meta.count = 0;
    const int first = token * kCombineTopK;
    for (int slot = first; slot < first + kCombineTopK; ++slot) {
        const int sorted = src.inverse[slot];
        if (sorted >= src.valid) continue;
        const bool own = sorted >= src.ownBegin && sorted < src.ownEnd;
        const int row = own ? sorted + src.ownOffset : sorted;
        GlobalTensor<int8_t> data;
        // GlobalTensor requires a mutable pointer even for a copy to UB.
        data.SetGlobalBuffer(const_cast<__gm__ int8_t*>((own ? src.ownQ : src.wireQ) + row * src.width));
        DataCopy(codes[meta.count * src.width], data, src.width);
        meta.scale[meta.count] = (own ? src.ownS : src.wireS)[row];
        meta.weight[meta.count] = src.weights[slot];
        ++meta.count;
    }
    in.EnQue(codes);
}

extern "C" __global__ __aicore__ void LiquidVectorCombine(__gm__ uint8_t* base, __gm__ const int8_t* ownQ,
    __gm__ const float* ownS, __gm__ const int32_t* ends, __gm__ const int32_t* inverse,
    __gm__ const float* weights, __gm__ bfloat16_t* y, Wire w)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C310_VEC__
    InitSocState();
    const int width = w.width;
    const int tokens = w.slots / kCombineTopK;
    const int begin = w.rank ? ends[w.rank * w.local - 1] : 0;
    const auto* inbox = base + w.Return();
    CombineRows src{reinterpret_cast<__gm__ const int8_t*>(inbox),
                    reinterpret_cast<__gm__ const float*>(inbox + w.slots * width),
                    ownQ, ownS, inverse, weights, begin, ends[(w.rank + 1) * w.local - 1],
                    ends[w.Experts() - 1], w.rank * w.slots - begin, width};

    TPipe pipe;
    CombineInput inputs;
    TQue<QuePosition::VECOUT, 2> outputs;
    TBuf<TPosition::VECCALC> scratch;
    // Two input banks, two output banks and three FP32-sized rows: 128 KiB
    // at H4096. Both public hidden sizes are aligned for whole-row copies.
    pipe.InitBuffer(inputs, 2, kCombineTopK * width * sizeof(int8_t));
    pipe.InitBuffer(outputs, 2, width * sizeof(bfloat16_t));
    pipe.InitBuffer(scratch, 3 * width * sizeof(float));
    auto sum = scratch.Get<float>();
    auto term = sum[width];
    auto mid = sum[2 * width].ReinterpretCast<half>();
    auto rounded = mid.ReinterpretCast<bfloat16_t>();
    GlobalTensor<bfloat16_t> outGM;
    outGM.SetGlobalBuffer(y);

    CombineMeta meta[2];
    const int first = GetBlockIdx();
    const int stride = GetBlockNum();
    int bank = 0;
    if (first < tokens) LoadCombineRows(src, first, inputs, meta[0]);
    for (int token = first; token < tokens; token += stride, bank ^= 1) {
        if (token + stride < tokens) LoadCombineRows(src, token + stride, inputs, meta[bank ^ 1]);
        auto codes = inputs.DeQue<int8_t>();
        Duplicate(sum, 0.0f, width);
        for (int choice = 0; choice < meta[bank].count; ++choice) {
            // Half represents every INT8 exactly. Keep the original BF16
            // rounding between dequantization and FP32 weighting/accumulation.
            Cast(mid, codes[choice * width], RoundMode::CAST_NONE, width);
            Cast(term, mid, RoundMode::CAST_NONE, width);
            Muls(term, term, meta[bank].scale[choice], width);
            Cast(rounded, term, RoundMode::CAST_RINT, width);
            Cast(term, rounded, RoundMode::CAST_NONE, width);
            Muls(term, term, meta[bank].weight[choice], width);
            Add(sum, sum, term, width);
        }
        inputs.FreeTensor(codes);
        auto out = outputs.AllocTensor<bfloat16_t>();
        Cast(out, sum, RoundMode::CAST_RINT, width);
        outputs.EnQue(out);
        auto ready = outputs.DeQue<bfloat16_t>();
        DataCopy(outGM[token * width], ready, width);
        outputs.FreeTensor(ready);
    }
#endif
}
}  // namespace liquid256

extern "C" void liquid_vector_combine(void* stream, uint8_t* base, int8_t* ownQ, float* ownS,
    int32_t* ends, int32_t* inverse, float* weights, bfloat16_t* y, int rank, int slots, int width, int local)
{
    liquid256::Wire w{rank, slots, width, local};
    liquid256::LiquidVectorCombine<<<liquid256::blocks, nullptr, stream>>>(
        base, ownQ, ownS, ends, inverse, weights, y, w);
}
