#pragma once

#include "liquid.hpp"

namespace liquid256 {

template <int width>
__simt_vf__ __aicore__ LAUNCH_BOUND(threads) inline void QuantCachedFC1(
    __gm__ const int32_t* dot, __gm__ const float* channels, __gm__ const float* rowScales,
    __gm__ const int32_t* expertIds, __gm__ const int64_t* ends, __gm__ const float* smooth,
    __gm__ int8_t* codes, __gm__ float* scales, int local, __ubuf__ float* cache)
{
    constexpr int warps = threads / 32;
    const int tid = Simt::GetThreadIdx<0>();
    const int lane = tid % 32;
    // A lane is the sole writer and reader of its columns, across all rows.
    auto* values = cache + tid / 32 * width;
    const int rows = static_cast<int>(ends[local - 1]);
    for (int row = Simt::GetBlockIdx() * warps + tid / 32; row < rows; row += blocks * warps) {
        const int expert = expertIds[row];
        const float rowScale = rowScales[row];
        float maximum = 1.0e-12f;
#pragma unroll 1
        for (int col = lane; col < width; col += 32) {
            const float value = ReadValue<Activation>(nullptr, dot, channels, smooth, row, col, width,
                                                       expert, rowScale);
            values[col] = value;
            maximum = Simt::Max(maximum, Simt::Abs(value));
        }
        // Keep the same compensated scale and RNE as Quant<Activation>.
        maximum = Simt::WarpReduceMaxSync(maximum);
        const float approx = maximum / 127.0f;
        const float scale = Simt::Fma(Simt::Fma(-approx, 127.0f, maximum), 1.0f / 127.0f, approx);
        const float reciprocal = 1.0f / scale;
        if (lane == 0) scales[row] = scale;
#pragma unroll 1
        for (int col = lane; col < width; col += 32) {
            const float value = values[col];
            const float ratio = value * reciprocal;
            const float remainder = Simt::Fma(-ratio, scale, value);
            const float code = Simt::Rint(Simt::Fma(remainder, reciprocal, ratio));
            codes[row * width + col] = static_cast<int8_t>(Simt::Max(-127.0f, Simt::Min(127.0f, code)));
        }
    }
}

template <int width>
__global__ __aicore__ void LiquidCachedFC1(
    __gm__ const int32_t* dot, __gm__ const float* channels, __gm__ const float* rowScales,
    __gm__ const int32_t* expertIds, __gm__ const int64_t* ends, __gm__ const float* smooth,
    __gm__ int8_t* q, __gm__ float* s, int local)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C310_VEC__
    TPipe pipe;
    TBuf<TPosition::VECCALC> scratch;
    pipe.InitBuffer(scratch, threads / 32 * width * sizeof(float));
    auto* values = reinterpret_cast<__ubuf__ float*>(scratch.Get<float>().GetPhyAddr());
    Simt::VF_CALL<QuantCachedFC1<width>>(Simt::Dim3{threads}, dot, channels, rowScales, expertIds, ends,
                                        smooth, q, s, local, values);
#endif
}
}  // namespace liquid256

extern "C" void liquid_epilogue_cached_fc1(void* stream, int32_t* dot, float* channels, float* rowScales,
    int32_t* expertIds, int64_t* ends, float* smooth, int8_t* q, float* s, int local, int width)
{
    if (width == 1280) {
        liquid256::LiquidCachedFC1<1280><<<liquid256::blocks, nullptr, stream>>>(
            dot, channels, rowScales, expertIds, ends, smooth, q, s, local);
    } else if (width == 1536) {
        liquid256::LiquidCachedFC1<1536><<<liquid256::blocks, nullptr, stream>>>(
            dot, channels, rowScales, expertIds, ends, smooth, q, s, local);
    } else {
        liquid_epilogue(stream, dot, channels, rowScales, expertIds, ends, smooth, q, s, local, width, 1);
    }
}
