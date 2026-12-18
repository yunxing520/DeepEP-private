#pragma once

// Vector post-processing and row quantization ported from DeepEP-gpt6.3 (liquid.hpp, static path).
// Included after liquid.hpp and compiled with DEEPEP_LIQUID_STATIC.

namespace liquid256 {
__simt_callee__ inline float RowScale(float maximum)
{
    const float approx = maximum / 127.0f;
    return Simt::Fma(Simt::Fma(-approx, 127.0f, maximum), 1.0f / 127.0f, approx);
}

__simt_callee__ inline int8_t RowCode(float value, float scale, float reciprocal)
{
    // Correct reciprocal lowering before RNE, including exact half-code ties.
    const float ratio = value * reciprocal;
    const float remainder = Simt::Fma(-ratio, scale, value);
    const float code = Simt::Rint(Simt::Fma(remainder, reciprocal, ratio));
    return static_cast<int8_t>(Simt::Max(-127.0f, Simt::Min(127.0f, code)));
}

#ifdef DEEPEP_LIQUID_STATIC
// Eight warps jointly quantize a row. Keep the rounded activation in registers
// until the per-token maximum is known. Every warp runs both barriers.
template <int stage, int width>
__simt_vf__ __aicore__ LAUNCH_BOUND(threads) inline void QuantRow(
    __gm__ const bfloat16_t* input, __gm__ const int32_t* dot, __gm__ const float* channels,
    __gm__ const float* rowScales, __gm__ const int32_t* expertIds, __gm__ const int64_t* ends,
    __gm__ const float* smooth, __gm__ int8_t* codes, __gm__ float* scales, int count,
    __ubuf__ float* partial, __gm__ const int32_t* destinations)
{
    static_assert(width % threads == 0);
    constexpr int columns = width / threads;
    const int tid = Simt::GetThreadIdx<0>();
    const int lane = tid % 32;
    const int rows = stage == Input ? count : static_cast<int>(ends[count - 1]);
    for (int row = Simt::GetBlockIdx(); row < rows; row += blocks) {
        const int expert = stage == Input ? 0 : expertIds[row];
        const float rowScale = stage == Input ? 1.0f : rowScales[row];
        const int target = destinations == nullptr ? row : destinations[row];
        float values[columns];
        float maximum = 1.0e-12f;
#pragma unroll
        for (int i = 0; i < columns; ++i) {
            values[i] = ReadValue<stage>(input, dot, channels, smooth, row, i * threads + tid,
                                         width, expert, rowScale);
            maximum = Simt::Max(maximum, Simt::Abs(values[i]));
        }
        maximum = Simt::WarpReduceMaxSync(maximum);
        if (lane == 0) partial[tid / 32] = maximum;
        Simt::ThreadBarrier();
        maximum = Simt::WarpReduceMaxSync(partial[lane % (threads / 32)]);
        Simt::ThreadBarrier();
        const float scale = RowScale(maximum);
        const float reciprocal = 1.0f / scale;
        if (tid == 0) scales[target] = scale;
#pragma unroll
        for (int i = 0; i < columns; ++i) {
            codes[target * width + i * threads + tid] = RowCode(values[i], scale, reciprocal);
        }
    }
}

// Match the host stub's BF16 pointer type so Bisheng resolves the device symbol.
// QuantRow still takes a read-only input.
template <int stage, int width>
__global__ __aicore__ void LiquidQuantRow(
    __gm__ bfloat16_t* input, __gm__ const int32_t* dot, __gm__ const float* channels,
    __gm__ const float* rowScales, __gm__ const int32_t* expertIds, __gm__ const int64_t* ends,
    __gm__ const float* smooth, __gm__ int8_t* codes, __gm__ float* scales, int count,
    __gm__ const int32_t* destinations, __gm__ int64_t* trace, int slot)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    mega_timer::init(trace); mega_timer::mark(trace, slot, 0);
#ifdef __DAV_C310_VEC__
    auto* partial = reinterpret_cast<__ubuf__ float*>(0);
    Simt::VF_CALL<QuantRow<stage, width>>(Simt::Dim3{threads}, input, dot, channels, rowScales, expertIds,
                                         ends, smooth, codes, scales, count, partial, destinations);
#endif

    mega_timer::mark(trace, slot, 1);
}

extern "C" void liquid_static_quant(void* stream, bfloat16_t* x, float* smooth,
                                    int8_t* q, float* s, int rows, int width, int64_t* trace, int slot)
{
    if (width == 3840) {
        LiquidQuantRow<Input, 3840><<<blocks, nullptr, stream>>>(
            x, nullptr, nullptr, nullptr, nullptr, nullptr, smooth, q, s, rows, nullptr, trace, slot);
    } else {
        LiquidQuantRow<Input, 4096><<<blocks, nullptr, stream>>>(
            x, nullptr, nullptr, nullptr, nullptr, nullptr, smooth, q, s, rows, nullptr, trace, slot);
    }
}

namespace row_quant {
#ifdef __DAV_C310_VEC__
using namespace AscendC::Reg;
constexpr CastTrait toFloat = {RegLayout::UNKNOWN, SatMode::NO_SAT, MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
constexpr CastTrait toBf16 = {RegLayout::ZERO, SatMode::NO_SAT, MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
constexpr CastTrait fromBf16 = {RegLayout::ZERO, SatMode::UNKNOWN, MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
constexpr CastTrait toInteger = {RegLayout::UNKNOWN, SatMode::SAT, MaskMergeMode::ZEROING, RoundMode::CAST_RINT};

__simd_callee__ inline void RoundBF16(RegTensor<float>& v, MaskReg& mask)
{
    RegTensor<bfloat16_t> rounded;
    Cast<bfloat16_t, float, toBf16>(rounded, v, mask);
    Cast<float, bfloat16_t, fromBf16>(v, rounded, mask);
}

__simd_callee__ inline void Project(RegTensor<float>& result, __ubuf__ int32_t* dots,
                                   __ubuf__ float* channels, float scale, MaskReg& mask)
{
    RegTensor<int32_t> dot;
    RegTensor<float> channel;
    LoadAlign(dot, dots);
    LoadAlign(channel, channels);
    Cast<float, int32_t, toFloat>(result, dot, mask);
    Muls(result, result, scale, mask);
    Mul(result, result, channel, mask);
    RoundBF16(result, mask);
}

// Use a whole row's maximum. Preserve both compensated divisions in RowCode
// and RowScale so that values at half-integer boundaries round identically.
__simd_callee__ inline void Encode(__ubuf__ float* values, __ubuf__ int8_t* codes, __ubuf__ float* scales,
                                  RegTensor<float>& maximum, MaskReg& mask, uint16_t vectors)
{
    RegTensor<float> divisor, inverse127, scale, negative, reciprocal, one;
    Duplicate(divisor, 127.0f);
    Duplicate(inverse127, 1.0f / 127.0f);
    Duplicate(one, 1.0f);
    ReduceMax(maximum, maximum, mask);
    Duplicate(maximum, maximum, mask);
    Div(scale, maximum, divisor, mask);
    Muls(negative, scale, -1.0f, mask);
    MulAddDst(maximum, negative, divisor, mask);
    MulAddDst(scale, maximum, inverse127, mask);
    Div(reciprocal, one, scale, mask);
    StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(scales, scale, mask);
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    for (uint16_t i = 0; i < vectors; ++i) {
        RegTensor<float> v, ratio, negRatio;
        RegTensor<int32_t> code;
        LoadAlign(v, values + i * 64);
        Mul(ratio, v, reciprocal, mask);
        Muls(negRatio, ratio, -1.0f, mask);
        MulAddDst(v, negRatio, scale, mask);
        MulAddDst(ratio, v, reciprocal, mask);
        Maxs(ratio, ratio, -127.0f, mask);
        Mins(ratio, ratio, 127.0f, mask);
        Cast<int32_t, float, toInteger>(code, ratio, mask);
        // Each clamped int32 lane already has the wanted signed byte at offset zero.
        StoreAlign<int8_t, StoreDist::DIST_PACK4_B32>(codes + i * 64, reinterpret_cast<RegTensor<int8_t>&>(code), mask);
    }
}

template <int stage>
__simd_vf__ inline void ProjectRow(__ubuf__ int32_t* dots, __ubuf__ float* channels, __ubuf__ float* smooth,
                                   __ubuf__ float* values, __ubuf__ int8_t* codes, __ubuf__ float* scales,
                                   float rowScale, uint16_t vectors)
{
    auto mask = CreateMask<float, MaskPattern::ALL>();
    RegTensor<float> maximum, one;
    Duplicate(maximum, 1.0e-12f);
    Duplicate(one, 1.0f);
    for (uint16_t i = 0; i < vectors; ++i) {
        RegTensor<float> v, magnitude;
        if constexpr (stage == Activation) {
            // W1 stores [gate128, up128] pairs. One vector holds 64 FP32 lanes.
            const uint32_t gate = (i / 2) * 256 + (i % 2) * 64;
            RegTensor<float> up, z, denom, numerator, sigmoid, multiplier;
            MaskReg positive;
            Project(v, dots + gate, channels + gate, rowScale, mask);
            Project(up, dots + gate + 128, channels + gate + 128, rowScale, mask);
            LoadAlign(multiplier, smooth + i * 64);
            Compares<float, CMPMODE::GE>(positive, v, 0.0f, mask);
            Abs(z, v, mask);
            Muls(z, z, -1.0f, mask);
            Exp(z, z, mask);
            Adds(denom, z, 1.0f, mask);
            Select(numerator, one, z, positive);
            Div(sigmoid, numerator, denom, mask);
            Mul(v, v, sigmoid, mask);
            Mul(v, v, up, mask);
            RoundBF16(v, mask);
            Mul(v, v, multiplier, mask);
        } else {
            Project(v, dots + i * 64, channels + i * 64, rowScale, mask);
        }
        StoreAlign(values + i * 64, v, mask);
        Abs(magnitude, v, mask);
        Max(maximum, maximum, magnitude, mask);
    }
    Encode(values, codes, scales, maximum, mask, vectors);
}
#endif

template <int depth>
__aicore__ inline void LoadProjection(TQue<QuePosition::VECIN, depth>& inputs,
                                      const GlobalTensor<int32_t>& gDot, const GlobalTensor<float>& gChannels,
                                      int row, int expert, int inputWidth)
{
    auto data = inputs.template AllocTensor<int32_t>();
    DataCopy(data, gDot[row * inputWidth], inputWidth);
    DataCopy(data[inputWidth].template ReinterpretCast<float>(), gChannels[expert * inputWidth], inputWidth);
    inputs.EnQue(data);
}

// Load the next row of this block: chunk by chunk, strided inside a chunk. The caller keeps
// depth - 1 rows in flight, so the load latency of a row hides behind the vector work of the
// rows before it, across chunk flags too.
template <int depth>
__aicore__ inline void PrefetchRow(TQue<QuePosition::VECIN, depth>& inputs, const GlobalTensor<int32_t>& gDot,
                                   const GlobalTensor<float>& gChannels, __gm__ int32_t* expertIds,
                                   __gm__ int64_t* ends, int count, int passes, int per, int rows, bool chunked,
                                   int first, int stride, int inputWidth, int& nextPass, int& next, int& nextBegin,
                                   int& nextEnd)
{
    while (nextPass < passes) {
        const int row = nextBegin + first + next * stride;
        if (row < nextEnd) {
            LoadProjection<depth>(inputs, gDot, gChannels, row, expertIds[row], inputWidth);
            ++next;
            return;
        }
        // The bounds of a chunk are read from global memory once per chunk, not once per row.
        ++nextPass;
        next = 0;
        nextBegin = nextPass * per ? static_cast<int>(ends[nextPass * per - 1]) : 0;
        nextEnd = chunked && (nextPass + 1) * per < count ? static_cast<int>(ends[(nextPass + 1) * per - 1]) : rows;
    }
}

// Prefetch the next expert row while the vector unit consumes the previous one.
// All supported widths are multiples of 64, so no partial vector is read.
template <int stage>
__global__ __aicore__ void LiquidProjection(
    __gm__ int32_t* dot, __gm__ float* channels, __gm__ float* rowScales, __gm__ int32_t* expertIds,
    __gm__ int64_t* ends, __gm__ float* smooth, __gm__ int8_t* codes, __gm__ float* scales,
    __gm__ int32_t* destinations, int count, int width, __gm__ int64_t* trace, int slot,
    __gm__ int32_t* flags, int chunks, int per, int workers)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    mega_timer::init(trace); mega_timer::mark(trace, slot, 0);
#ifdef __DAV_C310_VEC__
    const bool fineMode = mega_timer::fine(slot);
    mega_timer::Meter meter;
    // Without flags the kernel covers every row in one pass. With flags it walks the experts in
    // chunks of `per` experts, and after each chunk every block sets its flag (64 per chunk) once its rows are
    // stored. The return send waits for these flags chunk by chunk, so it overlaps the epilogue.
    const int rows = static_cast<int>(ends[count - 1]);
    const int first = GetBlockIdx();
    const int stride = GetBlockNum();
    const int inputWidth = stage == Activation ? width * 2 : width;
    // Two rows stay in flight on the way in. The two stores of a row are small and slow, so the
    // way out keeps more rows in flight; with two, a block waited for the store of two rows back.
    constexpr int depth = 2, outDepth = 2;
    TPipe pipe;
    TQue<QuePosition::VECIN, depth> inputs;
    TQue<QuePosition::VECOUT, outDepth> outputs;
    TBuf<TPosition::VECCALC> scratch;
    pipe.InitBuffer(inputs, depth, inputWidth * 8);
    pipe.InitBuffer(outputs, outDepth, width + 32);
    pipe.InitBuffer(scratch, (stage == Activation ? 2 : 1) * width * 4);
    auto values = scratch.Get<float>();
    GlobalTensor<int32_t> gDot;
    GlobalTensor<float> gChannels, gScales, gSmooth;
    GlobalTensor<int8_t> gCodes;
    gDot.SetGlobalBuffer(dot);
    gChannels.SetGlobalBuffer(channels);
    gCodes.SetGlobalBuffer(codes);
    gScales.SetGlobalBuffer(scales);
    if constexpr (stage == Activation) {
        gSmooth.SetGlobalBuffer(smooth);
        DataCopy(values[width], gSmooth, width);
    }
    const int passes = flags == nullptr ? 1 : chunks;
    TEventID stored;
    if (flags != nullptr) stored = pipe.AllocEventID<HardEvent::MTE3_V>();
    int nextPass = 0, next = 0, nextBegin = 0;
    int nextEnd = flags != nullptr && per < count ? static_cast<int>(ends[per - 1]) : rows;
    for (int d = 1; d < depth; ++d) {
        PrefetchRow<depth>(inputs, gDot, gChannels, expertIds, ends, count, passes, per, rows, flags != nullptr, first,
                           stride, inputWidth, nextPass, next, nextBegin, nextEnd);
    }
    for (int pass = 0; pass < passes; ++pass) {
        const int rowBegin = pass * per ? static_cast<int>(ends[pass * per - 1]) : 0;
        const int rowEnd = flags != nullptr && (pass + 1) * per < count ? static_cast<int>(ends[(pass + 1) * per - 1])
                                                                        : rows;
        for (int k = 0;; ++k) {
            const int row = rowBegin + first + k * stride;
            if (row >= rowEnd) break;
            // Issued before the row is processed, so the load overlaps the vector work of this row.
            PrefetchRow<depth>(inputs, gDot, gChannels, expertIds, ends, count, passes, per, rows, flags != nullptr,
                               first, stride, inputWidth, nextPass, next, nextBegin, nextEnd);
            const float rowScale = rowScales[row];
            const int target = destinations == nullptr ? row : destinations[row];
            auto data = inputs.DeQue<int32_t>();
            auto out = outputs.AllocTensor<int8_t>();
            auto* dots = reinterpret_cast<__ubuf__ int32_t*>(data.GetPhyAddr());
            auto* temp = reinterpret_cast<__ubuf__ float*>(values.GetPhyAddr());
            auto* q = reinterpret_cast<__ubuf__ int8_t*>(out.GetPhyAddr());
            // Fine mode: the vector work of one row is the compute; the rest is the wait for its load and stores.
            if (fineMode) meter.open();
            ProjectRow<stage>(dots, reinterpret_cast<__ubuf__ float*>(dots + inputWidth), temp + width, temp,
                              q, reinterpret_cast<__ubuf__ float*>(q + width), rowScale, width / 64);
            if (fineMode) meter.close();
            inputs.FreeTensor(data);
            outputs.EnQue(out);
            auto ready = outputs.DeQue<int8_t>();
            DataCopy(gCodes[target * width], ready, width);
            DataCopyPad(gScales[target], ready[width].ReinterpretCast<float>(), {1U, 4U, 0U, 0U, 0U});
            outputs.FreeTensor(ready);
        }
        if (flags != nullptr) {
            // Every store of this block has reached memory before the send kernel reads the rows.
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(stored);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(stored);
            AscendC::WriteGmByPassDCache(flags + pass * 64 + first, static_cast<int32_t>(1));
        }
    }
    mega_timer::report(trace, slot, meter);
#endif

    mega_timer::mark(trace, slot, 1);
}
}  // namespace row_quant

extern "C" void liquid_static_epilogue(void* stream, int32_t* dot, float* channels, float* rowScales,
    int32_t* expertIds, int64_t* ends, float* smooth, int8_t* q, float* s, int32_t* destinations,
    int local, int width, int largeBatch, int32_t* flags, int chunks, int per, int workers,
    int64_t* trace, int slot)
{
    const int grid = workers ? workers : blocks;
    if (largeBatch && smooth != nullptr) {
        row_quant::LiquidProjection<Activation><<<grid, nullptr, stream>>>(
            dot, channels, rowScales, expertIds, ends, smooth, q, s, destinations, local, width, trace, slot,
            nullptr, 0, 0, 0);
    } else if (width == 1280) {
        LiquidQuantRow<Activation, 1280><<<blocks, nullptr, stream>>>(
            nullptr, dot, channels, rowScales, expertIds, ends, smooth, q, s, local, nullptr, trace, slot);
    } else if (width == 1536) {
        LiquidQuantRow<Activation, 1536><<<blocks, nullptr, stream>>>(
            nullptr, dot, channels, rowScales, expertIds, ends, smooth, q, s, local, nullptr, trace, slot);
    } else if (largeBatch) {
        row_quant::LiquidProjection<Return><<<grid, nullptr, stream>>>(
            dot, channels, rowScales, expertIds, ends, nullptr, q, s, destinations, local, width, trace, slot,
            flags, chunks, per, workers);
    } else if (width == 3840) {
        LiquidQuantRow<Return, 3840><<<blocks, nullptr, stream>>>(
            nullptr, dot, channels, rowScales, expertIds, ends, nullptr, q, s, local, destinations, trace, slot);
    } else {
        LiquidQuantRow<Return, 4096><<<blocks, nullptr, stream>>>(
            nullptr, dot, channels, rowScales, expertIds, ends, nullptr, q, s, local, destinations, trace, slot);
    }
}
#endif

#ifdef DEEPEP_LIQUID_STATIC
// Fused Smooth, quantization and dispatch packing, ported from DeepEP-gpt6.3 (exchange.hpp).
namespace row_quant {
#ifdef __DAV_C310_VEC__
__simd_vf__ inline void SmoothRow(__ubuf__ bfloat16_t* x, __ubuf__ float* smooth,
                                 __ubuf__ float* values, __ubuf__ int8_t* codes, uint16_t vectors)
{
    auto mask = CreateMask<float, MaskPattern::ALL>();
    RegTensor<float> maximum;
    Duplicate(maximum, 1.0e-12f);
    for (uint16_t i = 0; i < vectors; ++i) {
        RegTensor<bfloat16_t> input;
        RegTensor<float> value, multiplier, magnitude;
        LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(input, x + i * 64);
        LoadAlign(multiplier, smooth + i * 64);
        Cast<float, bfloat16_t, fromBf16>(value, input, mask);
        Mul(value, value, multiplier, mask);
        StoreAlign(values + i * 64, value, mask);
        Abs(magnitude, value, mask);
        Max(maximum, maximum, magnitude, mask);
    }
    Encode(values, codes, reinterpret_cast<__ubuf__ float*>(codes + vectors * 64), maximum, mask, vectors);
}
#endif

// The layer shares one Smooth vector. Quantize once per token and fan out
// the same UB row and FP32 scale directly into all valid expert segments.
extern "C" __global__ __aicore__ void LiquidSmoothDispatch(__gm__ bfloat16_t* x, __gm__ float* smooth,
    __gm__ int32_t* inverse, __gm__ int32_t* ends, __gm__ int8_t* packed, __gm__ float* packedScale,
    int experts, int slots, int width, __gm__ int64_t* trace, int slot)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    mega_timer::init(trace); mega_timer::mark(trace, slot, 0);
#ifdef __DAV_C310_VEC__
    const int first = GetBlockIdx();
    const int stride = GetBlockNum();
    const int tokens = slots / 8;
    const int valid = ends[experts - 1];
    if (first >= tokens || valid == 0) return;
    TPipe pipe;
    TQue<QuePosition::VECIN, 2> inputs;
    TQue<QuePosition::VECOUT, 2> outputs;
    TBuf<TPosition::VECCALC> scratch;
    pipe.InitBuffer(inputs, 2, width * sizeof(bfloat16_t));
    pipe.InitBuffer(outputs, 2, width + 32);
    pipe.InitBuffer(scratch, 2 * width * sizeof(float));
    GlobalTensor<bfloat16_t> gX;
    GlobalTensor<float> gSmooth, gScales;
    GlobalTensor<int8_t> gCodes;
    gX.SetGlobalBuffer(x);
    gSmooth.SetGlobalBuffer(smooth);
    gCodes.SetGlobalBuffer(packed);
    gScales.SetGlobalBuffer(packedScale);
    auto scratchRow = scratch.Get<float>();
    auto* values = reinterpret_cast<__ubuf__ float*>(scratchRow.GetPhyAddr());
    DataCopy(scratchRow[width], gSmooth, width);
    auto initial = inputs.AllocTensor<bfloat16_t>();
    DataCopy(initial, gX[first * width], width);
    inputs.EnQue(initial);
    for (int token = first; token < tokens; token += stride) {
        if (token + stride < tokens) {
            auto next = inputs.AllocTensor<bfloat16_t>();
            DataCopy(next, gX[(token + stride) * width], width);
            inputs.EnQue(next);
        }
        auto data = inputs.DeQue<bfloat16_t>();
        auto out = outputs.AllocTensor<int8_t>();
        SmoothRow(reinterpret_cast<__ubuf__ bfloat16_t*>(data.GetPhyAddr()), values + width, values,
                  reinterpret_cast<__ubuf__ int8_t*>(out.GetPhyAddr()), width / 64);
        inputs.FreeTensor(data);
        outputs.EnQue(out);
        auto ready = outputs.DeQue<int8_t>();
        for (int slot = token * 8; slot < token * 8 + 8; ++slot) {
            const int target = inverse[slot];
            if (target >= valid) continue;
            DataCopy(gCodes[target * width], ready, width);
            DataCopyPad(gScales[target], ready[width].ReinterpretCast<float>(), {1U, 4U, 0U, 0U, 0U});
        }
        outputs.FreeTensor(ready);
    }
#endif

    mega_timer::mark(trace, slot, 1);
}
}  // namespace row_quant

extern "C" void liquid_smooth_dispatch(void* stream, bfloat16_t* x, float* smooth, int32_t* inverse,
    int32_t* ends, int8_t* packed, float* packedScale, int experts, int slots, int width, int64_t* trace, int slot)
{
    row_quant::LiquidSmoothDispatch<<<blocks, nullptr, stream>>>(
        x, smooth, inverse, ends, packed, packedScale, experts, slots, width, trace, slot);
}
#endif

}  // namespace liquid256
