#pragma once

#include <kernel_operator.h>
#include <c_api/asc_simd.h>
#include <simt_api/device_functions.h>
#include "liquid_trace.hpp"

namespace liquid256 {
using namespace AscendC;

constexpr int groupK = DEEPEP_LIQUID_GROUP_K;
static_assert(groupK == 64 || groupK == 256);
constexpr int groupsPerTile = 256 / groupK;
constexpr int threads = 256;
constexpr int blocks = 56;
constexpr int firstReadExpert = 3;
#ifdef DEEPEP_LIQUID_BF16_RETURN
constexpr bool bf16Return = true;
#else
constexpr bool bf16Return = false;
#endif
#ifdef DEEPEP_LIQUID_GROUP_RETURN
constexpr bool groupReturn = true;
#else
constexpr bool groupReturn = false;
#endif
constexpr bool orderedReturn = bf16Return || groupReturn;
// Each 256-channel fragment has four FP32 scales in one 32-byte DMA block.
constexpr int fragmentBytes = 256 + 32;
__aicore__ constexpr int returnRowBytes(int width)
{
    return groupReturn ? width / 256 * fragmentBytes : width * (bf16Return ? 2 : 1);
}
// A dispatch route's low half is the return address, including its source rank.
constexpr int routeBits = 16;
constexpr int routeMask = (1 << routeBits) - 1;

// One thread expands two K values. Each product plus offset fits a
// byte by the checkpoint invariant, so the low byte cannot carry into the high.
__simt_callee__ inline void DecodePair(__gm__ const uint8_t* packed, __gm__ const uint8_t* params,
                                       __gm__ uint16_t* matrix, int j, int groups)
{
    const int tile = j / 32768;
    constexpr int rowBytes = groupK == 64 ? 32 : 16;
    const int row = (j / rowBytes) % 256;
    const int group = j / (256 * (groupK / 2));
    const int meta = (group * 256 + row) * 2;
    const uint32_t byte = packed[j];
    const uint32_t codes = (byte & 15) | ((byte & 240) << 4);
    const uint32_t value = (codes * params[meta] + 257u * params[meta + 1]) ^ 0x8080u;
    const int outRow = tile / groups * 256 + row;
    auto* dst = matrix + (outRow * groups + tile % groups) * 128;
    if constexpr (groupK == 64) {
        auto* plane = reinterpret_cast<__gm__ uint8_t*>(dst) + (group % 4) * 64 + j % 32;
        plane[0] = static_cast<uint8_t>(value);
        plane[32] = static_cast<uint8_t>(value >> 8);
    } else {
        dst[(j / 4096) % 8 * 16 + j % 16] = value;
    }
}

template <bool sparse>
__simt_vf__ __aicore__ LAUNCH_BOUND(threads) inline void Decode(
    __gm__ const uint8_t* packed, __gm__ const uint8_t* params, __gm__ uint16_t* matrix,
    __gm__ const int64_t* ends, int pairs, int groups, int experts)
{
    const int tid = Simt::GetBlockIdx() * threads + Simt::GetThreadIdx<0>();
    // The group list can change on each graph replay. Empty groups consume no
    // matrix rows, so their weight spans can be skipped without compacting IDs.
    const int spans = sparse ? experts : 1;
    const int span = pairs / spans;
    for (int e = 0; e < spans; ++e) {
        if constexpr (sparse) {
            if (ends[e] == (e == 0 ? 0 : ends[e - 1])) continue;
        }
        for (int j = e * span + tid; j < (e + 1) * span; j += blocks * threads) {
            DecodePair(packed, params, matrix, j, groups);
        }
    }
}

enum Stage { Input, Activation, Return };

template <int stage>
__simt_callee__ inline float ReadValue(
    __gm__ const bfloat16_t* input, __gm__ const int32_t* dot, __gm__ const float* channels,
    __gm__ const float* smooth, int row, int col, int width, int expert, float rowScale)
{
    if constexpr (stage == Input) {
        float x = static_cast<float>(input[row * width + col]);
        return smooth == nullptr ? x : x * smooth[col];
    } else if constexpr (stage == Activation) {
        const int gate = col / 128 * 256 + col % 128;
        const int src = row * width * 2 + gate;
        const int scale = expert * width * 2 + gate;
        const float gateDot = static_cast<float>(dot[src]);
        const float upDot = static_cast<float>(dot[src + 128]);
        const float g = static_cast<float>(Simt::Cast<bfloat16_t, float, RoundMode::CAST_RINT>(
            orderedReturn ? gateDot * channels[scale] * rowScale : gateDot * rowScale * channels[scale]));
        const float u = static_cast<float>(Simt::Cast<bfloat16_t, float, RoundMode::CAST_RINT>(
            orderedReturn ? upDot * channels[scale + 128] * rowScale : upDot * rowScale * channels[scale + 128]));
        const float z = Simt::Exp(-Simt::Abs(g));
        const float sigmoid = (g >= 0.0f ? 1.0f : z) / (1.0f + z);
        const auto act = Simt::Cast<bfloat16_t, float, RoundMode::CAST_RINT>(g * sigmoid * u);
        return static_cast<float>(act) * smooth[col];
    } else {
        const float value = static_cast<float>(dot[row * width + col]) * rowScale * channels[expert * width + col];
        return static_cast<float>(Simt::Cast<bfloat16_t, float, RoundMode::CAST_RINT>(value));
    }
}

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

template <int stage>
__simt_vf__ __aicore__ LAUNCH_BOUND(threads) inline void Quant(
    __gm__ const bfloat16_t* input, __gm__ const int32_t* dot, __gm__ const float* channels,
    __gm__ const float* rowScales, __gm__ const int32_t* expertIds, __gm__ const int64_t* ends,
    __gm__ const float* smooth, __gm__ int8_t* codes, __gm__ float* scales, int count, int width)
{
    constexpr int warps = threads / 32;
    const int tid = Simt::GetThreadIdx<0>();
    const int lane = tid % 32;
    const int rows = stage == Input ? count : static_cast<int>(ends[count - 1]);
    for (int row = Simt::GetBlockIdx() * warps + tid / 32; row < rows; row += blocks * warps) {
        const int expert = stage == Input ? 0 : expertIds[row];
        const float rowScale = stage == Input ? 1.0f : rowScales[row];
        float maximum = 1.0e-12f;
        for (int col = lane; col < width; col += 32) {
            const float value = ReadValue<stage>(input, dot, channels, smooth, row, col, width, expert, rowScale);
            maximum = Simt::Max(maximum, Simt::Abs(value));
        }
        const float scale = RowScale(Simt::WarpReduceMaxSync(maximum));
        const float reciprocal = 1.0f / scale;
        if (lane == 0) scales[row] = scale;
        for (int col = lane; col < width; col += 32) {
            const float value = ReadValue<stage>(input, dot, channels, smooth, row, col, width, expert, rowScale);
            codes[row * width + col] = RowCode(value, scale, reciprocal);
        }
    }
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
        float maximum = orderedReturn ? 0.0f : 1.0e-12f;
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
        // G64 dispatch rounds x * (127 / peak) in FP32.
        float reciprocal;
        if constexpr (orderedReturn) {
            const float divisor = Simt::Max(maximum, 1.0e-32f);
            const float approx = 127.0f / divisor;
            reciprocal = scale > 1.0e-32f ?
                Simt::Fma(Simt::Fma(-approx, divisor, 127.0f), 1.0f / divisor, approx) : 0.0f;
        } else {
            reciprocal = 1.0f / scale;
        }
        if (tid == 0) scales[target] = scale;
#pragma unroll
        for (int i = 0; i < columns; ++i) {
            codes[target * width + i * threads + tid] = orderedReturn
                ? static_cast<int8_t>(Simt::Rint(values[i] * reciprocal))
                : RowCode(values[i], scale, reciprocal);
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
    __gm__ const int32_t* destinations LIQUID_TRACE_PARAM)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C310_VEC__
    LIQUID_TRACE_SCOPE(stage == Input ? TraceStage::InputQuant :
                       (stage == Activation ? TraceStage::ActivationQuant : TraceStage::ReturnQuant), GetBlockIdx());
    auto* partial = reinterpret_cast<__ubuf__ float*>(0);
    Simt::VF_CALL<QuantRow<stage, width>>(Simt::Dim3{threads}, input, dot, channels, rowScales, expertIds,
                                         ends, smooth, codes, scales, count, partial, destinations);
#endif
}

extern "C" void liquid_static_quant(void* stream, bfloat16_t* x, float* smooth,
                                    int8_t* q, float* s, int rows, int width LIQUID_TRACE_HOST_PARAM)
{
    if (width == 3840) {
        LiquidQuantRow<Input, 3840><<<blocks, nullptr, stream>>>(
            x, nullptr, nullptr, nullptr, nullptr, nullptr, smooth, q, s, rows, nullptr LIQUID_TRACE_ARG);
    } else {
        LiquidQuantRow<Input, 4096><<<blocks, nullptr, stream>>>(
            x, nullptr, nullptr, nullptr, nullptr, nullptr, smooth, q, s, rows, nullptr LIQUID_TRACE_ARG);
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
    if constexpr (orderedReturn) {
        // Match the G64 reference's FP32 multiplication order.
        Mul(result, result, channel, mask);
        Muls(result, result, scale, mask);
    } else {
        Muls(result, result, scale, mask);
        Mul(result, result, channel, mask);
    }
    RoundBF16(result, mask);
}

// Preserve compensated scale calculation for every row. Only the return
// projection guarantees BF16-rounded inputs to the encoding step.
template <bool bf16 = false, bool projection = false>
__simd_callee__ inline void Encode(__ubuf__ float* values, __ubuf__ int8_t* codes, __ubuf__ float* scales,
                                  RegTensor<float>& maximum, MaskReg& mask, uint16_t vectors)
{
    RegTensor<float> divisor, inverse127, scale, negative, reciprocal, one;
    Duplicate(divisor, 127.0f);
    Duplicate(inverse127, 1.0f / 127.0f);
    Duplicate(one, 1.0f);
    ReduceMax(maximum, maximum, mask);
    Duplicate(maximum, maximum, mask);
    RegTensor<float> middle;
    if constexpr (bf16) Muls(middle, maximum, 0.5f, mask);
    if constexpr (orderedReturn && !bf16) {
        RegTensor<float> peak, residual, inverse;
        Maxs(peak, maximum, 1.0e-32f, mask);
        Div(reciprocal, divisor, peak, mask);
        Div(inverse, one, peak, mask);
        Muls(negative, peak, -1.0f, mask);
        Duplicate(residual, 127.0f);
        MulAddDst(residual, negative, reciprocal, mask);
        MulAddDst(reciprocal, residual, inverse, mask);
    }
    Div(scale, maximum, divisor, mask);
    Muls(negative, scale, -1.0f, mask);
    MulAddDst(maximum, negative, divisor, mask);
    MulAddDst(scale, maximum, inverse127, mask);
    if constexpr (orderedReturn && !bf16) {
        MaskReg nonzero;
        RegTensor<float> zero;
        Duplicate(zero, 0.0f);
        Compares<float, CMPMODE::GT>(nonzero, scale, 1.0e-32f, mask);
        Select(reciprocal, reciprocal, zero, nonzero);
    } else {
        Div(reciprocal, one, scale, mask);
        Muls(negative, scale, -1.0f, mask);
    }
    StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(scales, scale, mask);
    if constexpr (bf16) {
        // With 8-bit significands m and f, a tie requires 254*f = odd*m*2^k.
        // Unless m == 254, the odd factor has to be 127, i.e. |x| = max/2.
        // Resolve that case with the same two FMAs as the scalar reference.
        // The 1e-12 floor has no BF16 input that close to a rounding boundary.
        RegTensor<float> tie, high, low, adjusted;
        Mul(tie, middle, reciprocal, mask);
        MulAddDst(middle, tie, negative, mask);
        MulAddDst(tie, middle, reciprocal, mask);
        MaskReg down, exactScale;
        Compares<float, CMPMODE::LT>(down, tie, 63.5f, mask);
        RegTensor<uint32_t> mantissa, fraction;
        Duplicate(mantissa, 0x7fffffU);
        And(fraction, reinterpret_cast<RegTensor<uint32_t>&>(scale), mantissa, mask);
        Compares<uint32_t, CMPMODE::EQ>(exactScale, fraction, 0U, mask);
        // Recover exact reciprocals for powers of two (multiple ties).
        // A nonfinite maximum already produces a NaN compensated scale,
        // for which the original bounds below still apply.
        RegTensor<float> error = one;
        MulAddDst(error, reciprocal, negative, mask);
        MulAddDst(reciprocal, error, reciprocal, mask);
        Muls(high, reciprocal, 1.0f + 0x1p-21f, mask);
        Muls(low, reciprocal, 1.0f - 0x1p-21f, mask);
        Select(adjusted, low, high, down);
        Select(reciprocal, reciprocal, adjusted, exactScale);
    }
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
#pragma unroll 2
    for (uint16_t i = 0; i < vectors; ++i) {
        RegTensor<float> v, ratio;
        RegTensor<int32_t> code;
        LoadAlign(v, values + i * 64);
        Mul(ratio, v, reciprocal, mask);
        if constexpr (!bf16 && !orderedReturn) {
            MulAddDst(v, ratio, negative, mask);
            MulAddDst(ratio, v, reciprocal, mask);
        }
        // Projection peaks are computed over the same FP32 values being
        // encoded, with a 1e-12 floor. For finite rows |v / scale| <= 127
        // up to FP32 rounding and the 2^-21 tie correction above. Both
        // are far below the half-unit margin to the next integer.
        if constexpr (!projection) {
            Maxs(ratio, ratio, -127.0f, mask);
            Mins(ratio, ratio, 127.0f, mask);
        }
        Cast<int32_t, float, toInteger>(code, ratio, mask);
        // Each rounded int32 lane has the wanted signed byte at offset zero.
        StoreAlign<int8_t, StoreDist::DIST_PACK4_B32>(codes + i * 64, reinterpret_cast<RegTensor<int8_t>&>(code), mask);
    }
}

template <int stage, bool expertStream = false>
__simd_vf__ inline void ProjectRow(__ubuf__ int32_t* dots, __ubuf__ float* channels, __ubuf__ float* smooth,
                                   __ubuf__ float* values, __ubuf__ int8_t* codes, __ubuf__ float* scales,
                                   float rowScale, uint16_t vectors)
{
    auto mask = CreateMask<float, MaskPattern::ALL>();
    RegTensor<float> maximum, one;
    Duplicate(maximum, orderedReturn ? 0.0f : 1.0e-12f);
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
    Encode<stage == Return, expertStream>(values, codes, scales, maximum, mask, vectors);
}
#endif

__aicore__ inline void LoadDots(TQue<QuePosition::VECIN, 4>& inputs,
                               const GlobalTensor<int32_t>& gDot, int row, int inputWidth, int rowStride)
{
    auto data = inputs.AllocTensor<int32_t>();
    DataCopy(data, gDot[row * rowStride], inputWidth);
    inputs.EnQue(data);
}

#ifdef __DAV_C310_VEC__
// FC2 restores BF16 before transport. One 64-lane vector owns one scale.
template<class Scale>
__simd_callee__ inline void EncodeFragments(__ubuf__ int32_t* dots, __ubuf__ float* channels,
    Scale rowScale, __ubuf__ int8_t* dst, uint16_t fragments)
{
    auto mask = CreateMask<float, MaskPattern::ALL>();
    RegTensor<float> divisor, inv127, one;
    Duplicate(divisor, 127.0f);
    Duplicate(inv127, 1.0f / 127.0f);
    Duplicate(one, 1.0f);
    for (uint16_t f = 0; f < fragments; ++f) {
        auto* block = dst + f * fragmentBytes;
        auto* scales = reinterpret_cast<__ubuf__ float*>(block + 256);
#pragma unroll
        for (int group = 0; group < 4; ++group) {
            const int col = f * 256 + group * 64;
            RegTensor<float> value, peak, scale, negative, reciprocal, ratio;
            if constexpr (std::is_same_v<Scale, float>) {
                Project(value, dots + col, channels + col, rowScale, mask);
            } else {
                RegTensor<int32_t> dot;
                RegTensor<float> channel;
                LoadAlign(dot, dots + col);
                LoadAlign(channel, channels + col);
                Cast<float, int32_t, toFloat>(value, dot, mask);
                Mul(value, value, channel, mask);
                Mul(value, value, rowScale, mask);
                RoundBF16(value, mask);
            }
            Abs(peak, value, mask);
            ReduceMax(peak, peak, mask);
            Duplicate(peak, peak, mask);
            // Compensate both divisions before rounding to nearest even.
            Div(scale, peak, divisor, mask);
            Muls(negative, scale, -1.0f, mask);
            MulAddDst(peak, negative, divisor, mask);
            MulAddDst(scale, peak, inv127, mask);
            StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(scales + group, scale, mask);
            Maxs(scale, scale, 1.0e-30f, mask);
            Div(reciprocal, one, scale, mask);
            Muls(negative, scale, -1.0f, mask);
            Mul(ratio, value, reciprocal, mask);
            MulAddDst(value, ratio, negative, mask);
            MulAddDst(ratio, value, reciprocal, mask);
            RegTensor<int32_t> code;
            Cast<int32_t, float, toInteger>(code, ratio, mask);
            StoreAlign<int8_t, StoreDist::DIST_PACK4_B32>(block + group * 64,
                reinterpret_cast<RegTensor<int8_t>&>(code), mask);
        }
    }
}

__simd_vf__ inline void StoreGroupedRow(__ubuf__ int32_t* dots, __ubuf__ float* channels,
    float scale, __ubuf__ int8_t* dst, uint16_t fragments)
{
    EncodeFragments(dots, channels, scale, dst, fragments);
}

__simd_vf__ inline void StoreGroupedColumn(__ubuf__ int32_t* dots, __ubuf__ float* channels,
    __ubuf__ float* scales, __ubuf__ int8_t* dst, uint16_t rows)
{
    for (uint16_t i = 0; i < rows; ++i) {
        AscendC::Reg::RegTensor<float> factor;
        LoadAlign<float, LoadDist::DIST_BRC_B32>(factor, scales + i);
        EncodeFragments(dots + i * 256, channels, factor, dst + i * fragmentBytes, 1);
    }
}

__simd_vf__ inline void StoreBf16Row(__ubuf__ int32_t* dots, __ubuf__ float* channels,
    float scale, __ubuf__ bfloat16_t* dst, uint16_t vectors)
{
    auto mask = CreateMask<float, MaskPattern::ALL>();
    for (uint16_t i = 0; i < vectors; ++i) {
        RegTensor<int32_t> dot;
        RegTensor<float> value, channel;
        RegTensor<bfloat16_t> result;
        LoadAlign(dot, dots + i * 64);
        LoadAlign(channel, channels + i * 64);
        Cast<float, int32_t, toFloat>(value, dot, mask);
        Mul(value, value, channel, mask);
        Muls(value, value, scale, mask);
        Cast<bfloat16_t, float, toBf16>(result, value, mask);
        StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(dst + i * 64, result, mask);
    }
}

// Each bank keeps its own channel vector. Input DMA can reuse the dot
// storage once the vector pipe finishes, even if the output DMA is busy.
template <bool ahead = false, bool oneExpert = false>
__aicore__ inline void ReturnRowsPipelined(
    __gm__ int32_t* dot, __gm__ float* channels, __gm__ float* rowScales, __gm__ int32_t* expertIds,
    __gm__ int8_t* codes, __gm__ float* scales, __gm__ int32_t* destinations,
    int begin, int end, int width, int worker = GetBlockIdx(), int workers = GetBlockNum(),
    int expertIndex = -1 LIQUID_SAMPLE_PARAM)
{
    const int first = begin + (end - begin) * worker / workers;
    const int limit = begin + (end - begin) * (worker + 1) / workers;
#ifdef DEEPEP_LIQUID_TRACE_DETAIL
    if (sample) {
        asc_store_dev(sample + 2, static_cast<int64_t>(limit - first));
    }
#endif
    if (first == limit) {
        if constexpr (ahead) WaitFlag<HardEvent::MTE2_S>(7);
        return;
    }
    constexpr int banks = 4;
    constexpr int vectorBytes = 4096 * sizeof(int32_t);
    constexpr int bankBytes = 2 * vectorBytes + returnRowBytes(4096) + 32;
    static_assert(banks * bankBytes + vectorBytes <= 248 * 1024);
    auto* scratch = reinterpret_cast<__ubuf__ float*>(banks * bankBytes);
    GlobalTensor<int32_t> gDot;
    GlobalTensor<float> gChannels, gScales;
    GlobalTensor<int8_t> gCodes;
    gDot.SetGlobalBuffer(dot);
    gChannels.SetGlobalBuffer(channels);
    gCodes.SetGlobalBuffer(codes);
    gScales.SetGlobalBuffer(scales);
    int cached[banks] = {-1, -1, -1, -1};
    const int active = limit - first < banks ? limit - first : banks;
    for (int bank = 0; bank < active; ++bank) {
        if constexpr (groupReturn) {
            // The last 16 bytes of each fragment are padding. Clear once
            // per bank, before the vector loop reuses it across rows.
            LocalTensor<int32_t> clear(TPosition::VECCALC, bank * bankBytes + 2 * vectorBytes,
                                       returnRowBytes(width) / 4);
            Duplicate(clear, 0, returnRowBytes(width) / 4);
        }
        SetFlag<HardEvent::MTE3_V>(bank);
        SetFlag<HardEvent::V_MTE2>(bank);
    }
    // Allow the ring's DMA requests to queue behind FIX before blocking scalar work.
    // Prime the ring, then consume each row before refilling the same bank.
    for (int row = first; row < limit + banks; ++row) {
        const int bank = (row - first) % banks;
        LocalTensor<int32_t> dots(TPosition::VECCALC, bank * bankBytes, width);
        // All rows in a single peer/expert slice use the same scale vector.
        // Load it with the first bank and keep it immutable until all stores drain.
        const int scaleBank = oneExpert ? 0 : bank;
        LocalTensor<float> factors(TPosition::VECCALC, scaleBank * bankBytes + vectorBytes, width);
        if (row >= first + banks) {
            const int source = row - banks;
            if constexpr (ahead) {
                if (source == first) {
#ifdef DEEPEP_LIQUID_TRACE_DETAIL
                    SampleFix(sample);
#else
                    WaitFlag<HardEvent::MTE2_S>(7);
#endif
                }
            }
            const int target = destinations[source] & routeMask;
            LocalTensor<int8_t> out(TPosition::VECCALC, bank * bankBytes + 2 * vectorBytes, returnRowBytes(width) + 32);
            auto* q = reinterpret_cast<__ubuf__ int8_t*>(out.GetPhyAddr());
#ifdef DEEPEP_LIQUID_TRACE_DETAIL
            auto* record = sample ? sample + 4 + (source - first) : nullptr;
            const bool probe = record && source == first &&
                               (oneExpert ? (workers > 1 ? worker == 0 : get_block_idx() == 15) : worker == 28);
            if (probe) Tick(sample + (oneExpert ? returnWords : tailWords) - 1);
#endif
            WaitFlag<HardEvent::MTE2_V>(bank);
            WaitFlag<HardEvent::MTE3_V>(bank);
#ifdef DEEPEP_LIQUID_TRACE_DETAIL
            if (probe) FinishVector();
            const int64_t issuedAt = record ? asc_get_system_cycle() : 0;
#endif
            if constexpr (groupReturn) {
                StoreGroupedRow(reinterpret_cast<__ubuf__ int32_t*>(dots.GetPhyAddr()),
                    reinterpret_cast<__ubuf__ float*>(factors.GetPhyAddr()), rowScales[source], q, width / 256);
            } else if constexpr (orderedReturn) {
                StoreBf16Row(reinterpret_cast<__ubuf__ int32_t*>(dots.GetPhyAddr()),
                    reinterpret_cast<__ubuf__ float*>(factors.GetPhyAddr()), rowScales[source],
                    reinterpret_cast<__ubuf__ bfloat16_t*>(q), width / 64);
            } else {
                ProjectRow<Return, oneExpert>(reinterpret_cast<__ubuf__ int32_t*>(dots.GetPhyAddr()),
                    reinterpret_cast<__ubuf__ float*>(factors.GetPhyAddr()), nullptr, scratch, q,
                    reinterpret_cast<__ubuf__ float*>(q + width), rowScales[source], width / 64);
            }
#ifdef DEEPEP_LIQUID_TRACE_DETAIL
            if (probe) FinishVector();
            if (record) RecordIssue(record, issuedAt);
#endif
            SetFlag<HardEvent::V_MTE2>(bank);
            SetFlag<HardEvent::V_MTE3>(bank);
            WaitFlag<HardEvent::V_MTE3>(bank);
            DataCopy(gCodes[target * returnRowBytes(width)], out, returnRowBytes(width));
            if constexpr (!orderedReturn)
                DataCopyPad(gScales[target], out[width].ReinterpretCast<float>(), {1U, 4U, 0U, 0U, 0U});
            SetFlag<HardEvent::MTE3_V>(bank);
        }
        if (row < limit) {
            const int expert = oneExpert ? expertIndex : expertIds[row];
            WaitFlag<HardEvent::V_MTE2>(bank);
            DataCopy(dots, gDot[row * width], width);
            if (cached[scaleBank] != expert) {
                DataCopy(factors, gChannels[expert * width], width);
                cached[scaleBank] = expert;
            }
            SetFlag<HardEvent::MTE2_V>(bank);
        }
    }
    for (int bank = 0; bank < active; ++bank) {
        WaitFlag<HardEvent::V_MTE2>(bank);
        WaitFlag<HardEvent::MTE3_V>(bank);
    }
}

// Each expert is split across at least 12 lanes on the streamed path.
// Prefetch the next channel vector on the same MTE2 pipe as this
// expert's dot rows. The first MTE2_V of its successor covers both.
__aicore__ inline void ActivateStripe(__gm__ int32_t* dot, __gm__ float* channels,
    __gm__ float* rowScales, __gm__ float* smooth, __gm__ int8_t* codes,
    __gm__ float* scales, int begin, int end, int worker, int workers, int expert,
    int flag, bool prefetchNext LIQUID_SAMPLE_PARAM)
{
    constexpr int rowsPerLoad = 5;
    constexpr int width = 1280;
    constexpr int stride = 3840;
    constexpr int inputBytes = 2 * width * sizeof(int32_t);
    constexpr int maximum = streamMaxRows / 12;
    constexpr int coeff = maximum * inputBytes;
    constexpr int channelStride = 64 * 1024;
    constexpr int scratch = coeff + inputBytes;
    constexpr int multiplier = scratch + width * sizeof(float);
    const int first = begin + (end - begin) * worker / workers;
    const int rows = begin + (end - begin) * (worker + 1) / workers - first;
    GlobalTensor<int32_t> src;
    GlobalTensor<float> coeffs, factors, ratio;
    GlobalTensor<int8_t> dst;
    src.SetGlobalBuffer(dot);
    coeffs.SetGlobalBuffer(channels);
    factors.SetGlobalBuffer(smooth);
    ratio.SetGlobalBuffer(scales);
    dst.SetGlobalBuffer(codes);
    LocalTensor<float> channel(TPosition::VECCALC, coeff + (expert % 2) * channelStride, 2 * width);
    LocalTensor<float> smoothRow(TPosition::VECCALC, multiplier, width);
    if (expert == 0) {
        DataCopy(channel, coeffs[0], 2 * width);
        DataCopy(smoothRow, factors, width);
    }

    constexpr int packed = multiplier + width * sizeof(float);
    constexpr int meta = packed + maximum * width;
    static_assert(meta + maximum * 32 <= coeff + channelStride);
    static_assert(coeff + channelStride + inputBytes <= 248 * 1024);
    LocalTensor<int32_t> dots(TPosition::VECCALC, 0, maximum * width * 2);
    LocalTensor<int8_t> out(TPosition::VECCALC, packed, maximum * width);
    LocalTensor<float> ratios(TPosition::VECCALC, meta, maximum * 8);
    if (flag >= 0) asc_sync_intra_wait(PIPE_MTE2, flag);
    SetFlag<HardEvent::MTE2_S>(7);
    const int chunks = (rows + rowsPerLoad - 1) / rowsPerLoad;
    for (int b = 0; b < chunks; ++b) {
        const int row = b * rowsPerLoad;
        const int count = rows - row < rowsPerLoad ? rows - row : rowsPerLoad;
        DataCopy(dots[row * 2 * width], src[(first + row) * stride],
                 DataCopyParams{static_cast<uint16_t>(count), inputBytes / 32,
                                (stride - 2 * width) * sizeof(int32_t) / 32, 0});
        SetFlag<HardEvent::MTE2_V>(b);
    }
    if (prefetchNext) {
        LocalTensor<float> later(TPosition::VECCALC, coeff + ((expert + 1) % 2) * channelStride, 2 * width);
        DataCopy(later, coeffs[(expert + 1) * 2 * width], 2 * width);
    }
#ifdef DEEPEP_LIQUID_TRACE_DETAIL
    if (sample) {
        asc_store_dev(sample + 2, static_cast<int64_t>(rows));
        SampleFix(sample);
    } else
#endif
    {
        WaitFlag<HardEvent::MTE2_S>(7);
    }
    for (int b = 0; b < chunks; ++b) {
        const int row = b * rowsPerLoad;
        const int count = rows - row < rowsPerLoad ? rows - row : rowsPerLoad;
#ifdef DEEPEP_LIQUID_TRACE_DETAIL
        if (sample && !b && !worker) Tick(sample + activationWords - 1);
#endif
        WaitFlag<HardEvent::MTE2_V>(b);
        for (int i = row; i < row + count; ++i) {
#ifdef DEEPEP_LIQUID_TRACE_DETAIL
            const bool probe = sample && !i && !worker;
            if (probe) FinishVector();
            const int64_t issuedAt = sample ? asc_get_system_cycle() : 0;
#endif
            ProjectRow<Activation, true>(reinterpret_cast<__ubuf__ int32_t*>(dots.GetPhyAddr()) + i * 2 * width,
                reinterpret_cast<__ubuf__ float*>(channel.GetPhyAddr()),
                reinterpret_cast<__ubuf__ float*>(smoothRow.GetPhyAddr()),
                reinterpret_cast<__ubuf__ float*>(scratch),
                reinterpret_cast<__ubuf__ int8_t*>(out.GetPhyAddr()) + i * width,
                reinterpret_cast<__ubuf__ float*>(ratios.GetPhyAddr()) + i * 8, rowScales[first + i], width / 64);
#ifdef DEEPEP_LIQUID_TRACE_DETAIL
            if (probe) FinishVector();
            if (sample) RecordIssue(sample + 4 + i, issuedAt);
#endif
        }
        SetFlag<HardEvent::V_MTE3>(b);
        WaitFlag<HardEvent::V_MTE3>(b);
        DataCopy(dst[(first + row) * width], out[row * width], width * count);
        DataCopyPad(ratio[first + row], ratios[row * 8],
                    {static_cast<uint16_t>(count), 4U, 0U, 0U, 0U});
    }
#ifdef DEEPEP_LIQUID_TRACE_DETAIL
    if (sample) Tick(sample + 3);
#endif
    SetFlag<HardEvent::MTE3_MTE2>(6);
    WaitFlag<HardEvent::MTE3_MTE2>(6);
}

// Split expert-major rows into contiguous stripes to reuse channel multipliers.
template <int stage, bool ahead = false>
__aicore__ inline void ProjectRows(
    __gm__ int32_t* dot, __gm__ float* channels, __gm__ float* rowScales, __gm__ int32_t* expertIds,
    __gm__ float* smooth, __gm__ int8_t* codes, __gm__ float* scales,
    __gm__ int32_t* destinations, int begin, int end, int width,
    int worker = GetBlockIdx(), int workers = GetBlockNum(), int dotStride = 0 LIQUID_SAMPLE_PARAM)
{
    if constexpr (stage == Return && orderedReturn) {
        ReturnRowsPipelined<ahead>(dot, channels, rowScales, expertIds, codes, scales,
                                    destinations, begin, end, width, worker, workers);
        return;
    }
    const int rows = end - begin;
    const int first = begin + rows * worker / workers;
    const int limit = begin + rows * (worker + 1) / workers;
#ifdef DEEPEP_LIQUID_TRACE_DETAIL
    if (sample) {
        asc_store_dev(sample + 2, static_cast<int64_t>(limit - first));
    }
#endif
    if (first == limit) {
        if constexpr (ahead) WaitFlag<HardEvent::MTE2_S>(7);
        return;
    }
    const int inputWidth = stage == Activation ? width * 2 : width;
    const int rowStride = dotStride ? dotStride : inputWidth;
    TPipe pipe;
    TQue<QuePosition::VECIN, 4> inputs;
    TQue<QuePosition::VECIN, 1> coefficients;
    TQue<QuePosition::VECOUT, 2> outputs;
    TBuf<TPosition::VECCALC> scratch;
    pipe.InitBuffer(inputs, 4, inputWidth * sizeof(int32_t));
    pipe.InitBuffer(coefficients, 1, inputWidth * sizeof(float));
    pipe.InitBuffer(outputs, 2, width + 32);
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
    LoadDots(inputs, gDot, first, inputWidth, rowStride);
    if (first + 1 < limit) LoadDots(inputs, gDot, first + 1, inputWidth, rowStride);
    if (first + 2 < limit) LoadDots(inputs, gDot, first + 2, inputWidth, rowStride);
    if constexpr (ahead) {
#ifdef DEEPEP_LIQUID_TRACE_DETAIL
        SampleFix(sample);
#else
        WaitFlag<HardEvent::MTE2_S>(7);
#endif
    }
    LocalTensor<float> channel;
    int previous = -1;
    for (int row = first; row < limit; ++row) {
        const int expert = expertIds[row];
        if (expert != previous) {
            if (row != first) coefficients.FreeTensor(channel);
            auto next = coefficients.AllocTensor<float>();
            DataCopy(next, gChannels[expert * inputWidth], inputWidth);
            coefficients.EnQue(next);
            channel = coefficients.DeQue<float>();
            previous = expert;
        }
        if (row + 3 < limit) LoadDots(inputs, gDot, row + 3, inputWidth, rowStride);
        const float rowScale = rowScales[row];
        const int target = destinations == nullptr ? row : destinations[row];
#ifdef DEEPEP_LIQUID_TRACE_DETAIL
        auto* record = sample ? sample + 4 + (row - first) : nullptr;
        const bool probe = record && row == first && worker == 0;
        if (probe) Tick(sample + activationWords - 1);
#endif
        auto data = inputs.DeQue<int32_t>();
        auto out = outputs.AllocTensor<int8_t>();
        auto* dots = reinterpret_cast<__ubuf__ int32_t*>(data.GetPhyAddr());
        auto* temp = reinterpret_cast<__ubuf__ float*>(values.GetPhyAddr());
        auto* q = reinterpret_cast<__ubuf__ int8_t*>(out.GetPhyAddr());
#ifdef DEEPEP_LIQUID_TRACE_DETAIL
        if (probe) FinishVector();
        const int64_t issuedAt = record ? asc_get_system_cycle() : 0;
#endif
        ProjectRow<stage>(dots, reinterpret_cast<__ubuf__ float*>(channel.GetPhyAddr()), temp + width, temp,
                          q, reinterpret_cast<__ubuf__ float*>(q + width), rowScale, width / 64);
#ifdef DEEPEP_LIQUID_TRACE_DETAIL
        if (probe) FinishVector();
        if (record) RecordIssue(record, issuedAt);
#endif
        inputs.FreeTensor(data);
        outputs.EnQue(out);
        auto ready = outputs.DeQue<int8_t>();
        DataCopy(gCodes[target * width], ready, width);
        DataCopyPad(gScales[target], ready[width].ReinterpretCast<float>(), {1U, 4U, 0U, 0U, 0U});
        outputs.FreeTensor(ready);
    }
#ifdef DEEPEP_LIQUID_TRACE_DETAIL
    if (sample) Tick(sample + 3);
#endif
    coefficients.FreeTensor(channel);
}
#endif

template <int stage>
__global__ __aicore__ void LiquidProjection(
    __gm__ int32_t* dot, __gm__ float* channels, __gm__ float* rowScales, __gm__ int32_t* expertIds,
    __gm__ int64_t* ends, __gm__ float* smooth, __gm__ int8_t* codes, __gm__ float* scales,
    __gm__ int32_t* destinations, int count, int width LIQUID_TRACE_PARAM)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C310_VEC__
    LIQUID_TRACE_SCOPE(stage == Activation ? TraceStage::ActivationQuant : TraceStage::ReturnQuant, GetBlockIdx());
    ProjectRows<stage>(dot, channels, rowScales, expertIds, smooth, codes, scales,
                       destinations, 0, ends[count - 1], width);
#endif
}
}  // namespace row_quant

extern "C" void liquid_static_epilogue(void* stream, int32_t* dot, float* channels, float* rowScales,
    int32_t* expertIds, int64_t* ends, float* smooth, int8_t* q, float* s, int32_t* destinations,
    int local, int width, int largeBatch LIQUID_TRACE_HOST_PARAM)
{
    if (largeBatch && smooth != nullptr) {
        row_quant::LiquidProjection<Activation><<<blocks, nullptr, stream>>>(
            dot, channels, rowScales, expertIds, ends, smooth, q, s, destinations, local, width LIQUID_TRACE_ARG);
    } else if (width == 1280) {
        LiquidQuantRow<Activation, 1280><<<blocks, nullptr, stream>>>(
            nullptr, dot, channels, rowScales, expertIds, ends, smooth, q, s, local, nullptr LIQUID_TRACE_ARG);
    } else if (width == 1536) {
        LiquidQuantRow<Activation, 1536><<<blocks, nullptr, stream>>>(
            nullptr, dot, channels, rowScales, expertIds, ends, smooth, q, s, local, nullptr LIQUID_TRACE_ARG);
    } else if (largeBatch || orderedReturn) {
        row_quant::LiquidProjection<Return><<<blocks, nullptr, stream>>>(
            dot, channels, rowScales, expertIds, ends, nullptr, q, s, destinations, local, width LIQUID_TRACE_ARG);
    } else if (width == 3840) {
        LiquidQuantRow<Return, 3840><<<blocks, nullptr, stream>>>(
            nullptr, dot, channels, rowScales, expertIds, ends, nullptr, q, s, local, destinations LIQUID_TRACE_ARG);
    } else {
        LiquidQuantRow<Return, 4096><<<blocks, nullptr, stream>>>(
            nullptr, dot, channels, rowScales, expertIds, ends, nullptr, q, s, local, destinations LIQUID_TRACE_ARG);
    }
}
#endif

__simt_vf__ __aicore__ LAUNCH_BOUND(threads) inline void Reduce(
    __gm__ const int8_t* codes, __gm__ const float* scales, __gm__ const float* weights,
    __gm__ bfloat16_t* output, int rows, int width)
{
    // Stripe short batches across columns while preserving the TopK sum order.
    for (int index = Simt::GetBlockIdx() * threads + Simt::GetThreadIdx<0>();
         index < rows * width; index += blocks * threads) {
        const int row = index / width;
        const int col = index % width;
        float sum = 0.0f;
        for (int slot = row * 8; slot < (row + 1) * 8; ++slot) {
            const float value = static_cast<float>(codes[slot * width + col]) * scales[slot];
            const auto received = Simt::Cast<bfloat16_t, float, RoundMode::CAST_RINT>(value);
            volatile float weighted = static_cast<float>(received) * weights[slot];
            sum += weighted;
        }
        output[index] = Simt::Cast<bfloat16_t, float, RoundMode::CAST_RINT>(sum);
    }
}

extern "C" __global__ __aicore__ void DecodeKernel(__gm__ const uint8_t* packed, __gm__ const uint8_t* params,
                                        __gm__ uint16_t* matrix, __gm__ const int64_t* ends,
                                        int pairs, int groups, int experts)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C310_VEC__
    if (ends != nullptr) {
        Simt::VF_CALL<Decode<true>>(Simt::Dim3{threads}, packed, params, matrix, ends, pairs, groups, experts);
    } else {
        Simt::VF_CALL<Decode<false>>(Simt::Dim3{threads}, packed, params, matrix, ends, pairs, groups, experts);
    }
#endif
}

extern "C" __global__ __aicore__ void QuantKernel(__gm__ const bfloat16_t* x, __gm__ const float* smooth,
                                       __gm__ int8_t* q, __gm__ float* s, int rows, int width)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C310_VEC__
    __gm__ const int32_t* unusedInt = nullptr;
    __gm__ const int64_t* unusedLong = nullptr;
    __gm__ const float* unusedFloat = nullptr;
    Simt::VF_CALL<Quant<Input>>(Simt::Dim3{threads}, x, unusedInt, unusedFloat, unusedFloat, unusedInt,
                                unusedLong, smooth, q, s, rows, width);
#endif
}

extern "C" __global__ __aicore__ void LiquidEpilogue(
    __gm__ const int32_t* dot, __gm__ const float* channels, __gm__ const float* rowScales,
    __gm__ const int32_t* expertIds, __gm__ const int64_t* ends, __gm__ const float* smooth,
    __gm__ int8_t* q, __gm__ float* s, int local, int width, int activation)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C310_VEC__
    __gm__ const bfloat16_t* unused = nullptr;
    if (activation) {
        Simt::VF_CALL<Quant<Activation>>(Simt::Dim3{threads}, unused, dot, channels, rowScales, expertIds,
                                         ends, smooth, q, s, local, width);
    } else {
        Simt::VF_CALL<Quant<Return>>(Simt::Dim3{threads}, unused, dot, channels, rowScales, expertIds,
                                     ends, smooth, q, s, local, width);
    }
#endif
}

extern "C" __global__ __aicore__ void ReduceKernel(__gm__ const int8_t* q, __gm__ const float* s,
                                        __gm__ const float* weights, __gm__ bfloat16_t* y, int rows, int width)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C310_VEC__
    Simt::VF_CALL<Reduce>(Simt::Dim3{threads}, q, s, weights, y, rows, width);
#endif
}
}  // namespace liquid256

extern "C" void liquid_decode(void* stream, uint8_t* packed, uint8_t* params, uint16_t* matrix,
                              int64_t* ends, int pairs, int groups, int experts)
{
    liquid256::DecodeKernel<<<liquid256::blocks, nullptr, stream>>>(packed, params, matrix, ends, pairs, groups, experts);
}

extern "C" void liquid_quant(void* stream, bfloat16_t* x, float* smooth, int8_t* q, float* s, int rows, int width)
{
    liquid256::QuantKernel<<<liquid256::blocks, nullptr, stream>>>(x, smooth, q, s, rows, width);
}

extern "C" void liquid_reduce(void* stream, int8_t* q, float* s, float* weights, bfloat16_t* y, int rows, int width)
{
    liquid256::ReduceKernel<<<liquid256::blocks, nullptr, stream>>>(q, s, weights, y, rows, width);
}

extern "C" void liquid_epilogue(void* stream, int32_t* dot, float* channels, float* rowScales,
                                 int32_t* expertIds, int64_t* ends, float* smooth, int8_t* q,
                                 float* s, int local, int width, int activation)
{
    liquid256::LiquidEpilogue<<<liquid256::blocks, nullptr, stream>>>(
        dot, channels, rowScales, expertIds, ends, smooth, q, s, local, width, activation);
}
