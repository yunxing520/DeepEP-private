#pragma once

#include <kernel_operator.h>
#include "pipeline_timer.hpp"
#include <simt_api/device_functions.h>

namespace liquid256 {
using namespace AscendC;

constexpr int threads = 256;
constexpr int blocks = 56;

// One thread expands two adjacent K values. Each product plus offset fits a
// byte by the checkpoint invariant, so the low byte cannot carry into the high.
__simt_callee__ inline void DecodePair(__gm__ const uint8_t* packed, __gm__ const uint8_t* params,
                                       __gm__ uint16_t* matrix, int j, int groups)
{
    const int tile = j / 32768;
    const int row = (j / 16) % 256;
    const int kPair = (j / 4096) % 8 * 16 + j % 16;
    const int meta = (tile * 256 + row) * 2;
    const uint32_t byte = packed[j];
    const uint32_t codes = (byte & 15) | ((byte & 240) << 4);
    const uint32_t value = codes * params[meta] + 257u * params[meta + 1];
    const int outRow = tile / groups * 256 + row;
    matrix[(outRow * groups + tile % groups) * 128 + kPair] = value ^ 0x8080u;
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

// One warp owns a complete row. The epilogue only touches rows covered by
// the device group list, even for an empty rank or an extreme routing skew.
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
        const float g = static_cast<float>(Simt::Cast<bfloat16_t, float, RoundMode::CAST_RINT>(
            static_cast<float>(dot[src]) * rowScale * channels[scale]));
        const float u = static_cast<float>(Simt::Cast<bfloat16_t, float, RoundMode::CAST_RINT>(
            static_cast<float>(dot[src + 128]) * rowScale * channels[scale + 128]));
        const float z = Simt::Exp(-Simt::Abs(g));
        const float sigmoid = (g >= 0.0f ? 1.0f : z) / (1.0f + z);
        const auto act = Simt::Cast<bfloat16_t, float, RoundMode::CAST_RINT>(g * sigmoid * u);
        return static_cast<float>(act) * smooth[col];
    } else {
        const float value = static_cast<float>(dot[row * width + col]) * rowScale * channels[expert * width + col];
        return static_cast<float>(Simt::Cast<bfloat16_t, float, RoundMode::CAST_RINT>(value));
    }
}

template <int stage>
__simt_vf__ __aicore__ LAUNCH_BOUND(threads) inline void Quant(
    __gm__ const bfloat16_t* input, __gm__ const int32_t* dot, __gm__ const float* channels,
    __gm__ const float* rowScales, __gm__ const int32_t* expertIds, __gm__ const int64_t* ends,
    __gm__ const float* smooth, __gm__ int8_t* codes, __gm__ float* scales,
    __gm__ const int32_t* storeIndex, int count, int width)
{
    constexpr int warps = threads / 32;
    const int tid = Simt::GetThreadIdx<0>();
    const int lane = tid % 32;
    const int rows = stage == Input ? count : static_cast<int>(ends[count - 1]);
    for (int row = Simt::GetBlockIdx() * warps + tid / 32; row < rows; row += blocks * warps) {
        const int expert = stage == Input ? 0 : expertIds[row];
        const float rowScale = stage == Input ? 1.0f : rowScales[row];
        // A store index scatters each row straight into a wire layout.
        const int out = storeIndex == nullptr ? row : storeIndex[row];
        float maximum = 1.0e-12f;
        for (int col = lane; col < width; col += 32) {
            const float value = ReadValue<stage>(input, dot, channels, smooth, row, col, width, expert, rowScale);
            maximum = Simt::Max(maximum, Simt::Abs(value));
        }
        // Correct reciprocal lowering before RNE, including exact half-code ties.
        maximum = Simt::WarpReduceMaxSync(maximum);
        const float approx = maximum / 127.0f;
        const float scale = Simt::Fma(Simt::Fma(-approx, 127.0f, maximum), 1.0f / 127.0f, approx);
        const float reciprocal = 1.0f / scale;
        if (lane == 0) scales[out] = scale;
        for (int col = lane; col < width; col += 32) {
            const float value = ReadValue<stage>(input, dot, channels, smooth, row, col, width, expert, rowScale);
            const float ratio = value * reciprocal;
            const float remainder = Simt::Fma(-ratio, scale, value);
            const float code = Simt::Rint(Simt::Fma(remainder, reciprocal, ratio));
            codes[out * width + col] = static_cast<int8_t>(Simt::Max(-127.0f, Simt::Min(127.0f, code)));
        }
    }
}

// Input quantization with memory-level parallelism: each lane loads C consecutive
// warp-lines of the row and of smooth before any arithmetic. The expressions are
// those of ReadValue<Input> and Quant, so codes and scales are bitwise unchanged.
template <int C>
__simt_vf__ __aicore__ LAUNCH_BOUND(threads) inline void QuantInput(
    __gm__ const bfloat16_t* input, __gm__ const float* smooth, __gm__ int8_t* codes,
    __gm__ float* scales, int count, int width)
{
    constexpr int warps = threads / 32;
    const int tid = Simt::GetThreadIdx<0>();
    const int lane = tid % 32;
    for (int row = Simt::GetBlockIdx() * warps + tid / 32; row < count; row += blocks * warps) {
        float maximum = 1.0e-12f;
        for (int base = 0; base < width; base += 32 * C) {
            bfloat16_t raw[C];
            float factors[C];
#pragma unroll
            for (int c = 0; c < C; ++c) {
                const int col = base + c * 32 + lane;
                raw[c] = col < width ? input[row * width + col] : static_cast<bfloat16_t>(0.0f);
                factors[c] = smooth != nullptr && col < width ? smooth[col] : 1.0f;
            }
#pragma unroll
            for (int c = 0; c < C; ++c) {
                const int col = base + c * 32 + lane;
                if (col < width) {
                    const float x = static_cast<float>(raw[c]);
                    maximum = Simt::Max(maximum, Simt::Abs(smooth == nullptr ? x : x * factors[c]));
                }
            }
        }
        maximum = Simt::WarpReduceMaxSync(maximum);
        const float approx = maximum / 127.0f;
        const float scale = Simt::Fma(Simt::Fma(-approx, 127.0f, maximum), 1.0f / 127.0f, approx);
        const float reciprocal = 1.0f / scale;
        if (lane == 0) scales[row] = scale;
        for (int base = 0; base < width; base += 32 * C) {
            bfloat16_t raw[C];
            float factors[C];
#pragma unroll
            for (int c = 0; c < C; ++c) {
                const int col = base + c * 32 + lane;
                raw[c] = col < width ? input[row * width + col] : static_cast<bfloat16_t>(0.0f);
                factors[c] = smooth != nullptr && col < width ? smooth[col] : 1.0f;
            }
#pragma unroll
            for (int c = 0; c < C; ++c) {
                const int col = base + c * 32 + lane;
                if (col < width) {
                    const float x = static_cast<float>(raw[c]);
                    const float value = smooth == nullptr ? x : x * factors[c];
                    const float ratio = value * reciprocal;
                    const float remainder = Simt::Fma(-ratio, scale, value);
                    const float code = Simt::Rint(Simt::Fma(remainder, reciprocal, ratio));
                    codes[row * width + col] = static_cast<int8_t>(Simt::Max(-127.0f, Simt::Min(127.0f, code)));
                }
            }
        }
    }
}

// Return stage with memory-level parallelism: one warp still owns a row, but
// each lane loads C consecutive warp-lines of dot and channels before any
// arithmetic, so the loads of one iteration overlap instead of exposing the
// memory latency once per element. The expressions are those of ReadValue<Return>
// and Quant, so codes and scales are bitwise unchanged.
template <int C>
__simt_vf__ __aicore__ LAUNCH_BOUND(threads) inline void QuantReturn(
    __gm__ const int32_t* dot, __gm__ const float* channels, __gm__ const float* rowScales,
    __gm__ const int32_t* expertIds, __gm__ const int64_t* ends, __gm__ int8_t* codes,
    __gm__ float* scales, __gm__ const int32_t* storeIndex, int count, int width)
{
    constexpr int warps = threads / 32;
    const int tid = Simt::GetThreadIdx<0>();
    const int lane = tid % 32;
    const int rows = static_cast<int>(ends[count - 1]);
    for (int row = Simt::GetBlockIdx() * warps + tid / 32; row < rows; row += blocks * warps) {
        const int expert = expertIds[row];
        const float rowScale = rowScales[row];
        const int out = storeIndex == nullptr ? row : storeIndex[row];
        float maximum = 1.0e-12f;
        for (int base = 0; base < width; base += 32 * C) {
            int32_t values[C];
            float factors[C];
#pragma unroll
            for (int c = 0; c < C; ++c) {
                const int col = base + c * 32 + lane;
                values[c] = col < width ? dot[row * width + col] : 0;
                factors[c] = col < width ? channels[expert * width + col] : 0.0f;
            }
#pragma unroll
            for (int c = 0; c < C; ++c) {
                const int col = base + c * 32 + lane;
                if (col < width) {
                    maximum = Simt::Max(maximum, Simt::Abs(static_cast<float>(
                        Simt::Cast<bfloat16_t, float, RoundMode::CAST_RINT>(
                            static_cast<float>(values[c]) * rowScale * factors[c]))));
                }
            }
        }
        maximum = Simt::WarpReduceMaxSync(maximum);
        const float approx = maximum / 127.0f;
        const float scale = Simt::Fma(Simt::Fma(-approx, 127.0f, maximum), 1.0f / 127.0f, approx);
        const float reciprocal = 1.0f / scale;
        if (lane == 0) scales[out] = scale;
        for (int base = 0; base < width; base += 32 * C) {
            int32_t values[C];
            float factors[C];
#pragma unroll
            for (int c = 0; c < C; ++c) {
                const int col = base + c * 32 + lane;
                values[c] = col < width ? dot[row * width + col] : 0;
                factors[c] = col < width ? channels[expert * width + col] : 0.0f;
            }
#pragma unroll
            for (int c = 0; c < C; ++c) {
                const int col = base + c * 32 + lane;
                if (col < width) {
                    const float value = static_cast<float>(Simt::Cast<bfloat16_t, float, RoundMode::CAST_RINT>(
                        static_cast<float>(values[c]) * rowScale * factors[c]));
                    const float ratio = value * reciprocal;
                    const float remainder = Simt::Fma(-ratio, scale, value);
                    const float code = Simt::Rint(Simt::Fma(remainder, reciprocal, ratio));
                    codes[out * width + col] = static_cast<int8_t>(Simt::Max(-127.0f, Simt::Min(127.0f, code)));
                }
            }
        }
    }
}

// Return stage as a vector kernel. One block owns whole rows, strided by the
// block count. The value chain, the scale correction and the code expression are
// those of ReadValue<Return> and Quant. Codes leave as packed bytes after two
// narrowing casts (int32 -> int16 -> uint16), which keeps every byte exact.
// Input chunks travel through two deep VECIN queues, so the MTE2 load of the next
// chunk overlaps the vector work on the current one; codes and scales go out
// through VECOUT queues, so their MTE3 stores also overlap. Scalar stores from
// AIV blocks do not persist, which is why scales take the MTE3 path.
constexpr int returnCols = 2048;  // columns per chunk
constexpr int returnKeep = 3;     // chunks whose values stay in UB (width <= 6144)

__aicore__ inline void LoadReturnChunk(TQue<QuePosition::VECIN, 2>& qDot, TQue<QuePosition::VECIN, 2>& qCh,
                                      const GlobalTensor<int32_t>& gDot, const GlobalTensor<float>& gCh,
                                      const GlobalTensor<int32_t>& gExpert, int& pr, int& pc, int bn, int rows,
                                      int width, int chunks)
{
    if (pr >= rows) return;
    constexpr int C = returnCols;
    LocalTensor<int32_t> tdn = qDot.AllocTensor<int32_t>();
    LocalTensor<float> tcn = qCh.AllocTensor<float>();
    const int len = width - pc * C < C ? width - pc * C : C;
    const int expert = gExpert.GetValue(pr);
    DataCopyPad(tdn, gDot[pr * width + pc * C], {1U, static_cast<uint32_t>(len * 4), 0U, 0U, 0U},
                {false, 0U, 0U, 0U});
    DataCopyPad(tcn, gCh[expert * width + pc * C], {1U, static_cast<uint32_t>(len * 4), 0U, 0U, 0U},
                {false, 0U, 0U, 0U});
    qDot.EnQue(tdn);
    qCh.EnQue(tcn);
    if (++pc == chunks) { pc = 0; pr += bn; }
}

__global__ __aicore__ void LiquidReturn(
    __gm__ const int32_t* dot, __gm__ const float* channels, __gm__ const float* rowScales,
    __gm__ const int32_t* expertIds, __gm__ const int64_t* ends, __gm__ int8_t* codes,
    __gm__ float* scales, __gm__ const int32_t* storeIndex, int count, int width, __gm__ int64_t* trace, int slot)
{
    const int rows = count > 0 ? static_cast<int>(ends[count - 1]) : 0;
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    mega_timer::init(trace); mega_timer::mark(trace, slot, 0);
    TPipe pipe;
    constexpr int C = returnCols;
    TQue<QuePosition::VECIN, 2> qDot, qCh;
    TQue<QuePosition::VECOUT, 2> qOut;
    TQue<QuePosition::VECOUT, 4> qScl;
    TBuf<TPosition::VECCALC> bVal, bR, bR2, bCi, bScl, bRcp, bCst, bMask, bXor, bTmp;
    pipe.InitBuffer(qDot, 2, C * 4); pipe.InitBuffer(qCh, 2, C * 4);
    pipe.InitBuffer(qOut, 2, C); pipe.InitBuffer(qScl, 4, 32);
    pipe.InitBuffer(bVal, 3 * C * 4); pipe.InitBuffer(bR, C * 4); pipe.InitBuffer(bR2, C * 4); pipe.InitBuffer(bCi, C * 4);
    pipe.InitBuffer(bScl, C * 4); pipe.InitBuffer(bRcp, C * 4); pipe.InitBuffer(bCst, 1024);
    pipe.InitBuffer(bMask, C * 2); pipe.InitBuffer(bXor, C); pipe.InitBuffer(bTmp, 32768);
    LocalTensor<float> val = bVal.Get<float>();
    LocalTensor<float> r = bR.Get<float>(), r2 = bR2.Get<float>();
    LocalTensor<bfloat16_t> bf = r2.ReinterpretCast<bfloat16_t>();
    LocalTensor<int32_t> ci = bCi.Get<int32_t>();
    LocalTensor<float> scl = bScl.Get<float>(), rcp = bRcp.Get<float>();
    LocalTensor<float> cst = bCst.Get<float>();
    LocalTensor<int32_t> mask = bMask.Get<int32_t>();
    LocalTensor<int16_t> xorMask = bXor.Get<int16_t>();
    LocalTensor<float> tmp = bTmp.Get<float>();
    GlobalTensor<int32_t> gDot; gDot.SetGlobalBuffer(const_cast<__gm__ int32_t*>(dot));
    GlobalTensor<float> gCh; gCh.SetGlobalBuffer(const_cast<__gm__ float*>(channels));
    GlobalTensor<float> gRowScales; gRowScales.SetGlobalBuffer(const_cast<__gm__ float*>(rowScales));
    GlobalTensor<int32_t> gExpert; gExpert.SetGlobalBuffer(const_cast<__gm__ int32_t*>(expertIds));
    GlobalTensor<int8_t> gCodes; gCodes.SetGlobalBuffer(codes, static_cast<int64_t>(rows) * width);
    GlobalTensor<float> gScales; gScales.SetGlobalBuffer(scales, rows);
    LocalTensor<float> s127 = cst[0], r127 = cst[8], one = cst[16], floor = cst[24];
    LocalTensor<float> m = cst[32], na = cst[48], rc = cst[56], nrc = cst[64];
    SetFlag<HardEvent::V_S>(EVENT_ID0); WaitFlag<HardEvent::V_S>(EVENT_ID0);
    cst.SetValue(0, 127.0f); cst.SetValue(8, 1.0f / 127.0f);
    cst.SetValue(16, 1.0f); cst.SetValue(24, 1.0e-12f);
    SetFlag<HardEvent::S_V>(EVENT_ID0); WaitFlag<HardEvent::S_V>(EVENT_ID0);
    Duplicate(xorMask, static_cast<int16_t>(-32640), C / 2);
    Duplicate(mask, static_cast<int32_t>(0xFFFF), C / 2);
    const int chunks = (width + C - 1) / C;
    const int bn = GetBlockNum();
    int pr = GetBlockIdx(), pc = 0;
    LoadReturnChunk(qDot, qCh, gDot, gCh, gExpert, pr, pc, bn, rows, width, chunks);
    for (int row = GetBlockIdx(); row < rows; row += bn) {
        const float rowScale = gRowScales.GetValue(row);
        const int out = storeIndex == nullptr ? row : storeIndex[row];
        for (int c = 0; c < chunks; ++c) {
            LoadReturnChunk(qDot, qCh, gDot, gCh, gExpert, pr, pc, bn, rows, width, chunks);
            LocalTensor<int32_t> td = qDot.DeQue<int32_t>();
            LocalTensor<float> tc = qCh.DeQue<float>();
            const int len = width - c * C < C ? width - c * C : C;
            LocalTensor<float> v = val[c * C];
            Cast(r, td, RoundMode::CAST_NONE, len);
            Muls(r, r, rowScale, len);
            Mul(r, r, tc, len);
            Cast(bf, r, RoundMode::CAST_RINT, len);
            Cast(v, bf, RoundMode::CAST_NONE, len);
            Abs(r, v, len);
            qDot.FreeTensor(td); qCh.FreeTensor(tc);
            ReduceMax(cst[72 + c * 8], r, tmp, len);
        }
        Max(m, cst[72], floor, 1);
        for (int c = 1; c < chunks; ++c) Max(m, m, cst[72 + c * 8], 1);
        LocalTensor<float> a = qScl.AllocTensor<float>();
        Div(a, m, s127, 1);
        Muls(na, a, -1.0f, 1);
        MulAddDst(m, na, s127, 1);
        MulAddDst(a, m, r127, 1);
        Div(rc, one, a, 1);
        Muls(nrc, rc, -1.0f, 1);
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        const float scale = a.GetValue(0);
        const float recip = rc.GetValue(0);
        const float negrecip = nrc.GetValue(0);
        qScl.EnQue(a);
        LocalTensor<float> a2 = qScl.DeQue<float>();
        DataCopyPad(gScales[out], a2, {1U, 4U, 0U, 0U, 0U});
        qScl.FreeTensor(a2);
        Duplicate(scl, scale, C);
        Duplicate(rcp, recip, C);
        for (int c = 0; c < chunks; ++c) {
            const int len = width - c * C < C ? width - c * C : C;
            const int pairs = (len + 1) / 2;
            LocalTensor<float> v = val[c * C];
            Mul(r, v, rcp, len);
            Muls(r2, v, negrecip, len);
            MulAddDst(v, r2, scl, len);
            MulAddDst(r, v, rcp, len);
            Round(r, r, len);
            Adds(r, r, 128.0f, len);
            Maxs(r, r, 1.0f, len);
            Mins(r, r, 255.0f, len);
            Cast(ci, r, RoundMode::CAST_RINT, len);
            LocalTensor<int16_t> pair16 = tmp.ReinterpretCast<int16_t>();
            LocalTensor<int32_t> x = tmp.ReinterpretCast<int32_t>();
            LocalTensor<int32_t> t = tmp[1024].ReinterpretCast<int32_t>();
            LocalTensor<uint16_t> packed = qOut.AllocTensor<uint16_t>();
            Cast(pair16, ci, RoundMode::CAST_NONE, len);
            ShiftRight(t, x, static_cast<int32_t>(8), pairs);
            Or(t, t, x, pairs);
            And(t, t, mask, pairs);
            Cast(packed, t, RoundMode::CAST_NONE, pairs);
            Xor(packed.ReinterpretCast<int16_t>(), packed.ReinterpretCast<int16_t>(), xorMask, pairs);
            qOut.EnQue(packed);
            LocalTensor<uint16_t> p2 = qOut.DeQue<uint16_t>();
            DataCopyPad(gCodes[static_cast<int64_t>(out) * width + c * C], p2.ReinterpretCast<int8_t>(), {1U, static_cast<uint32_t>(len), 0U, 0U, 0U});
            qOut.FreeTensor(p2);
        }
    }

    mega_timer::mark(trace, slot, 1);
}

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
                                       __gm__ int8_t* q, __gm__ float* s, int rows, int width, __gm__ int64_t* trace, int slot)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    mega_timer::init(trace); mega_timer::mark(trace, slot, 0);
#ifdef __DAV_C310_VEC__
    Simt::VF_CALL<QuantInput<16>>(Simt::Dim3{threads}, x, smooth, q, s, rows, width);
#endif

    mega_timer::mark(trace, slot, 1);
}

extern "C" __global__ __aicore__ void LiquidEpilogue(
    __gm__ const int32_t* dot, __gm__ const float* channels, __gm__ const float* rowScales,
    __gm__ const int32_t* expertIds, __gm__ const int64_t* ends, __gm__ const float* smooth,
    __gm__ int8_t* q, __gm__ float* s, __gm__ const int32_t* storeIndex, int local, int width, int activation, __gm__ int64_t* trace, int slot)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    mega_timer::init(trace); mega_timer::mark(trace, slot, 0);
#ifdef __DAV_C310_VEC__
    __gm__ const bfloat16_t* unused = nullptr;
    if (activation) {
        Simt::VF_CALL<Quant<Activation>>(Simt::Dim3{threads}, unused, dot, channels, rowScales, expertIds,
                                         ends, smooth, q, s, storeIndex, local, width);
    } else {
        Simt::VF_CALL<QuantReturn<16>>(Simt::Dim3{threads}, dot, channels, rowScales, expertIds,
                                       ends, q, s, storeIndex, local, width);
    }
#endif

    mega_timer::mark(trace, slot, 1);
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

extern "C" void liquid_quant(void* stream, bfloat16_t* x, float* smooth, int8_t* q, float* s, int rows, int width, int64_t* trace, int slot)
{
    liquid256::QuantKernel<<<liquid256::blocks, nullptr, stream>>>(x, smooth, q, s, rows, width, trace, slot);
}

extern "C" void liquid_reduce(void* stream, int8_t* q, float* s, float* weights, bfloat16_t* y, int rows, int width)
{
    liquid256::ReduceKernel<<<liquid256::blocks, nullptr, stream>>>(q, s, weights, y, rows, width);
}

extern "C" void liquid_epilogue(void* stream, int32_t* dot, float* channels, float* rowScales,
                                 int32_t* expertIds, int64_t* ends, float* smooth, int8_t* q,
                                 float* s, int32_t* storeIndex, int local, int width, int activation, int64_t* trace, int slot)
{
    if (!activation && width % 64 == 0 && width <= liquid256::returnCols * liquid256::returnKeep) {
        liquid256::LiquidReturn<<<liquid256::blocks, nullptr, stream>>>(
            dot, channels, rowScales, expertIds, ends, q, s, storeIndex, local, width, trace, slot);
        return;
    }
    liquid256::LiquidEpilogue<<<liquid256::blocks, nullptr, stream>>>(
        dot, channels, rowScales, expertIds, ends, smooth, q, s, storeIndex, local, width, activation, trace, slot);
}
