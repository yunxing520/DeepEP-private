#pragma once

#include "liquid.hpp"

namespace liquid256 {
// Both supported widths use two chunks. Keep the rounded values in UB while
// reducing the whole row, and prefetch across both chunk and row boundaries.
constexpr int returnCols = 2048;
constexpr int returnChunks = 2;

__aicore__ inline void LoadReturnChunk(
    TQue<QuePosition::VECIN, 2>& qDot, TQue<QuePosition::VECIN, 2>& qChannels,
    const GlobalTensor<int32_t>& gDot, const GlobalTensor<float>& gChannels,
    const GlobalTensor<int32_t>& gExpert, int& loadRow, int& loadChunk, int stride, int rows, int width)
{
    if (loadRow >= rows) return;
    LocalTensor<int32_t> nextDot = qDot.AllocTensor<int32_t>();
    LocalTensor<float> nextChannel = qChannels.AllocTensor<float>();
    const int offset = loadChunk * returnCols;
    const int len = width - offset < returnCols ? width - offset : returnCols;
    const int expert = gExpert.GetValue(loadRow);
    const DataCopyExtParams copy{1U, static_cast<uint32_t>(len * sizeof(int32_t)), 0U, 0U, 0U};
    DataCopyPad(nextDot, gDot[loadRow * width + offset], copy, {false, 0U, 0U, 0U});
    DataCopyPad(nextChannel, gChannels[expert * width + offset], copy, {false, 0U, 0U, 0U});
    qDot.EnQue(nextDot);
    qChannels.EnQue(nextChannel);
    if (++loadChunk == returnChunks) {
        loadChunk = 0;
        loadRow += stride;
    }
}

__global__ __aicore__ void LiquidVectorReturn(
    __gm__ const int32_t* dot, __gm__ const float* channels, __gm__ const float* rowScales,
    __gm__ const int32_t* expertIds, __gm__ const int64_t* ends, __gm__ const int32_t* destinations,
    __gm__ int8_t* codes, __gm__ float* scales, int count, int width)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int rows = static_cast<int>(ends[count - 1]);
    TPipe pipe;
    constexpr int chunkCols = returnCols;
    TQue<QuePosition::VECIN, 2> qDot, qChannels;
    TQue<QuePosition::VECOUT, 2> qOut;
    TQue<QuePosition::VECOUT, 4> qScale;
    TBuf<TPosition::VECCALC> bVal, bR, bR2, bCi, bScl, bRcp, bCst, bMask, bXor, bTmp;
    pipe.InitBuffer(qDot, 2, chunkCols * 4);
    pipe.InitBuffer(qChannels, 2, chunkCols * 4);
    pipe.InitBuffer(qOut, 2, chunkCols);
    pipe.InitBuffer(qScale, 4, 32);
    pipe.InitBuffer(bVal, returnChunks * chunkCols * 4);
    pipe.InitBuffer(bR, chunkCols * 4);
    pipe.InitBuffer(bR2, chunkCols * 4);
    pipe.InitBuffer(bCi, chunkCols * 4);
    pipe.InitBuffer(bScl, chunkCols * 4);
    pipe.InitBuffer(bRcp, chunkCols * 4);
    pipe.InitBuffer(bCst, 1024);
    pipe.InitBuffer(bMask, chunkCols * 2);
    pipe.InitBuffer(bXor, chunkCols);
    pipe.InitBuffer(bTmp, 32768);
    LocalTensor<float> val = bVal.Get<float>();
    LocalTensor<float> ratio = bR.Get<float>(), scratch = bR2.Get<float>();
    LocalTensor<bfloat16_t> rounded = scratch.ReinterpretCast<bfloat16_t>();
    LocalTensor<int32_t> integers = bCi.Get<int32_t>();
    LocalTensor<float> scalesUB = bScl.Get<float>(), recipUB = bRcp.Get<float>();
    LocalTensor<float> constants = bCst.Get<float>();
    LocalTensor<int32_t> mask = bMask.Get<int32_t>();
    LocalTensor<int16_t> xorMask = bXor.Get<int16_t>();
    LocalTensor<float> tmp = bTmp.Get<float>();
    GlobalTensor<int32_t> gDot, gExpert, gDestinations;
    gDot.SetGlobalBuffer(const_cast<__gm__ int32_t*>(dot));
    gExpert.SetGlobalBuffer(const_cast<__gm__ int32_t*>(expertIds));
    gDestinations.SetGlobalBuffer(const_cast<__gm__ int32_t*>(destinations));
    GlobalTensor<float> gChannels, gRowScales, gScales;
    gChannels.SetGlobalBuffer(const_cast<__gm__ float*>(channels));
    gRowScales.SetGlobalBuffer(const_cast<__gm__ float*>(rowScales));
    gScales.SetGlobalBuffer(scales);
    GlobalTensor<int8_t> gCodes;
    gCodes.SetGlobalBuffer(codes);
    LocalTensor<float> divisor = constants[0], inverse127 = constants[8], one = constants[16], floor = constants[24];
    LocalTensor<float> maximum = constants[32], negativeScale = constants[48], inverse = constants[56], negativeRecip = constants[64];
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    WaitFlag<HardEvent::V_S>(EVENT_ID0);
    constants.SetValue(0, 127.0f);
    constants.SetValue(8, 1.0f / 127.0f);
    constants.SetValue(16, 1.0f);
    constants.SetValue(24, 1.0e-12f);
    SetFlag<HardEvent::S_V>(EVENT_ID0);
    WaitFlag<HardEvent::S_V>(EVENT_ID0);
    Duplicate(xorMask, static_cast<int16_t>(-32640), chunkCols / 2);
    Duplicate(mask, static_cast<int32_t>(0xFFFF), chunkCols / 2);
    const int stride = GetBlockNum();
    int loadRow = GetBlockIdx(), loadChunk = 0;
    LoadReturnChunk(qDot, qChannels, gDot, gChannels, gExpert, loadRow, loadChunk, stride, rows, width);
    for (int row = GetBlockIdx(); row < rows; row += stride) {
        const float rowScale = gRowScales.GetValue(row);
        const int out = gDestinations.GetValue(row);
        for (int c = 0; c < returnChunks; ++c) {
            LoadReturnChunk(qDot, qChannels, gDot, gChannels, gExpert, loadRow, loadChunk, stride, rows, width);
            LocalTensor<int32_t> dots = qDot.DeQue<int32_t>();
            LocalTensor<float> channel = qChannels.DeQue<float>();
            const int len = width - c * chunkCols < chunkCols ? width - c * chunkCols : chunkCols;
            LocalTensor<float> values = val[c * chunkCols];
            Cast(ratio, dots, RoundMode::CAST_NONE, len);
            Muls(ratio, ratio, rowScale, len);
            Mul(ratio, ratio, channel, len);
            Cast(rounded, ratio, RoundMode::CAST_RINT, len);
            Cast(values, rounded, RoundMode::CAST_NONE, len);
            Abs(ratio, values, len);
            qDot.FreeTensor(dots);
            qChannels.FreeTensor(channel);
            ReduceMax(constants[72 + c * 8], ratio, tmp, len);
        }
        Max(maximum, constants[72], floor, 1);
        Max(maximum, maximum, constants[80], 1);
        LocalTensor<float> scaleVector = qScale.AllocTensor<float>();
        // Match the SIMT compensated division, then reuse one scale for both chunks.
        Div(scaleVector, maximum, divisor, 1);
        Muls(negativeScale, scaleVector, -1.0f, 1);
        MulAddDst(maximum, negativeScale, divisor, 1);
        MulAddDst(scaleVector, maximum, inverse127, 1);
        Div(inverse, one, scaleVector, 1);
        Muls(negativeRecip, inverse, -1.0f, 1);
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        const float scale = scaleVector.GetValue(0);
        const float recip = inverse.GetValue(0);
        const float negrecip = negativeRecip.GetValue(0);
        qScale.EnQue(scaleVector);
        LocalTensor<float> scaleOut = qScale.DeQue<float>();
        DataCopyPad(gScales[out], scaleOut, {1U, 4U, 0U, 0U, 0U});
        qScale.FreeTensor(scaleOut);
        Duplicate(scalesUB, scale, chunkCols);
        Duplicate(recipUB, recip, chunkCols);
        for (int c = 0; c < returnChunks; ++c) {
            const int len = width - c * chunkCols < chunkCols ? width - c * chunkCols : chunkCols;
#if !defined(DEEPEP_LIQUID_VECTOR_RETURN_CAST)
            const int pairs = len / 2;
#endif
            LocalTensor<float> values = val[c * chunkCols];
            Mul(ratio, values, recipUB, len);
            Muls(scratch, values, negrecip, len);
            MulAddDst(values, scratch, scalesUB, len);
            MulAddDst(ratio, values, recipUB, len);
            Round(ratio, ratio, len);
#if defined(DEEPEP_LIQUID_VECTOR_RETURN_CAST)
            // All clamped integer codes are exactly representable in FP16.
            // The first rounding stays in FP32, including half-code ties.
            Maxs(ratio, ratio, -127.0f, len);
            Mins(ratio, ratio, 127.0f, len);
            LocalTensor<half> halfCodes = scratch.ReinterpretCast<half>();
            LocalTensor<int8_t> packed = qOut.AllocTensor<int8_t>();
            Cast(halfCodes, ratio, RoundMode::CAST_RINT, len);
            Cast(packed, halfCodes, RoundMode::CAST_RINT, len);
            qOut.EnQue(packed);
            LocalTensor<int8_t> outCodes = qOut.DeQue<int8_t>();
            DataCopyPad(gCodes[static_cast<int64_t>(out) * width + c * chunkCols], outCodes,
                        {1U, static_cast<uint32_t>(len), 0U, 0U, 0U});
            qOut.FreeTensor(outCodes);
#else
            // Pack two unsigned codes into each halfword, then flip both sign bits.
            Adds(ratio, ratio, 128.0f, len);
            Maxs(ratio, ratio, 1.0f, len);
            Mins(ratio, ratio, 255.0f, len);
            Cast(integers, ratio, RoundMode::CAST_RINT, len);
            LocalTensor<int16_t> pair16 = tmp.ReinterpretCast<int16_t>();
            LocalTensor<int32_t> pairs32 = tmp.ReinterpretCast<int32_t>();
            LocalTensor<int32_t> packed32 = tmp[chunkCols / 2].ReinterpretCast<int32_t>();
            LocalTensor<uint16_t> packed = qOut.AllocTensor<uint16_t>();
            Cast(pair16, integers, RoundMode::CAST_NONE, len);
            ShiftRight(packed32, pairs32, static_cast<int32_t>(8), pairs);
            Or(packed32, packed32, pairs32, pairs);
            And(packed32, packed32, mask, pairs);
            Cast(packed, packed32, RoundMode::CAST_NONE, pairs);
            Xor(packed.ReinterpretCast<int16_t>(), packed.ReinterpretCast<int16_t>(), xorMask, pairs);
            qOut.EnQue(packed);
            LocalTensor<uint16_t> outCodes = qOut.DeQue<uint16_t>();
            DataCopyPad(gCodes[static_cast<int64_t>(out) * width + c * chunkCols], outCodes.ReinterpretCast<int8_t>(),
                        {1U, static_cast<uint32_t>(len), 0U, 0U, 0U});
            qOut.FreeTensor(outCodes);
#endif
        }
    }
}
}  // namespace liquid256

extern "C" void liquid_epilogue_vector_return(void* stream, int32_t* dot, float* channels, float* rowScales,
    int32_t* expertIds, int64_t* ends, int32_t* destinations, int8_t* q, float* s, int local, int width)
{
    liquid256::LiquidVectorReturn<<<liquid256::blocks, nullptr, stream>>>(
        dot, channels, rowScales, expertIds, ends, destinations, q, s, local, width);
}
