#pragma once

#include <kernel_operator.h>
#include <simt_api/device_functions.h>

// Gate-side dispatch preparation. The router stage hands over rows that are already
// quantized and already laid out in dispatch order, so the MoE forward neither quantizes
// nor gathers its input.
//
//   liquid_gate_count / liquid_gate_place   Routing plan: destination-sorted slots, the inverse
//                                            map and per-expert ends. Replaces where / argsort /
//                                            scatter_add / cumsum.
//   liquid_gate_quant                       Per-token input quantization whose codes and scale go
//                                            straight into every TopK slot's dispatch position.
//                                            Replaces liquid_quant plus two index_select.
// Orderings and arithmetic follow the replaced path bit for bit: slots sort by destination
// expert and then by slot; codes and scales are those of QuantInput.

namespace liquid_gate {
using namespace AscendC;

constexpr int threads = 256;
constexpr int blocks = 56;
constexpr int chunkSlots = 256;  // slots per histogram chunk
constexpr int cols = 2048;       // columns per vector chunk

// Block b owns chunk b, i.e. slots [b * chunkSlots, (b + 1) * chunkSlots). It records every
// slot's destination and counts them per expert inside the chunk. No atomics are involved, so
// the plan does not depend on scheduling.
// work = destinations of all slots (padded to a multiple of chunkSlots), followed by
//        chunks * (experts + 1) chunk histograms. Invalid expert ids map to `experts`.
__simt_vf__ __aicore__ LAUNCH_BOUND(threads) inline void GateCount(
    __gm__ const int32_t* topk, __gm__ int32_t* work, int slots, int experts)
{
    const int first = Simt::GetBlockIdx() * chunkSlots;
    if (first >= slots) {
        return;
    }
    const int tid = Simt::GetThreadIdx<0>();
    const int count = slots - first < chunkSlots ? slots - first : chunkSlots;
    const int s = first + tid;
    int dest = experts;
    if (tid < count) {
        const int id = topk[s];
        dest = id >= 0 && id < experts ? id : experts;
        work[s] = dest;
    }
    // The counts re-derive every destination from topk, so no thread reads what another wrote.
    __gm__ int32_t* histogram = work + ((slots + chunkSlots - 1) / chunkSlots) * chunkSlots;
    for (int e = tid; e <= experts; e += threads) {
        int total = 0;
        for (int i = 0; i < count; ++i) {
            const int id = topk[first + i];
            total += (id >= 0 && id < experts ? id : experts) == e;
        }
        histogram[Simt::GetBlockIdx() * (experts + 1) + e] = total;
    }
}

// ends[e] is the end of expert e's row range, i.e. the slots bound for the experts up to and
// including e, as cumsum produces. A slot's sorted position instead uses the experts below its
// own destination plus the same-expert slots in earlier chunks and earlier in its own chunk,
// which keeps the order by destination and then by slot.
__simt_vf__ __aicore__ LAUNCH_BOUND(threads) inline void GatePlace(
    __gm__ const int32_t* work, __gm__ int32_t* permutation, __gm__ int32_t* inverse, __gm__ int32_t* ends,
    int slots, int experts)
{
    const int chunks = (slots + chunkSlots - 1) / chunkSlots;
    const int stride = blocks * threads;
    const int tid = Simt::GetBlockIdx() * threads + Simt::GetThreadIdx<0>();
    __gm__ const int32_t* histogram = work + chunks * chunkSlots;
    for (int e = tid; e < experts; e += stride) {
        int below = 0;
        for (int c = 0; c < chunks; ++c) {
            for (int d = 0; d <= e; ++d) below += histogram[c * (experts + 1) + d];
        }
        ends[e] = below;
    }
    for (int s = tid; s < slots; s += stride) {
        const int dest = work[s];
        const int chunk = s / chunkSlots;
        int before = 0;
        for (int c = 0; c < chunks; ++c) {
            for (int d = 0; d < dest; ++d) before += histogram[c * (experts + 1) + d];
        }
        for (int c = 0; c < chunk; ++c) before += histogram[c * (experts + 1) + dest];
        for (int t = chunk * chunkSlots; t < s; ++t) before += work[t] == dest;
        permutation[before] = s;
        inverse[s] = before;
    }
}

// One token row per iteration. The row is quantized once and its codes and scale are
// written to the dispatch position of each TopK slot that routes the token.
// x holds BF16 rows but is passed as int16_t: a BF16 pointer in the parameter list keeps this
// vector kernel from executing, while the same type is fine for SIMT kernels.
__global__ __aicore__ void GateQuant(
    __gm__ const int16_t* x, __gm__ const float* smooth, __gm__ const int32_t* inverse,
    __gm__ int8_t* packed, __gm__ float* scales, int tokens, int width)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    constexpr int C = cols;
    TQue<QuePosition::VECIN, 2> qX, qSmooth;
    TQue<QuePosition::VECOUT, 2> qCodes;
    TQue<QuePosition::VECOUT, 8> qScale;
    TBuf<TPosition::VECCALC> bVal, bR, bR2, bCi, bScl, bRcp, bCst, bMask, bXor, bTmp;
    pipe.InitBuffer(qX, 2, C * 2);
    pipe.InitBuffer(qSmooth, 2, C * 4);
    pipe.InitBuffer(qCodes, 2, C);
    pipe.InitBuffer(qScale, 8, 32);
    pipe.InitBuffer(bVal, 2 * C * 4);
    pipe.InitBuffer(bR, C * 4);
    pipe.InitBuffer(bR2, C * 4);
    pipe.InitBuffer(bCi, C * 4);
    pipe.InitBuffer(bScl, C * 4);
    pipe.InitBuffer(bRcp, C * 4);
    pipe.InitBuffer(bCst, 1024);
    pipe.InitBuffer(bMask, C * 2);
    pipe.InitBuffer(bXor, C);
    pipe.InitBuffer(bTmp, 32768);
    LocalTensor<float> val = bVal.Get<float>();
    LocalTensor<float> r = bR.Get<float>(), r2 = bR2.Get<float>();
    LocalTensor<int32_t> ci = bCi.Get<int32_t>();
    LocalTensor<float> scl = bScl.Get<float>(), rcp = bRcp.Get<float>();
    LocalTensor<float> cst = bCst.Get<float>();
    LocalTensor<int32_t> mask = bMask.Get<int32_t>();
    LocalTensor<int16_t> xorMask = bXor.Get<int16_t>();
    LocalTensor<float> tmp = bTmp.Get<float>();
    GlobalTensor<bfloat16_t> gX;
    gX.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(const_cast<__gm__ int16_t*>(x)));
    GlobalTensor<float> gSmooth;
    gSmooth.SetGlobalBuffer(const_cast<__gm__ float*>(smooth));
    GlobalTensor<int32_t> gInverse;
    gInverse.SetGlobalBuffer(const_cast<__gm__ int32_t*>(inverse));
    GlobalTensor<int8_t> gCodes;
    gCodes.SetGlobalBuffer(packed, static_cast<int64_t>(tokens) * 8 * width);
    GlobalTensor<float> gScales;
    gScales.SetGlobalBuffer(scales, static_cast<int64_t>(tokens) * 8);
    LocalTensor<float> s127 = cst[0], r127 = cst[8], one = cst[16], floor = cst[24];
    LocalTensor<float> m = cst[32], na = cst[48], rc = cst[56], nrc = cst[64];
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    WaitFlag<HardEvent::V_S>(EVENT_ID0);
    cst.SetValue(0, 127.0f);
    cst.SetValue(8, 1.0f / 127.0f);
    cst.SetValue(16, 1.0f);
    cst.SetValue(24, 1.0e-12f);
    SetFlag<HardEvent::S_V>(EVENT_ID0);
    WaitFlag<HardEvent::S_V>(EVENT_ID0);
    Duplicate(xorMask, static_cast<int16_t>(-32640), C / 2);
    Duplicate(mask, static_cast<int32_t>(0xFFFF), C / 2);
    const int chunks = (width + C - 1) / C;
    const int bn = GetBlockNum();
    for (int row = GetBlockIdx(); row < tokens; row += bn) {
        for (int c = 0; c < chunks; ++c) {
            const int len = width - c * C < C ? width - c * C : C;
            LocalTensor<bfloat16_t> tx = qX.AllocTensor<bfloat16_t>();
            LocalTensor<float> ts = qSmooth.AllocTensor<float>();
            DataCopyPad(tx, gX[static_cast<int64_t>(row) * width + c * C],
                        {1U, static_cast<uint32_t>(len * 2), 0U, 0U, 0U}, {false, 0U, 0U, 0U});
            DataCopyPad(ts, gSmooth[c * C], {1U, static_cast<uint32_t>(len * 4), 0U, 0U, 0U},
                        {false, 0U, 0U, 0U});
            qX.EnQue(tx);
            qSmooth.EnQue(ts);
            LocalTensor<bfloat16_t> x2 = qX.DeQue<bfloat16_t>();
            LocalTensor<float> s2 = qSmooth.DeQue<float>();
            LocalTensor<float> v = val[c * C];
            Cast(v, x2, RoundMode::CAST_NONE, len);
            Mul(v, v, s2, len);
            qX.FreeTensor(x2);
            qSmooth.FreeTensor(s2);
            Abs(r, v, len);
            ReduceMax(cst[72 + c * 8], r, tmp, len);
        }
        Max(m, cst[72], floor, 1);
        for (int c = 1; c < chunks; ++c) Max(m, m, cst[72 + c * 8], 1);
        LocalTensor<float> a = qScale.AllocTensor<float>();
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
        int position[8];
        for (int k = 0; k < 8; ++k) position[k] = gInverse.GetValue(row * 8 + k);
        qScale.EnQue(a);
        LocalTensor<float> a2 = qScale.DeQue<float>();
        for (int k = 0; k < 8; ++k) {
            DataCopyPad(gScales[position[k]], a2, {1U, 4U, 0U, 0U, 0U});
        }
        qScale.FreeTensor(a2);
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
            LocalTensor<int32_t> packed32 = tmp.ReinterpretCast<int32_t>();
            LocalTensor<int32_t> shifted = tmp[1024].ReinterpretCast<int32_t>();
            LocalTensor<uint16_t> out = qCodes.AllocTensor<uint16_t>();
            Cast(pair16, ci, RoundMode::CAST_NONE, len);
            ShiftRight(shifted, packed32, static_cast<int32_t>(8), pairs);
            Or(shifted, shifted, packed32, pairs);
            And(shifted, shifted, mask, pairs);
            Cast(out, shifted, RoundMode::CAST_NONE, pairs);
            Xor(out.ReinterpretCast<int16_t>(), out.ReinterpretCast<int16_t>(), xorMask, pairs);
            qCodes.EnQue(out);
            LocalTensor<uint16_t> o2 = qCodes.DeQue<uint16_t>();
            for (int k = 0; k < 8; ++k) {
                DataCopyPad(gCodes[static_cast<int64_t>(position[k]) * width + c * C],
                            o2.ReinterpretCast<int8_t>(), {1U, static_cast<uint32_t>(len), 0U, 0U, 0U});
            }
            qCodes.FreeTensor(o2);
        }
    }
}
}  // namespace liquid_gate

extern "C" __global__ __aicore__ void GateCountKernel(__gm__ const int32_t* topk, __gm__ int32_t* work,
                                                       int slots, int experts)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C310_VEC__
    AscendC::Simt::VF_CALL<liquid_gate::GateCount>(AscendC::Simt::Dim3{liquid_gate::threads}, topk, work, slots,
                                                   experts);
#endif
}

extern "C" __global__ __aicore__ void GatePlaceKernel(__gm__ const int32_t* work, __gm__ int32_t* permutation,
                                                       __gm__ int32_t* inverse, __gm__ int32_t* ends, int slots,
                                                       int experts)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C310_VEC__
    AscendC::Simt::VF_CALL<liquid_gate::GatePlace>(AscendC::Simt::Dim3{liquid_gate::threads}, work, permutation,
                                                   inverse, ends, slots, experts);
#endif
}

extern "C" void liquid_gate_count(void* stream, const int32_t* topk, int32_t* work, int slots, int experts)
{
    GateCountKernel<<<liquid_gate::blocks, nullptr, stream>>>(topk, work, slots, experts);
}

extern "C" void liquid_gate_place(void* stream, const int32_t* work, int32_t* permutation, int32_t* inverse,
                                  int32_t* ends, int slots, int experts)
{
    GatePlaceKernel<<<liquid_gate::blocks, nullptr, stream>>>(work, permutation, inverse, ends, slots, experts);
}

extern "C" void liquid_gate_quant(void* stream, const int16_t* x, const float* smooth, const int32_t* inverse,
                                  int8_t* packed, float* scales, int tokens, int width)
{
    liquid_gate::GateQuant<<<liquid_gate::blocks, nullptr, stream>>>(x, smooth, inverse, packed, scales, tokens,
                                                                      width);
}
