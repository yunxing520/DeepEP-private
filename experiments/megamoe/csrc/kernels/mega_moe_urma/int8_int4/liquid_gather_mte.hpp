#pragma once

#include "exchange.hpp"
#include "liquid_gather_spans.hpp"

namespace liquid256 {

extern "C" __global__ __aicore__ void LiquidGatherMte(__gm__ uint8_t* base, __gm__ int8_t* selfQ,
    __gm__ float* selfS, __gm__ int8_t* outQ, __gm__ float* outS, __gm__ int32_t* ends,
    __gm__ int64_t* groups, __gm__ int32_t* index, Wire w)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C310_VEC__
    InitSocState();
    using namespace gather;
    const int rows = static_cast<int>(ReadGmBypassDCache(groups + w.local - 1));
    const int first = GetBlockIdx() * kStripeRows;
    if (first >= rows) return;
    const int ownBegin = w.rank ? ReadGmBypassDCache(ends + w.rank * w.local - 1) : 0;
    const int stride = GetBlockNum() * kStripeRows;
    auto* inbox = base + w.Inbox();

    GlobalTensor<int8_t> q[2], dstQ;
    GlobalTensor<float> s[2], dstS;
    GlobalTensor<int32_t> map;
    q[0].SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(inbox));
    s[0].SetGlobalBuffer(reinterpret_cast<__gm__ float*>(inbox + 16 * w.slots * w.width));
    q[1].SetGlobalBuffer(selfQ);
    s[1].SetGlobalBuffer(selfS);
    dstQ.SetGlobalBuffer(outQ);
    dstS.SetGlobalBuffer(outS);
    map.SetGlobalBuffer(index);

    TPipe pipe;
    TBuf<TPosition::VECCALC> metadata, payload;
    const int codeBytes = kMaxSpanRows * w.width;
    constexpr int scaleBytes = 32;
    static_assert(kMaxSpanRows * sizeof(float) <= scaleBytes);
    const int bankBytes = codeBytes + scaleBytes;
    pipe.InitBuffer(metadata, kStripeRows * sizeof(int32_t));
    pipe.InitBuffer(payload, 2 * bankBytes);
    auto mapped = metadata.Get<int32_t>();
    auto staging = payload.Get<int8_t>();
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);

    int bank = 0;
    for (int stripe = first; stripe < rows; stripe += stride) {
        const int count = rows - stripe < kStripeRows ? rows - stripe : kStripeRows;
        SetFlag<HardEvent::S_MTE2>(EVENT_ID2);
        WaitFlag<HardEvent::S_MTE2>(EVENT_ID2);
        DataCopyPad(mapped, map[stripe], {1U, static_cast<uint32_t>(count * sizeof(int32_t)), 0U, 0U, 0U},
                    {false, 0U, 0U, 0});
        SetFlag<HardEvent::MTE2_S>(EVENT_ID2);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID2);
        for (int offset = 0; offset < count;) {
            const auto span = SpanAt(mapped, offset, count, w.rank, w.slots, ownBegin);
            const int to = stripe + offset;
            auto codes = staging[bank * bankBytes];
            auto scales = codes[codeBytes].ReinterpretCast<float>();
            const auto event = static_cast<TEventID>(bank);
            const auto copyScale = DataCopyExtParams{1U, static_cast<uint32_t>(span.rows * sizeof(float)), 0U, 0U, 0U};
            WaitFlag<HardEvent::MTE3_MTE2>(event);
            DataCopy(codes, q[span.self][span.src * w.width], span.rows * w.width);
            DataCopyPad(scales, s[span.self][span.src], copyScale, {false, 0U, 0U, 0.0f});
            SetFlag<HardEvent::MTE2_MTE3>(event);
            WaitFlag<HardEvent::MTE2_MTE3>(event);
            DataCopy(dstQ[to * w.width], codes, span.rows * w.width);
            DataCopyPad(dstS[to], scales, copyScale);
            SetFlag<HardEvent::MTE3_MTE2>(event);
            offset += span.rows;
            bank ^= 1;
        }
    }
    // Both banks have retired their writes before the next kernel reads Q/scale.
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
#endif
}

} // namespace liquid256

extern "C" void liquid_gather_mte(void* stream, uint8_t* base, int8_t* selfQ, float* selfS, int8_t* outQ,
    float* outS, int32_t* ends, int64_t* groups, int32_t* index, int rank, int slots, int width, int local)
{
    const liquid256::Wire w{rank, slots, width, local};
    liquid256::LiquidGatherMte<<<liquid256::blocks, nullptr, stream>>>(
        base, selfQ, selfS, outQ, outS, ends, groups, index, w);
}
