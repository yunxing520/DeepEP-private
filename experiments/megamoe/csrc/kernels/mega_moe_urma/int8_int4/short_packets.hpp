#pragma once

// case3 EP16 with BS1 or BS10: the input page holds each token once, followed
// by its TopK IDs and scale. Each received expert row keeps the original
// (source, slot), so FC2 can write its code and scale directly to the source.
// Both full peer handshakes protect inbox reuse, including zero-contribution edges.
#include "liquid.hpp"
#include "liquid_gmm.hpp"
#include "exchange.hpp"

namespace liquid256 {
#ifdef __DAV_C310_VEC__
template <int bs>
__simt_callee__ inline void SlotMap(__ubuf__ int32_t* ids, __gm__ uint8_t* inbox, __gm__ int64_t* ends,
                                    __gm__ int32_t* map, __gm__ int32_t* experts, __gm__ int32_t* stats,
                                    __gm__ int8_t* q, __gm__ float* scales, int rank, int physical)
{
    constexpr int w = 3840, slots = bs * 8, total = 16 * slots, stride = bs * w + slots * 4 + ((bs + 7) / 8) * 32;
    const int tid = Simt::GetThreadIdx<0>(), lane = tid % 32, block = physical;
    const int e0 = rank * 24;
    for (int item = block * 8 + tid / 32; item < total + 24; item += blocks * 8) {
        const bool slot = item < total;
        const int key = slot ? ids[item] : e0 + item - total;
        if (key < e0 || key >= e0 + 24) continue;
        int n = 0, same = 0;
        for (int j = lane; j < total; j += 32) {
            const int id = ids[j];
            n += (id >= e0 && id < key) || (id == key && (!slot || j < item));
            same += id == key;
        }
        const int row = Simt::WarpReduceAddSync(n);
        if (!slot) {
            const int count = Simt::WarpReduceAddSync(same);
            if (!lane) {
                ends[key - e0] = row;
                if (stats) stats[key - e0] = static_cast<uint32_t>(stats[key - e0]) + count;
            }
            continue;
        }
        int token = (item % slots) / 8;
        auto* packet = inbox + (item / slots) * stride;
        if (!lane) {
            map[row] = item;
            experts[row] = key - e0;
            scales[row] = *reinterpret_cast<__gm__ float*>(packet + bs * w + slots * 4 + 4 * token);
        }
        auto* src = reinterpret_cast<__gm__ uint4*>(packet + token * w);
        auto* dst = reinterpret_cast<__gm__ uint4*>(q + row * w);
        for (int i = lane; i < w / 16; i += 32) dst[i] = src[i];
    }
}

template <int bs>
__simt_callee__ inline void ExpertMap(__ubuf__ int32_t* ids, __gm__ uint8_t* inbox, __gm__ int64_t* ends,
                                      __gm__ int32_t* map, __gm__ int32_t* experts, __gm__ int32_t* stats,
                                      __gm__ int8_t* q, __gm__ float* scales, int rank, int physical)
{
    constexpr int w = 3840, slots = bs * 8, total = 16 * slots, stride = bs * w + slots * 4 + ((bs + 7) / 8) * 32;
    constexpr int chunks = (total + 255) / 256;
    const int tid = Simt::GetThreadIdx<0>(), lane = tid % 32, warp = tid / 32, block = physical;
    const int e = block % 24, key = rank * 24 + e;
    auto* partial = ids + total;
    auto* hits = reinterpret_cast<__ubuf__ uint16_t*>(partial + 16);
    static_assert(total * 6 + 64 <= 8192);
    uint32_t masks[chunks];
    int lower = 0, count = 0;
#pragma unroll
    for (int j = 0; j < chunks; ++j) {
        const int i = (warp * chunks + j) * 32 + lane, id = i < total ? ids[i] : -1;
        lower += id >= rank * 24 && id < key;
        masks[j] = Simt::WarpBallotSync(id == key);
        count += Simt::Popc(masks[j]);
    }
    const int less = Simt::WarpReduceAddSync(lower);
    if (!lane) {
        partial[warp] = less;
        partial[8 + warp] = count;
    }
    Simt::ThreadBarrier();
    const int base = Simt::WarpReduceAddSync(lane < 8 ? partial[lane] : 0);
    const int sum = Simt::WarpReduceAddSync(lane < 8 ? partial[8 + lane] : 0);
    int before = Simt::WarpReduceAddSync(lane < warp ? partial[8 + lane] : 0);
    if (!tid && block < 24) {
        ends[e] = base + sum;
        if (stats) stats[e] = static_cast<uint32_t>(stats[e]) + sum;
    }
#pragma unroll
    for (int j = 0; j < chunks; ++j) {
        uint32_t mask = masks[j];
        if (mask & (1U << lane)) hits[before + Simt::Popc(mask & ((1U << lane) - 1))] = (warp * chunks + j) * 32 + lane;
        before += Simt::Popc(mask);
    }
    Simt::ThreadBarrier();
    for (int h = warp + 8 * (block / 24); h < sum; h += 16) {
        const int item = hits[h], token = (item % slots) / 8;
        auto* packet = inbox + (item / slots) * stride;
        if (!lane) {
            map[base + h] = item;
            experts[base + h] = e;
            scales[base + h] = *reinterpret_cast<__gm__ float*>(packet + bs * w + slots * 4 + 4 * token);
        }
        auto* a = reinterpret_cast<__gm__ uint4*>(packet + token * w);
        auto* out = reinterpret_cast<__gm__ uint4*>(q + (base + h) * w);
        for (int i = lane; i < w / 16; i += 32) out[i] = a[i];
    }
}

template <int bs>
__simt_vf__ __aicore__ LAUNCH_BOUND(threads) inline void TokenMap(__ubuf__ int32_t* ids, __gm__ uint8_t* inbox,
                                                                  __gm__ int64_t* ends, __gm__ int32_t* map,
                                                                  __gm__ int32_t* experts, __gm__ int32_t* stats,
                                                                  __gm__ int8_t* q, __gm__ float* scales, int rank,
                                                                  int physical)
{
    const int block = physical, tid = Simt::GetThreadIdx<0>(), lane = tid % 32, warp = tid / 32;
    // A pair of blocks per expert balances ordinary loads. On a hot rank,
    // distribute individual slots over all lanes instead of serializing the hotspot.
    bool dense = false;
    if constexpr (bs == 10) {
        int local = 0;
#pragma unroll
        for (int i = tid; i < 16 * bs * 8; i += threads) local += (ids[i] >= rank * 24 && ids[i] < (rank + 1) * 24);
        int partial = Simt::WarpReduceAddSync(local);
        auto* count = ids + 16 * bs * 8;
        if (!lane) count[warp] = partial;
        Simt::ThreadBarrier();
        int rows = Simt::WarpReduceAddSync(lane < 8 ? count[lane] : 0);
        dense = rows <= bs * 8 * 5 / 4;
        Simt::ThreadBarrier();
    }
    if (dense) {
        if (block < 48) ExpertMap<bs>(ids, inbox, ends, map, experts, stats, q, scales, rank, physical);
    } else
        SlotMap<bs>(ids, inbox, ends, map, experts, stats, q, scales, rank, physical);
}
#endif

template <int bs, typename Id>
__aicore__ inline void StageToken(__gm__ uint8_t* base, __gm__ Id* route, __gm__ int8_t* x, __gm__ float* scale,
                                  __gm__ int64_t* ends, __gm__ int32_t* map, __gm__ int32_t* expert,
                                  __gm__ int32_t* stats, __gm__ int8_t* q, __gm__ float* scales, Wire w, int block,
                                  __gm__ uint8_t* w1, __gm__ uint8_t* p1 LIQUID_TRACE_PARAM)
{
#ifdef __DAV_C310_VEC__
    InitSocState();
    constexpr int width = 3840, slots = bs * 8, dataSize = bs * width, idSize = 4 * slots,
                  stride = dataSize + idSize + ((bs + 7) / 8) * 32;
    {
        LIQUID_TRACE_SCOPE(TraceStage::Route, block);
#ifdef DEEPEP_LIQUID_TRACE
        asc_store_dev(timer.record + 191, static_cast<int64_t>(261224));  // source packet protocol
#endif
        if (block < 16) {
            LocalTensor<int8_t> payload(TPosition::VECCALC, 0, stride);
            GlobalTensor<int8_t> data;
            data.SetGlobalBuffer(x);
            GlobalTensor<Id> ids;
            ids.SetGlobalBuffer(route);
            GlobalTensor<float> sf;
            sf.SetGlobalBuffer(scale);
            DataCopy(payload, data, dataSize);
            DataCopyPad(payload[dataSize + idSize].ReinterpretCast<float>(), sf, {1U, bs * 4U, 0U, 0U, 0U},
                        {false, 0U, 0U, 0.0f});
            auto header = payload[dataSize].ReinterpretCast<int32_t>();
            if constexpr (sizeof(Id) == 4) {
                DataCopy(header, ids, slots);
            } else {
                LocalTensor<Id> tmp(TPosition::VECCALC, stride, slots);
                DataCopy(tmp, ids, slots);
                SetFlag<HardEvent::MTE2_S>(1);
                WaitFlag<HardEvent::MTE2_S>(1);
                for (int j = 0; j < slots; ++j) {
                    Id id = tmp.GetValue(j);
                    header.SetValue(j, id >= 0 && id < 384 ? static_cast<int>(id) : -1);
                }
                SetFlag<HardEvent::S_MTE3>(1);
                WaitFlag<HardEvent::S_MTE3>(1);
            }
            SetFlag<HardEvent::MTE2_MTE3>(0);
            WaitFlag<HardEvent::MTE2_MTE3>(0);
            auto* peer = block == w.rank ? base : reinterpret_cast<__gm__ uint8_t*>(aclshmem_ptr(base, block));
            GlobalTensor<int8_t> remote;
            remote.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(peer + w.Inbox() + w.rank * stride));
            remote.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
            DataCopyPad(remote, payload, {1U, dataSize + idSize + bs * 4U, 0U, 0U, 0U});
            SetFlag<HardEvent::MTE3_S>(0);
            WaitFlag<HardEvent::MTE3_S>(0);
            if (block != w.rank) {
                LocalTensor<uint64_t> sig(TPosition::VECCALC, stride + slots * 8, 4);
                PeerHandshake(base, w.rank, block, sig);
            }
        } else {
            // Only the 40 non-senders do speculative work. Neither the route table
            // nor its SIMT scratch uses L1. A miss leaves these five slots unused
            // until regular FC1 prefetch overwrites them.
            const uint32_t lane = block / 2, half = block % 2;
            auto* tmp = reinterpret_cast<__ubuf__ uint8_t*>(0);
            auto* out = reinterpret_cast<__ubuf__ uint8_t*>(32768);
            for (uint32_t j = 0; j < 5; ++j) {
                const uint32_t t = lane * 15 + j;
                asc_copy_gm2ub_align(tmp, w1 + (2 * t + half) * gmm::packedBytes, 1, gmm::packedBytes, 0, 0, false,
                                     asc_load_l2_cache_mode::NOTALLOC_KEEP, 0, 0);
                asc_copy_gm2ub_align(tmp + gmm::packedBytes, p1 + (2 * t + half) * 1024, 1, 1024, 0, 0, false,
                                     asc_load_l2_cache_mode::NOTALLOC_KEEP, 0, 0);
                SetFlag<HardEvent::MTE2_V>(2);
                WaitFlag<HardEvent::MTE2_V>(2);
                gmm::ExpandG64(tmp, out);
                SetFlag<HardEvent::V_MTE3>(2);
                WaitFlag<HardEvent::V_MTE3>(2);
                copy_ubuf_to_cbuf(reinterpret_cast<__cbuf__ uint8_t*>(j * gmm::tileBytes + half * gmm::halfBytes), out,
                                  0, 1, gmm::halfBytes / 32, 0, 0);
                SetFlag<HardEvent::MTE3_MTE2>(2);
                WaitFlag<HardEvent::MTE3_MTE2>(2);
            }
        }
    }
    SyncAll<true>();
    LIQUID_TRACE_SCOPE(TraceStage::Map, block);
#ifdef DEEPEP_LIQUID_TRACE
    asc_store_dev(timer.record + 2, static_cast<int64_t>(1));  // gather happens during row compaction
#endif
    if (bs > 1 || block < 19) {
        LocalTensor<int32_t> table(TPosition::VECCALC, 0, 16 * slots);
        GlobalTensor<int32_t> ids;
        ids.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(base + w.Inbox() + dataSize));
        DataCopyPad(table, ids, {16U, idSize, stride - idSize, 0U, 0U}, {false, 0U, 0U, 0});
        SetFlag<HardEvent::MTE2_V>(0);
        WaitFlag<HardEvent::MTE2_V>(0);
        Simt::VF_CALL<TokenMap<bs>>(Simt::Dim3{threads}, reinterpret_cast<__ubuf__ int32_t*>(table.GetPhyAddr()),
                                    base + w.Inbox(), ends, map, expert, stats, q, scales, w.rank, block);
    }
#endif
}

template <typename Id>
__global__ __aicore__ void LiquidCombinePackets(__gm__ uint8_t* base, __gm__ Id* ids, __gm__ float* weights,
                                                __gm__ bfloat16_t* y, Wire w LIQUID_TRACE_PARAM)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C310_VEC__
    InitSocState();
    const int block = GetBlockIdx(), bs = w.slots / 8;
    const int notify = block < 15 ? MegaMoeUrma::PeerForOwner(w.rank, block) : -1;
    if (notify >= 0) {
        LIQUID_TRACE_SCOPE(TraceStage::Return, block);
        LocalTensor<uint64_t> sig(TPosition::VECCALC, 0, 4);
        LIQUID_TRACE_MARK(2);
        LIQUID_TRACE_MARK(3);
        LIQUID_TRACE_MARK(4);
        PeerHandshake(base, w.rank, notify, sig);
    }
    SyncAll<true>();
    LIQUID_TRACE_SCOPE(TraceStage::Combine, block);
    const int shards = bs == 1 ? 8 : 5, token = block / shards, shard = block % shards;

    if (token < bs) {
        const int vectors = w.width / 64, col = shard * vectors / shards * 64;
        const int n = (shard + 1) * vectors / shards * 64 - col;
        LocalTensor<int8_t> row(TPosition::VECCALC, 0, 8 * n + metaBytes);
        auto meta = row[8 * n].ReinterpretCast<float>();
        LocalTensor<bfloat16_t> out(TPosition::VECCALC, 8 * n + metaBytes, n);
        GlobalTensor<float> prob;
        prob.SetGlobalBuffer(weights + token * 8);
        DataCopy(meta[64], prob, 8);
        auto* inbox = base + w.Return();
        int active = 0;
        for (int s = 0; s < 8; ++s) {
            Id id = ids[8 * token + s];
            if (id < 0 || id >= 384) continue;
            auto* packet = inbox + (8 * token + s) * (w.width + 32);
            GlobalTensor<int8_t> codes;
            GlobalTensor<float> ratio;
            codes.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(packet + col));
            ratio.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(packet + w.width));
            codes.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
            ratio.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
            DataCopy(row[s * n], codes, n);
            DataCopyPad(meta[s * 8], ratio, {1U, 4U, 0U, 0U, 0U}, {false, 0U, 0U, 0.0f});
            active |= 1 << s;
        }
        SetFlag<HardEvent::MTE2_V>(1);
        WaitFlag<HardEvent::MTE2_V>(1);
        auto* q = reinterpret_cast<__ubuf__ int8_t*>(row.GetPhyAddr());
        auto* dst = reinterpret_cast<__ubuf__ bfloat16_t*>(out.GetPhyAddr());
        if (active == 255)
            CombineRow<false>(q, dst, active, n);
        else
            CombineRow<true>(q, dst, active, n);
        SetFlag<HardEvent::V_MTE3>(1);
        WaitFlag<HardEvent::V_MTE3>(1);
        GlobalTensor<bfloat16_t> gy;
        gy.SetGlobalBuffer(y + token * w.width + col);
        DataCopy(gy, out, n);
    }

#endif
}

extern "C" void liquid_combine_packets(void* stream, uint8_t* base, void* ids, float* prob, bfloat16_t* y, int rank,
                                       int slots, int width, int local, int capacitySlots,
                                       int bytes LIQUID_TRACE_HOST_PARAM)
{
    Wire w{rank, slots, width, local, capacitySlots};
    if (bytes == 8)
        LiquidCombinePackets<int64_t>
            <<<blocks, nullptr, stream>>>(base, reinterpret_cast<int64_t*>(ids), prob, y, w LIQUID_TRACE_ARG);
    else
        LiquidCombinePackets<int32_t>
            <<<blocks, nullptr, stream>>>(base, reinterpret_cast<int32_t*>(ids), prob, y, w LIQUID_TRACE_ARG);
}
}  // namespace liquid256

namespace liquid256::gmm {
template <int bs, typename Id>
__schedmode__(1) __global__ __aicore__
    void LiquidRouteShort(__gm__ int8_t* rx, __gm__ uint8_t* w1, __gm__ uint8_t* p1, __gm__ int64_t* ends,
                          __gm__ int32_t* dot, __gm__ float* c1, __gm__ float* sx, __gm__ int32_t* experts,
                          __gm__ float* smooth, __gm__ int8_t* qa, __gm__ float* sa, __gm__ int32_t* completion,
                          __gm__ uint8_t* base, __gm__ int8_t* input, __gm__ float* inputScale, __gm__ int32_t* stats,
                          __gm__ int32_t* map, __gm__ uint8_t* w2, __gm__ uint8_t* p2, __gm__ float* c2, __gm__ Id* ids,
                          Wire w LIQUID_TRACE_PARAM)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
#if defined(__DAV_C310_VEC__) || defined(__DAV_C310_CUBE__)
    asc_init();
#ifdef __DAV_C310_VEC__
    StageToken<bs>(base, ids, input, inputScale, ends, map, experts, stats, rx, sx, w,
                   get_block_idx() * 2 + get_subblockid(), w1, p1 LIQUID_TRACE_ARG);
#endif
    AscendC::SyncAll<false>();
    ShortBody<3840, 1280, (bs == 10 ? 5 : 3), true>(rx, w1, p1, ends, dot, c1, sx, experts, smooth, qa, sa, completion,
                                                    w2, p2, c2, rx, sx, map, 24, base, w LIQUID_TRACE_ARG);
#endif
}
extern "C" void liquid_short_forward(void* stream, int8_t* rx, uint8_t* w1, uint8_t* p1, int64_t* ends, int32_t* dot,
                                     float* c1, float* sx, int32_t* experts, float* smooth, int8_t* qa, float* sa,
                                     int32_t* completion, uint8_t* base, int8_t* input, float* inputScale,
                                     int32_t* stats, int32_t* map, uint8_t* w2, uint8_t* p2, float* c2, void* ids,
                                     int rank, int slots, int capacity, int bytes LIQUID_TRACE_HOST_PARAM)
{
    Wire w{rank, slots, 3840, 24, capacity};
#define SHORT_LAUNCH(B, T)                                                                                       \
    LiquidRouteShort<B, T><<<28, nullptr, stream>>>(rx, w1, p1, ends, dot, c1, sx, experts, smooth, qa, sa,      \
                                                    completion, base, input, inputScale, stats, map, w2, p2, c2, \
                                                    reinterpret_cast<T*>(ids), w LIQUID_TRACE_ARG)
    if (slots == 8) {
        if (bytes == 8)
            SHORT_LAUNCH(1, int64_t);
        else
            SHORT_LAUNCH(1, int32_t);
    } else {
        if (bytes == 8)
            SHORT_LAUNCH(10, int64_t);
        else
            SHORT_LAUNCH(10, int32_t);
    }
#undef SHORT_LAUNCH
}

}  // namespace liquid256::gmm
