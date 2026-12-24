#pragma once

#include <kernel_operator.h>
#include <simt_api/device_functions.h>
#include "liquid_trace.hpp"
#if defined(__NPU_DEVICE__)
#include "kernels/mega_moe_urma/common/mega_moe_transport.hpp"
#endif

namespace liquid256 {
constexpr int shortSlots = 16 * 8;
constexpr int firstRowsPerSource = 112;

// The warp scan and the two-producer GMM have different crossover points.
// Only the static path switches to the four-wave protocol.
__host__ __aicore__ constexpr inline int StandaloneSlots(int local)
{
    return (local == 24 ? 24 : 80) * 8;
}

extern "C" int liquid_standalone_slots(int local)
{
    return StandaloneSlots(local);
}

// AIV1 reads headers and activation data over MTE2. MTE3 writes FC1 rows.
constexpr int sourceWords = 16 * (512 * 8 + 32);
constexpr int minHeadRows = 32;
constexpr int pullBit = 1 << 30;
constexpr int readGroups = 5;
constexpr int readCuts[readGroups + 1] = {1, firstReadExpert, 7, 13, 19, 24};

struct Wire {
    int rank;
    int slots;
    int width;
    int local;
    int capacitySlots;
    // Fifteen remote senders each own one prefix + scale packet. Local rows
    // stay in the local pack, so this fits the original sixteen scale stripes.
    int merged = 0;
    __aicore__ inline int MetaOffset(int source, int receiver) const
    {
        const int stripe = source - (source > receiver);
        return Inbox() + 16 * slots * width + stripe * (slots + 32) * sizeof(int32_t);
    }

    // The per-token path reuses the former source headers for 16 peer addresses.
    __aicore__ inline int SourceMeta(int receiver) const
    {
        return 4096 + 16 * Experts() * 4 + receiver * (slots + 32) * 4;
    }
    __aicore__ inline int Experts() const { return 16 * local; }
    __aicore__ inline int Inbox() const { return 4096 + (16 * Experts() + sourceWords) * 4; }
    // After the raw token rows, reserve one slots-sized region each for
    // IDs, scales, ordinal-to-slot and slot-to-row.
    // Peer zero also stores the shared plan (up to 16 * slots entries).
    __aicore__ inline __gm__ int32_t* Mailbox(__gm__ uint8_t* base, int peer) const
    {
        return reinterpret_cast<__gm__ int32_t*>(base + Inbox() + (peer * slots + slots / 8) * width);
    }
    // Return stays live while a faster peer starts its next Dispatch.
    __aicore__ inline int Return() const { return Inbox() + 16 * capacitySlots * (width + 4); }
};

extern "C" __global__ __aicore__ void LiquidBarrier(__gm__ uint8_t* base, int rank)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C310_VEC__
    AscendC::InitSocState();
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> storage;
    pipe.InitBuffer(storage, 32);
    auto* epoch = reinterpret_cast<__gm__ uint64_t*>(base + 2048);
    const auto sequence = AscendC::ReadGmByPassDCache(epoch) + 1ULL;
    AscendC::WriteGmByPassDCache(epoch, static_cast<uint64_t>(sequence));
    MegaMoeUrma::RankBarrier(base, 0, rank, sequence, storage.Get<uint64_t>(), 0);
#endif
}

#ifdef __DAV_C310_VEC__
// One AIV owns both directions of a peer edge. The first 2 KiB hold
// incoming epochs, the next 2 KiB hold local counters, one cache line per
// peer. They outlive all graphs and batch sizes sharing this workspace.
__aicore__ inline void PeerHandshake(__gm__ uint8_t* base, int rank, int peer,
                                     AscendC::LocalTensor<uint64_t> signal)
{
    constexpr uint32_t stride = MegaMoeUrma::kSignalSlotBytes;
    static_assert(2 * 16 * stride <= 4096);
    auto* epoch = reinterpret_cast<__gm__ uint64_t*>(base + (16 + peer) * stride);
    const uint64_t sequence = AscendC::ReadGmBypassDCache(epoch) + 1;
    AscendC::WriteGmBypassDCache(epoch, sequence);
    MegaMoeUrma::PublishDone(base, rank * stride, peer, sequence, signal, 0);
    MegaMoeUrma::WaitStartAtLeast(base + peer * stride, sequence);
}

// The previous Return handshake already retired every reader of this peer's
// dispatch rows and prefix. Its Combine reads only the fixed return region.
// Each source publishes a local epoch after its packed rows retire.
// Only the return path sends notifications to remote memory.
constexpr int signalStride = MegaMoeUrma::kSignalSlotBytes;
constexpr int headSignal = 64;
constexpr int returnSignal = 80;
constexpr int prefixReady = 112;
constexpr int notifyEnd = 19;
constexpr int prefixSlots = 3;
static_assert(prefixReady + sizeof(uint64_t) <= signalStride);
__aicore__ inline __gm__ uint64_t* LocalEpoch(__gm__ uint8_t* base, int peer)
{
    return reinterpret_cast<__gm__ uint64_t*>(base + (16 + peer) * signalStride + headSignal);
}

// Match the data path's QP and write opcode. SO orders the flag after the
// preceding RO payloads. The source stays live until the final Return Quiet.
__aicore__ inline void PublishEpoch(__gm__ uint8_t* base, int rank, int peer, int offset)
{
    aclshmemx_udma_qp_put_nbi<uint8_t, PIPE_S, ACLSHMEMX_UDMA_OP_CONFIG_SO>(
        base + rank * signalStride + offset, reinterpret_cast<__gm__ uint8_t*>(LocalEpoch(base, peer)),
        nullptr, sizeof(uint64_t), peer, MegaMoeUrma::kCommunicationQp, 0U);
}

// Only publish after the local token rows and remote TopK stores complete.
__aicore__ inline void PublishLocal(__gm__ uint8_t* base, int peer)
{
    auto* epoch = LocalEpoch(base, peer);
    const uint64_t next = ReadGmBypassDCache(epoch) + 1;
    asc_sync_data_barrier(DSB_DDR);
    WriteGmBypassDCache(epoch, next);
    asc_sync_data_barrier(DSB_DDR);
}

__aicore__ inline __gm__ uint8_t* AcquireSource(__gm__ uint8_t* base, int rank, int peer)
{
    auto* remote = reinterpret_cast<__gm__ uint8_t*>(aclshmem_ptr(base, peer));
    const auto generation = ReadGmBypassDCache(LocalEpoch(base, peer));
    GlobalTensor<uint64_t> ready;
    ready.SetGlobalBuffer(LocalEpoch(remote, rank));
    ready.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    LocalTensor<uint64_t> stamp(TPosition::VECCALC, 0, 4);
    do {
        DataCopy(stamp, ready, 4);
        SetFlag<HardEvent::MTE2_S>(6);
        WaitFlag<HardEvent::MTE2_S>(6);
    } while (stamp.GetValue(0) < generation);
    return remote;
}

__aicore__ inline void ReadHeader(__gm__ uint8_t* base, Wire w, int peer)
{
    auto* remote = AcquireSource(base, w.rank, peer);
    GlobalTensor<int32_t> src, dst;
    src.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(remote + w.SourceMeta(w.rank)));
    src.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    dst.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(base + w.MetaOffset(peer, w.rank)));
    LocalTensor<int32_t> packet(TPosition::VECCALC, 32, w.slots + 32);
    // The header determines the exact number of scales to read.
    DataCopy(packet, src, 32);
    SetFlag<HardEvent::MTE2_S>(6);
    WaitFlag<HardEvent::MTE2_S>(6);
    const int first = packet.GetValue(7);
    const int rows = packet.GetValue(31) - first;
    const int aligned = (rows + 7) / 8 * 8;
    if (aligned) DataCopy(packet[32], src[32], aligned);
    SetFlag<HardEvent::MTE2_MTE3>(6);
    WaitFlag<HardEvent::MTE2_MTE3>(6);
    DataCopy(dst, packet, aligned + 32);
    SetFlag<HardEvent::MTE3_S>(6);
    WaitFlag<HardEvent::MTE3_S>(6);
}

__aicore__ inline void WaitSource(__gm__ uint8_t* base, int peer, int offset)
{
    const uint64_t sequence = ReadGmBypassDCache(LocalEpoch(base, peer));
    MegaMoeUrma::WaitStartAtLeast(base + peer * signalStride + offset, sequence);
    SetFlag<HardEvent::S_MTE2>(0);
    WaitFlag<HardEvent::S_MTE2>(0);
}

__aicore__ inline void CopyStripe(LocalTensor<uint8_t> packet, __gm__ uint8_t* dst,
                                  __gm__ uint8_t* src, int bytes)
{
    GlobalTensor<uint8_t> in, out;
    in.SetGlobalBuffer(src);
    in.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    out.SetGlobalBuffer(dst);
    const DataCopyExtParams params{1U, static_cast<uint32_t>(bytes), 0U, 0U, 0U};
    DataCopyPad(packet, in, params, {false, 0U, 0U, 0U});
    SetFlag<HardEvent::MTE2_MTE3>(0);
    WaitFlag<HardEvent::MTE2_MTE3>(0);
    DataCopyPad(out, packet, params);
    SetFlag<HardEvent::MTE3_MTE2>(0);
    WaitFlag<HardEvent::MTE3_MTE2>(0);
}

// Small batches and the general grouped path share the same receiver-
// issued protocol. Stage each local stripe once before publishing it.
__aicore__ inline void PullPacked(__gm__ uint8_t* base, Wire w, __gm__ int32_t* ends,
    __gm__ uint8_t* codes, __gm__ uint8_t* scales, int peer LIQUID_TRACE_PARAM)
{
    const int owner = get_block_idx();
    LIQUID_TRACE_SCOPE(TraceStage::Dispatch, owner);
    constexpr int burst = 32;
    LocalTensor<uint8_t> packet(TPosition::VECCALC, 32, burst * 4096);
    const int scaleOffset = w.Inbox() + 16 * w.slots * w.width;
    if (owner == 0)
        CopyStripe(packet, base + 4096 + w.rank * w.Experts() * 4, reinterpret_cast<__gm__ uint8_t*>(ends), w.Experts() * 4);
    if (owner == 1) CopyStripe(packet, base + scaleOffset + w.rank * w.slots * 4, scales, w.slots * 4);
    const int chunk = (w.slots + 14) / 15;
    const int limit = (owner + 1) * chunk < w.slots ? (owner + 1) * chunk : w.slots;
    for (int i = owner * chunk; i < limit; i += burst) {
        const int n = limit - i < burst ? limit - i : burst;
        CopyStripe(packet, base + w.Inbox() + (w.rank * w.slots + i) * w.width, codes + i * w.width, n * w.width);
    }
    asc_sync_inter_arrive(PIPE_MTE3, 0);
    asc_sync_inter_wait(PIPE_S, 0);
    PublishLocal(base, peer);
    LIQUID_TRACE_MARK(2);
    auto* remote = AcquireSource(base, w.rank, peer);
    LIQUID_TRACE_MARK(3);
    const int prefix = 4096 + peer * w.Experts() * 4;
    CopyStripe(packet, base + prefix, remote + prefix, w.Experts() * 4);
    SetFlag<HardEvent::MTE3_S>(1);
    WaitFlag<HardEvent::MTE3_S>(1);
    auto* table = reinterpret_cast<__gm__ int32_t*>(base + prefix);
    const int begin = w.rank * w.local;
    const int first = begin ? ReadGmBypassDCache(table + begin - 1) : 0;
    const int count = ReadGmBypassDCache(table + begin + w.local - 1) - first;
    LIQUID_TRACE_MARK(4);
    if (count) {
        const int row = peer * w.slots;
        CopyStripe(packet, base + scaleOffset + row * 4, remote + scaleOffset + (row + first) * 4, count * 4);
        for (int i = 0; i < count; i += burst) {
            const int n = count - i < burst ? count - i : burst;
            CopyStripe(packet, base + w.Inbox() + (row + i) * w.width, remote + w.Inbox() + (row + first + i) * w.width, n * w.width);
        }
    }
#ifdef DEEPEP_LIQUID_TRACE
    asc_store_dev(timer.record + 40, static_cast<int64_t>(1));
    asc_store_dev(timer.record + 29, static_cast<int64_t>(1));
#endif
}

// Stage one small peer packet in disjoint UB ranges. Scales can begin
// anywhere within a cache line shared with another sender.
constexpr int shortPacketRows = 8;
constexpr int prefixBytes = (40 + 8) * sizeof(int32_t);
constexpr int packetBytes = prefixBytes + shortPacketRows * (returnRowBytes(4096) + sizeof(float));

__aicore__ inline void CopyPacketField(__gm__ uint8_t* remote, __gm__ uint8_t* source,
    AscendC::LocalTensor<uint8_t> scratch, uint32_t bytes, int event)
{
    GlobalTensor<uint8_t> input, output;
    input.SetGlobalBuffer(source);
    output.SetGlobalBuffer(remote);
    output.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    const DataCopyExtParams copy{1U, bytes, 0U, 0U, 0U};
    DataCopyPad(scratch, input, copy, {false, 0U, 0U, 0U});
    SetFlag<HardEvent::MTE2_MTE3>(event);
    WaitFlag<HardEvent::MTE2_MTE3>(event);
    DataCopyPad(output, scratch, copy);
}
#endif

extern "C" __global__ __aicore__ void LiquidSend(__gm__ uint8_t* base, __gm__ int32_t* ends,
    __gm__ uint8_t* codes, __gm__ uint8_t* scales, Wire w, int returning LIQUID_TRACE_PARAM)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C310_VEC__
    AscendC::InitSocState();
    const int peer = MegaMoeUrma::PeerForOwner(w.rank, get_block_idx());
    if (!returning) {
        PullPacked(base, w, ends, codes, scales, peer LIQUID_TRACE_ARG);
        return;
    }
    LIQUID_TRACE_SCOPE(TraceStage::Return, get_block_idx());
#ifdef DEEPEP_LIQUID_STATIC
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> storage;
    pipe.InitBuffer(storage, MegaMoeUrma::kSignalCopyBytes + packetBytes);
    auto signal = storage.Get<uint64_t>();
    // Return retires all dispatch readers on this edge. The next return
    // cannot overwrite an active Combine until both peers dispatch again.
    LIQUID_TRACE_MARK(2);
#endif
    ends = reinterpret_cast<__gm__ int32_t*>(base + 4096) + peer * w.Experts();
    const int begin = w.rank * w.local;
    const int first = begin ? AscendC::ReadGmByPassDCache(ends + begin - 1) : 0;
    const int count = AscendC::ReadGmByPassDCache(ends + begin + w.local - 1) - first;
    const int offset = w.Return();
    const int capacity = w.slots;
    const bool raw = orderedReturn;
    const int rowBytes = returnRowBytes(w.width);
    const int src = peer * w.slots;
    const int dst = first;
#ifdef DEEPEP_LIQUID_STATIC
    if (count <= shortPacketRows) {
#ifdef DEEPEP_LIQUID_TRACE
        asc_store_dev(timer.record + 19, static_cast<int64_t>(1));
#endif
        auto* remote = reinterpret_cast<__gm__ uint8_t*>(aclshmem_ptr(base, peer));
        auto packet = storage.Get<uint8_t>()[MegaMoeUrma::kSignalCopyBytes];
        if (count) {
            CopyPacketField(remote + offset + dst * rowBytes, codes + src * rowBytes,
                            packet[prefixBytes], count * rowBytes, 1);
            if (!raw)
                CopyPacketField(remote + offset + capacity * w.width + dst * 4, scales + src * 4,
                                packet[prefixBytes + shortPacketRows * 4096], count * 4, 2);
        }
        LIQUID_TRACE_MARK(3);
        SetFlag<HardEvent::MTE3_S>(0);
        WaitFlag<HardEvent::MTE3_S>(0);
        LIQUID_TRACE_MARK(4);
        PeerHandshake(base, w.rank, peer, signal);
        return;
    }
#endif
    for (int i = 0; i < count; i += 128) {
        const int n = count - i < 128 ? count - i : 128;
        MegaMoeUrma::Put(base, offset + (dst + i) * rowBytes, codes + (src + i) * rowBytes, n * rowBytes, peer);
        if (!raw)
            MegaMoeUrma::Put(base, offset + capacity * w.width + (dst + i) * 4, scales + (src + i) * 4, n * 4, peer);
    }
    LIQUID_TRACE_MARK(3);
    if (count) MegaMoeUrma::Quiet(peer);
    LIQUID_TRACE_MARK(4);
#ifdef DEEPEP_LIQUID_STATIC
    // Publish only after the payload is visible. Even empty edges advance
    // both epochs. Kernel completion joins the 15 incoming edges.
    PeerHandshake(base, w.rank, peer, signal);
#endif
#endif
}
}  // namespace liquid256

extern "C" void liquid_barrier(void* stream, uint8_t* base, int rank)
{
    liquid256::LiquidBarrier<<<1, nullptr, stream>>>(base, rank);
}

extern "C" void liquid_send(void* stream, uint8_t* base, int32_t* ends, uint8_t* codes,
                             uint8_t* scales, int rank, int slots, int width, int local, int capacitySlots,
                             int returning LIQUID_TRACE_HOST_PARAM)
{
    liquid256::Wire w{rank, slots, width, local, capacitySlots};
    liquid256::LiquidSend<<<15, nullptr, stream>>>(base, ends, codes, scales, w, returning LIQUID_TRACE_ARG);
}

namespace liquid256 {
#ifdef DEEPEP_LIQUID_STATIC
// One warp scans the input for each packed position or expert prefix.
template <typename Index, bool saveRows = false>
__simt_vf__ __aicore__ LAUNCH_BOUND(threads) inline void RouteSmall(
    __gm__ const Index* ids, __gm__ int32_t* inverse, __gm__ int32_t* ends, int experts, int slots,
    __ubuf__ int32_t* targets)
{
    const int tid = Simt::GetThreadIdx<0>();
    const int lane = tid % 32;
    constexpr int warps = threads / 32;
    for (int item = Simt::GetBlockIdx() * warps + tid / 32; item < slots + experts; item += blocks * warps) {
        const bool slot = item < slots;
        const Index id = slot ? ids[item] : item - slots;
        const int key = id >= 0 && id < experts ? static_cast<int>(id) : experts;
        const int limit = slot ? item : slots;
        int count = 0;
        for (int j = lane; j < slots; j += 32) {
            const Index other = ids[j];
            const int dest = other >= 0 && other < experts ? static_cast<int>(other) : experts;
            count += dest < key || (dest == key && j < limit);
        }
        const int prefix = Simt::WarpReduceAddSync(count);
        if (lane == 0) {
            if (slot) {
                inverse[item] = prefix;
                if constexpr (saveRows) targets[tid / 32] = key < experts ? prefix : slots;
            } else {
                ends[key] = prefix;
            }
        }
    }
}

// Each block owns a contiguous stripe of slots. Count all routes (low 16
// bits) and earlier stripes (high 16 bits) together. At most 4096 slots
// can contribute, so neither half overflows even for a fully masked batch.
constexpr int routeStripe = 80;
constexpr int maxSlots = 512 * 8;
static_assert(maxSlots < (pullBit >> routeBits));
constexpr int maxExperts = 640;
constexpr int stripeUnit = 1 << 16;
constexpr int countMask = stripeUnit - 1;
static_assert(blocks * routeStripe >= maxSlots && maxSlots % threads == 0);
static_assert(maxSlots < stripeUnit / 2);
static_assert(16 * maxSlots <= (1U << routeBits));

// The SIMT prefix scan occupies the first 4 KiB. Keep the VF snapshots
// and the incoming IDs disjoint until all inverse indices are written.
constexpr int countsOffset = 4096;
constexpr int stripeIdsOffset = countsOffset + 2 * maxExperts * sizeof(uint16_t);
constexpr int routeIdsOffset = 8192;
constexpr int mapOffset = 3072;
static_assert((maxExperts + 1 + routeStripe + maxExperts / 32) * sizeof(int32_t) <= mapOffset);
static_assert(stripeIdsOffset + routeStripe * sizeof(uint32_t) <= routeIdsOffset);

#ifdef __DAV_C310_VEC__
// Each match mask selects just the low byte of matching INT32 IDs. Group
// by the upper bits before narrowing so masked IDs never alias valid bins.
__simd_callee__ inline void CountBank(Reg::RegTensor<uint16_t>& counts, Reg::RegTensor<uint32_t>& bank,
                                      Reg::RegTensor<uint32_t>& keys, uint32_t index, Reg::MaskReg& words)
{
    using namespace AscendC::Reg;
    MaskReg selected;
    Compares<uint32_t, CMPMODE::EQ>(selected, bank, index, words);
    Histograms<uint8_t, uint16_t, HistogramsBinType::BIN0, HistogramsType::FREQUENCY>(
        counts, reinterpret_cast<RegTensor<uint8_t>&>(keys), selected);
}

// Count both sides of the stripe separately. The boundary is always
// 32-byte aligned, but either side can end part-way through a vector.
__simd_vf__ inline void MergedRouteCounts(__ubuf__ uint32_t* ids, __ubuf__ uint16_t* counts,
                                    uint32_t first, uint32_t slots)
{
    using namespace AscendC::Reg;
    auto bins = CreateMask<uint16_t, MaskPattern::ALL>();
    RegTensor<uint16_t> bank0, bank1, bank2;
    Duplicate(bank0, uint16_t(0), bins);
    Duplicate(bank1, uint16_t(0), bins);
    Duplicate(bank2, uint16_t(0), bins);
    RegTensor<uint32_t> low;
    Duplicate(low, 127U);
    for (uint32_t start = 0; start < first; start += 64) {
        uint32_t remaining = first - start;
        auto words = UpdateMask<uint32_t>(remaining);
        RegTensor<uint32_t> values, bank, keys;
        LoadAlign(values, ids + start);
        ShiftRights(bank, values, static_cast<int16_t>(7), words);
        And(keys, values, low, words);
        CountBank(bank0, bank, keys, 0, words);
        CountBank(bank1, bank, keys, 1, words);
        CountBank(bank2, bank, keys, 2, words);
    }
    StoreAlign(counts + maxExperts, bank0, bins);
    StoreAlign(counts + maxExperts + 128, bank1, bins);
    StoreAlign(counts + maxExperts + 256, bank2, bins);
    for (uint32_t start = first; start < slots; start += 64) {
        uint32_t remaining = slots - start;
        auto words = UpdateMask<uint32_t>(remaining);
        RegTensor<uint32_t> values, bank, keys;
        LoadAlign(values, ids + start);
        ShiftRights(bank, values, static_cast<int16_t>(7), words);
        And(keys, values, low, words);
        CountBank(bank0, bank, keys, 0, words);
        CountBank(bank1, bank, keys, 1, words);
        CountBank(bank2, bank, keys, 2, words);
    }
    StoreAlign(counts, bank0, bins);
    StoreAlign(counts + 128, bank1, bins);
    StoreAlign(counts + 256, bank2, bins);
}

__simd_vf__ inline void RouteCounts(__ubuf__ uint32_t* ids, __ubuf__ uint16_t* counts,
                                    uint32_t experts, uint32_t slots, uint32_t first)
{
    using namespace AscendC::Reg;
    auto bins = CreateMask<uint16_t, MaskPattern::ALL>();
    RegTensor<uint16_t> bank0, bank1, bank2, bank3, bank4;
    Duplicate(bank0, uint16_t(0), bins);
    Duplicate(bank1, uint16_t(0), bins);
    Duplicate(bank2, uint16_t(0), bins);
    Duplicate(bank3, uint16_t(0), bins);
    Duplicate(bank4, uint16_t(0), bins);
    RegTensor<uint32_t> low;
    Duplicate(low, 127U);
    for (uint32_t start = 0; start < slots; start += 64) {
        uint32_t remaining = slots - start;
        auto words = UpdateMask<uint32_t>(remaining);
        RegTensor<uint32_t> values, bank, keys;
        LoadAlign(values, ids + start);
        ShiftRights(bank, values, static_cast<int16_t>(7), words);
        And(keys, values, low, words);
        CountBank(bank0, bank, keys, 0, words);
        CountBank(bank1, bank, keys, 1, words);
        CountBank(bank2, bank, keys, 2, words);
        if (experts == 640) {
            CountBank(bank3, bank, keys, 3, words);
            CountBank(bank4, bank, keys, 4, words);
        }
        // Snapshot the counts just before the stripe's first vector.
        if (start + 64 == first) {
            StoreAlign(counts + maxExperts, bank0, bins);
            StoreAlign(counts + maxExperts + 128, bank1, bins);
            StoreAlign(counts + maxExperts + 256, bank2, bins);
            StoreAlign(counts + maxExperts + 384, bank3, bins);
            StoreAlign(counts + maxExperts + 512, bank4, bins);
        }
    }
    StoreAlign(counts, bank0, bins);
    StoreAlign(counts + 128, bank1, bins);
    StoreAlign(counts + 256, bank2, bins);
    StoreAlign(counts + 384, bank3, bins);
    StoreAlign(counts + 512, bank4, bins);
}
#endif

__simt_vf__ __aicore__ LAUNCH_BOUND(384) inline void ScanMergedStripe(
    __gm__ int32_t* inverse, __gm__ int32_t* ends,
    __ubuf__ int32_t* starts, __ubuf__ uint16_t* counts, __gm__ int32_t* scales, __ubuf__ const int32_t* rowScales,
    int stripe, int slots)
{
    const int tid = Simt::GetThreadIdx<0>();
    const int lane = tid % 32;
    const int warp = tid / 32;
    const int block = Simt::GetBlockIdx();
    const int first = block * stripe;
    // The starts table, twelve totals, twelve valid counts and stripe keys
    // must fit before the per-block destinations in the first 8 KiB of UB.
    static_assert((384 + 12 + 12 + routeStripe) * sizeof(int32_t) <= mapOffset);
    auto* bins = starts + 384;
    auto* valid = bins + 12;
    auto* keys = valid + 12;
    if (tid < stripe) {
        const int id = first + tid < slots ? reinterpret_cast<__ubuf__ const int32_t*>(stripeIdsOffset)[tid] : -1;
        keys[tid] = static_cast<unsigned>(id) < 384 ? id : 384;
    }
    const int n = counts[tid];
    const int prior = block ? counts[maxExperts + tid] : 0;
    const int validCount = Simt::WarpReduceAddSync(prior);
    int prefix = n;
#pragma unroll
    for (int delta = 1; delta < 32; delta *= 2) {
        const int prev = Simt::WarpShflUpSync(prefix, delta);
        if (lane >= delta) prefix += prev;
    }
    starts[tid] = prefix - n + prior;
    if (lane == 31) {
        bins[warp] = prefix;
        valid[warp] = validCount;
    }
    Simt::ThreadBarrier();
    int before = lane < 12 ? bins[lane] : 0;
    const int validBefore = Simt::WarpReduceAddSync(lane < 12 ? valid[lane] : 0);
#pragma unroll
    for (int delta = 1; delta < 12; delta *= 2) {
        const int prev = Simt::WarpShflUpSync(before, delta);
        if (lane >= delta) before += prev;
    }
    if (block == warp) {
        const int earlier = Simt::WarpShflSync(before, warp ? warp - 1 : 0);
        const int end = (warp ? earlier : 0) + prefix;
        ends[tid] = end;
        // starts[] includes each stripe's previous hits. Subtract them to
        // recover the same global packet origin in both contributing warps.
        const int peer = tid / 24;
        const int base = peer * 24;
        const int chunk = base / 32;
        const int left = Simt::WarpShflSync(before, chunk ? chunk - 1 : 0);
        const int origin = (chunk ? left : 0) + starts[base] - (block ? counts[maxExperts + base] : 0);
        auto* header = scales + peer * (slots + 32);
        const int column = tid - base;
        if (column < 8) header[column] = column == 7 ? origin : 0;
        header[column + 8] = end;
    }
    if (tid >= stripe * 4) return;
    // Four lanes count equal keys before i. Preserve the input order
    // even for repeated experts and move masked slots behind valid rows.
    const int i = tid / 4;
    const int key = keys[i];
    const int sublane = tid % 4;
    int ordinal = 0;
#pragma unroll
    for (int j = 0; j < routeStripe; j += 4) {
        ordinal += (j + sublane < i) && (keys[j + sublane] == key);
    }
    ordinal += Simt::WarpShflDownSync(ordinal, 2);
    ordinal += Simt::WarpShflDownSync(ordinal, 1);
    const int bin = key / 32;
    const int earlier = Simt::WarpShflSync(before, bin ? bin - 1 : 0);
    const int start = (bin ? earlier : 0) + (key == 384 ? first - validBefore : starts[key]);
    const int dst = key < 384 ? key / 24 : 0;
    const int base = dst * 24;
    const int chunk = base / 32;
    const int left = Simt::WarpShflSync(before, chunk ? chunk - 1 : 0);
    const int origin = (chunk ? left : 0) + starts[base] - (block ? counts[maxExperts + base] : 0);
    if (!sublane && first + i < slots) {
        const int row = start + ordinal;
        if constexpr (orderedReturn) {
            // Sort each group of eight in parallel. Equal experts keep
            // original slot order, and invalid slots sort to the end.
            const int token = i / 8 * 8;
            const int slot = i % 8;
            const int peer = key / 24;
            int position = 0;
            bool groupEnd = true;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int other = keys[token + j];
                const bool earlier = other < key || (other == key && j < slot);
                position += earlier;
                if (j != slot && !earlier && other / 24 == peer) groupEnd = false;
            }
            // Low 16 bits address the sorted return inbox. The high
            // bits encode router weight index, peer, and rounding boundary.
            inverse[first + token + position] = row | (slot << 16) | (peer << 19) | (int(groupEnd) << 24);
        } else {
            inverse[first + i] = row;
        }
        starts[mapOffset / sizeof(int32_t) + i] = key == 384 ? slots : row;
        if (key < 384) scales[dst * (slots + 32) + 32 + row - origin] = rowScales[(i / 8) * 8];
    }
}

template <typename Index, int stripe = routeStripe, bool saveRows = false>
__simt_vf__ __aicore__ LAUNCH_BOUND(threads) inline void RouteLarge(
    __gm__ const Index* ids, __gm__ int32_t* inverse, __gm__ int32_t* ends,
    __ubuf__ int32_t* histogram, int experts, int slots, __ubuf__ uint16_t* counts, int writer)
{
    const int tid = Simt::GetThreadIdx<0>();
    const int lane = tid % 32;
    const int warp = tid / 32;
    const int first = writer * stripe;
    auto* keys = histogram + maxExperts + 1;
    if (counts) {
        const int aligned = first / 64 * 64;
        int earlierValid = 0;
        for (int e = tid; e < experts; e += threads) {
            const int earlier = aligned && first < slots ? counts[maxExperts + e] : 0;
            histogram[e] = counts[e] + earlier * stripeUnit;
            earlierValid += earlier;
        }
        // Masked slots follow all valid keys in their original order.
        if (!tid) histogram[experts] = first < slots ? aligned * stripeUnit : 0;
        Simt::ThreadBarrier();
        const int validInWarp = Simt::WarpReduceAddSync(earlierValid);
        if (!lane && validInWarp) Simt::AtomicAdd(histogram + experts, -validInWarp * stripeUnit);
        // Complete the partial vector preceding this stripe.
        const int j = aligned + tid;
        if (j < slots && j < first + stripe) {
            const Index id = ids[j];
            const int key = id >= 0 && id < experts ? static_cast<int>(id) : experts;
            if (j < first) Simt::AtomicAdd(histogram + key, stripeUnit);
            else keys[j - first] = key;
        }
    } else {
        for (int e = tid; e <= experts; e += threads) histogram[e] = 0;
        Simt::ThreadBarrier();
        // Issue independent GM reads before the histogram's serial UB atomics.
        Index batch[maxSlots / threads];
#pragma unroll
        for (int i = 0; i < maxSlots / threads; ++i) {
            const int j = tid + i * threads;
            if (j < slots) batch[i] = ids[j];
        }
#pragma unroll
        for (int i = 0; i < maxSlots / threads; ++i) {
            const int j = tid + i * threads;
            if (j >= slots) continue;
            const Index id = batch[i];
            const int key = id >= 0 && id < experts ? static_cast<int>(id) : experts;
            Simt::AtomicAdd(histogram + key, j < first ? stripeUnit + 1 : 1);
            if (j >= first && j < first + stripe) keys[j - first] = key;
        }
    }
    Simt::ThreadBarrier();
    // Each warp scans a 32-expert bin. Keep the earlier-stripe count in
    // the upper half while replacing the lower half with an inclusive sum.
    constexpr int warps = threads / 32;
    auto* bins = keys + stripe;
    const int binCount = experts / 32;
    for (int bin = warp; bin < binCount; bin += warps) {
        const int e = bin * 32 + lane;
        const int value = histogram[e];
        int prefix = value & countMask;
#pragma unroll
        for (int delta = 1; delta < 32; delta *= 2) {
            const int prev = Simt::WarpShflUpSync(prefix, delta);
            if (lane >= delta) prefix += prev;
        }
        histogram[e] = (value & ~countMask) | prefix;
        if (lane == 31) bins[bin] = prefix;
    }
    Simt::ThreadBarrier();
    int before = lane < binCount ? bins[lane] : 0;
#pragma unroll
    for (int delta = 1; delta < 32; delta *= 2) {
        const int prev = Simt::WarpShflUpSync(before, delta);
        if (lane >= delta) before += prev;
    }
    for (int bin = writer * warps + warp; bin < binCount; bin += blocks * warps) {
        const int e = bin * 32 + lane;
        const int earlier = Simt::WarpShflSync(before, bin ? bin - 1 : 0);
        ends[e] = (bin ? earlier : 0) + (histogram[e] & countMask);
    }
    for (int i = warp; i < stripe && first + i < slots; i += warps) {
        const int key = keys[i];
        const int bin = key / 32;
        const int earlier = Simt::WarpShflSync(before, bin ? bin - 1 : 0);
        const int start = (bin ? earlier : 0) + (key % 32 ? histogram[key - 1] & countMask : 0);
        int count = 0;
        for (int j = lane; j < i; j += 32) count += keys[j] == key;
        const int row = start + Simt::WarpReduceAddSync(count) + histogram[key] / stripeUnit;
        if (lane == 0) {
            inverse[first + i] = row;
            if constexpr (saveRows) histogram[mapOffset / sizeof(int32_t) + i] = key < experts ? row : slots;
        }
    }
}

// Reconstruct just the 25 absolute row boundaries the destination consumes.
// All source IDs, including invalid slots, use the same histogram as Pack.
__simt_vf__ __aicore__ LAUNCH_BOUND(32) inline void PeerRowBounds(
    __ubuf__ const uint16_t* counts, __ubuf__ int32_t* packet, int rank)
{
    const int lane = Simt::GetThreadIdx<0>();
    const int offset = rank * 24;
    int earlier = 0;
    for (int id = lane; id < offset; id += 32) earlier += counts[id];
    const int origin = Simt::WarpReduceAddSync(earlier);
    int sum = lane >= 8 ? counts[offset + lane - 8] : 0;
#pragma unroll
    for (int step = 1; step < 32; step *= 2) {
        const int left = Simt::WarpShflUpSync(sum, step);
        if (lane >= step) sum += left;
    }
    packet[lane] = lane < 7 ? 0 : origin + sum;
}

// The peer's first rows stay in UB across BuildMap. SIMT can only
// address the low 8 KiB, so keep the token and destination lists there.
constexpr int earlyRows = 16;
#ifdef DEEPEP_LIQUID_TOKEN_URMA
constexpr bool useUdmaGet = !orderedReturn;
#else
constexpr bool useUdmaGet = false;
#endif
// Leave space for the shared plan and two words per route in each mailbox.
constexpr int peerPlan = 4 + 16;
constexpr int peerStaging = peerPlan + 2;
static_assert((3840 * 7 / 8 - peerStaging * 4) * 1024 >= earlyRows * 3840);
constexpr int earlyPlanOffset = 2048;
constexpr int earlyDataOffset = 32 * 1024;
static_assert(earlyPlanOffset >= (32 + 16 * 24) * sizeof(int32_t));
static_assert(earlyPlanOffset + 2 * earlyRows * sizeof(int32_t) <= countsOffset);
static_assert(earlyDataOffset >= routeIdsOffset + maxSlots * sizeof(int32_t));
static_assert(earlyDataOffset + earlyRows * 3840 <= 248 * 1024);

// Each warp owns a contiguous range of slots. Prefix the per-warp
// counts in expert order before assigning deterministic return offsets.
__simt_vf__ __aicore__ LAUNCH_BOUND(512) inline void IndexSlots(
    __gm__ const int32_t* ids, __gm__ int32_t* slotOf, __ubuf__ int32_t* packet, int rank, int slots)
{
    constexpr int warps = 16;
    constexpr int bins = 24;
    constexpr int rounds = maxSlots / (warps * 32);
    const int tid = Simt::GetThreadIdx<0>();
    const int lane = tid % 32;
    const int warp = tid / 32;
    const int start = warp * rounds * 32 + lane;
    auto* offsets = packet + 32;
    if (tid < bins * warps) offsets[tid] = 0;
    uint32_t keys[rounds];
#pragma unroll
    for (int i = 0; i < rounds; ++i) {
        const int slot = start + i * 32;
        keys[i] = slot < slots ? static_cast<uint32_t>(ids[slot]) - rank * bins : bins;
    }
    Simt::ThreadBarrier();
#pragma unroll
    for (int i = 0; i < rounds; ++i) {
        if (keys[i] < bins) Simt::AtomicAdd(offsets + keys[i] * warps + warp, 1);
    }
    Simt::ThreadBarrier();
    const int bin = tid / warps;
    const int group = tid % warps;
    int total = bin < bins ? offsets[tid] : 0;
    const int own = total;
#pragma unroll
    for (int shift = 1; shift < warps; shift *= 2) {
        const int prev = Simt::WarpShflUpSync(total, shift);
        if (group >= shift) total += prev;
    }
    if (bin < bins) offsets[tid] = packet[7 + bin] - packet[7] + total - own;
    Simt::ThreadBarrier();
    int cursor = lane < bins ? offsets[lane * warps + warp] : 0;
#pragma unroll
    for (int i = 0; i < rounds; ++i) {
        const uint32_t key = keys[i] < bins ? keys[i] : bins;
        uint32_t same = ~0U;
        uint32_t owned = ~0U;
#pragma unroll
        for (int bit = 1; bit < 32; bit *= 2) {
            const uint32_t mask = Simt::WarpBallotSync(key & bit);
            same &= key & bit ? mask : ~mask;
            owned &= lane & bit ? mask : ~mask;
        }
        const int row = Simt::WarpShflSync(cursor, key) + Simt::Popc(same & ((1U << lane) - 1));
        // All eight slots of a token are in the same warp. Keep multi-hit
        // tokens on the ordinary path, where one read serves every copy.
        const uint32_t hits = Simt::WarpBallotSync(key < bins);
        if (key < bins) {
            const int slot = start + i * 32;
            slotOf[row] = slot;
            if (row < earlyRows) {
                auto* tokens = reinterpret_cast<__ubuf__ int32_t*>(earlyPlanOffset);
                const uint32_t tokenMask = 255U << (lane & ~7);
                tokens[row] = Simt::Popc(hits & tokenMask) == 1 ? slot / 8 : -1;
            }
        }
        cursor += Simt::Popc(owned);
    }
}

#ifdef __DAV_C310_VEC__
__aicore__ inline int MapSource(__gm__ uint8_t* base, Wire w, int peer, int prefixDone LIQUID_TRACE_PARAM)
{
    auto* sourceBase = peer == w.rank ? base : AcquireSource(base, w.rank, peer);
    // Resolve each peer once per Map. Cache the address table in UB
    // alongside the row plan instead of doing a SHMEM lookup per row.
    auto* addresses = reinterpret_cast<__gm__ uint64_t*>(base + w.SourceMeta(0));
    WriteGmBypassDCache(addresses + peer, reinterpret_cast<uint64_t>(sourceBase + w.Inbox()));
#ifdef DEEPEP_LIQUID_TRACE
    auto* markers = trace + (static_cast<int>(TraceStage::Map) * TraceSpan::lanes +
                              2 * get_block_idx() + 1) * TraceSpan::words;
    asc_store_dev(markers + 10, asc_get_system_cycle());
#endif
    auto* ids = w.Mailbox(base, peer);
    GlobalTensor<uint32_t> source;
    source.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(ids));
    source.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    LocalTensor<uint32_t> keys(TPosition::VECCALC, routeIdsOffset, maxSlots);
    DataCopy(keys, source, w.slots);
    SetFlag<HardEvent::MTE2_V>(6);
    WaitFlag<HardEvent::MTE2_V>(6);
    auto* counts = reinterpret_cast<__ubuf__ uint16_t*>(countsOffset);
    MergedRouteCounts(reinterpret_cast<__ubuf__ uint32_t*>(keys.GetPhyAddr()), counts, 0, w.slots);
    PipeBarrier<PIPE_V>();
    LocalTensor<int32_t> bounds(TPosition::VECCALC, 0, 32 + 16 * 24);
    auto* packet = reinterpret_cast<__ubuf__ int32_t*>(bounds.GetPhyAddr());
    Simt::VF_CALL<PeerRowBounds>(Simt::Dim3{32}, counts, packet, w.rank);
    // Only the 25 row boundaries are shared. Each peer owner builds
    // its own slot list and starts MTE2 before joining the prefix fence.
    SetFlag<HardEvent::V_MTE3>(6);
    WaitFlag<HardEvent::V_MTE3>(6);
    GlobalTensor<int32_t> dst;
    const int header = peer == w.rank ? w.SourceMeta(1) : w.MetaOffset(peer, w.rank);
    dst.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(base + header));
    DataCopy(dst, bounds, 32);
    asc_sync_inter_arrive(PIPE_MTE3, prefixDone);
    PipeBarrier<PIPE_V>();
    Simt::VF_CALL<IndexSlots>(Simt::Dim3{512}, ids, ids + 2 * w.slots, packet, w.rank, w.slots);
    SetFlag<HardEvent::V_S>(6);
    WaitFlag<HardEvent::V_S>(6);
    const int count = bounds.GetValue(31) - bounds.GetValue(7);
    const int take = count < earlyRows ? count : earlyRows;
    LocalTensor<int32_t> tokens(TPosition::VECCALC, earlyPlanOffset, earlyRows);
    LocalTensor<int8_t> data(TPosition::VECCALC, earlyDataOffset, earlyRows * w.width);
    GlobalTensor<int8_t> input;
    input.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(sourceBase + w.Inbox() + peer * w.slots * w.width));
    input.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
#ifdef DEEPEP_LIQUID_TRACE
    asc_store_dev(markers + 13, asc_get_system_cycle());
    int pulled = 0;
#endif
    for (int i = 0; i < take; ++i) {
        const int token = tokens.GetValue(i);
        if (token < 0) continue;
        if (useUdmaGet && peer != w.rank) {
            auto* staging = reinterpret_cast<__gm__ uint8_t*>(ids + peerStaging * w.slots);
            aclshmemx_udma_qp_get_nbi<uint8_t, PIPE_S, ACLSHMEMX_UDMA_OP_CONFIG_RO>(
                staging + i * w.width, base + w.Inbox() + (peer * w.slots + token) * w.width,
                nullptr, w.width, peer, MegaMoeUrma::kCommunicationQp, 0U);
        } else {
            DataCopy(data[i * w.width], input[token * w.width], w.width);
        }
#ifdef DEEPEP_LIQUID_TRACE
        ++pulled;
#endif
    }
    if (!useUdmaGet || peer == w.rank) SetFlag<HardEvent::MTE2_MTE3>(5);
#ifdef DEEPEP_LIQUID_TRACE
    asc_store_dev(markers + 14, static_cast<int64_t>(pulled));
#endif
    return take;
}

__aicore__ inline void StoreHead(__gm__ uint8_t* base, Wire w, int peer,
                                     __gm__ int8_t* x, int take LIQUID_TRACE_PARAM)
{
    const int width = w.width;
    LocalTensor<int32_t> plan(TPosition::VECCALC, earlyPlanOffset, 2 * earlyRows);
    LocalTensor<int8_t> data(TPosition::VECCALC, earlyDataOffset, earlyRows * width);
    GlobalTensor<int8_t> output;
    output.SetGlobalBuffer(x);
    SetFlag<HardEvent::V_S>(5);
    WaitFlag<HardEvent::V_S>(5);
#ifdef DEEPEP_LIQUID_TRACE
    auto* record = trace + (static_cast<int>(TraceStage::Map) * TraceSpan::lanes +
                             2 * get_block_idx() + 1) * TraceSpan::words;
    asc_store_dev(record + 23, asc_get_system_cycle());
#endif
    if (useUdmaGet && peer != w.rank) {
        MegaMoeUrma::Quiet(peer);
        SetFlag<HardEvent::S_MTE2>(5);
        WaitFlag<HardEvent::S_MTE2>(5);
        GlobalTensor<int8_t> input;
        input.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(w.Mailbox(base, peer) + peerStaging * w.slots));
        input.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        if (take) DataCopy(data, input, take * width);
        SetFlag<HardEvent::MTE2_MTE3>(5);
    }
    WaitFlag<HardEvent::MTE2_MTE3>(5);
    for (int i = 0; i < take; ++i) {
        if (plan.GetValue(i) < 0) continue;
        const int row = plan.GetValue(earlyRows + i);
        DataCopy(output[row * width], data[i * width], width);
    }
}

// Build the inverse for the local Combine during Map. All source slots
// are ordered exactly like the remote expert scans, including masked IDs.
__aicore__ inline void MapInverse(__gm__ uint8_t* base, Wire w, __gm__ int32_t* ends, int worker)
{
    constexpr int stripe = 176;
    // The twelve lanes outside the 16 peer scans each own two stripes.
    static_assert(24 * stripe >= maxSlots && stripe + 63 <= threads);
    const int first = worker * stripe;
    if (first >= w.slots) return;
    auto* ids = w.Mailbox(base, w.rank);
    GlobalTensor<uint32_t> source;
    source.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(ids));
    LocalTensor<uint32_t> keys(TPosition::VECCALC, routeIdsOffset, maxSlots);
    DataCopy(keys, source, w.slots);
    SetFlag<HardEvent::MTE2_V>(6);
    WaitFlag<HardEvent::MTE2_V>(6);
    auto* counts = reinterpret_cast<__ubuf__ uint16_t*>(countsOffset);
    MergedRouteCounts(reinterpret_cast<__ubuf__ uint32_t*>(keys.GetPhyAddr()), counts, first / 64 * 64, w.slots);
    PipeBarrier<PIPE_V>();
    Simt::VF_CALL<RouteLarge<int32_t, stripe>>(Simt::Dim3{threads}, ids, ends + w.Experts(), ends,
        reinterpret_cast<__ubuf__ int32_t*>(0), w.Experts(), w.slots, counts, worker);
    SetFlag<HardEvent::V_S>(5);
    WaitFlag<HardEvent::V_S>(5);
}
#endif

template <typename Index>
__global__ __aicore__ void LiquidRoute(__gm__ Index* ids, __gm__ int32_t* inverse,
                                       __gm__ int32_t* ends, int experts, int slots LIQUID_TRACE_PARAM)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C310_VEC__
    LIQUID_TRACE_SCOPE(TraceStage::Route, get_block_idx());
    if (slots <= shortSlots) {
        __ubuf__ int32_t* unused = nullptr;
        Simt::VF_CALL<RouteSmall<Index>>(Simt::Dim3{threads}, ids, inverse, ends, experts, slots, unused);
    } else {
        auto* histogram = reinterpret_cast<__ubuf__ int32_t*>(0);
        __ubuf__ uint16_t* counts = nullptr;
        if constexpr (sizeof(Index) == 4) {
            if (slots >= 2048) {
                InitSocState();
                LocalTensor<uint32_t> data(TPosition::VECCALC, routeIdsOffset, maxSlots);
                GlobalTensor<uint32_t> source;
                source.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(ids));
                DataCopy(data, source, slots);
                SetFlag<HardEvent::MTE2_V>(0);
                WaitFlag<HardEvent::MTE2_V>(0);
                counts = reinterpret_cast<__ubuf__ uint16_t*>(countsOffset);
                RouteCounts(reinterpret_cast<__ubuf__ uint32_t*>(data.GetPhyAddr()), counts, experts,
                            slots, get_block_idx() * routeStripe / 64 * 64);
                PipeBarrier<PIPE_V>();
            }
        }
        Simt::VF_CALL<RouteLarge<Index>>(Simt::Dim3{threads}, ids, inverse, ends, histogram, experts, slots, counts, get_block_idx());
    }
#endif
}

extern "C" void liquid_route(void* stream, int32_t* ids, int32_t* inverse, int32_t* ends,
                             int experts, int slots, int bytes LIQUID_TRACE_HOST_PARAM)
{
    if (bytes == 8) {
        LiquidRoute<int64_t><<<blocks, nullptr, stream>>>(
            reinterpret_cast<int64_t*>(ids), inverse, ends, experts, slots LIQUID_TRACE_ARG);
    } else {
        LiquidRoute<int32_t><<<blocks, nullptr, stream>>>(ids, inverse, ends, experts, slots LIQUID_TRACE_ARG);
    }
}

// Both hidden widths fit four 256-word stripes. Issue the row loads before
// stores, including the partial fourth stripe for H=3840.
__simt_callee__ inline void CopyToken(__gm__ const uint32_t* src, __gm__ uint32_t* dst, int words)
{
    const int lane = Simt::GetThreadIdx<0>();
    uint32_t value[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int col = i * threads + lane;
        if (col < words) value[i] = src[col];
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int col = i * threads + lane;
        if (col < words) dst[col] = value[i];
    }
}

// Both ends of the exchange use the same original-slot to packed-row map.
__simt_vf__ __aicore__ LAUNCH_BOUND(threads) inline void PackDispatch(
    __gm__ const uint32_t* q, __gm__ const float* scale, __gm__ const int32_t* inverse,
    __gm__ const int32_t* ends, __gm__ uint32_t* packed, __gm__ float* packedScale,
    int experts, int slots, int words)
{
    const int block = Simt::GetBlockIdx();
    const int tid = Simt::GetThreadIdx<0>();
    const int valid = ends[experts - 1];
    if (slots <= shortSlots) {
        // Split short batches across columns for more concurrent loads.
        for (int tile = block; tile < slots * 4; tile += blocks) {
            const int row = inverse[tile / 4];
            if (row >= valid) continue;
            const int col = tile % 4 * threads + tid;
            const int token = tile / 32;
            if (col < words) packed[row * words + col] = q[token * words + col];
            if (col == 0) packedScale[row] = scale[token];
        }
        return;
    }
    for (int slot = block; slot < slots; slot += blocks) {
        const int row = inverse[slot];
        if (row >= valid) continue;
        const int token = slot / 8;
        CopyToken(q + token * words, packed + row * words, words);
        if (tid == 0) packedScale[row] = scale[token];
    }
}

extern "C" __global__ __aicore__ void LiquidPackDispatch(__gm__ uint32_t* q, __gm__ float* scale,
    __gm__ int32_t* inverse, __gm__ int32_t* ends, __gm__ uint32_t* packed, __gm__ float* packedScale,
    int experts, int slots, int width LIQUID_TRACE_PARAM)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C310_VEC__
    LIQUID_TRACE_SCOPE(TraceStage::Pack, get_block_idx());
    Simt::VF_CALL<PackDispatch>(Simt::Dim3{threads}, q, scale, inverse, ends, packed, packedScale,
                               experts, slots, width / 4);
#endif
}

extern "C" void liquid_pack_dispatch(void* stream, uint32_t* q, float* scale, int32_t* inverse,
    int32_t* ends, uint32_t* packed, float* packedScale, int experts, int slots, int width LIQUID_TRACE_HOST_PARAM)
{
    LiquidPackDispatch<<<blocks, nullptr, stream>>>(
        q, scale, inverse, ends, packed, packedScale, experts, slots, width LIQUID_TRACE_ARG);
}

namespace row_quant {
#ifdef __DAV_C310_VEC__
__simd_vf__ inline void SmoothRow(__ubuf__ bfloat16_t* x, __ubuf__ float* smooth,
                                 __ubuf__ float* values, __ubuf__ int8_t* codes, uint16_t vectors)
{
    auto mask = CreateMask<float, MaskPattern::ALL>();
    RegTensor<float> maximum;
    Duplicate(maximum, orderedReturn ? 0.0f : 1.0e-12f);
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

#ifdef __DAV_C310_VEC__
#ifdef DEEPEP_LIQUID_META_UDMA
constexpr bool udmaMetadata = true;
#else
constexpr bool udmaMetadata = false;
#endif

// Each source sends the original int32 IDs and per-token FP32 scales.
// Use identical byte counts and one writer per destination in both modes.
__aicore__ inline void TransferMetadata(__gm__ uint8_t* base, Wire w, __gm__ int32_t* ids,
                                       __gm__ float* scales, int peer)
{
    const int tokens = w.slots / 8;
    const int offset = w.Inbox() + (w.rank * w.slots + tokens) * w.width;
    if (udmaMetadata && peer != w.rank) {
        MegaMoeUrma::Put(base, offset, reinterpret_cast<__gm__ uint8_t*>(ids), w.slots * 4, peer);
        MegaMoeUrma::Put(base, offset + w.slots * 4, reinterpret_cast<__gm__ uint8_t*>(scales), tokens * 4, peer);
    } else {
        auto* destination = peer == w.rank ? base : reinterpret_cast<__gm__ uint8_t*>(aclshmem_ptr(base, peer));
        LocalTensor<uint8_t> scratch(TPosition::VECCALC, 0, maxSlots * 5);
        CopyPacketField(destination + offset, reinterpret_cast<__gm__ uint8_t*>(ids),
                        scratch, w.slots * 4, 2);
        CopyPacketField(destination + offset + w.slots * 4, reinterpret_cast<__gm__ uint8_t*>(scales),
                        scratch[maxSlots * 4], tokens * 4, 3);
    }
}

__aicore__ inline void CompleteMetadata(int rank, int peer)
{
    if (udmaMetadata && peer < 16 && peer != rank) {
        MegaMoeUrma::Quiet(peer);
        SetFlag<HardEvent::S_MTE3>(4);
        WaitFlag<HardEvent::S_MTE3>(4);
    }
}

// A source publishes one INT8 row per token. The unused portion of each
// source stripe holds raw TopK IDs, per-token scales and Map scratch.
template <bool staged = false>
__aicore__ inline void PublishTokens(__gm__ uint8_t* base, Wire w, __gm__ int32_t* ids,
                                    __gm__ int8_t* x, __gm__ float* scales LIQUID_TRACE_PARAM)
{
    const int block = get_block_idx();
    const int tokens = w.slots / 8;
    const int first = tokens * block / blocks;
    const int count = tokens * (block + 1) / blocks - first;
    const int stripe = w.Inbox() + w.rank * w.slots * w.width;
    if constexpr (!staged) {
        LIQUID_TRACE_SCOPE(TraceStage::Route, block);
#ifdef DEEPEP_LIQUID_TRACE
        asc_store_dev(timer.record + 4, static_cast<int64_t>(2));
#endif
        if (block < 16) TransferMetadata(base, w, ids, scales, block);
    }
    {
        LIQUID_TRACE_SCOPE(TraceStage::Pack, block);
        if (count) {
            LocalTensor<uint8_t> rows(TPosition::VECCALC, 32768, count * w.width);
            CopyPacketField(base + stripe + first * w.width, reinterpret_cast<__gm__ uint8_t*>(x) + first * w.width,
                            rows, count * w.width, 0);
        }
        if constexpr (!staged) CompleteMetadata(w.rank, block);
        LIQUID_TRACE_MARK(2);
        asc_sync_inter_arrive(PIPE_MTE3, 1);
        asc_sync_inter_wait(PIPE_S, 1);
    }
    if (block < 15) {
        LIQUID_TRACE_SCOPE(TraceStage::Dispatch, block);
        PublishLocal(base, MegaMoeUrma::PeerForOwner(w.rank, block));
#ifdef DEEPEP_LIQUID_TRACE
        asc_store_dev(timer.record + 29, static_cast<int64_t>(1));
        asc_store_dev(timer.record + 40, static_cast<int64_t>(4 + udmaMetadata + 2 * useUdmaGet));
#endif
    }
}
#endif

// Each AIV computes the inverse for a whole number of tokens and retains
// the destinations in its own UB. The packer only reads this local stripe.
template <typename Input>
__schedmode__(1) __global__ __aicore__ void LiquidRoutePack(__gm__ int32_t* ids, __gm__ int32_t* inverse,
    __gm__ int32_t* ends, __gm__ Input* x, __gm__ float* smooth, __gm__ int8_t* packed,
    __gm__ float* packedScale, int experts, int slots, int width, __gm__ uint8_t* base, int rank LIQUID_TRACE_PARAM)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C310_VEC__
    InitSocState();
    const int block = get_block_idx();
    if constexpr (sizeof(Input) == 1 && !orderedReturn) {
        if (base) {
            PublishTokens(base, Wire{rank, slots, width, 24, slots, 1}, ids,
                          reinterpret_cast<__gm__ int8_t*>(x), smooth LIQUID_TRACE_ARG);
            return;
        }
    }
    // The merged path has at least 15 active stripes, covering all 12 header writers.
    const bool shortRoute = slots <= blocks * 8;
    const int longStripe = slots <= blocks * 64 ? 64 : routeStripe;
    const int stripe = shortRoute ? 8 : (slots <= blocks * 32 ? 32 : longStripe);
    const int first = block * stripe;
    static_assert(mapOffset + routeStripe * sizeof(int32_t) <= countsOffset);
    static_assert(routeStripe % 8 == 0);
    constexpr int maxWidth = 4096;
    constexpr int inputBytes = maxWidth * sizeof(bfloat16_t);
    constexpr int outputBytes = maxWidth + 32;
    constexpr int inputOffset = routeIdsOffset + maxSlots * sizeof(uint32_t);
    constexpr int smoothOffset = inputOffset + 2 * inputBytes;
    constexpr int valueOffset = smoothOffset + maxWidth * sizeof(float);
    constexpr int outputOffset = valueOffset + maxWidth * sizeof(float);
    static_assert(outputOffset + 2 * outputBytes <= 248 * 1024);
    LocalTensor<int32_t> targets(TPosition::VECCALC, mapOffset, routeStripe);
    LocalTensor<uint32_t> data(TPosition::VECCALC, routeIdsOffset, maxSlots);
    LocalTensor<float> factors(TPosition::VECCALC, smoothOffset, width);
    GlobalTensor<uint32_t> source;
    GlobalTensor<Input> input;
    GlobalTensor<float> multipliers, scales;
    GlobalTensor<int8_t> codes;
    source.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(ids));
    input.SetGlobalBuffer(x);
    multipliers.SetGlobalBuffer(smooth);
    codes.SetGlobalBuffer(packed);
    scales.SetGlobalBuffer(packedScale);
    const int stop = first + stripe < slots ? first + stripe : slots;
    const int tokens = first < stop ? (stop - first) / 8 : 0;
    constexpr bool prequantized = sizeof(Input) == 1;
    // The SIMT scan also writes the FP32 scale bits. All SIMT accesses
    // must stay in the low 8 KiB of UB, below the original input IDs.
    constexpr int scaleOffset = 3584;
    static_assert(mapOffset + routeStripe * sizeof(int32_t) <= scaleOffset);
    static_assert(scaleOffset + routeStripe * sizeof(int32_t) <= countsOffset);
    static_assert(scaleOffset + routeStripe * sizeof(float) <= 248 * 1024);
    if constexpr (prequantized) {
        // All rows in this stripe fit in UB. Load each token once while routing.
        if (tokens) {
            LocalTensor<int8_t> rows(TPosition::VECCALC, inputOffset, tokens * width);
            LocalTensor<float> rowScales(TPosition::VECCALC, scaleOffset, routeStripe);
            DataCopyPad(rowScales, multipliers[first / 8], {static_cast<uint16_t>(tokens), 4U, 0U, 0U, 0U},
                        {false, 0U, 0U, 0.0f});
            if (base) {
                // Route needs the scale and IDs only. Start its histogram
                // while MTE2 is still loading the INT8 rows for Pack.
                LocalTensor<uint32_t> inputKeys(TPosition::VECCALC, stripeIdsOffset, routeStripe);
                DataCopy(inputKeys, source[first], tokens * 8);
                DataCopy(data, source, slots);
                SetFlag<HardEvent::MTE2_V>(0);
            }
            DataCopy(rows, input[first / 8 * width], tokens * width);
            SetFlag<HardEvent::MTE2_MTE3>(0);
        }
    }
    {
        LIQUID_TRACE_SCOPE(TraceStage::Route, block);
#ifdef DEEPEP_LIQUID_TRACE
        asc_store_dev(timer.record + 2, static_cast<int64_t>(tokens));
        asc_store_dev(timer.record + 3, static_cast<int64_t>(stripe));
#endif
        if (shortRoute) {
            // Eight warps compute one token's packed positions. Other
            // blocks build the expert ends while this block packs the row.
            static_assert(threads / 32 == 8);
            if constexpr (!prequantized) {
                if (tokens) {
                    LocalTensor<bfloat16_t> row(TPosition::VECCALC, inputOffset, width);
                    DataCopy(factors, multipliers, width);
                    DataCopy(row, input[block * width], width);
                    SetFlag<HardEvent::MTE2_V>(1);
                }
            }
            Simt::VF_CALL<RouteSmall<int32_t, true>>(Simt::Dim3{threads}, ids, inverse, ends, experts,
                slots, reinterpret_cast<__ubuf__ int32_t*>(targets.GetPhyAddr()));
            SetFlag<HardEvent::V_S>(0);
            WaitFlag<HardEvent::V_S>(0);
        } else if (tokens) {
            if (!base || !prequantized) {
                DataCopy(data, source, slots);
                SetFlag<HardEvent::MTE2_V>(0);
            }
            // MTE2 loads the shared coefficients and first two BF16 rows
            // while the vector pipe counts routes and assigns destinations.
            if constexpr (!prequantized) {
                DataCopy(factors, multipliers, width);
                for (int i = 0; i < 2 && i < tokens; ++i) {
                    LocalTensor<bfloat16_t> row(TPosition::VECCALC, inputOffset + i * inputBytes, width);
                    DataCopy(row, input[(first / 8 + i) * width], width);
                    SetFlag<HardEvent::MTE2_V>(i + 1);
                }
            }
            WaitFlag<HardEvent::MTE2_V>(0);
            auto* counts = reinterpret_cast<__ubuf__ uint16_t*>(countsOffset);
            if (base) {
                MergedRouteCounts(reinterpret_cast<__ubuf__ uint32_t*>(data.GetPhyAddr()), counts, first, slots);
            } else {
                RouteCounts(reinterpret_cast<__ubuf__ uint32_t*>(data.GetPhyAddr()), counts, experts,
                            slots, first / 64 * 64);
            }
            PipeBarrier<PIPE_V>();
            auto* histogram = reinterpret_cast<__ubuf__ int32_t*>(0);
            if (base) {
                Simt::VF_CALL<ScanMergedStripe>(Simt::Dim3{384}, inverse, ends,
                    histogram, counts, reinterpret_cast<__gm__ int32_t*>(packedScale),
                    reinterpret_cast<__ubuf__ const int32_t*>(scaleOffset), stripe, slots);
            } else if (stripe == 32) {
                Simt::VF_CALL<RouteLarge<int32_t, 32, true>>(Simt::Dim3{threads}, ids, inverse, ends,
                    histogram, experts, slots, counts, get_block_idx());
            } else if (stripe == 64) {
                Simt::VF_CALL<RouteLarge<int32_t, 64, true>>(Simt::Dim3{threads}, ids, inverse, ends,
                    histogram, experts, slots, counts, get_block_idx());
            } else {
                Simt::VF_CALL<RouteLarge<int32_t, routeStripe, true>>(Simt::Dim3{threads}, ids, inverse, ends,
                    histogram, experts, slots, counts, get_block_idx());
            }
            SetFlag<HardEvent::V_S>(0);
            WaitFlag<HardEvent::V_S>(0);
        }
    }
    // Even an empty stripe participates in publication.
    if (!tokens && !base) {
        LIQUID_TRACE_SCOPE(TraceStage::Pack, block);
        return;
    }
    if constexpr (prequantized) {
        if (base) asc_sync_inter_arrive(PIPE_V, 0);
        {
            LIQUID_TRACE_SCOPE(TraceStage::Pack, block);
            LocalTensor<int8_t> rows(TPosition::VECCALC, inputOffset, tokens * width);
            LocalTensor<float> rowScales(TPosition::VECCALC, scaleOffset, routeStripe);
            if (tokens) WaitFlag<HardEvent::MTE2_MTE3>(0);
            for (int i = 0; i < tokens; ++i) {
#pragma unroll
                for (int slot = 0; slot < 8; ++slot) {
                    const int target = targets.GetValue(i * 8 + slot);
                    if (target >= slots) continue;
                    DataCopy(codes[target * width], rows[i * width], width);
                    if (!base) DataCopyPad(scales[target], rowScales[i * 8], {1U, 4U, 0U, 0U, 0U});
                }
            }
        }
        if (base) {
            asc_sync_inter_arrive(PIPE_MTE3, 1);
            asc_sync_inter_wait(PIPE_S, 0);
            asc_sync_inter_wait(PIPE_S, 1);
            const int owner = (block + 1) % blocks;
            if (owner < 15) {
                LIQUID_TRACE_SCOPE(TraceStage::Dispatch, owner);
                PublishLocal(base, MegaMoeUrma::PeerForOwner(rank, owner));
#ifdef DEEPEP_LIQUID_TRACE
                asc_store_dev(timer.record + 31, static_cast<int64_t>(block + 1));
                asc_store_dev(timer.record + 32, static_cast<int64_t>(1));
                asc_store_dev(timer.record + 29, static_cast<int64_t>(1));
                asc_store_dev(timer.record + 40, static_cast<int64_t>(2));
#endif
            }
        }
    } else {
        LIQUID_TRACE_SCOPE(TraceStage::Pack, block);
        for (int bank = 0; bank < 2; ++bank) SetFlag<HardEvent::MTE3_V>(bank);
        for (int i = 0; i < tokens; ++i) {
            const int bank = i % 2;
            LocalTensor<bfloat16_t> row(TPosition::VECCALC, inputOffset + bank * inputBytes, width);
            LocalTensor<int8_t> out(TPosition::VECCALC, outputOffset + bank * outputBytes, width + 32);
            WaitFlag<HardEvent::MTE2_V>(bank + 1);
            WaitFlag<HardEvent::MTE3_V>(bank);
            SmoothRow(reinterpret_cast<__ubuf__ bfloat16_t*>(row.GetPhyAddr()),
                      reinterpret_cast<__ubuf__ float*>(factors.GetPhyAddr()), reinterpret_cast<__ubuf__ float*>(valueOffset),
                      reinterpret_cast<__ubuf__ int8_t*>(out.GetPhyAddr()), width / 64);
            if (i + 2 < tokens) {
                SetFlag<HardEvent::V_MTE2>(bank);
                WaitFlag<HardEvent::V_MTE2>(bank);
                DataCopy(row, input[(first / 8 + i + 2) * width], width);
                SetFlag<HardEvent::MTE2_V>(bank + 1);
            }
            SetFlag<HardEvent::V_MTE3>(bank);
            WaitFlag<HardEvent::V_MTE3>(bank);
            for (int slot = 0; slot < 8; ++slot) {
                const int target = targets.GetValue(i * 8 + slot);
                if (target >= slots) continue;
                DataCopy(codes[target * width], out, width);
                DataCopyPad(scales[target], out[width].ReinterpretCast<float>(), {1U, 4U, 0U, 0U, 0U});
            }
            SetFlag<HardEvent::MTE3_V>(bank);
        }
        for (int bank = 0; bank < 2; ++bank) WaitFlag<HardEvent::MTE3_V>(bank);
    }
#endif
}

extern "C" void liquid_route_pack(void* stream, int32_t* ids, int32_t* inverse, int32_t* ends,
    bfloat16_t* x, float* smooth, int8_t* packed, float* packedScale, int experts, int slots, int width LIQUID_TRACE_HOST_PARAM)
{
    LiquidRoutePack<bfloat16_t><<<blocks, nullptr, stream>>>(
        ids, inverse, ends, x, smooth, packed, packedScale, experts, slots, width, nullptr, 0 LIQUID_TRACE_ARG);
}

#if defined(DEEPEP_LIQUID_META_PROBE) && !defined(DEEPEP_LIQUID_TRACE)
// Separate launches let the device profiler measure metadata alone.
// The second kernel still publishes the epoch after staging the INT8 input.
__schedmode__(1) __global__ __aicore__ void LiquidRouteMetadata(
    __gm__ uint8_t* base, Wire w, __gm__ int32_t* ids, __gm__ float* scales)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C310_VEC__
    InitSocState();
    const int peer = get_block_idx();
    TransferMetadata(base, w, ids, scales, peer);
    CompleteMetadata(w.rank, peer);
    SetFlag<HardEvent::MTE3_S>(4);
    WaitFlag<HardEvent::MTE3_S>(4);
#endif
}

__schedmode__(1) __global__ __aicore__ void LiquidStageTokens(
    __gm__ uint8_t* base, Wire w, __gm__ int8_t* x)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C310_VEC__
    InitSocState();
    PublishTokens<true>(base, w, nullptr, x, nullptr);
#endif
}
#endif

extern "C" void liquid_route_pack_int8(void* stream, int32_t* ids, int32_t* inverse, int32_t* ends,
    int8_t* x, float* scales, int8_t* packed, float* packedScale, int experts, int slots, int width,
    uint8_t* base, int rank LIQUID_TRACE_HOST_PARAM)
{
#if defined(DEEPEP_LIQUID_META_PROBE) && !defined(DEEPEP_LIQUID_TRACE)
    if (base && !orderedReturn) {
        Wire w{rank, slots, width, 24, slots, 1};
        LiquidRouteMetadata<<<16, nullptr, stream>>>(base, w, ids, scales);
        LiquidStageTokens<<<blocks, nullptr, stream>>>(base, w, x);
        return;
    }
#endif
    LiquidRoutePack<int8_t><<<blocks, nullptr, stream>>>(
        ids, inverse, ends, x, scales, packed, packedScale, experts, slots, width, base, rank LIQUID_TRACE_ARG);
}

// The layer shares one Smooth vector. Quantize once per token and fan out
// the same UB row and FP32 scale directly into all valid expert segments.
extern "C" __global__ __aicore__ void LiquidSmoothDispatch(__gm__ bfloat16_t* x, __gm__ float* smooth,
    __gm__ int32_t* inverse, __gm__ int32_t* ends, __gm__ int8_t* packed, __gm__ float* packedScale,
    int experts, int slots, int width LIQUID_TRACE_PARAM)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C310_VEC__
    LIQUID_TRACE_SCOPE(TraceStage::Pack, GetBlockIdx());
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
}
}  // namespace row_quant

extern "C" void liquid_smooth_dispatch(void* stream, bfloat16_t* x, float* smooth, int32_t* inverse,
    int32_t* ends, int8_t* packed, float* packedScale, int experts, int slots, int width LIQUID_TRACE_HOST_PARAM)
{
    row_quant::LiquidSmoothDispatch<<<blocks, nullptr, stream>>>(
        x, smooth, inverse, ends, packed, packedScale, experts, slots, width LIQUID_TRACE_ARG);
}
#endif

// For each (expert, source), assign the intersection of its source-major
// wire interval and its expert-major GMM interval. Only valid rows get a map.
template <bool gather, int writers = blocks>
__simt_vf__ __aicore__ LAUNCH_BOUND(threads) inline void BuildMap(
    __gm__ int32_t* summaries, __gm__ int32_t* selfEnds, __gm__ int64_t* groupEnds,
    __gm__ int32_t* index, __gm__ int32_t* expertId, __gm__ int32_t* stats, int rank, int slots, int local,
    __gm__ uint32_t* wireQ, __gm__ float* wireS, __gm__ uint32_t* localQ, __gm__ float* localS,
    __gm__ uint32_t* dstQ, __gm__ float* dstS, int width, int merged, int writer)
{
    const int lane = Simt::GetThreadIdx<0>() % 32;
    const int experts = local * 16;
    const int base = rank * local;
    const int stride = merged ? slots + 32 : experts;
    constexpr bool byPeer = writers == 16;
    const int start = byPeer ? writer * local : writer * 8;
    const int stop = byPeer ? start + local : local * 16;
    for (int pair = start + Simt::GetThreadIdx<0>() / 32;
         pair < stop; pair += byPeer ? 8 : writers * 8) {
        // Distribute the sixteen sources of a hot expert across blocks.
        // Peer ownership lets an AIV consume its own prefetched UB rows.
        const int e = (gather || byPeer) ? pair % local : pair / 16;
        const int src = (gather || byPeer) ? pair / local : pair % 16;
        int part = 0;
        if (lane < 16) {
            auto* ends = lane == rank ? selfEnds : summaries + (lane - (merged && lane > rank)) * stride;
            const int before = base ? ends[base - 1] : 0;
            const int stop = base + e + (lane < src);
            part = stop ? ends[stop - 1] - before : 0;
        }
        const int row = Simt::WarpReduceAddSync(part);
#ifdef DEEPEP_LIQUID_STATIC
        // At src == 0, part spans [0, e) on each source. If any remote
        // source has a long run, use the first rows of E0 to start.
        if (slots > StandaloneSlots(local) && src == 0 && e == local / gmm::headDivisor) {
            const bool trimmed = part > slots / gmm::headLoadDivisor &&
                                 (merged ? part > minHeadRows : lane != rank);
            const int anyTrimmed = Simt::WarpReduceAddSync(static_cast<int>(trimmed));
            int ready = row;
            if (anyTrimmed) {
                int firstExpert = 0;
                if (lane < 16) {
                    auto* source = lane == rank ? selfEnds : summaries + (lane - (merged && lane > rank)) * stride;
                    const int n = source[base] - (base ? source[base - 1] : 0);
                    firstExpert = n < firstRowsPerSource ? n : firstRowsPerSource;
                }
                ready = Simt::WarpReduceAddSync(firstExpert);
            }
            if (merged) {
                int remote = 0;
                if (lane < 16 && lane != rank) {
                    auto* source = summaries + (lane - (lane > rank)) * stride;
                    remote = source[base] - (base ? source[base - 1] : 0);
                }
                // The streamed E0 projection needs a nonempty remainder.
                if (!Simt::WarpReduceAddSync(remote)) ready = 0;
            }
            if (lane == 0) groupEnds[local] = ready;
        }
#endif
        auto* ends = src == rank ? selfEnds : summaries + (src - (merged && src > rank)) * stride;
        const int first = base + e ? ends[base + e - 1] : 0;
        const int count = ends[base + e] - first;
        const int sendBase = base ? ends[base - 1] : 0;
        if (src == 15) {
            if (lane == 0) groupEnds[e] = row + count;
            // One warp per expert already sees all 16 source prefixes.
            if (stats != nullptr) {
                int received = 0;
                if (lane < 16) {
                    auto* source = lane == rank ? selfEnds : summaries + (lane - (merged && lane > rank)) * stride;
                    received = source[base + e] - (base + e ? source[base + e - 1] : 0);
                }
                const int total = Simt::WarpReduceAddSync(received);
                if (lane == 0) stats[e] = static_cast<uint32_t>(stats[e]) + total;
            }
        }
        int headRow = row;
        int tailRow = row;
#ifdef DEEPEP_LIQUID_STATIC
        const bool splitHead = e == 0 && slots > StandaloneSlots(local);
        if (splitHead) {
            // Keep each source in wire order but group the initial rows of
            // every source together, so Cube can start before the hot tail.
            int n = 0;
            if (lane < 16) {
                auto* source = lane == rank ? selfEnds : summaries + (lane - (merged && lane > rank)) * stride;
                n = source[base] - (base ? source[base - 1] : 0);
            }
            const int head = n < firstRowsPerSource ? n : firstRowsPerSource;
            headRow = Simt::WarpReduceAddSync(lane < src ? head : 0);
            const int ownHead = count < firstRowsPerSource ? count : firstRowsPerSource;
            tailRow = row + Simt::WarpReduceAddSync(head) - headRow - ownHead;
        }
#endif
        // Local E0 rows occupy the first positions, so their output
        // addresses are known before any remote header has arrived.
        if (merged) {
            int position = src;
            if (e == 0) {
                const int localRows = selfEnds[base] - (base ? selfEnds[base - 1] : 0);
                const int localHead = localRows < firstRowsPerSource ? localRows : firstRowsPerSource;
                if (src == rank) headRow = 0;
                else if (src < rank) headRow += localHead;
                position = src == rank ? 0 : src + (src < rank);
            }
            if (lane == 0) {
                auto* rowEnds = reinterpret_cast<__gm__ int32_t*>(wireQ) - 16 * experts - sourceWords;
                rowEnds[16 * e + position] = headRow + count;
            }
        }
        const bool pull = merged && e >= firstReadExpert && rank != src;
        for (int i = lane; i < count; i += 32) {
            const int target = (i < firstRowsPerSource ? headRow : tailRow) + i;
            int route = src * slots + first - sendBase + i;
#ifdef DEEPEP_LIQUID_STATIC
            // Bits 16..29 count consecutive source rows. Bit 30 selects
            // the direct GET path. Expert zero may have two disjoint runs.
            if (!gather && slots > StandaloneSlots(local)) {
                const bool split = splitHead && i < firstRowsPerSource && count > firstRowsPerSource;
                const int remaining = (split ? firstRowsPerSource : count) - i;
                route |= remaining << routeBits;
            }
#endif
            if (pull) {
                route |= pullBit;
            }
            if (merged && !orderedReturn) {
                const int words = slots * (width / 4);
                auto* mail = reinterpret_cast<__gm__ int32_t*>(wireQ) + src * words + words / 8;
                const int slot = mail[2 * slots + first - sendBase + i];
                const int token = slot / 8;
                dstS[target] = reinterpret_cast<__gm__ float*>(mail + slots)[token];
                mail[3 * slots + slot] = target;
                // The earliest local expert owns the single MTE2 read.
                // Replicate its UB row to every other local expert via MTE3.
                uint32_t copies = 0;
                bool firstUse = true;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int other = token * 8 + j;
                    const uint32_t key = static_cast<uint32_t>(mail[other]) - base;
                    if (other == slot || key >= 24) continue;
                    if (key < e || (key == e && other < slot)) firstUse = false;
                    copies |= 1U << j;
                }
                auto* plan = wireQ + words / 8 + 4 * slots;
                if constexpr (byPeer) {
                    const int ordinal = first - sendBase + i;
                    if (ordinal < earlyRows && !copies) {
                        auto* destinations = reinterpret_cast<__ubuf__ int32_t*>(earlyPlanOffset) + earlyRows;
                        destinations[ordinal] = target;
                        firstUse = false;
                    }
                }
                if constexpr (useUdmaGet) {
                    auto* job = mail + peerPlan * slots + 2 * (first - sendBase + i);
                    job[0] = target;
                    job[1] = firstUse ? token | (copies << 16) : -1;
                } else {
                    plan[target] = firstUse ? (src * slots + token) | (copies << 16) : 0xffffffffU;
                }
            } else if (merged) {
                const int field = (src - (src > rank)) * stride + first - sendBase + i;
                dstS[target] = src == rank ? localS[rank * (slots + 32) + 32 + first - sendBase + i] : wireS[field];
            }
            index[target] = route;
            expertId[target] = e;
        }
        if constexpr (gather) {
            // The warp already knows both offsets. Read directly from the
            // source stripe without waiting for the other map writers.
            const int from = src == rank ? first : src * slots + first - sendBase;
            auto* scale = src == rank ? localS : wireS;
            for (int i = lane; i < count; i += 32) dstS[row + i] = scale[from + i];
            const int vectors = width / 16;
            auto* input = reinterpret_cast<__gm__ uint4*>(src == rank ? localQ : wireQ) + from * vectors;
            auto* output = reinterpret_cast<__gm__ uint4*>(dstQ) + row * vectors;
            for (int i = 0; i < count; ++i) {
                uint4 values[8];
#pragma unroll
                for (int v = 0; v < 8; ++v) {
                    const int col = v * 32 + lane;
                    if (col < vectors) values[v] = input[i * vectors + col];
                }
#pragma unroll
                for (int v = 0; v < 8; ++v) {
                    const int col = v * 32 + lane;
                    if (col < vectors) output[i * vectors + col] = values[v];
                }
            }
        }
    }
}

extern "C" __global__ __aicore__ void LiquidMap(__gm__ uint8_t* base, __gm__ int32_t* ends,
    __gm__ int64_t* groups, __gm__ int32_t* index, __gm__ int32_t* expert, __gm__ int32_t* stats,
    __gm__ uint32_t* localQ, __gm__ float* localS, __gm__ uint32_t* dstQ, __gm__ float* dstS,
    Wire w LIQUID_TRACE_PARAM)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C310_VEC__
    LIQUID_TRACE_SCOPE(TraceStage::Map, get_block_idx());
    auto* summaries = reinterpret_cast<__gm__ int32_t*>(base + 4096);
    auto* q = reinterpret_cast<__gm__ uint32_t*>(base + w.Inbox());
    auto* scale = reinterpret_cast<__gm__ float*>(base + w.Inbox() + 16 * w.slots * w.width);
    if (w.merged) {
        // Columns [7,31] hold the preceding end and the 24 local ends.
        summaries = reinterpret_cast<__gm__ int32_t*>(scale) + 8 - w.rank * w.local;
        scale += 32;
    }
    if (dstQ && !w.merged) {
#ifdef DEEPEP_LIQUID_TRACE
        asc_store_dev(timer.record + 2, static_cast<int64_t>(1));
#endif
        Simt::VF_CALL<BuildMap<true>>(Simt::Dim3{threads}, summaries, ends, groups, index, expert, stats,
            w.rank, w.slots, w.local, q, scale, localQ, localS, dstQ, dstS, w.width, w.merged, get_block_idx());
    } else {
        Simt::VF_CALL<BuildMap<false>>(Simt::Dim3{threads}, summaries, ends, groups, index, expert, stats,
            w.rank, w.slots, w.local, q, scale, localQ, localS, dstQ, dstS, w.width, w.merged, get_block_idx());
    }
#endif
}

// Gather into GMM order, scatter back to the original source segments, then
// restore the local TopK slot order. Q and scale always share the same index.
enum Move { Gather, Scatter, Unpack };
#if defined(DEEPEP_LIQUID_STATIC) && defined(__DAV_C310_VEC__)
// The map is expert-major, with consecutive rows from the same source.
// Coalesce runs inside an eight-row stripe without crossing a source boundary.
__aicore__ inline void GatherRuns(__gm__ uint32_t* wireQ, __gm__ float* wireS,
    __gm__ uint32_t* localQ, __gm__ float* localS, __gm__ uint32_t* dstQ, __gm__ float* dstS,
    __gm__ int32_t* ends, __gm__ int32_t* index, Wire w, int firstRow, int rows, int worker, int workers)
{
    constexpr int rowsPerStripe = 8;
    constexpr int banks = 4;
    constexpr int bankBytes = rowsPerStripe * (4096 + sizeof(float));
    static_assert(banks * bankBytes <= 248 * 1024);
    InitSocState();
    // One MTE2 burst for the route interval, including runs from multiple sources.
    constexpr int planBytes = 248 * 1024 - banks * bankBytes;
    const int entries = rows - firstRow;
    const bool cachedPlan = entries > 0 && entries <= planBytes / sizeof(int32_t);
    LocalTensor<int32_t> plan(TPosition::VECCALC, banks * bankBytes, planBytes / sizeof(int32_t));
    if (cachedPlan) {
        GlobalTensor<int32_t> indices;
        indices.SetGlobalBuffer(index);
        DataCopyPad(plan, indices[firstRow], {1U, static_cast<uint32_t>(entries * sizeof(int32_t)), 0U, 0U, 0U},
                    {false, 0U, 0U, 0});
        SetFlag<HardEvent::MTE2_S>(1);
    }
    const int localBegin = w.rank * w.slots;
    const int first = w.rank ? ends[w.rank * w.local - 1] : 0;
    GlobalTensor<uint32_t> codesOut;
    GlobalTensor<float> scalesOut;
    codesOut.SetGlobalBuffer(dstQ);
    scalesOut.SetGlobalBuffer(dstS);
    for (int bank = 0; bank < banks; ++bank) SetFlag<HardEvent::MTE3_MTE2>(bank);
    if (cachedPlan) WaitFlag<HardEvent::MTE2_S>(1);
    int bank = 0;
    for (int start = firstRow + worker * rowsPerStripe; start < rows; start += workers * rowsPerStripe) {
        const int stop = start + rowsPerStripe < rows ? start + rowsPerStripe : rows;
        for (int row = start; row < stop;) {
            const int route = cachedPlan ? plan.GetValue(row - firstRow) : index[row];
            const int mapped = route & routeMask;
            const int peer = mapped / w.slots;
            const bool local = peer == w.rank;
            const int run = (route & ~pullBit) >> routeBits;
            const int count = run < stop - row ? run : stop - row;
            if (route & pullBit) {
                // The UDMA owner reads this run directly into its final rows.
                row += count;
                continue;
            }
            int from = local ? first + mapped - localBegin : mapped;
            GlobalTensor<uint32_t> codesIn;
            GlobalTensor<float> scalesIn;
            codesIn.SetGlobalBuffer(local ? localQ : wireQ);
            scalesIn.SetGlobalBuffer(local ? localS : wireS);
            const int words = w.width / 4;
            LocalTensor<uint32_t> codes(TPosition::VECCALC, bank * bankBytes, rowsPerStripe * words);
            LocalTensor<float> scales(TPosition::VECCALC, bank * bankBytes + rowsPerStripe * w.width, rowsPerStripe);
            const DataCopyExtParams scaleCopy{1U, static_cast<uint32_t>(count * sizeof(float)), 0U, 0U, 0U};
            WaitFlag<HardEvent::MTE3_MTE2>(bank);
            DataCopy(codes, codesIn[from * words], count * words);
            if (!w.merged) DataCopyPad(scales, scalesIn[from], scaleCopy, {false, 0U, 0U, 0.0f});
            SetFlag<HardEvent::MTE2_MTE3>(bank);
            WaitFlag<HardEvent::MTE2_MTE3>(bank);
            DataCopy(codesOut[row * words], codes, count * words);
            if (!w.merged) DataCopyPad(scalesOut[row], scales, scaleCopy);
            SetFlag<HardEvent::MTE3_MTE2>(bank);
            bank = (bank + 1) % banks;
            row += count;
        }
    }
    for (int i = 0; i < banks; ++i) WaitFlag<HardEvent::MTE3_MTE2>(i);
}
#endif

template <int phase>
__simt_vf__ __aicore__ LAUNCH_BOUND(threads) inline void MoveRows(
    __gm__ uint32_t* wireQ, __gm__ float* wireS, __gm__ uint32_t* srcQ, __gm__ float* srcS,
    __gm__ uint32_t* dstQ, __gm__ float* dstS, __gm__ int32_t* ends, __gm__ int64_t* groups,
    __gm__ int32_t* index, int rank, int slots, int local, int width)
{
    const int tid = Simt::GetThreadIdx<0>();
    const int begin = rank ? ends[rank * local - 1] : 0;
    const int end = ends[(rank + 1) * local - 1];
    const int rows = phase == Unpack ? ends[16 * local - 1] : static_cast<int>(groups[local - 1]);
    for (int row = Simt::GetBlockIdx(); row < rows; row += blocks) {
        const int mapped = index[row];
        int from = row;
        int to = row;
        bool remote = false;
        if constexpr (phase == Gather) {
            remote = mapped / slots != rank;
            from = remote ? mapped : begin + mapped % slots;
        } else if constexpr (phase == Scatter) {
            to = mapped;
        } else {
            remote = row < begin || row >= end;
            from = remote ? row : rank * slots + row - begin;
            to = mapped;
        }
        auto* q = remote ? wireQ : srcQ;
        auto* s = remote ? wireS : srcS;
        if (tid == 0) dstS[to] = s[from];
#ifdef DEEPEP_LIQUID_STATIC
        CopyToken(q + from * width, dstQ + to * width, width);
#else
        for (int i = tid; i < width; i += threads) dstQ[to * width + i] = q[from * width + i];
#endif
    }
}

extern "C" __global__ __aicore__ void LiquidMove(__gm__ uint8_t* base, __gm__ uint32_t* srcQ,
    __gm__ float* srcS, __gm__ uint32_t* dstQ, __gm__ float* dstS, __gm__ int32_t* ends,
    __gm__ int64_t* groups, __gm__ int32_t* index, Wire w, int phase LIQUID_TRACE_PARAM)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C310_VEC__
    LIQUID_TRACE_SCOPE(TraceStage::Gather, get_block_idx());
    const int capacity = phase == Unpack ? w.slots : 16 * w.slots;
    auto* data = base + (phase == Unpack ? w.Return() : w.Inbox());
    auto* q = reinterpret_cast<__gm__ uint32_t*>(data);
    auto* s = reinterpret_cast<__gm__ float*>(data + capacity * w.width);
    if (phase == Gather) {
        Simt::VF_CALL<MoveRows<Gather>>(Simt::Dim3{threads}, q, s, srcQ, srcS, dstQ, dstS, ends,
                                         groups, index, w.rank, w.slots, w.local, w.width / 4);
    } else if (phase == Scatter) {
        Simt::VF_CALL<MoveRows<Scatter>>(Simt::Dim3{threads}, q, s, srcQ, srcS, dstQ, dstS, ends,
                                          groups, index, w.rank, w.slots, w.local, w.width / 4);
    } else {
        Simt::VF_CALL<MoveRows<Unpack>>(Simt::Dim3{threads}, q, s, srcQ, srcS, dstQ, dstS, ends,
                                         groups, index, w.rank, w.slots, w.local, w.width / 4);
    }
#endif
}
}  // namespace liquid256

extern "C" void liquid_map(void* stream, uint8_t* base, int32_t* ends, int64_t* groups,
                           int32_t* index, int32_t* expert, int32_t* stats,
                           uint32_t* localQ, float* localS, uint32_t* dstQ, float* dstS,
                           int rank, int slots, int width, int local, int capacitySlots, int merged LIQUID_TRACE_HOST_PARAM)
{
    liquid256::Wire w{rank, slots, width, local, capacitySlots, merged};
    liquid256::LiquidMap<<<liquid256::blocks, nullptr, stream>>>(
        base, ends, groups, index, expert, stats, localQ, localS, dstQ, dstS, w LIQUID_TRACE_ARG);
}

extern "C" void liquid_move(void* stream, uint8_t* base, uint32_t* srcQ, float* srcS, uint32_t* dstQ,
                            float* dstS, int32_t* ends, int64_t* groups, int32_t* index,
                            int rank, int slots, int width, int local, int capacitySlots, int phase LIQUID_TRACE_HOST_PARAM)
{
    liquid256::Wire w{rank, slots, width, local, capacitySlots};
    liquid256::LiquidMove<<<liquid256::blocks, nullptr, stream>>>(
        base, srcQ, srcS, dstQ, dstS, ends, groups, index, w, phase LIQUID_TRACE_ARG);
}

#ifdef DEEPEP_LIQUID_STATIC
namespace liquid256 {
#ifdef __DAV_C310_VEC__
// BuildMap orders rows by (expert, source, slot). At an arbitrary cut,
// earlier sources have finished this expert, later ones have not started
// it, and the source at the boundary has an exact packed offset.
__aicore__ inline int ReturnPrefix(__gm__ int32_t* prefix, __gm__ int32_t* expertIds,
    __gm__ int32_t* destinations, int first, int begin, int peer, int slots, int end, bool merged)
{
    if (!end) return 0;
    const int last = destinations[end - 1] & routeMask;
    const int source = last / slots;
    if (peer == source) return last % slots + 1;
    const int expert = expertIds[end - 1];
    if (expert == 0) {
        const int count = ReadGmBypassDCache(prefix + begin) - first;
        const int head = count < firstRowsPerSource ? count : firstRowsPerSource;
        if (last % slots < firstRowsPerSource) {
            if (merged && source == begin / 24) return 0;
            return peer < source ? head : 0;
        }
        return peer < source ? count : head;
    }
    const int cut = begin + expert + (peer < source);
    return cut ? ReadGmBypassDCache(prefix + cut - 1) - first : 0;
}

// Each peer has one QP0 owner. Post RO writes as soon as their data are
// available. The final SO write publishes the epoch and requests a CQE
// covering all earlier data on this queue, including the MIX handoff.
inline constexpr aclshmemx_udma_op_config_t streamData{0U, 0U, 0U, ACLSHMEMX_UDMA_ODR_RO};
struct SendWindow {
    __gm__ aclshmemi_udma_wq_ctx_t* context;
    __gm__ aclshmemi_udma_queue_state_t* state;
    __gm__ aclshmemi_ubmem_info_t* memory;
    bool active;
    uint32_t next;
    // Up to 24 expert ranges, two scale ranges and two ordered epochs.
    static constexpr uint32_t reserve = 32;

    __aicore__ inline void Open(int peer)
    {
        constexpr auto qp = MegaMoeUrma::kCommunicationQp;
        auto* table = aclshmemi_udma_qp_info_fetch();
        const uint32_t slot = aclshmemi_udma_compute_slot(peer, static_cast<uint32_t>(-1));
        context = aclshmemi_udma_get_qp_ctx(table, slot, qp);
        memory = aclshmemi_udma_get_mem_info(table, slot, qp);
        state = reinterpret_cast<__gm__ aclshmemi_udma_queue_state_t*>(context->state_addr);
        active = context->depth == shm::UDMA_SQ_BASKBLK_CNT && aclshmemi_udma_sq_has_credit(state, reserve);
        next = state->sq_head;
    }

    __aicore__ inline void Push(__gm__ uint8_t* base, int offset, __gm__ uint8_t* data,
                                int bytes, int peer, bool defer = false)
    {
        if (!bytes) return;
        if (!active) {
            // Use normal SHMEM completions under pressure or with another queue layout.
            MegaMoeUrma::Put(base, offset, data, bytes, peer);
            return;
        }
        auto* device = aclshmemi_get_state();
        aclshmemi_udma_addr_ctx_t addressing{reinterpret_cast<uint64_t>(device->heap_base), memory->addr};
        constexpr auto write = aclshmemi_udma_opcode_t::UDMA_OP_WRITE;
        static_assert(get_wqe_bb_cnt<write>() == 1);
        aclshmemi_udma_fill_post_send_wqe<uint8_t, write, streamData>(context, memory,
            base + offset, data, next, context->wqe_size, bytes, {}, addressing);
        ++next;
        if (!defer) aclshmemi_udma_post_send_update_info(next, context, state);
    }
};

struct ReturnPeer {
    SendWindow window;
    int peer;
    int begin;
    int first;
    int sent;
    __gm__ int32_t* prefix;

    __aicore__ inline void Init(__gm__ uint8_t* base, Wire w, int owner)
    {
        peer = MegaMoeUrma::PeerForOwner(w.rank, owner);
        window.Open(peer);
        begin = w.rank * w.local;
        if (w.merged) {
            prefix = reinterpret_cast<__gm__ int32_t*>(base + w.MetaOffset(peer, w.rank)) + 8 - begin;
        } else {
            prefix = reinterpret_cast<__gm__ int32_t*>(base + 4096) + peer * w.Experts();
        }
        first = begin ? ReadGmBypassDCache(prefix + begin - 1) : 0;
        sent = 0;
    }

    __aicore__ inline void Post(__gm__ uint8_t* base, Wire w, __gm__ int8_t* codes,
                               int limit, bool defer = false)
    {
        if (limit <= sent) return;
        const int src = peer * w.slots + sent;
        const int dst = first + sent;
        const int bytes = returnRowBytes(w.width);
        // Only the legacy INT8 format sends a separate scale packet.
        window.Push(base, w.Return() + dst * bytes,
            reinterpret_cast<__gm__ uint8_t*>(codes + src * bytes), (limit - sent) * bytes, peer, defer && !orderedReturn);
        sent = limit;
    }
};

// The last FC2 stripe is produced by all AIVs. Read the peer's packet
// header before the barrier: a later dispatch may use a different stride.
__aicore__ inline int PrepareLastReturn(ReturnPeer& sender, Wire w, int owner, __gm__ uint8_t* base,
    __gm__ int32_t* dot, __gm__ float* channels, __gm__ float* rowScales, __gm__ int32_t* expertIds,
    __gm__ int64_t* groups, __gm__ int32_t* destinations, __gm__ int8_t* codes, __gm__ float* scales
    LIQUID_TRACE_PARAM)
{
    int total = 0;
    {
        LIQUID_TRACE_SCOPE(TraceStage::ReturnQuant, owner);
        const bool stream = gmm::ExpertStream(groups, w.local, w.merged);
        if (stream) {
            if (owner < 15) sender.peer = MegaMoeUrma::PeerForOwner(w.rank, owner);
            LIQUID_TRACE_MARK(2);
            return 0;
        }
        const int first = gmm::WaveEnd(groups, w.local, gmm::parts - 2).row;
        if (owner < 15) {
            sender.Init(base, w, owner);
            total = ReadGmBypassDCache(sender.prefix + sender.begin + w.local - 1) - sender.first;
            sender.sent = ReturnPrefix(sender.prefix, expertIds, destinations, sender.first,
                                       sender.begin, sender.peer, w.slots, first, w.merged);
        }
        row_quant::ReturnRowsPipelined(dot, channels, rowScales, expertIds, codes, scales,
            destinations, first, groups[w.local - 1], w.width, GetBlockIdx(), GetBlockNum(), -1);
        LIQUID_TRACE_MARK(2);
        SetFlag<HardEvent::S_MTE3>(6);
        WaitFlag<HardEvent::S_MTE3>(6);
        asc_sync_inter_arrive(PIPE_MTE3, 0);
        asc_sync_inter_wait(PIPE_S, 0);
    }
    return total;
}
#endif

extern "C" __schedmode__(1) __global__ __aicore__ void LiquidReturn(
    __gm__ uint8_t* base, __gm__ int32_t* dot, __gm__ float* channels, __gm__ float* rowScales,
    __gm__ int32_t* expertIds, __gm__ int64_t* groups, __gm__ int32_t* destinations,
    __gm__ int8_t* codes, __gm__ float* scales, Wire w LIQUID_TRACE_PARAM)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C310_VEC__
    InitSocState();
    const int owner = GetBlockIdx();
    ReturnPeer sender;
    const int total = PrepareLastReturn(sender, w, owner, base, dot, channels, rowScales,
                                        expertIds, groups, destinations, codes, scales LIQUID_TRACE_ARG);
    if (owner < 15) {
        LIQUID_TRACE_SCOPE(TraceStage::Return, owner);
        const uint64_t sequence = ReadGmBypassDCache(LocalEpoch(base, sender.peer));
        // The final SO completion releases all contributions on this peer.
        sender.Post(base, w, codes, total, true);
        if constexpr (!orderedReturn) {
            const int offset = w.Return() + w.slots * w.width + sender.first * 4;
            auto* ratio = reinterpret_cast<__gm__ uint8_t*>(scales + sender.peer * w.slots);
            sender.window.Push(base, offset, ratio, total * 4, sender.peer);
        }
        PublishEpoch(base, w.rank, sender.peer, returnSignal);
        LIQUID_TRACE_MARK(2);
        MegaMoeUrma::Quiet(sender.peer);
        LIQUID_TRACE_MARK(3);
        MegaMoeUrma::WaitStartAtLeast(base + sender.peer * signalStride + returnSignal, sequence);
    }
#endif
}

extern "C" void liquid_return(void* stream, uint8_t* base, int32_t* dot, float* channels, float* rowScales,
    int32_t* expertIds, int64_t* groups, int32_t* destinations, int8_t* codes, float* scales,
    int rank, int slots, int width, int local, int capacitySlots, int merged LIQUID_TRACE_HOST_PARAM)
{
    Wire w{rank, slots, width, local, capacitySlots, merged};
    LiquidReturn<<<blocks, nullptr, stream>>>(
        base, dot, channels, rowScales, expertIds, groups, destinations, codes, scales, w LIQUID_TRACE_ARG);
}

// Read the return inbox directly. One queue entry holds a token's valid
// contributions in original TopK order; local experts bypass the wire.
struct ReturnRows {
    __gm__ int8_t* remoteQ;
    __gm__ float* remoteScale;
    __gm__ int8_t* localQ;
    __gm__ float* localScale;
    __gm__ int32_t* inverse;
    __gm__ float* weights;
    int begin;
    int end;
    int valid;
    int localOffset;
    int width;
    int column;
    int length;
};

// A queue entry holds eight Q rows, eight independently fetched FP32
// scales (one 32-byte block each) and a contiguous row of TopK weights.
constexpr int metaBytes = 9 * 32;

__aicore__ inline int FetchContributions(const ReturnRows& src, int token, LocalTensor<int8_t> codes,
    int first, int last, __ubuf__ const int32_t* rows)
{
    auto meta = codes[8 * src.length].ReinterpretCast<float>();
    GlobalTensor<float> weights;
    weights.SetGlobalBuffer(src.weights + token * 8);
    DataCopy(meta[64], weights, 8);
    int active = 0;
    for (int s = first; s < last; ++s) {
        const int j = rows ? rows[s] : src.inverse[token * 8 + s];
        if (j >= src.valid) continue;
        const bool local = j >= src.begin && j < src.end;
        const int row = local ? j + src.localOffset : j;
        GlobalTensor<int8_t> data;
        GlobalTensor<float> scale;
        data.SetGlobalBuffer((local ? src.localQ : src.remoteQ) + row * src.width + src.column);
        scale.SetGlobalBuffer((local ? src.localScale : src.remoteScale) + row);
        // Packed return codes are consumed once per slot.
        if (rows) data.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        DataCopy(codes[s * src.length], data, src.length);
        DataCopyPad(meta[s * 8], scale, {1U, 4U, 0U, 0U, 0U}, {false, 0U, 0U, 0.0f});
        active |= 1 << s;
    }
    return active;
}

__aicore__ inline int LoadContributions(const ReturnRows& src, int token, TQue<QuePosition::VECIN, 2>& inputs)
{
    auto codes = inputs.AllocTensor<int8_t>();
    const int active = FetchContributions(src, token, codes, 0, 8, nullptr);
    inputs.EnQue(codes);
    return active;
}

#ifdef __DAV_C310_VEC__
// Load each slot's scale and weight once for all channel vectors. BF16
// rounding precedes weighting, so these two multipliers stay separate.
template <bool masked, int first = 0, int last = 8>
__simd_vf__ inline void CombineRow(__ubuf__ int8_t* codes, __ubuf__ bfloat16_t* dst, int active, int width,
                                 __ubuf__ float* partial = nullptr)
{
    using namespace AscendC::Reg;
    auto mask = CreateMask<float, MaskPattern::ALL>();
    auto* meta = reinterpret_cast<__ubuf__ float*>(codes + 8 * width);
    RegTensor<float> scales[8], weights[8];
#pragma unroll
    for (int s = first; s < last; ++s) {
        if (masked && !(active & (1 << s))) continue;
        LoadAlign<float, LoadDist::DIST_BRC_B32>(scales[s], meta + s * 8);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(weights[s], meta + 64 + s);
    }
    // Flip the sign bit in each zero-extended byte. The FP32 mantissa
    // then represents 2^23 + 128 + signed_code exactly.
    RegTensor<uint32_t> exponent;
    Duplicate(exponent, 0x4b000080U);
    for (uint16_t v = 0; v < width / 64; ++v) {
        RegTensor<float> sum;
        if constexpr (first == 0) Duplicate(sum, 0.0f);
        else LoadAlign(sum, partial + v * 64);
#pragma unroll
        for (int s = first; s < last; ++s) {
            if (masked && !(active & (1 << s))) continue;
            RegTensor<int8_t> packed;
            RegTensor<uint32_t> decoded;
            RegTensor<float> value;
            LoadAlign<int8_t, LoadDist::DIST_UNPACK4_B8>(packed, codes + s * width + v * 64);
            Xor(decoded, reinterpret_cast<RegTensor<uint32_t>&>(packed), exponent, mask);
            Adds(value, reinterpret_cast<RegTensor<float>&>(decoded), -8388736.0f, mask);
            Mul(value, value, scales[s], mask);
            row_quant::RoundBF16(value, mask);
            Mul(value, value, weights[s], mask);
            Add(sum, sum, value, mask);
        }
        if constexpr (last == 8) {
            RegTensor<bfloat16_t> rounded;
            Cast<bfloat16_t, float, row_quant::toBf16>(rounded, sum, mask);
            StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(dst + v * 64, rounded, mask);
        } else {
            StoreAlign(partial + v * 64, sum, mask);
        }
    }
}
#endif

#ifdef __DAV_C310_VEC__
// The wire carries one raw BF16 row per expert hit. Apply the router
// weights at the source, where their input order is already available.
// Round each peer's FP32 partial exactly once before the ordered fold.
template <bool distinct>
__simd_vf__ inline void FoldOrdered(__ubuf__ bfloat16_t* rows, __ubuf__ float* weights,
    __ubuf__ bfloat16_t* output, uint32_t permutation, uint32_t groupEnds, int hits, int width, int column, int strideBytes)
{
    using namespace AscendC::Reg;
    auto mask = CreateMask<float, MaskPattern::ALL>();
    RegTensor<float> factors[8];
#pragma unroll
    for (int s = 0; s < 8; ++s) {
        const int slot = (permutation >> (3 * s)) & 7;
        LoadAlign<float, LoadDist::DIST_BRC_B32>(factors[s], weights + slot);
    }
    for (uint16_t v = 0; v < width / 64; ++v) {
        RegTensor<float> sum, partial;
        Duplicate(sum, 0.0f);
        Duplicate(partial, 0.0f);
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            if (!distinct && s >= hits) continue;
            RegTensor<bfloat16_t> data;
            RegTensor<float> value;
            if constexpr (groupReturn) {
                const int group = column / 64 + v;
                auto* block = reinterpret_cast<__ubuf__ int8_t*>(rows) + s * strideBytes;
                RegTensor<int8_t> packed;
                RegTensor<uint32_t> decoded, exponent;
                RegTensor<float> scale;
                Duplicate(exponent, 0x4b000080U);
                LoadAlign<int8_t, LoadDist::DIST_UNPACK4_B8>(packed, block + group * 64);
                LoadAlign<float, LoadDist::DIST_BRC_B32>(scale, reinterpret_cast<__ubuf__ float*>(block + strideBytes - returnScaleBytes) + group);
                Xor(decoded, reinterpret_cast<RegTensor<uint32_t>&>(packed), exponent, mask);
                Adds(value, reinterpret_cast<RegTensor<float>&>(decoded), -8388736.0f, mask);
                Mul(value, value, scale, mask);
                row_quant::RoundBF16(value, mask);
            } else {
                LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(data, rows + s * width + v * 64);
                Cast<float, bfloat16_t, row_quant::fromBf16>(value, data, mask);
            }
            Mul(value, value, factors[s], mask);
            if constexpr (distinct) {
                row_quant::RoundBF16(value, mask);
                Add(sum, sum, value, mask);
                continue;
            }
            Add(partial, partial, value, mask);
            if (groupEnds & (1U << s)) {
                row_quant::RoundBF16(partial, mask);
                Add(sum, sum, partial, mask);
                Duplicate(partial, 0.0f);
            }
        }
        RegTensor<bfloat16_t> result;
        Cast<bfloat16_t, float, row_quant::toBf16>(result, sum, mask);
        StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(output + v * 64, result, mask);
    }
}

__aicore__ inline void CombineOrdered(__gm__ uint8_t* base, __gm__ int8_t* localData,
    __gm__ int32_t* inverse, __gm__ int32_t* ends, __gm__ float* weights,
    __gm__ bfloat16_t* y, __gm__ int32_t* ids, Wire w LIQUID_TRACE_PARAM)
{
    const int owner = GetBlockIdx();
    const int tokens = w.slots / 8;
    const int shards = tokens < blocks / 8 ? 8 : (tokens < blocks ? blocks / tokens : 1);
    const int shard = owner % shards;
    const int first = owner / shards;
    if (first >= tokens) return;
    const int stride = blocks / shards;
    const int vectors = w.width / 64;
    const int column = (shard * vectors / shards) * 64;
    const int width = ((shard + 1) * vectors / shards) * 64 - column;
    const int begin = w.rank ? ends[w.rank * w.local - 1] : 0;
    const int localOffset = w.rank * w.slots - begin;
    GlobalTensor<bfloat16_t> dst, remote, local;
    GlobalTensor<int32_t> expert, inverseRow;
    GlobalTensor<float> prob;
    dst.SetGlobalBuffer(y);
    remote.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(base + w.Return()));
    local.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(localData));
    expert.SetGlobalBuffer(ids);
    inverseRow.SetGlobalBuffer(inverse);
    prob.SetGlobalBuffer(weights);
    // One strided burst per metadata array, independent of row DMA.
    constexpr int maxTokens = (maxSlots / 8 + blocks - 1) / blocks;
    constexpr int mapBytes = maxTokens * 8 * sizeof(int32_t);
    constexpr int bankBytes = 9 * 4096 * sizeof(bfloat16_t);
    static_assert(2 * bankBytes + 3 * mapBytes + 16 * 32 <= 248 * 1024);
    const int count = (tokens - first + stride - 1) / stride;
    const DataCopyParams plan{static_cast<uint16_t>(count), 1, static_cast<uint16_t>(stride - 1), 0};
    LocalTensor<int32_t> keys(TPosition::VECCALC, 0, maxTokens * 8);
    LocalTensor<int32_t> indices(TPosition::VECCALC, mapBytes, maxTokens * 8);
    LocalTensor<float> factors(TPosition::VECCALC, 2 * mapBytes, maxTokens * 8);
    constexpr int epochStride = 32 / sizeof(uint64_t);
    LocalTensor<uint64_t> epochs(TPosition::VECCALC, 3 * mapBytes, 16 * epochStride);
    if (w.merged) {
        GlobalTensor<uint64_t> current;
        current.SetGlobalBuffer(LocalEpoch(base, 0));
        const DataCopyParams epochPlan{16, 1, 3, 0};
        DataCopy(epochs, current, epochPlan);
    } else {
        DataCopy(keys, expert[first * 8], plan);
    }
    DataCopy(indices, inverseRow[first * 8], plan);
    DataCopy(factors, prob[first * 8], plan);
    SetFlag<HardEvent::MTE2_S>(7);
    WaitFlag<HardEvent::MTE2_S>(7);
    remote.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    local.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    for (int b = 0; b < 2; ++b) {
        SetFlag<HardEvent::V_MTE2>(b);
        SetFlag<HardEvent::MTE3_V>(b);
    }
    uint32_t acquired = 1U << w.rank;
#ifdef DEEPEP_LIQUID_TRACE
    int waits = 0;
    auto* record = trace + (static_cast<int>(TraceStage::Combine) * TraceSpan::lanes + owner) * TraceSpan::words;
#endif
    for (int j = 0; j < count; ++j) {
        const int token = first + j * stride;
        const int bank = j % 2;
        const int addr = 3 * mapBytes + 16 * 32 + bank * bankBytes;
        const int rowWords = returnRowBytes(w.width) / 2;
        const int words = groupReturn ? rowWords : width;
        const int offset = groupReturn ? 0 : column;
        LocalTensor<bfloat16_t> data(TPosition::VECCALC, addr, 8 * words);
        LocalTensor<bfloat16_t> result(TPosition::VECCALC, addr + 16 * words, width);
        WaitFlag<HardEvent::V_MTE2>(bank);
        int order[8];
        int hits = 8;
        if (!w.merged) {
            hits = 0;
            for (int s = 0; s < 8; ++s) {
                const int e = keys.GetValue(j * 8 + s);
                if (static_cast<unsigned>(e) >= w.Experts()) continue;
                const int key = 8 * e + s;
                int i = hits++;
                while (i && order[i - 1] > key) {
                    order[i] = order[i - 1];
                    --i;
                }
                order[i] = key;
            }
        }
        // Acquire only the sources touched by this token. Each bit is
        // retired once per lane, and the FP32 fold retains its fixed order.
        if (w.merged) {
            uint32_t needed = 0;
#pragma unroll
            for (int i = 0; i < 8; ++i) needed |= 1U << ((indices.GetValue(j * 8 + i) >> 19) & 31);
            uint32_t missing = (needed & 0xffffU) & ~acquired;
            if (missing) {
#ifdef DEEPEP_LIQUID_TRACE
                const int pos = 16 + 3 * waits++;
                asc_store_dev(record + pos, static_cast<int64_t>(missing));
                asc_store_dev(record + pos + 1, asc_get_system_cycle());
#endif
                acquired |= missing;
                while (missing) {
                    const int peer = GetBitCount<1>((missing & -missing) - 1);
                    MegaMoeUrma::WaitStartAtLeast(base + peer * signalStride + returnSignal,
                                                 epochs.GetValue(peer * epochStride));
                    missing &= missing - 1;
                }
                SetFlag<HardEvent::S_MTE2>(7);
                WaitFlag<HardEvent::S_MTE2>(7);
#ifdef DEEPEP_LIQUID_TRACE
                asc_store_dev(record + pos + 2, asc_get_system_cycle());
#endif
            }
        }
        uint32_t permutation = 0, groupEnds = 0;
        for (int i = 0; i < hits; ++i) {
            int slot, row, peer;
            if (w.merged) {
                const int packed = indices.GetValue(j * 8 + i);
                peer = (packed >> 19) & 31;
                if (peer >= 16) {
                    hits = i;
                    break;
                }
                row = packed & routeMask;
                slot = (packed >> 16) & 7;
                groupEnds |= ((packed >> 24) & 1U) << i;
            } else {
                slot = order[i] & 7;
                peer = order[i] / (8 * w.local);
                row = indices.GetValue(j * 8 + slot);
                if (i + 1 == hits || order[i + 1] / (8 * w.local) != peer) groupEnds |= 1U << i;
            }
            permutation |= static_cast<uint32_t>(slot) << (3 * i);
            if (peer == w.rank)
                DataCopy(data[i * words], local[(row + localOffset) * rowWords + offset], words);
            else
                DataCopy(data[i * words], remote[row * rowWords + offset], words);
        }
        SetFlag<HardEvent::MTE2_V>(bank);
        WaitFlag<HardEvent::MTE2_V>(bank);
        WaitFlag<HardEvent::MTE3_V>(bank);
        auto* rows = reinterpret_cast<__ubuf__ bfloat16_t*>(data.GetPhyAddr());
        auto* probs = reinterpret_cast<__ubuf__ float*>(factors.GetPhyAddr()) + j * 8;
        auto* output = reinterpret_cast<__ubuf__ bfloat16_t*>(result.GetPhyAddr());
        if (groupEnds == 255)
            FoldOrdered<true>(rows, probs, output, permutation, groupEnds, hits, width, column, 2 * words);
        else
            FoldOrdered<false>(rows, probs, output, permutation, groupEnds, hits, width, column, 2 * words);
        SetFlag<HardEvent::V_MTE2>(bank);
        SetFlag<HardEvent::V_MTE3>(bank);
        WaitFlag<HardEvent::V_MTE3>(bank);
        DataCopy(dst[token * w.width + column], result, width);
        SetFlag<HardEvent::MTE3_V>(bank);
    }
#ifdef DEEPEP_LIQUID_TRACE
    asc_store_dev(record + 16 + 3 * waits, static_cast<int64_t>(0));
#endif
    for (int b = 0; b < 2; ++b) {
        WaitFlag<HardEvent::V_MTE2>(b);
        WaitFlag<HardEvent::MTE3_V>(b);
    }
}
#endif

// A prefix notification covers the first notifyEnd local experts. Reduce
// an available leading run of TopK entries in original order, keeping its
// FP32 sum in UB. Rows without a complete prefix use the one-pass path.
extern "C" __schedmode__(1) __global__ __aicore__ void LiquidCombineReturn(
    __gm__ uint8_t* base, __gm__ int32_t* dot, __gm__ float* channels, __gm__ float* rowScales,
    __gm__ int32_t* expertIds, __gm__ int64_t* groups, __gm__ int32_t* destinations,
    __gm__ int8_t* codes, __gm__ float* scales, __gm__ int32_t* inverse, __gm__ int32_t* ends,
    __gm__ float* weights, __gm__ bfloat16_t* y, __gm__ int32_t* ids, Wire w LIQUID_TRACE_PARAM)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C310_VEC__
    InitSocState();
    const int owner = GetBlockIdx();
    ReturnPeer sender;
    const int total = PrepareLastReturn(sender, w, owner, base, dot, channels, rowScales,
                                        expertIds, groups, destinations, codes, scales LIQUID_TRACE_ARG);
    if (owner < 15) {
        LIQUID_TRACE_SCOPE(TraceStage::Return, owner);
        if (!gmm::ExpertStream(groups, w.local, w.merged)) {
            const int previous = sender.sent;
            sender.Post(base, w, codes, total, true);
            if constexpr (!orderedReturn) {
                const int offset = w.Return() + w.slots * w.width + sender.first * 4;
                auto* ratio = reinterpret_cast<__gm__ uint8_t*>(scales + sender.peer * w.slots);
                const bool early = gmm::WaveEnd(groups, w.local, gmm::parts - 2).row >= groups[notifyEnd - 1];
                const int sentScales = early ? previous : 0;
                sender.window.Push(base, offset + 4 * sentScales, ratio + 4 * sentScales, 4 * (total - sentScales), sender.peer);
                if (!early) PublishEpoch(base, w.rank, sender.peer, prefixReady);
            }
            PublishEpoch(base, w.rank, sender.peer, returnSignal);
        }
        LIQUID_TRACE_MARK(2);
    }
    LIQUID_TRACE_SCOPE(TraceStage::Combine, owner);
#ifdef DEEPEP_LIQUID_TRACE
    asc_store_dev(timer.record + 48, static_cast<int64_t>(groupReturn ? 2 : bf16Return));
#endif
    PipeBarrier<PIPE_ALL>();
    if constexpr (orderedReturn) {
        LIQUID_TRACE_MARK(2);
        CombineOrdered(base, codes, inverse, ends, weights, y, ids, w LIQUID_TRACE_ARG);
        LIQUID_TRACE_MARK(3);
        // Empty peer edges still retire the epoch before the next dispatch.
        if (owner < 15) WaitSource(base, sender.peer, returnSignal);
#ifdef DEEPEP_LIQUID_TRACE
        asc_store_dev(timer.record + 49, static_cast<int64_t>(1));
#endif
        LIQUID_TRACE_MARK(7);
        if (owner < 15) MegaMoeUrma::Quiet(sender.peer);
        LIQUID_TRACE_MARK(8);
        return;
    }
    const int begin = w.rank ? ends[w.rank * w.local - 1] : 0;
    auto* inbox = base + w.Return();
    constexpr int width = 3840;
    ReturnRows src{reinterpret_cast<__gm__ int8_t*>(inbox),
                   reinterpret_cast<__gm__ float*>(inbox + w.slots * width),
                   codes, scales, inverse, weights, begin, ends[(w.rank + 1) * w.local - 1],
                   ends[w.Experts() - 1], w.rank * w.slots - begin, width, 0, width};
    // AIVs take strided tokens, including a partial last round. Keep
    // TopK at eight independently of the number of tokens per AIV.
    constexpr int maxTokens = (maxSlots / 8 + blocks - 1) / blocks;
    const int tokens = (w.slots / 8 + blocks - 1 - owner) / blocks;
    constexpr int mapBytes = maxTokens * 8 * sizeof(int32_t);
    constexpr int partials = 2 * mapBytes + 16 * 32;
    constexpr int arena = partials + maxTokens * width * sizeof(float);
    constexpr int bankBytes = 10 * width + 512;
    constexpr int banks = 2;
    static_assert(arena + banks * bankBytes <= 248 * 1024);
    GlobalTensor<bfloat16_t> dst;
    dst.SetGlobalBuffer(y);
    auto* partial = reinterpret_cast<__ubuf__ float*>(partials);
    LocalTensor<int32_t> targets(TPosition::VECCALC, 0, maxTokens * 8);
    LocalTensor<int32_t> positions(TPosition::VECCALC, mapBytes, maxTokens * 8);
    const int laneBegin = owner;
    constexpr int laneStride = blocks;
    // Each source owns one 128-byte signal slot. Cache the 32-byte
    // block containing its immutable local epoch alongside the row map.
    static_assert(signalStride == 128 && headSignal % 32 == 0);
    constexpr int epochStride = 32 / sizeof(uint64_t);
    LocalTensor<uint64_t> epochs(TPosition::VECCALC, 2 * mapBytes, 16 * epochStride);
    GlobalTensor<uint64_t> sequenceData;
    sequenceData.SetGlobalBuffer(LocalEpoch(base, 0));
    DataCopy(epochs, sequenceData, DataCopyParams{16, 1, signalStride / 32 - 1, 0});
    int cuts[maxTokens];
    uint32_t pending[maxTokens];
    {
        GlobalTensor<int32_t> experts, packed;
        experts.SetGlobalBuffer(ids + laneBegin * 8);
        packed.SetGlobalBuffer(inverse + laneBegin * 8);
        const DataCopyParams gather{static_cast<uint16_t>(tokens), 1, static_cast<uint16_t>(laneStride - 1), 0};
        DataCopy(targets, experts, gather);
        DataCopy(positions, packed, gather);
        SetFlag<HardEvent::MTE2_S>(7);
        WaitFlag<HardEvent::MTE2_S>(7);
        for (int i = 0; i < tokens; ++i) {
            bool ready = src.valid == w.slots;
            uint32_t peers = 0;
#pragma unroll
            for (int slot = 0; slot < 8; ++slot) {
                const uint32_t expert = targets.GetValue(i * 8 + slot);
                const bool late = expert < 384 && expert % 24 >= notifyEnd && expert / 24 != w.rank;
                if (late) peers |= 1U << (expert / 24);
                if (slot < prefixSlots && late) ready = false;
            }
            pending[i] = peers;
            cuts[i] = ready ? prefixSlots : 0;
        }
    }
    auto* rows = reinterpret_cast<__ubuf__ const int32_t*>(positions.GetPhyAddr());
    for (int b = 0; b < banks; ++b) {
        SetFlag<HardEvent::V_MTE2>(b);
        SetFlag<HardEvent::MTE3_V>(b);
    }
    int issued = 0;
#ifdef DEEPEP_LIQUID_TRACE
    asc_store_dev(timer.record + 9, static_cast<int64_t>(prefixSlots));
    int prefixRows = 0;
    for (int i = 0; i < tokens; ++i) prefixRows += cuts[i] != 0;
    asc_store_dev(timer.record + 10, static_cast<int64_t>(prefixRows));
#endif
    LIQUID_TRACE_MARK(2);
    if (owner < 15) WaitSource(base, sender.peer, prefixReady);
    SetFlag<HardEvent::S_MTE3>(6);
    WaitFlag<HardEvent::S_MTE3>(6);
    asc_sync_inter_arrive(PIPE_MTE3, 1);
    asc_sync_inter_wait(PIPE_S, 1);
    SetFlag<HardEvent::S_MTE2>(7);
    WaitFlag<HardEvent::S_MTE2>(7);
    LIQUID_TRACE_MARK(3);
    // Keep the original TopK arithmetic order. Complete rows covered by
    // the prefix before waiting for the other rows' actual remote writers.
    uint32_t checked = 0;
    uint32_t remaining = 0;
#ifdef DEEPEP_LIQUID_TRACE
    int waits = 0;
#endif
    for (int pass = 0; pass < 3; ++pass) {
        const bool phase = pass != 0;
        if (pass == 1) PipeBarrier<PIPE_V>();
        for (int step = 0; step < tokens; ++step) {
            int i = step;
            if (pass == 0 && !cuts[i]) continue;
            if (pass == 1 && pending[i]) {
                remaining |= 1U << i;
                continue;
            }
            if (pass == 2) {
                if (!remaining) break;
                // Reuse each acquired peer immediately. The lowest token
                // index wins ties. Arithmetic within a token never moves.
                int best = 9;
                uint32_t options = remaining;
                while (options) {
                    const int k = GetBitCount<1>((options & -options) - 1);
                    const int unseen = GetBitCount<1>(pending[k] & ~checked);
                    if (unseen < best) {
                        best = unseen;
                        i = k;
                    }
                    if (!best) break;
                    options &= options - 1;
                }
                remaining &= ~(1U << i);
            }
            const int cut = cuts[i];
            if (pass == 2 && (pending[i] & ~checked)) {
                uint32_t missing = pending[i] & ~checked;
#ifdef DEEPEP_LIQUID_TRACE
                const int pos = 16 + 3 * waits++;
                asc_store_dev(timer.record + pos, static_cast<int64_t>(missing));
                timer.mark(pos + 1);
#endif
                while (missing) {
                    const int peer = GetBitCount<1>((missing & -missing) - 1);
                    const uint64_t sequence = epochs.GetValue(peer * epochStride);
                    MegaMoeUrma::WaitStartAtLeast(base + peer * signalStride + returnSignal, sequence);
                    missing &= missing - 1;
                }
                SetFlag<HardEvent::S_MTE2>(0);
                WaitFlag<HardEvent::S_MTE2>(0);
                checked |= pending[i];
#ifdef DEEPEP_LIQUID_TRACE
                timer.mark(pos + 2);
#endif
            }
            const int token = laneBegin + i * laneStride;
            const int bank = issued++ % banks;
            const int addr = arena + bank * bankBytes;
            LocalTensor<int8_t> codes(TPosition::VECCALC, addr, 8 * width + metaBytes);
            LocalTensor<bfloat16_t> out(TPosition::VECCALC, addr + 8 * width + 512, width);
            WaitFlag<HardEvent::V_MTE2>(bank);
            const int current = FetchContributions(src, token, codes, phase ? cut : 0, phase ? 8 : cut, rows + i * 8);
            SetFlag<HardEvent::MTE2_V>(bank);
            WaitFlag<HardEvent::MTE2_V>(bank);
            auto* q = reinterpret_cast<__ubuf__ int8_t*>(codes.GetPhyAddr());
            auto* row = partial + i * width;
            if (!phase) {
                CombineRow<false, 0, prefixSlots>(q, nullptr, current, width, row);
                SetFlag<HardEvent::V_MTE2>(bank);
                continue;
            }
            WaitFlag<HardEvent::MTE3_V>(bank);
            auto* yRow = reinterpret_cast<__ubuf__ bfloat16_t*>(out.GetPhyAddr());
            if (cut) {
                CombineRow<false, prefixSlots, 8>(q, yRow, current, width, row);
            } else if (current == 255) {
                CombineRow<false>(q, yRow, current, width);
            } else {
                CombineRow<true>(q, yRow, current, width);
            }
            SetFlag<HardEvent::V_MTE2>(bank);
            SetFlag<HardEvent::V_MTE3>(bank);
            WaitFlag<HardEvent::V_MTE3>(bank);
            DataCopy(dst[token * w.width], out, width);
            SetFlag<HardEvent::MTE3_V>(bank);
        }
        LIQUID_TRACE_MARK(4 + pass);
    }
    for (int b = 0; b < banks; ++b) {
        WaitFlag<HardEvent::V_MTE2>(b);
        WaitFlag<HardEvent::MTE3_V>(b);
    }
    LIQUID_TRACE_MARK(7);
    // A peer with zero late rows must still retire its epoch before the
    // next graph replay can reuse the shared window.
    if (owner < 15 && !(checked & (1U << sender.peer))) WaitSource(base, sender.peer, returnSignal);
#ifdef DEEPEP_LIQUID_TRACE
    // A new routing pattern may have fewer waits than the previous replay.
    asc_store_dev(timer.record + 16 + 3 * waits, static_cast<int64_t>(0));
#endif
    LIQUID_TRACE_MARK(11);
    if (owner < 15) MegaMoeUrma::Quiet(sender.peer);
    LIQUID_TRACE_MARK(8);
#endif
}

extern "C" void liquid_combine_return(void* stream, uint8_t* base, int32_t* dot, float* channels, float* rowScales,
    int32_t* expertIds, int64_t* groups, int32_t* destinations, int8_t* codes, float* scales,
    int32_t* inverse, int32_t* ends, float* weights, bfloat16_t* y, int32_t* ids,
    int rank, int slots, int width, int local, int capacitySlots, int merged LIQUID_TRACE_HOST_PARAM)
{
    Wire w{rank, slots, width, local, capacitySlots, merged};
    LiquidCombineReturn<<<blocks, nullptr, stream>>>(
        base, dot, channels, rowScales, expertIds, groups, destinations, codes, scales, inverse, ends, weights, y, ids, w LIQUID_TRACE_ARG);
}

extern "C" __global__ __aicore__ void LiquidCombine(__gm__ uint8_t* base, __gm__ int8_t* localQ,
    __gm__ float* localScale, __gm__ int32_t* inverse, __gm__ int32_t* ends, __gm__ float* weights,
    __gm__ bfloat16_t* y, __gm__ int32_t* ids, Wire w LIQUID_TRACE_PARAM)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C310_VEC__
    LIQUID_TRACE_SCOPE(TraceStage::Combine, GetBlockIdx());
#ifdef DEEPEP_LIQUID_TRACE
    asc_store_dev(timer.record + 48, static_cast<int64_t>(groupReturn ? 2 : bf16Return));
#endif
    InitSocState();
    if constexpr (orderedReturn) {
        CombineOrdered(base, localQ, inverse, ends, weights, y, ids, w LIQUID_TRACE_ARG);
        return;
    }
    const int tokens = w.slots / 8;
    // For short batches, partition 64-channel vectors across AIVs. Each
    // shard owns a disjoint output interval and walks all eight slots.
    // Beyond eight shards the duplicated scale and weight loads dominate
    // the small column slices, especially for one or two tokens.
    const int shards = tokens < blocks / 8 ? 8 : (tokens < blocks ? blocks / tokens : 1);
    const int shard = GetBlockIdx() % shards;
    const int first = GetBlockIdx() / shards;
    if (first >= tokens) return;
    const int stride = GetBlockNum() / shards;
    const int vectors = w.width / 64;
    const int column = (shard * vectors / shards) * 64;
    const int width = ((shard + 1) * vectors / shards) * 64 - column;
    const int begin = w.rank ? ends[w.rank * w.local - 1] : 0;
    auto* inbox = base + w.Return();
    ReturnRows src{reinterpret_cast<__gm__ int8_t*>(inbox),
                   reinterpret_cast<__gm__ float*>(inbox + w.slots * w.width),
                   localQ, localScale, inverse, weights, begin, ends[(w.rank + 1) * w.local - 1],
                   ends[w.Experts() - 1], w.rank * w.slots - begin, w.width, column, width};
    TPipe pipe;
    TQue<QuePosition::VECIN, 2> inputs;
    TQue<QuePosition::VECOUT, 2> outputs;
    pipe.InitBuffer(inputs, 2, 8 * width + metaBytes);
    pipe.InitBuffer(outputs, 2, width * sizeof(bfloat16_t));
    GlobalTensor<bfloat16_t> dst;
    dst.SetGlobalBuffer(y);
    int active = LoadContributions(src, first, inputs);
    for (int token = first; token < tokens; token += stride) {
        const int current = active;
        if (token + stride < tokens) active = LoadContributions(src, token + stride, inputs);
        auto codes = inputs.DeQue<int8_t>();
        auto out = outputs.AllocTensor<bfloat16_t>();
        auto* q = reinterpret_cast<__ubuf__ int8_t*>(codes.GetPhyAddr());
        auto* yRow = reinterpret_cast<__ubuf__ bfloat16_t*>(out.GetPhyAddr());
        if (current == 255) CombineRow<false>(q, yRow, current, width);
        else CombineRow<true>(q, yRow, current, width);
        inputs.FreeTensor(codes);
        outputs.EnQue(out);
        auto ready = outputs.DeQue<bfloat16_t>();
        DataCopy(dst[token * w.width + column], ready, width);
        outputs.FreeTensor(ready);
    }
#endif
}
}  // namespace liquid256

extern "C" void liquid_combine(void* stream, uint8_t* base, int8_t* localQ, float* localScale,
    int32_t* inverse, int32_t* ends, float* weights, bfloat16_t* y, int32_t* ids, int rank, int slots, int width, int local,
    int capacitySlots LIQUID_TRACE_HOST_PARAM)
{
    liquid256::Wire w{rank, slots, width, local, capacitySlots};
    liquid256::LiquidCombine<<<liquid256::blocks, nullptr, stream>>>(
        base, localQ, localScale, inverse, ends, weights, y, ids, w LIQUID_TRACE_ARG);
}
#endif

#ifdef DEEPEP_LIQUID_STATIC
namespace liquid256::gmm {
// Short batches already have expert-ordered activations from BuildMap.
// Both vector lanes expand each weight tile. Between projections AIV1
// quantizes the activation while AIV0 primes its half of the FC2 ring.
template <uint32_t width, uint32_t hidden, uint32_t banks>
__schedmode__(1) __global__ __aicore__ void LiquidShortMix(
    __gm__ int8_t* x, __gm__ uint8_t* packed, __gm__ uint8_t* params, __gm__ int64_t* ends,
    __gm__ int32_t* dot, __gm__ float* channels, __gm__ float* rowScales, __gm__ int32_t* expertIds,
    __gm__ float* smooth, __gm__ int8_t* codes, __gm__ float* scales, __gm__ int32_t* completion,
    __gm__ uint8_t* down, __gm__ uint8_t* downParams, __gm__ float* downChannels,
    __gm__ int8_t* txQ, __gm__ float* txS, __gm__ int32_t* index, int experts LIQUID_TRACE_PARAM)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
#if defined(__DAV_C310_CUBE__) || defined(__DAV_C310_VEC__)
    asc_init();
    const uint32_t worker = get_block_idx();
    const int rows = ends[experts - 1];
    const Boundary last{experts, rows};
    Projection up{x, packed, params, 2 * hidden, width, width, worker};
    Projection reduce{codes, down, downParams, width, hidden, width, worker};
    uint32_t sequence = 0;
#ifdef __DAV_C310_VEC__
    if (worker == 0 && get_subblockid() == 1) AscendC::WriteGmBypassDCache(completion, 0);
#endif
    OpenRing<banks, false>();
    RunGmm<banks, Pass::Standalone>(up, ends, dot, experts, {0, 0}, last, 0,
                                     sequence LIQUID_TRACE_ARG, expertIds);
    CloseRing<banks, false>();
    AscendC::SyncAll<false>();
#ifdef __DAV_C310_VEC__
    if (get_subblockid() == 1) {
        LIQUID_TRACE_SCOPE(TraceStage::ActivationQuant, worker);
#ifdef DEEPEP_LIQUID_TRACE
        asc_store_dev(timer.record + 2, static_cast<int64_t>(1));
#endif
        row_quant::ProjectRows<Activation>(dot, channels, rowScales, expertIds, smooth, codes,
            scales, nullptr, 0, rows, hidden, worker, get_block_num(), width);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
        AscendC::AtomicAdd(completion, 1);
    }
#endif
    sequence = 0;
    OpenRing<banks, false>();
#ifdef __DAV_C310_CUBE__
#ifdef DEEPEP_LIQUID_TRACE
    auto* wait = trace + (static_cast<int>(TraceStage::Gmm2) * TraceSpan::lanes + worker) * TraceSpan::words;
    asc_store_dev(wait + 189, asc_get_system_cycle());
#endif
    while (AscendC::ReadGmBypassDCache(completion) < get_block_num()) {}
    AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(0);
    AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(0);
#endif
    RunGmm<banks, Pass::Standalone>(reduce, ends, dot, experts, {0, 0}, last, 0,
                                     sequence LIQUID_TRACE_ARG, expertIds);
    CloseRing<banks, false>();
    AscendC::SyncAll<false>();
#ifdef __DAV_C310_VEC__
    const int lane = 2 * worker + get_subblockid();
    LIQUID_TRACE_SCOPE(TraceStage::ReturnQuant, lane);
    row_quant::ProjectRows<Return>(dot, downChannels, scales, expertIds, nullptr, txQ, txS,
        index, 0, rows, width, lane, 2 * get_block_num());
#endif
#endif
}

#ifdef __DAV_C310_VEC__
// Use one reader per source for URMA GET. A queue
// has a single owner, shared with the subsequent Return to the same peer.
__aicore__ inline int ReadPeer(__gm__ uint8_t* base, Wire w, __gm__ int8_t* x,
                              int begin, int end, int peer)
{
    const int header = peer == w.rank ? w.SourceMeta(1) : w.MetaOffset(peer, w.rank);
    auto* packet = reinterpret_cast<__gm__ int32_t*>(base + header);
    const int rows = ReadGmBypassDCache(packet + 31) - ReadGmBypassDCache(packet + 7);
    if (!rows) return 0;
    auto* mail = w.Mailbox(base, peer);
    GlobalTensor<int32_t> source;
    source.SetGlobalBuffer(mail + peerPlan * w.slots);
    // One (destination row, raw token + local copy mask) pair per route.
    LocalTensor<int32_t> jobs(TPosition::VECCALC, 0, 2 * maxSlots);
    DataCopy(jobs, source, (rows * 2 + 7) / 8 * 8);
    SetFlag<HardEvent::MTE2_S>(4);
    WaitFlag<HardEvent::MTE2_S>(4);
    GlobalTensor<int8_t> target, input;
    target.SetGlobalBuffer(x);
    const int stripe = w.Inbox() + peer * w.slots * w.width;
    const bool remoteGet = peer != w.rank;
    if (!remoteGet) {
        auto* mapped = peer == w.rank ? base : reinterpret_cast<__gm__ uint8_t*>(aclshmem_ptr(base, peer));
        input.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(mapped + stripe));
        input.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    }
    constexpr int banks = 4;
    constexpr int width = 3840;
    LocalTensor<int8_t> data(TPosition::VECCALC, 32768, banks * width);
    for (int b = 0; b < banks; ++b) SetFlag<HardEvent::MTE3_MTE2>(b);
    int count = 0;
    int fanout = 0;
    for (int i = 0; i < rows; ++i) {
        const int row = jobs.GetValue(2 * i);
        if (row < begin) continue;
        if (row >= end) break;
        const int entry = jobs.GetValue(2 * i + 1);
        if (entry < 0) continue;
        const int token = entry & routeMask;
        const int bank = count % banks;
        if (remoteGet) {
            aclshmemx_udma_qp_get_nbi<uint8_t, PIPE_S, ACLSHMEMX_UDMA_OP_CONFIG_RO>(
                reinterpret_cast<__gm__ uint8_t*>(x) + row * width,
                base + stripe + token * width, nullptr, width, peer, MegaMoeUrma::kCommunicationQp, 0U);
        } else {
            WaitFlag<HardEvent::MTE3_MTE2>(bank);
            DataCopy(data[bank * width], input[token * width], width);
            SetFlag<HardEvent::MTE2_MTE3>(bank);
            WaitFlag<HardEvent::MTE2_MTE3>(bank);
            DataCopy(target[row * width], data[bank * width], width);
            SetFlag<HardEvent::MTE3_MTE2>(bank);
        }
        if (entry >> 16) {
            jobs.SetValue(fanout * 2, row);
            jobs.SetValue(fanout * 2 + 1, entry);
            ++fanout;
        }
        ++count;
    }
    for (int b = 0; b < banks; ++b) WaitFlag<HardEvent::MTE3_MTE2>(b);
    if (remoteGet && count) {
        MegaMoeUrma::Quiet(peer);
        SetFlag<HardEvent::S_MTE2>(4);
        WaitFlag<HardEvent::S_MTE2>(4);
        SetFlag<HardEvent::S_MTE3>(4);
        WaitFlag<HardEvent::S_MTE3>(4);
    }
    // Both transports fetch a multi-hit token once. Replicate locally
    // only after the producer has retired the write to the first row.
    for (int i = 0; i < fanout; ++i) {
        const int row = jobs.GetValue(2 * i);
        const int entry = jobs.GetValue(2 * i + 1);
        auto* destinations = mail + 3 * w.slots + 8 * (entry & routeMask);
        DataCopy(data, target[row * width], width);
        SetFlag<HardEvent::MTE2_MTE3>(4);
        WaitFlag<HardEvent::MTE2_MTE3>(4);
        for (int slot = 0, copies = entry >> 16; copies; ++slot, copies >>= 1) {
            if (copies & 1) {
                const int other = ReadGmBypassDCache(destinations + slot);
                DataCopy(target[other * width], data, width);
            }
        }
        SetFlag<HardEvent::MTE3_MTE2>(4);
        WaitFlag<HardEvent::MTE3_MTE2>(4);
    }
    return count;
}

// All AIV1 writers contribute rows to each AIC input. Fence the writes
// on MTE3 before releasing the paired Cube's MTE2.
// Turn one expert-ordered row interval into disjoint MTE2 reads. The
// 28 AIV1 lanes share the resulting GM rows across all FC1 column tiles.
__aicore__ inline void ReadRows(__gm__ uint8_t* base, Wire w, __gm__ int32_t* index, __gm__ int8_t* x,
                              int begin, int end, int worker, int group LIQUID_TRACE_PARAM)
{
    constexpr int stripe = 8;
    constexpr int banks = 4;
    constexpr int bankBytes = stripe * 3840;
    constexpr int batch = 4;
    constexpr int depth = 4;
    constexpr int planOffset = orderedReturn ? bankBytes * banks : batch * depth * 3840;
    // ActivateStripe keeps channel factors at 150 KiB between calls.
    constexpr int capacity = (150 * 1024 - planOffset - 128) / 4;
    static_assert(capacity >= 1080);
    if constexpr (!orderedReturn) index = w.Mailbox(base, 0) + 4 * w.slots;
    const int entries = end - begin;
    const bool cached = entries && entries <= capacity;
    GlobalTensor<int32_t> indices;
    indices.SetGlobalBuffer(index);
    LocalTensor<int32_t> plan(TPosition::VECCALC, planOffset, capacity);
#ifdef DEEPEP_LIQUID_TRACE
    auto* mark = trace + (static_cast<int>(TraceStage::Gather) * TraceSpan::lanes + worker) * TraceSpan::words + 100 + group * 4;
    asc_store_dev(mark, asc_get_system_cycle());
    int remoteRows = 0;
    int localRows = 0;
#endif
    if constexpr (useUdmaGet) {
        const int peer = worker < 15 ? MegaMoeUrma::PeerForOwner(w.rank, worker) : w.rank;
        const int count = worker < 16 ? ReadPeer(base, w, x, begin, end, peer) : 0;
#ifdef DEEPEP_LIQUID_TRACE
        asc_store_dev(mark + 1, asc_get_system_cycle());
        asc_store_dev(mark + 2, static_cast<int64_t>(peer == w.rank ? 0 : count));
        asc_store_dev(mark + 3, static_cast<int64_t>(peer == w.rank ? count : 0));
#endif
        return;
    }
    LocalTensor<uint64_t> addresses(TPosition::VECCALC, 150 * 1024 - 128, 16);
    if constexpr (!orderedReturn) {
        GlobalTensor<uint64_t> table;
        table.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(base + w.SourceMeta(0)));
        DataCopy(addresses, table, 16);
    }
    if (cached) {
        DataCopyPad(plan, indices[begin], {1U, static_cast<uint32_t>(entries * 4), 0U, 0U, 0U}, {false, 0U, 0U, 0});
    }
    SetFlag<HardEvent::MTE2_S>(4);
    GlobalTensor<int8_t> target;
    target.SetGlobalBuffer(x);
    WaitFlag<HardEvent::MTE2_S>(4);
    if constexpr (!orderedReturn) {
        LocalTensor<int8_t> storage(TPosition::VECCALC, 0, batch * depth * 3840);
        for (int b = 0; b < depth; ++b) SetFlag<HardEvent::MTE3_MTE2>(b);
        for (int first = begin + worker, step = 0; first < end; first += 28 * batch, ++step) {
            const int bank = step % depth;
            const int start = bank * batch * 3840;
            WaitFlag<HardEvent::MTE3_MTE2>(bank);
            for (int i = 0; i < batch && first + i * 28 < end; ++i) {
                const int row = first + i * 28;
                const uint32_t entry = cached ? plan.GetValue(row - begin) : ReadGmBypassDCache(index + row);
                if (entry == 0xffffffffU) continue;
                const int offset = entry & routeMask;
                const int peer = offset / w.slots;
                GlobalTensor<int8_t> in;
                in.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(addresses.GetValue(peer)) + offset * 3840);
                in.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
                DataCopy(storage[start + i * 3840], in, 3840);
#ifdef DEEPEP_LIQUID_TRACE
                if (peer == w.rank) ++localRows;
                else ++remoteRows;
#endif
            }
            SetFlag<HardEvent::MTE2_MTE3>(bank);
            WaitFlag<HardEvent::MTE2_MTE3>(bank);
            for (int i = 0; i < batch && first + i * 28 < end; ++i) {
                const int row = first + i * 28;
                const uint32_t entry = cached ? plan.GetValue(row - begin) : ReadGmBypassDCache(index + row);
                if (entry == 0xffffffffU) continue;
                auto data = storage[start + i * 3840];
                DataCopy(target[row * 3840], data, 3840);
                if (entry >> 16) {
                    const int offset = entry & routeMask;
                    auto* destinations = w.Mailbox(base, offset / w.slots) + 3 * w.slots + 8 * (offset % w.slots);
                    uint32_t copies = entry >> 16;
                    for (int slot = 0; copies; ++slot, copies >>= 1) {
                        if (copies & 1U) {
                            const int other = ReadGmBypassDCache(destinations + slot);
                            DataCopy(target[other * 3840], data, 3840);
                        }
                    }
                }
            }
            SetFlag<HardEvent::MTE3_MTE2>(bank);
        }
        for (int b = 0; b < depth; ++b) WaitFlag<HardEvent::MTE3_MTE2>(b);
    } else {
        for (int b = 0; b < banks; ++b) SetFlag<HardEvent::MTE3_MTE2>(b);
        int bank = 0;
        for (int first = begin + worker * stripe; first < end; first += 28 * stripe) {
            const int last = first + stripe < end ? first + stripe : end;
            for (int row = first; row < last;) {
                const int route = cached ? plan.GetValue(row - begin) : ReadGmBypassDCache(index + row);
                const int offset = route & routeMask;
                const int peer = offset / w.slots;
                const int run = (route & ~pullBit) >> routeBits;
                const int rows = run < last - row ? run : last - row;
                const int header = peer == w.rank ? w.SourceMeta(w.rank) : w.MetaOffset(peer, w.rank);
                const int origin = ReadGmBypassDCache(reinterpret_cast<__gm__ int32_t*>(base + header) + 7);
                auto* source = peer == w.rank ? base : reinterpret_cast<__gm__ uint8_t*>(aclshmem_ptr(base, peer));
                GlobalTensor<int8_t> in;
                in.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(source + w.Inbox() + (origin + offset) * w.width));
                in.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
                LocalTensor<int8_t> data(TPosition::VECCALC, bank * bankBytes, bankBytes);
                WaitFlag<HardEvent::MTE3_MTE2>(bank);
                DataCopy(data, in, rows * w.width);
                SetFlag<HardEvent::MTE2_MTE3>(bank);
                WaitFlag<HardEvent::MTE2_MTE3>(bank);
                DataCopy(target[row * w.width], data, rows * w.width);
                SetFlag<HardEvent::MTE3_MTE2>(bank);
                bank = (bank + 1) % banks;
#ifdef DEEPEP_LIQUID_TRACE
                if (peer == w.rank) localRows += rows;
                else remoteRows += rows;
#endif
                row += rows;
            }
        }
        for (int b = 0; b < banks; ++b) WaitFlag<HardEvent::MTE3_MTE2>(b);
    }
#ifdef DEEPEP_LIQUID_TRACE
    asc_store_dev(mark + 1, asc_get_system_cycle());
    asc_store_dev(mark + 2, static_cast<int64_t>(remoteRows));
    asc_store_dev(mark + 3, static_cast<int64_t>(localRows));
#endif
}

__aicore__ inline void PublishInput(int flag)
{
    asc_sync_inter_arrive(PIPE_MTE3, flag);
    asc_sync_inter_wait(PIPE_MTE3, flag);
    asc_sync_intra_arrive(PIPE_MTE3, flag);
}

// Projection epilogues read the scales on the scalar pipe and the dot
// products on MTE2. Both must follow the matching Cube completion.
template<bool ahead = false>
__aicore__ inline void WaitProjection(int flag)
{
    asc_sync_intra_wait(PIPE_MTE2, flag);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(7);
    if constexpr (!ahead) AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(7);
}

// Dispatch has retired inter-core slot 14 by the time the stream starts.
// The final pair uses all 28 finished weight lanes and 12 activation lanes.
constexpr int tailReady = 14;
constexpr int peerOwners = 16;
static_assert(tailLanes <= 28);
__aicore__ inline void QuantizeTail(__gm__ int64_t* ends, __gm__ int32_t* dot,
    __gm__ float* channels, __gm__ float* scales, __gm__ int32_t* expertIds,
    __gm__ int8_t* txQ, __gm__ float* txS, __gm__ int32_t* index, int width LIQUID_TRACE_PARAM)
{
    constexpr int last = streamExperts - 1;
    const int block = get_block_idx();
    const bool activationLane = get_subblockid() == 1;
    const int lane = activationLane ? get_block_num() + block - peerOwners : TailOrder(block);
    const int expert = lane < tailLanes ? last - 1 : last;
#ifdef DEEPEP_LIQUID_TRACE
    // AIV0 and AIV1 have disjoint words within the block's return record.
    auto* markers = trace + (static_cast<int>(TraceStage::ReturnQuant) * TraceSpan::lanes + blocks + block)
                            * TraceSpan::words + (activationLane ? 104 : 100);
    asc_store_dev(markers, asc_get_system_cycle());
#endif
    WaitProjection(activationLane ? downFlag + last % streamLead : tailFlag);
#ifdef DEEPEP_LIQUID_TRACE
    asc_store_dev(markers + 1, asc_get_system_cycle());
#endif
#ifdef DEEPEP_LIQUID_TRACE_DETAIL
    // The activation lanes have no E22 quantization of their own.
    auto* detail = Detail(trace, block) + returnOffset + (last - activationLane) * returnWords;
#endif
    row_quant::ReturnRowsPipelined<false, true>(dot, channels, scales, expertIds, txQ, txS,
        index, ends[expert - 1], ends[expert], width, lane < tailLanes ? lane : lane - tailLanes,
        lane < tailLanes ? tailLanes : blocks - peerOwners - tailLanes, expert LIQUID_SAMPLE_ARG(detail));
#ifdef DEEPEP_LIQUID_TRACE
    asc_store_dev(markers + 2, asc_get_system_cycle());
#endif
    asc_sync_inter_arrive(PIPE_MTE3, tailReady);
    asc_sync_inter_wait(PIPE_S, tailReady);
#ifdef DEEPEP_LIQUID_TRACE
    asc_store_dev(markers + 3, asc_get_system_cycle());
#endif
}

// Peer owners publish through E21 before waiting on the two writer groups.
// Their next write covers both E22 and E23 in packed order.
__aicore__ inline void StreamEpilogue(ReturnPeer& sender, Wire w, __gm__ uint8_t* base, __gm__ int8_t* x,
    __gm__ int64_t* ends, __gm__ int32_t* dot, __gm__ float* channels, __gm__ float* rowScales,
    __gm__ int32_t* expertIds, __gm__ float* smooth, __gm__ int8_t* codes, __gm__ float* scales,
    __gm__ int8_t* txQ, __gm__ float* txS, __gm__ int32_t* index, __gm__ float* downChannels LIQUID_TRACE_PARAM)
{
    const int worker = get_block_idx();
    const int peer = worker < 15 ? sender.peer : w.rank;
    auto* rowEnds = reinterpret_cast<__gm__ int32_t*>(base + 4096);
#ifdef DEEPEP_LIQUID_TRACE
    TraceSpan act(trace, TraceStage::ActivationQuant, worker);
    TraceSpan ret(trace, TraceStage::ReturnQuant, blocks + worker);
    asc_store_dev(ret.record + 108, static_cast<int64_t>(tailLanes));
    asc_store_dev(ret.record + 109, static_cast<int64_t>(tailStart));
#ifdef DEEPEP_LIQUID_TRACE_DETAIL
    asc_store_dev(ret.record + 110, static_cast<int64_t>(detailStride));
#endif
    asc_store_dev(act.record + 2, static_cast<int64_t>(streamExperts));
    asc_store_dev(act.record + 191, static_cast<int64_t>(12));
#endif
    // Read each remaining group ahead of the FC1 columns consuming it.
    // Only return traffic uses the peer queues.
    if (worker < peerOwners) asc_sync_inter_arrive(PIPE_MTE3, tailReady);
    int nextRead = 1;
    constexpr int startAt[readGroups] = {-1, 0, 1, 3, 7};
    for (int step = 0; step < streamExperts + streamLead; ++step) {
        if (nextRead < readGroups && step == startAt[nextRead]) {
            const int first = ends[readCuts[nextRead] - 1];
            const int end = ends[readCuts[nextRead + 1] - 1];
            ReadRows(base, w, index, x, first, end, worker, nextRead + 1 LIQUID_TRACE_ARG);
            // The GETs advanced QP0. Refresh its head before issuing Return writes.
            if (useUdmaGet && worker < 15) sender.window.Open(peer);
            const int flag = gatherFlag + nextRead;
            asc_sync_inter_arrive(PIPE_MTE3, flag);
            asc_sync_inter_wait(PIPE_MTE3, flag);
            asc_sync_intra_arrive(PIPE_MTE3, flag % 4);
            ++nextRead;
        }
        // Once activations are assigned to the other 12 lanes, a peer
        // owner can publish its empty arrival ahead of return processing.
        const int upcoming = step + 3;
        if (worker < peerOwners && upcoming >= streamLead && upcoming < streamExperts)
            asc_sync_inter_arrive(PIPE_MTE3, rowFlag + upcoming % rowDepth);
        if (step >= streamLead && worker < 16) {
            const int e = step - streamLead;
            if (e == streamExperts - 2) continue;
            const bool final = e == streamExperts - 1;
            const int mark = 3 + 4 * e;
#ifdef DEEPEP_LIQUID_TRACE
            ret.mark(mark);
#endif
            if (!final) WaitProjection(downFlag + e % streamLead);
#ifdef DEEPEP_LIQUID_TRACE
            ret.mark(mark + 1);
#endif
            const bool flush = (e & 1) == 0 || e >= streamExperts - 3;
            if (final) {
                asc_sync_inter_wait(PIPE_S, tailReady);
            } else {
                const int pos = e == 0 ? (peer == w.rank ? 0 : peer + (peer < w.rank)) : 16 * e + peer;
                const int begin = pos ? ReadGmBypassDCache(rowEnds + pos - 1) : 0;
                const int end = ReadGmBypassDCache(rowEnds + pos);
                row_quant::ReturnRowsPipelined<false, true>(dot, downChannels, scales, expertIds, txQ, txS,
                    index, begin, end, w.width, 0, 1, e
                    LIQUID_SAMPLE_ARG(Detail(trace, worker) + returnOffset + e * returnWords));
            }
            if (flush) {
#ifdef DEEPEP_LIQUID_TRACE_DETAIL
                if (!final) Tick(Detail(trace, worker) + returnOffset + e * returnWords + 3);
#endif
                SetFlag<HardEvent::MTE3_S>(6);
                WaitFlag<HardEvent::MTE3_S>(6);
            }
#ifdef DEEPEP_LIQUID_TRACE
            ret.mark(mark + 2);
#endif
            if (worker < 15 && flush) {
                const int limit = ReadGmBypassDCache(sender.prefix + sender.begin + e) - sender.first;
                const bool notify = (!orderedReturn && e + 1 == notifyEnd) || final;
                sender.Post(base, w, txQ, limit, notify);
                if (notify) {
                    if constexpr (!orderedReturn) {
                        const int offset = w.Return() + w.slots * w.width + sender.first * 4;
                        auto* ratio = reinterpret_cast<__gm__ uint8_t*>(txS + peer * w.slots);
                        const int prior = final ? ReadGmBypassDCache(sender.prefix + sender.begin + notifyEnd - 1) - sender.first : 0;
                        sender.window.Push(base, offset + 4 * prior, ratio + 4 * prior, (limit - prior) * 4, peer);
                    }
                    PublishEpoch(base, w.rank, peer, final ? returnSignal : prefixReady);
                    // The ordered notification advanced the SHMEM queue.
                    if (!final) sender.window.Open(peer);
                }
            }
#ifdef DEEPEP_LIQUID_TRACE
            if (worker < 15 && flush) ret.mark(mark + 3);
#endif
        }
        if (step < streamExperts) {
            const int mark = 3 + step * 3;
#ifdef DEEPEP_LIQUID_TRACE
            if (step < streamLead || worker >= 16) act.mark(mark);
#endif
            // The 15 remote owners plus the local return owner can advance
            // their QPs as soon as the matching FC2 expert has finished.
            const int firstWorker = step < streamLead ? 0 : 16;
            if (worker >= firstWorker) {
#ifdef DEEPEP_LIQUID_TRACE
                act.mark(mark + 1);
#endif
                const int begin = step ? ends[step - 1] : 0;
                row_quant::ActivateStripe(dot, channels, rowScales, smooth, codes, scales,
                    begin, ends[step], worker - firstWorker, get_block_num() - firstWorker, step,
                    upFlag + step % streamLead,
                    step + 1 < streamExperts && (step + 1 < streamLead || worker >= peerOwners)
                    LIQUID_SAMPLE_ARG(Detail(trace, worker) + activationOffset + step * activationWords));
            }
            const int flag = rowFlag + step % rowDepth;
            if (worker >= firstWorker) asc_sync_inter_arrive(PIPE_MTE3, flag);
            asc_sync_inter_wait(PIPE_MTE3, flag);
            if (DownColumn(step, worker) >= 0)
                asc_sync_intra_arrive(PIPE_MTE3, activationFlag + step % streamLead);
#ifdef DEEPEP_LIQUID_TRACE
            if (worker >= firstWorker) act.mark(mark + 2);
#endif
        }
    }
    if (worker >= peerOwners)
        QuantizeTail(ends, dot, downChannels, scales, expertIds, txQ, txS, index, w.width LIQUID_TRACE_ARG);
}
#endif

template <uint32_t banks>
__schedmode__(1) __global__ __aicore__ void LiquidGmmActivation(
    __gm__ int8_t* x, __gm__ uint8_t* packed, __gm__ uint8_t* params, __gm__ int64_t* ends,
    __gm__ int32_t* dot, __gm__ float* channels, __gm__ float* rowScales, __gm__ int32_t* expertIds,
    __gm__ float* smooth, __gm__ int8_t* codes, __gm__ float* scales,
    __gm__ uint8_t* base, __gm__ int32_t* prefix, __gm__ uint32_t* localQ, __gm__ float* localS,
    __gm__ int8_t* txQ, __gm__ float* txS, __gm__ int32_t* index, __gm__ uint8_t* down, __gm__ uint8_t* downParams,
    __gm__ float* downChannels, __gm__ int32_t* stats, Wire w LIQUID_TRACE_PARAM)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
#if defined(__DAV_C310_CUBE__) || defined(__DAV_C310_VEC__)
    asc_init();
    const int experts = w.local;
    const int n = w.local == 24 ? 2560 : 3072;
    const int k = w.width;
    const int worker = get_block_idx();
    const int workers = get_block_num();
    // AIV0 primes the first L1 weight tiles while AIV1 builds the row map.
    const bool fusedDispatch = w.merged;
    int localHead = 0;
#ifdef __DAV_C310_VEC__
    const bool projectionLane = get_subblockid() == 0;
#else
    constexpr bool projectionLane = true;
#endif
    if (projectionLane) {
        OpenRing<banks, true>();
        if (fusedDispatch && orderedReturn) {
            const int begin = w.rank * w.local;
            const int first = begin ? prefix[begin - 1] : 0;
            const int count = prefix[begin] - first;
            localHead = count < firstRowsPerSource ? count : firstRowsPerSource;
            if (localHead && worker >= firstUpLane) {
                const int column = worker - firstUpLane;
                Projection local{reinterpret_cast<__gm__ int8_t*>(localQ) + first * k, packed, params,
                                 static_cast<uint32_t>(n), static_cast<uint32_t>(k),
                                 static_cast<uint32_t>(k), static_cast<uint32_t>(column)};
                uint32_t pos = 0;
#ifdef DEEPEP_LIQUID_TRACE
                auto* mark = trace + (static_cast<int>(TraceStage::Map) * TraceSpan::lanes + 2 * worker)
                                       * TraceSpan::words;
#ifdef __DAV_C310_CUBE__
                mark += 12;
                auto* sample = mark + 1;
#else
                mark += 16;
                __gm__ int64_t* sample = nullptr;
#endif
                asc_store_dev(mark, asc_get_system_cycle());
                asc_store_dev(mark + 3, static_cast<int64_t>(localHead));
#endif
                IssueColumn<banks, true>(local, ends, dot, 0, column, 0, localHead, pos, 0, true
                                         LIQUID_SAMPLE_ARG(sample));
#ifdef __DAV_C310_VEC__
                FinishWeights<banks, true>(0, pos * 2);
#endif
                CloseRing<banks, true>();
#ifdef DEEPEP_LIQUID_TRACE
                asc_store_dev(mark + 2, asc_get_system_cycle());
#endif
                OpenRing<banks, true>();
            }
        }
    }
    if (fusedDispatch) {
        constexpr int prefixDone = 14;
        constexpr int mapDone = 15;
#ifdef __DAV_C310_VEC__
        const int vector = 2 * worker + get_subblockid();
        if (get_subblockid() == 1) {
            AscendC::InitSocState();
            int take = 0;
            if (!orderedReturn || worker < 15) {
                // Each peer supplies raw TopK. The receiver builds both directions of the map.
#ifdef DEEPEP_LIQUID_TRACE
                auto* markers = trace + (static_cast<int>(TraceStage::Map) * TraceSpan::lanes + vector) * TraceSpan::words;
                asc_store_dev(markers + 8, asc_get_system_cycle());
#endif
                if constexpr (orderedReturn) {
                    ReadHeader(base, w, MegaMoeUrma::PeerForOwner(w.rank, worker));
                } else {
                    if (worker < 16) {
                        take = MapSource(base, w, worker, prefixDone LIQUID_TRACE_ARG);
                    } else {
                        asc_sync_inter_arrive(PIPE_MTE3, prefixDone);
                        asc_sync_inter_arrive(PIPE_MTE3, mapDone);
                        // Combine alone needs this inverse. Build it in parallel
                        // with the other lanes' GETs and final row placement.
                        MapInverse(base, w, prefix, worker - 16);
                    }
                }
#ifdef DEEPEP_LIQUID_TRACE
                asc_store_dev(markers + 9, asc_get_system_cycle());
#endif
            }
            if constexpr (orderedReturn) {
                AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(6);
                AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(6);
                asc_sync_inter_arrive(PIPE_MTE3, prefixDone);
            }
            asc_sync_inter_wait(PIPE_S, prefixDone);
            auto* q = reinterpret_cast<__gm__ uint32_t*>(base + w.Inbox());
            auto* scale = reinterpret_cast<__gm__ float*>(base + w.Inbox() + 16 * w.slots * w.width);
            auto* summaries = reinterpret_cast<__gm__ int32_t*>(scale) + 8 - w.rank * w.local;
            LIQUID_TRACE_SCOPE(TraceStage::Map, vector);
            if constexpr (orderedReturn) {
                Simt::VF_CALL<BuildMap<false, 28>>(Simt::Dim3{threads}, summaries, prefix, ends,
                    index, expertIds, stats, w.rank, w.slots, w.local, q, scale + 32, localQ, localS,
                    reinterpret_cast<__gm__ uint32_t*>(x), rowScales, w.width, w.merged, worker);
            } else if (worker < 16) {
                auto* self = reinterpret_cast<__gm__ int32_t*>(base + w.SourceMeta(1)) + 8 - w.rank * w.local;
                Simt::VF_CALL<BuildMap<false, 16>>(Simt::Dim3{threads}, summaries, self, ends,
                    index, expertIds, stats, w.rank, w.slots, w.local, q, scale + 32, localQ, localS,
                    reinterpret_cast<__gm__ uint32_t*>(x), rowScales, w.width, w.merged, worker);
                StoreHead(base, w, worker, x, take LIQUID_TRACE_ARG);
            }
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(5);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(5);
            if (orderedReturn || worker < 16) asc_sync_inter_arrive(PIPE_MTE3, mapDone);
            if (!orderedReturn && worker >= 16) {
                MapInverse(base, w, prefix, worker - 4);
            }
        } else {
            asc_sync_inter_arrive(PIPE_MTE3, prefixDone);
            asc_sync_inter_arrive(PIPE_MTE3, headFlag);
            asc_sync_inter_arrive(PIPE_MTE3, mapDone);
            LIQUID_TRACE_SCOPE(TraceStage::Map, vector);
            constexpr uint32_t ahead = inputBanks<banks, true> - 1;
            const uint32_t column = (worker + rotation) % 28;
            const uint32_t first = column * (3840 / tile);
#ifdef DEEPEP_LIQUID_TRACE_DETAIL
            auto* detail = Detail(trace, worker);
#endif
            for (uint32_t i = 0; i < primedHalves + ahead; ++i) {
                LoadWeight<banks, true>(packed, params, first + i / 2, i, asc_load_l2_cache_mode::NOTALLOC_KEEP);
                if (i >= ahead) {
                    Produce<banks, true>(i - ahead LIQUID_SAMPLE_ARG(detail + i - ahead)
                        LIQUID_SAMPLE_ARG(column % 10 == 0 && i == ahead));
                }
            }
#ifdef DEEPEP_LIQUID_TRACE
            asc_store_dev(timer.record + 6, static_cast<int64_t>(primedHalves));
            if constexpr (!orderedReturn) timer.mark(23);
#endif
            asc_sync_inter_wait(PIPE_S, prefixDone);
        }
        asc_sync_inter_wait(PIPE_S, mapDone);
#ifdef DEEPEP_LIQUID_TRACE
        auto* readyMark = trace + (static_cast<int>(TraceStage::Map) * TraceSpan::lanes + vector) * TraceSpan::words;
        asc_store_dev(readyMark + 22, asc_get_system_cycle());
#endif
        if (get_subblockid() == 1) {
            asc_sync_intra_arrive(PIPE_S, mapDone);
            asc_sync_inter_arrive(PIPE_MTE3, prefixDone);
            LIQUID_TRACE_SCOPE(TraceStage::Gather, worker);
            auto* q = reinterpret_cast<__gm__ uint32_t*>(base + w.Inbox());
            auto* s = reinterpret_cast<__gm__ float*>(base + w.Inbox() + 16 * w.slots * w.width);
            const int ready = ExpertStream(ends, experts, w.merged) ? ends[0] : HeadRows(ends, experts);
            ReadRows(base, w, index, x, 0, ready, worker, 0 LIQUID_TRACE_ARG);
            PublishInput(headFlag);
        } else {
            asc_sync_inter_arrive(PIPE_MTE3, prefixDone);
            asc_sync_inter_wait(PIPE_MTE3, prefixDone);
        }
#else
        asc_sync_intra_wait(PIPE_S, PeerFlag(1, mapDone));
#endif
    }
    Boundary cuts[parts + 1] = {};
    for (int wave = 0; wave < parts; ++wave) cuts[wave + 1] = WaveEnd(ends, experts, wave);
    const bool stream = ExpertStream(ends, experts, w.merged);
    const int lead = w.merged && orderedReturn && ends[experts - 1] >= 2048 ? 1 : 2;
#ifdef __DAV_C310_CUBE__
    // The fallback discards the speculative column and returns its
    // five L1 credits. The weight producer also reclaims the UB inputs.
    if (fusedDispatch && !stream) {
        for (uint32_t slot = 0; slot < primedHalves / 2; ++slot) {
            asc_sync_intra_wait(PIPE_MTE1, PeerFlag(0, slot));
            asc_sync_intra_wait(PIPE_MTE1, PeerFlag(0, 2 * stages + slot));
            asc_sync_intra_arrive(PIPE_MTE1, PeerFlag(0, emptyFlag + slot));
        }
    }
#endif
#ifdef __DAV_C310_VEC__
    if (fusedDispatch && !stream && get_subblockid() == 0) {
        for (uint32_t i = 0; i < primedReads; ++i) {
            const uint32_t bank = (primedHalves + i) % inputBanks<banks, true>;
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(bank);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(bank);
        }
    }
    // Send the first complete experts of the second wave before quantizing
    // its remaining rows. Empty experts still advance the same event.
    constexpr int earlyEnd = 12;
    constexpr int packetFlag = sendFlag + parts;  // One additional AIV inter-core event.
    const bool split = w.merged && cuts[1].row == ends[7] && cuts[2].row == ends[13];
    const int splitRow = split ? static_cast<int>(ends[earlyEnd - 1]) : cuts[1].row;
    // A long tail of tiny experts keeps AIV0 busy expanding weights.
    // Share the third return only when the remaining FC2 work is small.
    const int tailExperts = experts - cuts[sharedWave + 1].expert;
    const int returnRows = cuts[sharedWave + 1].row - cuts[sharedWave].row;
    const bool shareReturn = experts == 24 && returnRows >= 640 && tailExperts <= experts / 3;
    if (get_subblockid() == 1) {
        auto* inbox = base + w.Inbox();
        auto* q = reinterpret_cast<__gm__ uint32_t*>(inbox);
        auto* s = reinterpret_cast<__gm__ float*>(inbox + 16 * w.slots * w.width);
        int begin = stream ? ends[0] : HeadRows(ends, experts);
        if (!fusedDispatch) {
            LIQUID_TRACE_SCOPE(TraceStage::Gather, worker);
            GatherRuns(q, s, localQ, localS, reinterpret_cast<__gm__ uint32_t*>(x), rowScales,
                       prefix, index, w, 0, begin, worker, workers);
            PublishInput(headFlag);
        }
        if (stream) {
#ifdef DEEPEP_LIQUID_TRACE
            auto* marks = trace + (static_cast<int>(TraceStage::Gather) * TraceSpan::lanes + worker)
                                    * TraceSpan::words;
            asc_store_dev(marks + 4, asc_get_system_cycle());
#endif
            ReadRows(base, w, index, x, begin, ends[firstReadExpert - 1], worker, 1 LIQUID_TRACE_ARG);
            PublishInput(gatherFlag);
#ifdef DEEPEP_LIQUID_TRACE
            asc_store_dev(marks + 5, asc_get_system_cycle());
#endif
        }
        if (fusedDispatch) asc_sync_inter_wait(PIPE_S, 14);
        for (int cut = 0; !stream && cut < 3; ++cut) {
            const int end = cut == 2 ? cuts[parts].row : cuts[cut + 1].row;
#ifdef DEEPEP_LIQUID_TRACE
            auto* record = trace + (static_cast<int>(TraceStage::Gather) * TraceSpan::lanes + worker) * TraceSpan::words;
            asc_store_dev(record + 8 + (cut + 1) * 46, static_cast<int64_t>(0));
            asc_store_dev(record + 2 + 2 * cut, asc_get_system_cycle());
#endif
            if (begin < end) {
                if (w.merged) {
                    ReadRows(base, w, index, x, begin, end, worker, cut + 1 LIQUID_TRACE_ARG);
                } else {
                    GatherRuns(q, s, localQ, localS, reinterpret_cast<__gm__ uint32_t*>(x), rowScales,
                               prefix, index, w, begin, end, worker, workers);
                }
                begin = end;
            }
            PublishInput(gatherFlag + cut);
#ifdef DEEPEP_LIQUID_TRACE
            asc_store_dev(record + 3 + 2 * cut, asc_get_system_cycle());
#endif
        }
        ReturnPeer sender;
        if (worker < 15) {
            sender.Init(base, w, worker);
        }
        if (stream) {
            StreamEpilogue(sender, w, base, x, ends, dot, channels, rowScales, expertIds, smooth, codes, scales,
                           txQ, txS, index, downChannels LIQUID_TRACE_ARG);
            return;
        }
        // Follow the same FC1 lead as Cube so FC2 can overlap later waves.
        for (int wave = 0; wave < parts - 1 + lead; ++wave) {
            if (wave < parts) {
                LIQUID_TRACE_SCOPE(TraceStage::ActivationQuant, worker);
                LIQUID_TRACE_MARK(3 + 3 * wave);
                WaitProjection<true>(upFlag + wave);
                LIQUID_TRACE_MARK(4 + 3 * wave);
                int beginRow = cuts[wave].row;
                int endRow = cuts[wave + 1].row;
                int lane = worker, lanes = workers;
                // Fifteen lanes also submit remote returns. Give them
                // a shorter final activation stripe to offset that delay.
                if (wave == 3 && w.merged) {
                    const int boundary = beginRow + (endRow - beginRow) * 43 / 100;
                    if (worker < 15) {
                        endRow = boundary;
                        lanes = 15;
                    } else {
                        beginRow = boundary;
                        lane -= 15;
                        lanes -= 15;
                    }
                }
                if (w.merged && endRow <= ends[0] && endRow > beginRow) {
                    // WaitProjection has already acquired this wave's FIX.
                    // The entire slice can reuse E0's channel vector.
                    WaitFlag<HardEvent::MTE2_S>(7);
                    const int chunk = lanes * (streamMaxRows / 12);
                    for (int first = beginRow; first < endRow; first += chunk) {
                        const int stop = first + chunk < endRow ? first + chunk : endRow;
                        row_quant::ActivateStripe(dot, channels, rowScales, smooth, codes, scales,
                            first, stop, lane, lanes, 0, -1, false);
                    }
                } else {
                    row_quant::ProjectRows<Activation, true>(dot, channels, rowScales, expertIds, smooth, codes,
                        scales, nullptr, beginRow, endRow, n / 2, lane, lanes, k);
                }
                PublishInput(activationFlag + wave);
                LIQUID_TRACE_MARK(5 + 3 * wave);
#ifdef DEEPEP_LIQUID_TRACE
                asc_store_dev(timer.record + 2, static_cast<int64_t>(parts));
#endif
            }
            if (wave < lead) continue;
            const int previous = wave - lead;
            LIQUID_TRACE_SCOPE(TraceStage::ReturnQuant, blocks + worker);
            LIQUID_TRACE_MARK(3 + 3 * previous);
            WaitProjection<true>(downFlag + previous);
            LIQUID_TRACE_MARK(4 + 3 * previous);
#ifdef DEEPEP_LIQUID_TRACE
            if (previous == 1) {
                asc_store_dev(timer.record + 21, static_cast<int64_t>(0));
                asc_store_dev(timer.record + 23, static_cast<int64_t>(0));
            }
#endif
            if (split && previous == 1) {
                row_quant::ReturnRowsPipelined<true>(dot, downChannels, scales, expertIds, txQ, txS,
                    index, cuts[1].row, splitRow, k, worker, workers);
                LIQUID_TRACE_MARK(21);
                asc_sync_inter_arrive(PIPE_MTE3, packetFlag);
                asc_sync_inter_wait(PIPE_S, packetFlag);
                LIQUID_TRACE_MARK(22);
                if (worker < 15) {
                    const int limit = ReadGmBypassDCache(sender.prefix + sender.begin + earlyEnd - 1) - sender.first;
                    sender.Post(base, w, txQ, limit);
                    LIQUID_TRACE_MARK(23);
                }
            }
            const int end = cuts[previous + 1].row;
            const int producers = shareReturn && previous == sharedWave ? 2 * workers : workers;
            if (split && previous == 1) {
                row_quant::ReturnRowsPipelined(dot, downChannels, scales, expertIds, txQ, txS,
                    index, splitRow, end, k, worker, producers);
            } else {
                row_quant::ReturnRowsPipelined<true>(dot, downChannels, scales, expertIds, txQ, txS,
                    index, previous == 1 ? splitRow : cuts[previous].row, end, k, worker, producers);
            }
            LIQUID_TRACE_MARK(5 + 3 * previous);
            asc_sync_inter_arrive(PIPE_MTE3, sendFlag + previous);
            asc_sync_inter_wait(PIPE_S, sendFlag + previous);
            if (worker < 15) {
                const int limit = ReturnPrefix(sender.prefix, expertIds, index, sender.first,
                                               sender.begin, sender.peer, w.slots, end, w.merged);
                LIQUID_TRACE_MARK(12 + 2 * previous);
                const bool advance = !orderedReturn && w.merged && previous == 2 && end >= ends[notifyEnd - 1];
                sender.Post(base, w, txQ, limit, advance);
                // Only release a prefix containing all 19 experts, even
                // when a hot expert shifts this rank's wave boundaries.
                if (advance) {
                    const int offset = w.Return() + w.slots * w.width + sender.first * 4;
                    auto* ratio = reinterpret_cast<__gm__ uint8_t*>(txS + sender.peer * w.slots);
                    sender.window.Push(base, offset, ratio, limit * 4, sender.peer);
                    PublishEpoch(base, w.rank, sender.peer, prefixReady);
                }
                LIQUID_TRACE_MARK(13 + 2 * previous);
            }
        }
        return;
    }
    // Only a shared third return needs this AIV0 to publish rows.
    // Post the empty contributions now and consume the events after
    // feeding weights. This keeps weight production off the wait path.
    if (!stream && split) asc_sync_inter_arrive(PIPE_MTE3, packetFlag);
    const int emptyEnd = stream ? gatherFlag + readGroups : sendFlag + (shareReturn ? sharedWave : parts - 1);
    for (int flag = fusedDispatch ? headFlag + 1 : headFlag; flag < emptyEnd; ++flag)
        asc_sync_inter_arrive(PIPE_MTE3, flag);
#endif
    // Give activation two waves of FC1 work to hide behind. AIV0 follows
    // the same order as Cube without waiting on activation or gather.
    Projection up{x, packed, params, static_cast<uint32_t>(n), static_cast<uint32_t>(k),
                  static_cast<uint32_t>(k), static_cast<uint32_t>(worker)};
    Projection reduce{codes, down, downParams, static_cast<uint32_t>(k), static_cast<uint32_t>(n / 2),
                      static_cast<uint32_t>(k), static_cast<uint32_t>(worker)};
    uint32_t sequence = 0;
    if (stream) {
        StreamGmm<banks>(up, reduce, ends, dot, sequence, localHead LIQUID_TRACE_ARG);
#ifdef __DAV_C310_VEC__
        FinishWeights<banks, true>(0, sequence * 2 LIQUID_SAMPLE_ARG(Detail(trace, worker)), reduce.pendingWidth);
#ifdef DEEPEP_LIQUID_TRACE_DETAIL
        Tick(Detail(trace, worker) + sequence * 2);
#endif
#endif
        CloseRing<banks, true>();
#if defined(DEEPEP_LIQUID_TRACE_DETAIL) && defined(__DAV_C310_CUBE__)
        auto* record = trace + (static_cast<int>(TraceStage::Gmm1) * TraceSpan::lanes + worker) * TraceSpan::words;
        asc_store_dev(record + 176, asc_get_system_cycle());
#endif
#ifdef __DAV_C310_VEC__
        // Finish reading the last weight banks before reusing UB.
        PipeBarrier<PIPE_ALL>();
        QuantizeTail(ends, dot, downChannels, scales, expertIds, txQ, txS, index, w.width LIQUID_TRACE_ARG);
        for (int flag = headFlag; flag < emptyEnd; ++flag)
            asc_sync_inter_wait(PIPE_MTE3, flag);
        for (int i = 0; i < rowDepth; ++i)
            asc_sync_inter_wait(PIPE_MTE3, rowFlag + i);
#endif
        return;
    }
    // Derive the schedule from this rank's map on both Cube and AIV0.
    // The contiguous FC2 quotas require one M tile per expert and complete
    // experts at the 8, 14 and 19 boundaries. Other routes use round robin.
    bool linear = w.merged && !localHead && cuts[1].expert == 8 &&
                  cuts[2].expert == 14 && cuts[3].expert == 19 &&
                  cuts[1].row == ends[7] && cuts[2].row == ends[13] && cuts[3].row == ends[18];
    if (linear) {
        int previous = 0;
#pragma unroll 4
        for (int e = 0; e < 24; ++e) {
            const int next = ends[e];
            linear &= static_cast<uint32_t>(next - previous - 1) < tile;
            previous = next;
        }
    }
#if defined(DEEPEP_LIQUID_TRACE) && defined(__DAV_C310_CUBE__)
    auto* schedule = trace + (static_cast<int>(TraceStage::Gmm2) * TraceSpan::lanes + worker) * TraceSpan::words;
    asc_store_dev(schedule + 189, static_cast<int64_t>(linear ? 1 : 0));
#endif
    for (int wave = 0; wave < parts + lead; ++wave) {
        if (wave < parts) {
            Boundary first = cuts[wave];
            if (first.row < localHead) first.row = localHead;
            RunGmm<banks, Pass::Up>(up, ends, dot, experts, first, cuts[wave + 1],
                                wave, sequence LIQUID_TRACE_ARG, nullptr, linear);
        }
        if (wave >= lead) {
            const int ready = wave - lead;
            RunGmm<banks, Pass::Down>(reduce, ends, dot, experts, cuts[ready], cuts[ready + 1],
                                  ready, sequence LIQUID_TRACE_ARG, nullptr, linear);
        }
    }
#ifdef __DAV_C310_VEC__
    FinishWeights<banks, true>(0, sequence * 2);
#endif
    CloseRing<banks, true>();
#ifdef __DAV_C310_VEC__
#ifdef DEEPEP_LIQUID_TRACE
    // AIV1 owns words 0..17 and 21..23. AIV0 records the shared batch in 18..20.
    auto* helper = trace + (static_cast<int>(TraceStage::ReturnQuant) * TraceSpan::lanes + blocks + worker)
                           * TraceSpan::words + 18;
    asc_store_dev(helper, shareReturn ? asc_get_system_cycle() : static_cast<int64_t>(0));
#endif
    for (int flag = headFlag; flag < emptyEnd; ++flag)
        asc_sync_inter_wait(PIPE_MTE3, flag);
    if (split) asc_sync_inter_wait(PIPE_MTE3, packetFlag);
    WaitProjection(downFlag + sharedWave);
    if (shareReturn) {
        // Retire outstanding weight stores before reusing UB for quantization.
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(0);
#ifdef DEEPEP_LIQUID_TRACE
        asc_store_dev(helper + 1, asc_get_system_cycle());
#endif
        row_quant::ReturnRowsPipelined(dot, downChannels, scales, expertIds, txQ, txS,
            index, cuts[sharedWave].row, cuts[sharedWave + 1].row, k, worker + workers, 2 * workers);
#ifdef DEEPEP_LIQUID_TRACE
        asc_store_dev(helper + 2, asc_get_system_cycle());
#endif
        asc_sync_inter_arrive(PIPE_MTE3, sendFlag + sharedWave);
        asc_sync_inter_wait(PIPE_MTE3, sendFlag + sharedWave);
    }
#endif
#endif
}
}  // namespace liquid256::gmm

extern "C" void liquid_gmm_activation(void* stream, int8_t* x, uint8_t* packed, uint8_t* params,
    int64_t* ends, int32_t* dot, float* channels, float* rowScales, int32_t* expertIds, float* smooth,
    int8_t* codes, float* scales, int32_t* completion, uint8_t* base, int32_t* prefix,
    uint32_t* localQ, float* localS, int8_t* txQ, float* txS, int32_t* index,
    uint8_t* down, uint8_t* downParams, float* downChannels,
    int rank, int slots, int width, int local, int capacitySlots, int merged LIQUID_TRACE_HOST_PARAM)
{
    if (slots <= liquid256::StandaloneSlots(local)) {
        if (local == 24) {
            liquid256::gmm::LiquidShortMix<3840, 1280, 3><<<28, nullptr, stream>>>(x, packed, params, ends, dot, channels,
                rowScales, expertIds, smooth, codes, scales, completion, down, downParams, downChannels,
                txQ, txS, index, local LIQUID_TRACE_ARG);
        } else {
            liquid256::gmm::LiquidShortMix<4096, 1536, 4><<<28, nullptr, stream>>>(x, packed, params, ends, dot, channels,
                rowScales, expertIds, smooth, codes, scales, completion, down, downParams, downChannels,
                txQ, txS, index, local LIQUID_TRACE_ARG);
        }
        return;
    }
    // A third input bank keeps two K tiles prefetched during head gather.
    if (local == 40 || slots >= 256 * 8) {
        liquid256::gmm::LiquidGmmActivation<3><<<28, nullptr, stream>>>(x, packed, params, ends, dot, channels,
            rowScales, expertIds, smooth, codes, scales, base, prefix, localQ, localS, txQ, txS, index,
            down, downParams, downChannels, completion, liquid256::Wire{rank, slots, width, local, capacitySlots, merged} LIQUID_TRACE_ARG);
    } else {
        liquid256::gmm::LiquidGmmActivation<2><<<28, nullptr, stream>>>(x, packed, params, ends, dot, channels,
            rowScales, expertIds, smooth, codes, scales, base, prefix, localQ, localS, txQ, txS, index,
            down, downParams, downChannels, completion, liquid256::Wire{rank, slots, width, local, capacitySlots, merged} LIQUID_TRACE_ARG);
    }
}

#endif
