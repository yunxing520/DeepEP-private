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

// Metadata is a matrix of exclusive expert ends, indexed [source, global expert].
// Static senders transmit only the part needed by each destination.
struct Wire {
    int rank;
    int slots;
    int width;
    int local;
    int capacitySlots;

    __aicore__ inline int Experts() const { return 16 * local; }
    __aicore__ inline int Inbox() const { return 4096 + 16 * Experts() * 4; }
    // Combine may still be reading the previous return while a faster peer
    // starts Dispatch with a different batch size. Keep the two ranges disjoint.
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

#if defined(DEEPEP_LIQUID_STATIC) && defined(__DAV_C310_VEC__)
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
// Short batches use the first 32 bytes for MTE. Large batches use one
// immutable local sequence and six independent incoming QP0 signals.
constexpr int signalStride = MegaMoeUrma::kSignalSlotBytes;
constexpr int headSignal = 64;
constexpr int tailSignal = 72;
constexpr int returnSignal = 80;
constexpr int middleSignal = 88;
constexpr int prefixSignal = 96;
constexpr int secondSignal = 104;
static_assert(headSignal >= MegaMoeUrma::kSignalCopyBytes &&
              secondSignal + sizeof(uint64_t) <= signalStride);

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

// WRITE_WITH_NOTIFY ties the signal to these bytes. Empty intervals
// still need an epoch, as a receiver may check a source with no rows.
template <const aclshmemx_udma_op_config_t& config>
__aicore__ inline void PutWithEpoch(__gm__ uint8_t* base, Wire w, int peer, int signal, uint64_t sequence,
                                   int dst, __gm__ uint8_t* src, int bytes)
{
    if (bytes == 0) {
        PublishEpoch(base, w.rank, peer, signal);
        return;
    }
    auto* flag = reinterpret_cast<__gm__ uint64_t*>(base + w.rank * signalStride + signal);
    aclshmemx_udma_qp_put_signal_nbi<uint8_t, PIPE_S, config>(
        base + dst, src, bytes, flag, sequence, peer, MegaMoeUrma::kCommunicationQp,
        nullptr, 0U);
}

__aicore__ inline void PostDispatch(__gm__ uint8_t* base, __gm__ int32_t* ends,
    __gm__ uint8_t* codes, __gm__ uint8_t* scales, Wire w, int owner LIQUID_TRACE_PARAM)
{
    const int peer = MegaMoeUrma::PeerForOwner(w.rank, owner);
    LIQUID_TRACE_SCOPE(TraceStage::Dispatch, owner);
    auto* epoch = LocalEpoch(base, peer);
    const uint64_t sequence = ReadGmBypassDCache(epoch) + 1;
    WriteGmBypassDCache(epoch, sequence);
    asc_sync_data_barrier(DSB_DDR);
    LIQUID_TRACE_MARK(2);
    const int begin = peer * w.local;
    const int start = begin ? (begin - 1) / 8 * 8 : 0;
    const int first = begin ? ReadGmBypassDCache(ends + begin - 1) : 0;
    const int stripe = ReadGmBypassDCache(ends + begin + w.local / gmm::headDivisor - 1) - first;
    int head = stripe;
    if (stripe > w.slots / gmm::headLoadDivisor) {
        const int count = ReadGmBypassDCache(ends + begin) - first;
        head = count < firstRowsPerSource ? count : firstRowsPerSource;
    }
    const int rows = ReadGmBypassDCache(ends + begin + w.local - 1) - first;
    const int target = w.Inbox() + w.rank * w.slots * w.width;
    LIQUID_TRACE_MARK(9);
    PutWithEpoch<ACLSHMEMX_UDMA_OP_CONFIG_SO>(base, w, peer, prefixSignal, sequence,
        4096 + (w.rank * w.Experts() + start) * 4, reinterpret_cast<__gm__ uint8_t*>(ends + start),
        (begin + w.local - start) * 4);
    LIQUID_TRACE_MARK(10);
    MegaMoeUrma::Put(base, w.Inbox() + (16 * w.width + 4 * w.rank) * w.slots,
                     scales + first * 4, rows * 4, peer);
    LIQUID_TRACE_MARK(11);
    MegaMoeUrma::Put(base, target, codes + first * w.width, head * w.width, peer);
    LIQUID_TRACE_MARK(12);
    PublishEpoch(base, w.rank, peer, headSignal);
    LIQUID_TRACE_MARK(13);
    const int middle = ReadGmBypassDCache(ends + begin + gmm::MiddleExperts(w.local) - 1) - first;
    PutWithEpoch<ACLSHMEMX_UDMA_OP_CONFIG_RO>(base, w, peer, middleSignal, sequence,
        target + head * w.width, codes + (first + head) * w.width, (middle - head) * w.width);
    LIQUID_TRACE_MARK(20);
    const int second = ReadGmBypassDCache(ends + begin + gmm::SecondExperts(w.local) - 1) - first;
    PutWithEpoch<ACLSHMEMX_UDMA_OP_CONFIG_RO>(base, w, peer, secondSignal, sequence,
        target + middle * w.width, codes + (first + middle) * w.width, (second - middle) * w.width);
    LIQUID_TRACE_MARK(30);
    MegaMoeUrma::Put(base, target + second * w.width, codes + (first + second) * w.width, (rows - second) * w.width, peer);
    LIQUID_TRACE_MARK(14);
    PublishEpoch(base, w.rank, peer, tailSignal);
    LIQUID_TRACE_MARK(3);
#ifdef DEEPEP_LIQUID_TRACE
    asc_store_dev(timer.record + 35, static_cast<int64_t>(gmm::dispatchLanes));
    asc_store_dev(timer.record + 31, static_cast<int64_t>(gmm::auxLanes));
    asc_store_dev(timer.record + 32, static_cast<int64_t>(gmm::dedicatedGather));
    asc_store_dev(timer.record + 33, static_cast<int64_t>(gmm::splitWeights));
    asc_store_dev(timer.record + 29, static_cast<int64_t>(1));  // per-source gather
    asc_store_dev(timer.record + 15, static_cast<int64_t>(head));
    asc_store_dev(timer.record + 16, static_cast<int64_t>(rows - head));
#endif
}

// Each worker acquires a source only when one of its input runs needs it.
// The head signal also covers scales. Middle and second can arrive out
// of order, so a cumulative cut must acquire the preceding ranges too.
// The final SO signal covers the whole queue, including empty ranges.
__aicore__ inline void WaitSource(__gm__ uint8_t* base, int peer, int offset)
{
    const uint64_t sequence = ReadGmBypassDCache(LocalEpoch(base, peer));
    auto* incoming = base + peer * signalStride;
    if (offset == middleSignal || offset == secondSignal) {
        MegaMoeUrma::WaitStartAtLeast(incoming + headSignal, sequence);
    }
    if (offset == secondSignal) MegaMoeUrma::WaitStartAtLeast(incoming + middleSignal, sequence);
    MegaMoeUrma::WaitStartAtLeast(incoming + offset, sequence);
    SetFlag<HardEvent::S_MTE2>(0);
    WaitFlag<HardEvent::S_MTE2>(0);
}

// The source buffers live through this MIX launch. Only incoming signals
// gate Gather. Retire the outgoing queue while Cube is processing FC2.
__aicore__ inline void DrainDispatch(Wire w, int owner LIQUID_TRACE_PARAM)
{
#ifdef DEEPEP_LIQUID_TRACE
    auto* record = trace + (static_cast<int>(TraceStage::Dispatch) * TraceSpan::lanes + owner) * TraceSpan::words;
    asc_store_dev(record + 17, asc_get_system_cycle());
#endif
    MegaMoeUrma::Quiet(MegaMoeUrma::PeerForOwner(w.rank, owner));
#ifdef DEEPEP_LIQUID_TRACE
    asc_store_dev(record + 18, asc_get_system_cycle());
#endif
}

// Stage one small peer packet in disjoint UB ranges. Scales can begin
// anywhere within a cache line shared with another sender.
constexpr int shortPacketRows = 8;
constexpr int prefixBytes = (40 + 8) * sizeof(int32_t);
constexpr int packetBytes = prefixBytes + shortPacketRows * (4096 + sizeof(float));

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
#ifdef DEEPEP_LIQUID_STATIC
    if (!returning && w.slots > StandaloneSlots(w.local)) {
        // Post both edges before waiting. Waiting inside the first submission
        // could strand a peer that needs the second edge to make progress.
        for (int owner = get_block_idx(); owner < 15; owner += gmm::dispatchLanes)
            PostDispatch(base, ends, codes, scales, w, owner LIQUID_TRACE_ARG);
        for (int owner = get_block_idx(); owner < 15; owner += gmm::dispatchLanes) {
            const int source = MegaMoeUrma::PeerForOwner(w.rank, owner);
#ifdef DEEPEP_LIQUID_TRACE
            auto* record = trace + (static_cast<int>(TraceStage::Dispatch) * TraceSpan::lanes + owner) * TraceSpan::words;
            asc_store_dev(record + 34, asc_get_system_cycle());
#endif
            MegaMoeUrma::WaitStartAtLeast(base + source * signalStride + prefixSignal,
                                          ReadGmBypassDCache(LocalEpoch(base, source)));
#ifdef DEEPEP_LIQUID_TRACE
            asc_store_dev(record + 4, asc_get_system_cycle());
#endif
        }
        return;
    }
#endif
    LIQUID_TRACE_SCOPE(returning ? TraceStage::Return : TraceStage::Dispatch, get_block_idx());
#ifdef DEEPEP_LIQUID_STATIC
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> storage;
    pipe.InitBuffer(storage, MegaMoeUrma::kSignalCopyBytes + packetBytes);
    auto signal = storage.Get<uint64_t>();
    // Return retires all dispatch readers on this edge. The next return
    // cannot overwrite an active Combine until both peers dispatch again.
    LIQUID_TRACE_MARK(2);
#endif
    if (returning) {
        ends = reinterpret_cast<__gm__ int32_t*>(base + 4096) + peer * w.Experts();
    }
    const int dest = returning ? w.rank : peer;
    const int begin = dest * w.local;
    const int first = begin ? AscendC::ReadGmByPassDCache(ends + begin - 1) : 0;
    const int count = AscendC::ReadGmByPassDCache(ends + begin + w.local - 1) - first;
    const int offset = returning ? w.Return() : w.Inbox();
    const int capacity = returning ? w.slots : 16 * w.slots;
    const int src = returning ? peer * w.slots : first;
    const int dst = returning ? first : w.rank * w.slots;
#ifdef DEEPEP_LIQUID_STATIC
    if (count <= shortPacketRows) {
#ifdef DEEPEP_LIQUID_TRACE
        asc_store_dev(timer.record + 19, static_cast<int64_t>(1));
#endif
        auto* remote = reinterpret_cast<__gm__ uint8_t*>(aclshmem_ptr(base, peer));
        auto packet = storage.Get<uint8_t>()[MegaMoeUrma::kSignalCopyBytes];
        if (!returning) {
            const int start = begin ? (begin - 1) / 8 * 8 : 0;
            CopyPacketField(remote + 4096 + (w.rank * w.Experts() + start) * 4,
                            reinterpret_cast<__gm__ uint8_t*>(ends + start), packet,
                            (begin + w.local - start) * 4, 0);
        }
        if (count) {
            CopyPacketField(remote + offset + dst * w.width, codes + src * w.width,
                            packet[prefixBytes], count * w.width, 1);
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
    if (!returning) {
#ifdef DEEPEP_LIQUID_STATIC
        // BuildMap and the return sender need only the peer's expert ends
        // and the preceding end. Round the start down to a 32-byte boundary.
        const int start = begin ? (begin - 1) / 8 * 8 : 0;
        MegaMoeUrma::Put(base, 4096 + (w.rank * w.Experts() + start) * 4,
                         reinterpret_cast<__gm__ uint8_t*>(ends + start), (begin + w.local - start) * 4, peer);
#else
        MegaMoeUrma::Put(base, 4096 + w.rank * w.Experts() * 4,
                         reinterpret_cast<__gm__ uint8_t*>(ends), w.Experts() * 4, peer);
#endif
    }
    for (int i = 0; i < count; i += 128) {
        const int n = count - i < 128 ? count - i : 128;
        MegaMoeUrma::Put(base, offset + (dst + i) * w.width, codes + (src + i) * w.width, n * w.width, peer);
        MegaMoeUrma::Put(base, offset + capacity * w.width + (dst + i) * 4, scales + (src + i) * 4, n * 4, peer);
    }
    LIQUID_TRACE_MARK(3);
    if (!returning || count) MegaMoeUrma::Quiet(peer);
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
    int lanes = 15;
#ifdef DEEPEP_LIQUID_STATIC
    if (!returning && slots > liquid256::StandaloneSlots(local)) lanes = liquid256::gmm::dispatchLanes;
#endif
    liquid256::LiquidSend<<<lanes, nullptr, stream>>>(base, ends, codes, scales, w, returning LIQUID_TRACE_ARG);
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
constexpr int maxExperts = 640;
constexpr int stripeUnit = 1 << 16;
constexpr int countMask = stripeUnit - 1;
static_assert(blocks * routeStripe >= maxSlots && maxSlots % threads == 0);
static_assert(maxSlots < stripeUnit / 2);

// The SIMT prefix scan occupies the first 4 KiB. Keep the VF snapshots
// and the incoming IDs disjoint until all inverse indices are written.
constexpr int countsOffset = 4096;
constexpr int routeIdsOffset = 8192;
constexpr int mapOffset = 3072;
static_assert((maxExperts + 1 + routeStripe + maxExperts / 32) * sizeof(int32_t) <= mapOffset);
static_assert(countsOffset + 2 * maxExperts * sizeof(uint16_t) <= routeIdsOffset);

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

template <typename Index, int stripe = routeStripe, bool saveRows = false>
__simt_vf__ __aicore__ LAUNCH_BOUND(threads) inline void RouteLarge(
    __gm__ const Index* ids, __gm__ int32_t* inverse, __gm__ int32_t* ends,
    __ubuf__ int32_t* histogram, int experts, int slots, __ubuf__ uint16_t* counts)
{
    const int tid = Simt::GetThreadIdx<0>();
    const int lane = tid % 32;
    const int warp = tid / 32;
    const int first = Simt::GetBlockIdx() * stripe;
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
    for (int bin = Simt::GetBlockIdx() * warps + warp; bin < binCount; bin += blocks * warps) {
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
        Simt::VF_CALL<RouteLarge<Index>>(Simt::Dim3{threads}, ids, inverse, ends, histogram, experts, slots, counts);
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

// Each AIV computes the inverse for a whole number of tokens and retains
// the destinations in its own UB. The packer only reads this local stripe.
extern "C" __global__ __aicore__ void LiquidRoutePack(__gm__ int32_t* ids, __gm__ int32_t* inverse,
    __gm__ int32_t* ends, __gm__ bfloat16_t* x, __gm__ float* smooth, __gm__ int8_t* packed,
    __gm__ float* packedScale, int experts, int slots, int width LIQUID_TRACE_PARAM)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C310_VEC__
    InitSocState();
    const int block = get_block_idx();
    // At most 448 tokens fit exactly in 56 vector-aligned stripes.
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
    GlobalTensor<bfloat16_t> input;
    GlobalTensor<float> multipliers, scales;
    GlobalTensor<int8_t> codes;
    source.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(ids));
    input.SetGlobalBuffer(x);
    multipliers.SetGlobalBuffer(smooth);
    codes.SetGlobalBuffer(packed);
    scales.SetGlobalBuffer(packedScale);
    const int stop = first + stripe < slots ? first + stripe : slots;
    const int tokens = first < stop ? (stop - first) / 8 : 0;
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
            if (tokens) {
                LocalTensor<bfloat16_t> row(TPosition::VECCALC, inputOffset, width);
                DataCopy(factors, multipliers, width);
                DataCopy(row, input[block * width], width);
                SetFlag<HardEvent::MTE2_V>(1);
            }
            Simt::VF_CALL<RouteSmall<int32_t, true>>(Simt::Dim3{threads}, ids, inverse, ends, experts,
                slots, reinterpret_cast<__ubuf__ int32_t*>(targets.GetPhyAddr()));
            SetFlag<HardEvent::V_S>(0);
            WaitFlag<HardEvent::V_S>(0);
        } else if (tokens) {
            DataCopy(data, source, slots);
            SetFlag<HardEvent::MTE2_V>(0);
            // MTE2 loads the shared coefficients and first two BF16 rows
            // while the vector pipe counts routes and assigns destinations.
            DataCopy(factors, multipliers, width);
            for (int i = 0; i < 2 && i < tokens; ++i) {
                LocalTensor<bfloat16_t> row(TPosition::VECCALC, inputOffset + i * inputBytes, width);
                DataCopy(row, input[(first / 8 + i) * width], width);
                SetFlag<HardEvent::MTE2_V>(i + 1);
            }
            WaitFlag<HardEvent::MTE2_V>(0);
            auto* counts = reinterpret_cast<__ubuf__ uint16_t*>(countsOffset);
            RouteCounts(reinterpret_cast<__ubuf__ uint32_t*>(data.GetPhyAddr()), counts, experts,
                        slots, first / 64 * 64);
            PipeBarrier<PIPE_V>();
            auto* histogram = reinterpret_cast<__ubuf__ int32_t*>(0);
            if (stripe == 32) {
                Simt::VF_CALL<RouteLarge<int32_t, 32, true>>(Simt::Dim3{threads}, ids, inverse, ends,
                    histogram, experts, slots, counts);
            } else if (stripe == 64) {
                Simt::VF_CALL<RouteLarge<int32_t, 64, true>>(Simt::Dim3{threads}, ids, inverse, ends,
                    histogram, experts, slots, counts);
            } else {
                Simt::VF_CALL<RouteLarge<int32_t, routeStripe, true>>(Simt::Dim3{threads}, ids, inverse, ends,
                    histogram, experts, slots, counts);
            }
            SetFlag<HardEvent::V_S>(0);
            WaitFlag<HardEvent::V_S>(0);
        }
    }
    LIQUID_TRACE_SCOPE(TraceStage::Pack, block);
    if (!tokens) return;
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
#endif
}

extern "C" void liquid_route_pack(void* stream, int32_t* ids, int32_t* inverse, int32_t* ends,
    bfloat16_t* x, float* smooth, int8_t* packed, float* packedScale, int experts, int slots, int width LIQUID_TRACE_HOST_PARAM)
{
    LiquidRoutePack<<<blocks, nullptr, stream>>>(
        ids, inverse, ends, x, smooth, packed, packedScale, experts, slots, width LIQUID_TRACE_ARG);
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
template <bool gather>
__simt_vf__ __aicore__ LAUNCH_BOUND(threads) inline void BuildMap(
    __gm__ int32_t* summaries, __gm__ int32_t* selfEnds, __gm__ int64_t* groupEnds,
    __gm__ int32_t* index, __gm__ int32_t* expertId, __gm__ int32_t* stats, int rank, int slots, int local,
    __gm__ uint32_t* wireQ, __gm__ float* wireS, __gm__ uint32_t* localQ, __gm__ float* localS,
    __gm__ uint32_t* dstQ, __gm__ float* dstS, int width)
{
    const int lane = Simt::GetThreadIdx<0>() % 32;
    const int experts = local * 16;
    const int base = rank * local;
    for (int pair = Simt::GetBlockIdx() * 8 + Simt::GetThreadIdx<0>() / 32;
         pair < local * 16; pair += blocks * 8) {
        // Distribute the sixteen sources of a hot expert across blocks.
        const int e = gather ? pair % local : pair / 16;
        const int src = gather ? pair / local : pair % 16;
        int part = 0;
        if (lane < 16) {
            auto* ends = lane == rank ? selfEnds : summaries + lane * experts;
            const int before = base ? ends[base - 1] : 0;
            const int stop = base + e + (lane < src);
            part = stop ? ends[stop - 1] - before : 0;
        }
        const int row = Simt::WarpReduceAddSync(part);
#ifdef DEEPEP_LIQUID_STATIC
        // At src == 0, part spans [0, e) on each source. If any remote
        // sender shortened its stripe, only expert 0 is safe to gather.
        if (slots > StandaloneSlots(local) && src == 0 && e == local / gmm::headDivisor) {
            const bool trimmed = lane != rank && part > slots / gmm::headLoadDivisor;
            const int anyTrimmed = Simt::WarpReduceAddSync(static_cast<int>(trimmed));
            int ready = row;
            if (anyTrimmed) {
                int firstExpert = 0;
                if (lane < 16) {
                    auto* source = lane == rank ? selfEnds : summaries + lane * experts;
                    const int n = source[base] - (base ? source[base - 1] : 0);
                    firstExpert = n < firstRowsPerSource ? n : firstRowsPerSource;
                }
                ready = Simt::WarpReduceAddSync(firstExpert);
            }
            if (lane == 0) groupEnds[local] = ready;
        }
#endif
        auto* ends = src == rank ? selfEnds : summaries + src * experts;
        const int first = base + e ? ends[base + e - 1] : 0;
        const int count = ends[base + e] - first;
        const int sendBase = base ? ends[base - 1] : 0;
        if (src == 15) {
            if (lane == 0) groupEnds[e] = row + count;
            // One warp per expert already sees all 16 source prefixes.
            if (stats != nullptr) {
                int received = 0;
                if (lane < 16) {
                    auto* source = lane == rank ? selfEnds : summaries + lane * experts;
                    received = source[base + e] - (base + e ? source[base + e - 1] : 0);
                }
                const int total = Simt::WarpReduceAddSync(received);
                if (lane == 0) stats[e] = static_cast<uint32_t>(stats[e]) + total;
            }
        }
        int headRow = row;
        int tailRow = row;
#ifdef DEEPEP_LIQUID_STATIC
        if (e == 0 && slots > StandaloneSlots(local)) {
            // Keep each source in wire order but group the initial rows of
            // every source together, so Cube can start before the hot tail.
            int n = 0;
            if (lane < 16) {
                auto* source = lane == rank ? selfEnds : summaries + lane * experts;
                n = source[base] - (base ? source[base - 1] : 0);
            }
            const int head = n < firstRowsPerSource ? n : firstRowsPerSource;
            headRow = Simt::WarpReduceAddSync(lane < src ? head : 0);
            const int ownHead = count < firstRowsPerSource ? count : firstRowsPerSource;
            tailRow = row + Simt::WarpReduceAddSync(head) - headRow - ownHead;
        }
#endif
        for (int i = lane; i < count; i += 32) {
            const int target = (i < firstRowsPerSource ? headRow : tailRow) + i;
            index[target] = src * slots + first - sendBase + i;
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
    if (dstQ) {
#ifdef DEEPEP_LIQUID_TRACE
        asc_store_dev(timer.record + 2, static_cast<int64_t>(1));
#endif
        Simt::VF_CALL<BuildMap<true>>(Simt::Dim3{threads}, summaries, ends, groups, index, expert, stats,
            w.rank, w.slots, w.local, q, scale, localQ, localS, dstQ, dstS, w.width);
    } else {
        Simt::VF_CALL<BuildMap<false>>(Simt::Dim3{threads}, summaries, ends, groups, index, expert, stats,
            w.rank, w.slots, w.local, q, scale, localQ, localS, dstQ, dstS, w.width);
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
    __gm__ int32_t* ends, __gm__ int32_t* index, Wire w, int firstRow, int rows, int worker, int workers,
    __gm__ uint8_t* base, int signal, int segment LIQUID_TRACE_PARAM)
{
#ifdef DEEPEP_LIQUID_TRACE
    // Gather words 8..191 hold four counts and 15 (peer, begin, end) triples per segment.
    auto* waits = trace + (static_cast<int>(TraceStage::Gather) * TraceSpan::lanes + worker)
                            * TraceSpan::words + 8 + segment * 46;
    int acquired = 0;
#endif
    constexpr int rowsPerStripe = 8;
    constexpr int banks = 4;
    constexpr int bankBytes = rowsPerStripe * (4096 + sizeof(float));
    static_assert(banks * bankBytes <= 248 * 1024);
    InitSocState();
    uint32_t ready = 1U << w.rank;
    const int localBegin = w.rank * w.slots;
    const int first = w.rank ? ends[w.rank * w.local - 1] : 0;
    GlobalTensor<uint32_t> codesOut;
    GlobalTensor<float> scalesOut;
    codesOut.SetGlobalBuffer(dstQ);
    scalesOut.SetGlobalBuffer(dstS);
    for (int bank = 0; bank < banks; ++bank) SetFlag<HardEvent::MTE3_MTE2>(bank);
    int bank = 0;
    for (int start = firstRow + worker * rowsPerStripe; start < rows; start += workers * rowsPerStripe) {
        const int stop = start + rowsPerStripe < rows ? start + rowsPerStripe : rows;
        for (int row = start; row < stop;) {
            const int mapped = index[row];
            const int peer = mapped / w.slots;
            const bool local = peer == w.rank;
            if (!(ready & (1U << peer))) {
#ifdef DEEPEP_LIQUID_TRACE
                auto* entry = waits + 1 + 3 * acquired++;
                asc_store_dev(entry, static_cast<int64_t>(peer));
                asc_store_dev(entry + 1, asc_get_system_cycle());
#endif
                WaitSource(base, peer, signal);
#ifdef DEEPEP_LIQUID_TRACE
                asc_store_dev(entry + 2, asc_get_system_cycle());
#endif
                ready |= 1U << peer;
            }
            const int from = local ? first + mapped - localBegin : mapped;
            const int available = w.slots - mapped % w.slots;
            int count = 1;
            while (row + count < stop && count < available && index[row + count] == mapped + count) ++count;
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
            DataCopyPad(scales, scalesIn[from], scaleCopy, {false, 0U, 0U, 0.0f});
            SetFlag<HardEvent::MTE2_MTE3>(bank);
            WaitFlag<HardEvent::MTE2_MTE3>(bank);
            DataCopy(codesOut[row * words], codes, count * words);
            DataCopyPad(scalesOut[row], scales, scaleCopy);
            SetFlag<HardEvent::MTE3_MTE2>(bank);
            bank = (bank + 1) % banks;
            row += count;
        }
    }
    for (int i = 0; i < banks; ++i) WaitFlag<HardEvent::MTE3_MTE2>(i);
#ifdef DEEPEP_LIQUID_TRACE
    asc_store_dev(waits, static_cast<int64_t>(acquired));
#endif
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
                           int rank, int slots, int width, int local, int capacitySlots LIQUID_TRACE_HOST_PARAM)
{
    liquid256::Wire w{rank, slots, width, local, capacitySlots};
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
    __gm__ int32_t* destinations, int first, int begin, int peer, int slots, int end)
{
    if (!end) return 0;
    const int last = destinations[end - 1];
    const int source = last / slots;
    if (peer == source) return last % slots + 1;
    const int expert = expertIds[end - 1];
    if (expert == 0) {
        const int count = ReadGmBypassDCache(prefix + begin) - first;
        const int head = count < firstRowsPerSource ? count : firstRowsPerSource;
        if (last % slots < firstRowsPerSource) return peer < source ? head : 0;
        return peer < source ? count : head;
    }
    const int cut = begin + expert + (peer < source);
    return cut ? ReadGmBypassDCache(prefix + cut - 1) - first : 0;
}

struct ReturnPeer {
    int peer;
    int begin;
    int first;
    int sent;
    __gm__ int32_t* prefix;

    __aicore__ inline void Init(__gm__ uint8_t* base, Wire w, int owner)
    {
        peer = MegaMoeUrma::PeerForOwner(w.rank, owner);
        begin = w.rank * w.local;
        prefix = reinterpret_cast<__gm__ int32_t*>(base + 4096) + peer * w.Experts();
        first = begin ? ReadGmBypassDCache(prefix + begin - 1) : 0;
        sent = 0;
    }

    __aicore__ inline void Post(__gm__ uint8_t* base, Wire w, __gm__ int8_t* codes,
                               __gm__ float* scales, int limit)
    {
        if (limit <= sent) return;
        const int src = peer * w.slots + sent;
        const int dst = first + sent;
        MegaMoeUrma::Put(base, w.Return() + dst * w.width,
            reinterpret_cast<__gm__ uint8_t*>(codes + src * w.width), (limit - sent) * w.width, peer);
        MegaMoeUrma::Put(base, w.Return() + w.slots * w.width + dst * 4,
            reinterpret_cast<__gm__ uint8_t*>(scales + src), (limit - sent) * 4, peer);
        sent = limit;
    }
};

// Each AUX owns one or two independent QPs. Preserve per-peer prefix
// progress even when a hot expert straddles multiple row boundaries.
struct AuxSender {
    static constexpr int edges = (15 + gmm::auxLanes - 1) / gmm::auxLanes;
    ReturnPeer peers[edges];
    int lane;

    __aicore__ inline void Init(__gm__ uint8_t* base, Wire w, int worker)
    {
        lane = worker;
        for (int i = 0; i < edges && lane + i * gmm::auxLanes < 15; ++i)
            peers[i].Init(base, w, lane + i * gmm::auxLanes);
    }

    __aicore__ inline void Submit(__gm__ uint8_t* base, Wire w, __gm__ int8_t* codes,
        __gm__ float* scales, __gm__ int32_t* expertIds, __gm__ int32_t* index,
        int end, int cut LIQUID_TRACE_PARAM)
    {
        for (int i = 0; i < edges && lane + i * gmm::auxLanes < 15; ++i) {
            auto& sender = peers[i];
#ifdef DEEPEP_LIQUID_TRACE
            auto* mark = trace + (static_cast<int>(TraceStage::Return) * TraceSpan::lanes
                         + lane + i * gmm::auxLanes) * TraceSpan::words + 16 + 3 * cut;
            asc_store_dev(mark, asc_get_system_cycle());
#endif
            const int limit = ReturnPrefix(sender.prefix, expertIds, index, sender.first,
                                           sender.begin, sender.peer, w.slots, end);
#ifdef DEEPEP_LIQUID_TRACE
            asc_store_dev(mark + 2, static_cast<int64_t>(limit - sender.sent));
#endif
            sender.Post(base, w, codes, scales, limit);
#ifdef DEEPEP_LIQUID_TRACE
            asc_store_dev(mark + 1, asc_get_system_cycle());
#endif
        }
    }
};
#endif

// The final wave uses all 56 vector lanes. QP0 continues in the same
// order across the kernel boundary. Only this owner drains the queue.
extern "C" __schedmode__(1) __global__ __aicore__ void LiquidReturn(
    __gm__ uint8_t* base, __gm__ int32_t* dot, __gm__ float* channels, __gm__ float* rowScales,
    __gm__ int32_t* expertIds, __gm__ int64_t* groups, __gm__ int32_t* destinations,
    __gm__ int8_t* codes, __gm__ float* scales, Wire w LIQUID_TRACE_PARAM)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C310_VEC__
    InitSocState();
    const int owner = GetBlockIdx();
    AuxSender aux;
    {
        LIQUID_TRACE_SCOPE(TraceStage::ReturnQuant, owner);
        const int first = gmm::WaveEnd(groups, w.local, gmm::parts - 2).row;
        if (owner < gmm::auxLanes) {
            aux.Init(base, w, owner);
            for (int i = 0; i < aux.edges && owner + i * gmm::auxLanes < 15; ++i) {
                auto& sender = aux.peers[i];
                sender.sent = ReturnPrefix(sender.prefix, expertIds, destinations, sender.first,
                                           sender.begin, sender.peer, w.slots, first);
            }
        }
        row_quant::ReturnRowsPipelined(dot, channels, rowScales, expertIds, codes, scales,
            destinations, first, groups[w.local - 1], w.width);
        LIQUID_TRACE_MARK(2);
        asc_sync_inter_arrive(PIPE_MTE3, 0);
        asc_sync_inter_wait(PIPE_S, 0);
    }
    if (owner >= gmm::auxLanes) return;
    for (int i = 0; i < aux.edges && owner + i * gmm::auxLanes < 15; ++i) {
        auto& sender = aux.peers[i];
        LIQUID_TRACE_SCOPE(TraceStage::Return, owner + i * gmm::auxLanes);
        const int total = ReadGmBypassDCache(sender.prefix + sender.begin + w.local - 1) - sender.first;
        sender.Post(base, w, codes, scales, total);
        PublishEpoch(base, w.rank, sender.peer, returnSignal);
    }
    for (int i = 0; i < aux.edges && owner + i * gmm::auxLanes < 15; ++i) {
        const int peer = aux.peers[i].peer;
#ifdef DEEPEP_LIQUID_TRACE
        auto* record = trace + (static_cast<int>(TraceStage::Return) * TraceSpan::lanes + owner
                                + i * gmm::auxLanes) * TraceSpan::words;
        asc_store_dev(record + 2, asc_get_system_cycle());
#endif
        MegaMoeUrma::Quiet(peer);
#ifdef DEEPEP_LIQUID_TRACE
        asc_store_dev(record + 3, asc_get_system_cycle());
#endif
        MegaMoeUrma::WaitStartAtLeast(base + peer * signalStride + returnSignal,
                                     ReadGmBypassDCache(LocalEpoch(base, peer)));
#ifdef DEEPEP_LIQUID_TRACE
        asc_store_dev(record + 4, asc_get_system_cycle());
#endif
    }
#endif
}

extern "C" void liquid_return(void* stream, uint8_t* base, int32_t* dot, float* channels, float* rowScales,
    int32_t* expertIds, int64_t* groups, int32_t* destinations, int8_t* codes, float* scales,
    int rank, int slots, int width, int local, int capacitySlots LIQUID_TRACE_HOST_PARAM)
{
    Wire w{rank, slots, width, local, capacitySlots};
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

__aicore__ inline int LoadContributions(const ReturnRows& src, int token, TQue<QuePosition::VECIN, 2>& inputs)
{
    auto codes = inputs.AllocTensor<int8_t>();
    auto meta = codes[8 * src.length].ReinterpretCast<float>();
    GlobalTensor<float> weights;
    weights.SetGlobalBuffer(src.weights + token * 8);
    DataCopy(meta[64], weights, 8);
    int active = 0;
    for (int s = 0; s < 8; ++s) {
        const int j = src.inverse[token * 8 + s];
        if (j >= src.valid) continue;
        const bool local = j >= src.begin && j < src.end;
        const int row = local ? j + src.localOffset : j;
        GlobalTensor<int8_t> data;
        GlobalTensor<float> scale;
        data.SetGlobalBuffer((local ? src.localQ : src.remoteQ) + row * src.width + src.column);
        scale.SetGlobalBuffer((local ? src.localScale : src.remoteScale) + row);
        DataCopy(codes[s * src.length], data, src.length);
        DataCopyPad(meta[s * 8], scale, {1U, 4U, 0U, 0U, 0U}, {false, 0U, 0U, 0.0f});
        active |= 1 << s;
    }
    inputs.EnQue(codes);
    return active;
}

#ifdef __DAV_C310_VEC__
constexpr AscendC::Reg::CastTrait widenCode = {AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::UNKNOWN,
    AscendC::Reg::MaskMergeMode::ZEROING, AscendC::RoundMode::UNKNOWN};

// Load each slot's scale and weight once for all channel vectors. BF16
// rounding precedes weighting, so these two multipliers stay separate.
template <bool masked>
__simd_vf__ inline void CombineRow(__ubuf__ int8_t* codes, __ubuf__ bfloat16_t* dst, int active, int width)
{
    using namespace AscendC::Reg;
    auto mask = CreateMask<float, MaskPattern::ALL>();
    auto* meta = reinterpret_cast<__ubuf__ float*>(codes + 8 * width);
    RegTensor<float> scales[8], weights[8];
#pragma unroll
    for (int s = 0; s < 8; ++s) {
        if (masked && !(active & (1 << s))) continue;
        LoadAlign<float, LoadDist::DIST_BRC_B32>(scales[s], meta + s * 8);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(weights[s], meta + 64 + s);
    }
    for (uint16_t v = 0; v < width / 64; ++v) {
        RegTensor<float> sum;
        Duplicate(sum, 0.0f);
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            if (masked && !(active & (1 << s))) continue;
            RegTensor<int8_t> packed;
            RegTensor<int32_t> code;
            RegTensor<float> value;
            LoadAlign<int8_t, LoadDist::DIST_UNPACK4_B8>(packed, codes + s * width + v * 64);
            Cast<int32_t, int8_t, widenCode>(code, packed, mask);
            Cast<float, int32_t, row_quant::toFloat>(value, code, mask);
            Mul(value, value, scales[s], mask);
            row_quant::RoundBF16(value, mask);
            Mul(value, value, weights[s], mask);
            Add(sum, sum, value, mask);
        }
        RegTensor<bfloat16_t> rounded;
        Cast<bfloat16_t, float, row_quant::toBf16>(rounded, sum, mask);
        StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(dst + v * 64, rounded, mask);
    }
}
#endif

extern "C" __global__ __aicore__ void LiquidCombine(__gm__ uint8_t* base, __gm__ int8_t* localQ,
    __gm__ float* localScale, __gm__ int32_t* inverse, __gm__ int32_t* ends, __gm__ float* weights,
    __gm__ bfloat16_t* y, Wire w LIQUID_TRACE_PARAM)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C310_VEC__
    LIQUID_TRACE_SCOPE(TraceStage::Combine, GetBlockIdx());
    InitSocState();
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
    int32_t* inverse, int32_t* ends, float* weights, bfloat16_t* y, int rank, int slots, int width, int local,
    int capacitySlots LIQUID_TRACE_HOST_PARAM)
{
    liquid256::Wire w{rank, slots, width, local, capacitySlots};
    liquid256::LiquidCombine<<<liquid256::blocks, nullptr, stream>>>(
        base, localQ, localScale, inverse, ends, weights, y, w LIQUID_TRACE_ARG);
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
// All AIV1 writers contribute rows to each AIC input. Fence the writes
// on MTE3 before releasing the paired Cube's MTE2.
__aicore__ inline void PublishInput(int flag)
{
    asc_sync_inter_arrive(PIPE_MTE3, flag);
    asc_sync_inter_wait(PIPE_MTE3, flag);
    asc_sync_intra_arrive(PIPE_MTE3, flag);
}

// Projection epilogues read the scales on the scalar pipe and the dot
// products on MTE2. Both must follow the matching Cube completion.
__aicore__ inline void WaitProjection(int flag)
{
    asc_sync_intra_wait(PIPE_MTE2, flag);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);
}
#endif

template <uint32_t banks>
__schedmode__(1) __global__ __aicore__ void LiquidGmmActivation(
    __gm__ int8_t* x, __gm__ uint8_t* packed, __gm__ uint8_t* params, __gm__ int64_t* ends,
    __gm__ int32_t* dot, __gm__ float* channels, __gm__ float* rowScales, __gm__ int32_t* expertIds,
    __gm__ float* smooth, __gm__ int8_t* codes, __gm__ float* scales,
    __gm__ uint8_t* base, __gm__ int32_t* prefix, __gm__ uint32_t* localQ, __gm__ float* localS,
    __gm__ int8_t* txQ, __gm__ float* txS, __gm__ int32_t* index, __gm__ uint8_t* down, __gm__ uint8_t* downParams,
    __gm__ float* downChannels, Wire w LIQUID_TRACE_PARAM)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
#if defined(__DAV_C310_CUBE__) || defined(__DAV_C310_VEC__)
    asc_init();
    const int experts = w.local;
    const int n = w.local == 24 ? 2560 : 3072;
    const int k = w.width;
    const int worker = get_block_idx();
    const int workers = get_block_num();
    Boundary cuts[parts + 1] = {};
    for (int wave = 0; wave < parts; ++wave) cuts[wave + 1] = WaveEnd(ends, experts, wave);
    Projection up{x, packed, params, static_cast<uint32_t>(n), static_cast<uint32_t>(k),
                  static_cast<uint32_t>(k), static_cast<uint32_t>(worker)};
    Projection reduce{codes, down, downParams, static_cast<uint32_t>(k), static_cast<uint32_t>(n / 2),
                      static_cast<uint32_t>(k), static_cast<uint32_t>(worker)};
    uint32_t sequence = 0;
    const bool paired = splitWeights && worker >= auxLanes;
    const bool early = EarlyReturn(ends, cuts[1]);
#ifdef __DAV_C310_VEC__
    // A long tail of tiny experts keeps AIV0 busy expanding weights.
    // Share the third return only when the remaining FC2 work is small.
    const int tailExperts = experts - cuts[sharedWave + 1].expert;
    const int returnRows = cuts[sharedWave + 1].row - cuts[sharedWave].row;
    const bool shareReturn = experts == 24 && returnRows >= 640 && tailExperts <= experts / 3;
#ifdef DEEPEP_LIQUID_TRACE
    if (get_subblockid() == 1 && worker < auxLanes) {
        auto* record = trace + (static_cast<int>(TraceStage::ReturnQuant) * TraceSpan::lanes
                                + blocks + worker) * TraceSpan::words;
        asc_store_dev(record + 21, static_cast<int64_t>(0));
        asc_store_dev(record + 24, static_cast<int64_t>(early && reserveAux));
    }
#endif
    if (early && (get_subblockid() == 0 || worker >= auxLanes))
        asc_sync_inter_arrive(PIPE_MTE3, earlySend);
    if (get_subblockid() == 1) {
        const int gatherLanes = dedicatedGather ? auxLanes : workers;
        const bool gather = worker < gatherLanes;
        // A passive AIV1 still relays each gather release to its own Cube.
        if (!gather) {
            for (int flag = headFlag; flag < activationFlag; ++flag) asc_sync_inter_arrive(PIPE_MTE3, flag);
        }
        // The wire splits by expert, the compute waves by actual row count.
        // A hot expert can cover both early waves. Wait for each wire
        // signal only when the next gather needs rows beyond its prefix.
        const int headRows = ends[experts];
        const int middleRows = ends[MiddleExperts(experts) - 1];
        const int secondRows = ends[SecondExperts(experts) - 1];
        auto* inbox = base + w.Inbox();
        auto* q = reinterpret_cast<__gm__ uint32_t*>(inbox);
        auto* s = reinterpret_cast<__gm__ float*>(inbox + 16 * w.slots * w.width);
        int begin = HeadRows(ends, experts);
        if (gather) {
            LIQUID_TRACE_SCOPE(TraceStage::Gather, worker);
            GatherRuns(q, s, localQ, localS, reinterpret_cast<__gm__ uint32_t*>(x), rowScales,
                       prefix, index, w, 0, begin, worker, gatherLanes, base, headSignal, 0 LIQUID_TRACE_ARG);
            PublishInput(headFlag);
        } else {
            asc_sync_inter_wait(PIPE_MTE3, headFlag);
            asc_sync_intra_arrive(PIPE_MTE3, headFlag);
        }
        for (int cut = 0; cut < 3; ++cut) {
            if (!gather) {
                asc_sync_inter_wait(PIPE_MTE3, gatherFlag + cut);
                asc_sync_intra_arrive(PIPE_MTE3, gatherFlag + cut);
                if (cut == 0 && paired) {
                    OpenRing<banks, false>();
                    RunGmm<banks, Pass::Up, true>(up, ends, dot, experts, cuts[0], cuts[1],
                                                  0, sequence LIQUID_TRACE_ARG);
                    CloseRing<banks, false>();
                    SetFlag<HardEvent::MTE3_MTE2>(0);
                    WaitFlag<HardEvent::MTE3_MTE2>(0);
                }
                continue;
            }
            const int end = cut == 2 ? cuts[parts].row : cuts[cut + 1].row;
            int signal = tailSignal;
            if (end <= headRows) signal = headSignal;
            else if (end <= middleRows) signal = middleSignal;
            else if (end <= secondRows) signal = secondSignal;
#ifdef DEEPEP_LIQUID_TRACE
            auto* record = trace + (static_cast<int>(TraceStage::Gather) * TraceSpan::lanes + worker) * TraceSpan::words;
            asc_store_dev(record + 8 + (cut + 1) * 46, static_cast<int64_t>(0));
            asc_store_dev(record + 2 + 2 * cut, asc_get_system_cycle());
#endif
            if (begin < end) {
                GatherRuns(q, s, localQ, localS, reinterpret_cast<__gm__ uint32_t*>(x), rowScales,
                           prefix, index, w, begin, end, worker, gatherLanes, base, signal, cut + 1 LIQUID_TRACE_ARG);
                begin = end;
            }
            PublishInput(gatherFlag + cut);
#ifdef DEEPEP_LIQUID_TRACE
            asc_store_dev(record + 3 + 2 * cut, asc_get_system_cycle());
#endif
        }
        AuxSender aux;
        if (worker < auxLanes) aux.Init(base, w, worker);
        for (int owner = worker; owner < 15 && worker < auxLanes; owner += auxLanes) {
            // Retire empty edges too, before return can release the peer.
#ifdef DEEPEP_LIQUID_TRACE
            auto* dispatch = trace + (static_cast<int>(TraceStage::Dispatch) * TraceSpan::lanes + owner)
                                        * TraceSpan::words;
            asc_store_dev(dispatch + 6, asc_get_system_cycle());
#endif
            WaitSource(base, MegaMoeUrma::PeerForOwner(w.rank, owner), tailSignal);
#ifdef DEEPEP_LIQUID_TRACE
            asc_store_dev(dispatch + 8, asc_get_system_cycle());
#endif
            DrainDispatch(w, owner LIQUID_TRACE_ARG);
        }
        // Once FC1 wave 2 completes, the non-AUX lanes can activate it
        // while AUX waits for the first complete FC2 expert.
        for (int wave = 0; wave <= parts; ++wave) {
            if (wave == 2 && early && worker < auxLanes) {
                // Issue a complete expert prefix while Cube finishes the rest of FC2.
                LIQUID_TRACE_SCOPE(TraceStage::ReturnQuant, blocks + worker);
                LIQUID_TRACE_MARK(21);
                WaitProjection(earlyFix);
                LIQUID_TRACE_MARK(22);
                const int firstEnd = earlyExperts ? ends[earlyExperts - 1] : 0;
                row_quant::ReturnRowsPipelined(dot, downChannels, scales, expertIds, txQ, txS,
                    index, 0, firstEnd, k, worker, auxLanes);
                LIQUID_TRACE_MARK(23);
                asc_sync_inter_arrive(PIPE_MTE3, earlySend);
                asc_sync_inter_wait(PIPE_S, earlySend);
                LIQUID_TRACE_MARK(25);
                aux.Submit(base, w, txQ, txS, expertIds, index, firstEnd, 0 LIQUID_TRACE_ARG);
            }
            if (wave < parts) {
                LIQUID_TRACE_SCOPE(TraceStage::ActivationQuant, worker);
                LIQUID_TRACE_MARK(3 + 3 * wave);
                WaitProjection(upFlag + wave);
                LIQUID_TRACE_MARK(4 + 3 * wave);
                const int reserve = wave >= 2 && early && reserveAux ? auxLanes : 0;
                if (worker >= reserve) {
                    row_quant::ProjectRows<Activation>(dot, channels, rowScales, expertIds, smooth, codes,
                        scales, nullptr, cuts[wave].row, cuts[wave + 1].row, n / 2, worker - reserve, workers - reserve, k);
                }
                PublishInput(activationFlag + wave);
                LIQUID_TRACE_MARK(5 + 3 * wave);
#ifdef DEEPEP_LIQUID_TRACE
                asc_store_dev(timer.record + 2, static_cast<int64_t>(parts));
#endif
            }
            if (wave < 2) continue;
            const int previous = wave - 2;
            LIQUID_TRACE_SCOPE(TraceStage::ReturnQuant, blocks + worker);
            LIQUID_TRACE_MARK(3 + 3 * previous);
            WaitProjection(downFlag + previous);
            LIQUID_TRACE_MARK(4 + 3 * previous);
            const int first = early && previous == 0 ? static_cast<int>(ends[earlyExperts - 1]) : cuts[previous].row;
            const int end = cuts[previous + 1].row;
            const int reserve = previous == 0 && early && reserveAux ? auxLanes : 0;
            const int producers = shareReturn && previous == sharedWave ? 2 * workers : workers - reserve;
            if (worker >= reserve) {
                row_quant::ReturnRowsPipelined(dot, downChannels, scales, expertIds, txQ, txS,
                    index, first, end, k, worker - reserve, producers);
            }
            LIQUID_TRACE_MARK(5 + 3 * previous);
            asc_sync_inter_arrive(PIPE_MTE3, sendFlag + previous);
            asc_sync_inter_wait(PIPE_S, sendFlag + previous);
            LIQUID_TRACE_MARK(26 + previous);
            if (worker < auxLanes) {
                aux.Submit(base, w, txQ, txS, expertIds, index, end, previous + 1 LIQUID_TRACE_ARG);
            }
        }
        if (early && worker >= auxLanes) asc_sync_inter_wait(PIPE_MTE3, earlySend);
        return;
    }
    // Only a shared third return needs this AIV0 to publish rows.
    // Post the empty contributions now and consume the events after
    // feeding weights. This keeps weight production off the wait path.
    const int emptyEnd = sendFlag + (shareReturn ? sharedWave : parts - 1);
    for (int flag = headFlag; flag < emptyEnd; ++flag)
        asc_sync_inter_arrive(PIPE_MTE3, flag);
#endif
    // Give activation two waves of FC1 work to hide behind. AIV0 follows
    // the same order as Cube without waiting on activation or gather.
    if (paired) {
        OpenRing<banks, false>();
        RunGmm<banks, Pass::Up, true>(up, ends, dot, experts, cuts[0], cuts[1], 0, sequence LIQUID_TRACE_ARG);
        CloseRing<banks, false>();
#ifdef __DAV_C310_VEC__
        // The next ring reuses UB with a different packed/expanded layout.
        SetFlag<HardEvent::MTE3_MTE2>(0);
        WaitFlag<HardEvent::MTE3_MTE2>(0);
#endif
        sequence = 0;
    }
    OpenRing<banks, true>();
    constexpr int lead = 2;
    for (int wave = paired ? 1 : 0; wave < parts + lead; ++wave) {
        if (wave < parts) {
            RunGmm<banks, Pass::Up>(up, ends, dot, experts, cuts[wave], cuts[wave + 1],
                                wave, sequence LIQUID_TRACE_ARG);
        }
        if (wave >= lead) {
            const int ready = wave - lead;
            RunGmm<banks, Pass::Down>(reduce, ends, dot, experts, cuts[ready], cuts[ready + 1],
                                  ready, sequence LIQUID_TRACE_ARG);
        }
    }
    CloseRing<banks, true>();
#ifdef __DAV_C310_VEC__
#ifdef DEEPEP_LIQUID_TRACE
    // AIV1 uses words 0..17. Clear the helper marker on routing changes.
    auto* helper = trace + (static_cast<int>(TraceStage::ReturnQuant) * TraceSpan::lanes + blocks + worker)
                           * TraceSpan::words + 18;
    asc_store_dev(helper, shareReturn ? asc_get_system_cycle() : static_cast<int64_t>(0));
#endif
    for (int flag = headFlag; flag < emptyEnd; ++flag)
        asc_sync_inter_wait(PIPE_MTE3, flag);
    if (early) asc_sync_inter_wait(PIPE_MTE3, earlySend);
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
    int rank, int slots, int width, int local, int capacitySlots LIQUID_TRACE_HOST_PARAM)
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
            down, downParams, downChannels, liquid256::Wire{rank, slots, width, local, capacitySlots} LIQUID_TRACE_ARG);
    } else {
        liquid256::gmm::LiquidGmmActivation<2><<<28, nullptr, stream>>>(x, packed, params, ends, dot, channels,
            rowScales, expertIds, smooth, codes, scales, base, prefix, localQ, localS, txQ, txS, index,
            down, downParams, downChannels, liquid256::Wire{rank, slots, width, local, capacitySlots} LIQUID_TRACE_ARG);
    }
}

#endif
