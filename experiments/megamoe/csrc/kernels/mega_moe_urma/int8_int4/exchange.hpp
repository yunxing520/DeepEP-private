#pragma once

#include <kernel_operator.h>
#include <simt_api/device_functions.h>
#include "liquid_trace.hpp"
#if defined(__NPU_DEVICE__)
#include "kernels/mega_moe_urma/common/mega_moe_transport.hpp"
#endif

namespace liquid256 {
constexpr int shortSlots = 10 * 8;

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
// The epoch goes out on the payload's ordered queue, so the peer sees it
// after every PUT of this kernel and no Quiet has to precede it.
__aicore__ inline void PeerHandshakeQp(__gm__ uint8_t* base, int rank, int peer)
{
    constexpr uint32_t stride = MegaMoeUrma::kSignalSlotBytes;
    auto* epoch = reinterpret_cast<__gm__ uint64_t*>(base + (16 + peer) * stride);
    const uint64_t sequence = AscendC::ReadGmBypassDCache(epoch) + 1;
    AscendC::WriteGmBypassDCache(epoch, sequence);
    asc_sync_data_barrier(DSB_DDR);
    aclshmemx_udma_qp_put_nbi<uint8_t, PIPE_S, ACLSHMEMX_UDMA_OP_CONFIG_SO>(
        base + rank * stride, reinterpret_cast<__gm__ uint8_t*>(epoch), nullptr, sizeof(uint64_t), peer,
        MegaMoeUrma::kCommunicationQp, 0U);
    MegaMoeUrma::WaitStartAtLeast(base + peer * stride, sequence);
}

// The previous Return handshake already retired every reader of this peer's
// dispatch rows and prefix. Its Combine reads only the fixed return region.
// Short batches use the first word of each slot on QP0. Large batches use one
// immutable local sequence and three independent incoming QP0 signals.
constexpr int signalStride = MegaMoeUrma::kSignalSlotBytes;
constexpr int headSignal = 64;
constexpr int tailSignal = 72;
constexpr int returnSignal = 80;
// The rows from the end of the first eighth to the middle of the second
// quarter of the destination's experts form the middle cut. Its own signal
// lets Gather start before the last rows land.
constexpr int middleSignal = 88;
constexpr int senders = 15;
static_assert(headSignal >= MegaMoeUrma::kSignalCopyBytes &&
              returnSignal + sizeof(uint64_t) <= signalStride && middleSignal + sizeof(uint64_t) <= signalStride);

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

__aicore__ inline void PostDispatch(__gm__ uint8_t* base, __gm__ int32_t* ends,
    __gm__ uint8_t* codes, __gm__ uint8_t* scales, Wire w, int peer LIQUID_TRACE_PARAM)
{
    LIQUID_TRACE_SCOPE(TraceStage::Dispatch, get_block_idx());
    auto* epoch = LocalEpoch(base, peer);
    const uint64_t sequence = ReadGmBypassDCache(epoch) + 1;
    WriteGmBypassDCache(epoch, sequence);
    asc_sync_data_barrier(DSB_DDR);
    LIQUID_TRACE_MARK(2);
    const int begin = peer * w.local;
    const int start = begin ? (begin - 1) / 8 * 8 : 0;
    const int first = begin ? ReadGmBypassDCache(ends + begin - 1) : 0;
    const int head = ReadGmBypassDCache(ends + begin + gmm::HeadExperts(w.local) - 1) - first;
    const int rows = ReadGmBypassDCache(ends + begin + w.local - 1) - first;
    const int target = w.Inbox() + w.rank * w.slots * w.width;
    LIQUID_TRACE_MARK(9);
    MegaMoeUrma::Put(base, 4096 + (w.rank * w.Experts() + start) * 4,
                     reinterpret_cast<__gm__ uint8_t*>(ends + start), (begin + w.local - start) * 4, peer);
    LIQUID_TRACE_MARK(10);
    MegaMoeUrma::Put(base, w.Inbox() + (16 * w.width + 4 * w.rank) * w.slots,
                     scales + first * 4, rows * 4, peer);
    LIQUID_TRACE_MARK(11);
    MegaMoeUrma::Put(base, target, codes + first * w.width, head * w.width, peer);
    LIQUID_TRACE_MARK(12);
    PublishEpoch(base, w.rank, peer, headSignal);
    LIQUID_TRACE_MARK(13);
    // The middle cut goes out right behind the head of the same edge. Both
    // are posted before this launch waits for the incoming heads.
    const int middle = ReadGmBypassDCache(ends + begin + gmm::MiddleExperts(w.local) - 1) - first;
    MegaMoeUrma::Put(base, target + head * w.width, codes + (first + head) * w.width,
                     (middle - head) * w.width, peer);
    PublishEpoch(base, w.rank, peer, middleSignal);
#ifdef DEEPEP_LIQUID_TRACE
    asc_store_dev(timer.record + 23, asc_get_system_cycle());
#endif
    LIQUID_TRACE_MARK(3);
    MegaMoeUrma::WaitStartAtLeast(base + peer * signalStride + headSignal, sequence);
    LIQUID_TRACE_MARK(4);
#ifdef DEEPEP_LIQUID_TRACE
    asc_store_dev(timer.record + 15, static_cast<int64_t>(head));
    asc_store_dev(timer.record + 16, static_cast<int64_t>(rows - head));
#endif
}

// The tail goes out in a launch of its own. The dispatch launch ends as soon
// as the heads have arrived, about 20 us after its start; the tails follow
// at about the time they had when the dispatch launch still held them back.
__aicore__ inline void PostDispatchRest(__gm__ uint8_t* base, __gm__ int32_t* ends,
    __gm__ uint8_t* codes, Wire w, int lane LIQUID_TRACE_PARAM)
{
    const int peer = MegaMoeUrma::PeerForOwner(w.rank, lane);
#ifdef DEEPEP_LIQUID_TRACE
    // The tail publish time keeps the record word the dispatch launch used
    // for it before the tails moved into this launch.
    auto* record = trace + (static_cast<int>(TraceStage::Dispatch) * TraceSpan::lanes + lane) * TraceSpan::words;
#endif
    const int begin = peer * w.local;
    const int first = begin ? ReadGmBypassDCache(ends + begin - 1) : 0;
    const int middle = ReadGmBypassDCache(ends + begin + gmm::MiddleExperts(w.local) - 1) - first;
    const int rows = ReadGmBypassDCache(ends + begin + w.local - 1) - first;
    const int target = w.Inbox() + w.rank * w.slots * w.width;
    MegaMoeUrma::Put(base, target + middle * w.width, codes + (first + middle) * w.width,
                     (rows - middle) * w.width, peer);
#ifdef DEEPEP_LIQUID_TRACE
    asc_store_dev(record + 14, asc_get_system_cycle());
#endif
    PublishEpoch(base, w.rank, peer, tailSignal);
}

// The middle cut gates the first AIV1 gather, the tail signal the second.
__aicore__ inline void WaitDispatchCut(__gm__ uint8_t* base, Wire w, int owner, int offset LIQUID_TRACE_PARAM)
{
    const int peer = MegaMoeUrma::PeerForOwner(w.rank, owner);
    const uint64_t sequence = ReadGmBypassDCache(LocalEpoch(base, peer));
#ifdef DEEPEP_LIQUID_TRACE
    auto* record = trace + (static_cast<int>(TraceStage::Dispatch) * TraceSpan::lanes + owner) * TraceSpan::words;
    const int word = offset == middleSignal ? 6 : 19;
    asc_store_dev(record + word, asc_get_system_cycle());
#endif
    MegaMoeUrma::WaitStartAtLeast(base + peer * signalStride + offset, sequence);
#ifdef DEEPEP_LIQUID_TRACE
    asc_store_dev(record + word + 2, asc_get_system_cycle());
#endif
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
#endif

extern "C" __global__ __aicore__ void LiquidSend(__gm__ uint8_t* base, __gm__ int32_t* ends,
    __gm__ uint8_t* codes, __gm__ uint8_t* scales, Wire w, int returning LIQUID_TRACE_PARAM)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C310_VEC__
    AscendC::InitSocState();
    const int peer = MegaMoeUrma::PeerForOwner(w.rank, get_block_idx());
#ifdef DEEPEP_LIQUID_STATIC
    if (!returning && w.slots > shortSlots) {
        PostDispatch(base, ends, codes, scales, w, peer LIQUID_TRACE_ARG);
        return;
    }
#endif
    LIQUID_TRACE_SCOPE(returning ? TraceStage::Return : TraceStage::Dispatch, get_block_idx());
#ifdef DEEPEP_LIQUID_STATIC
    // The short path publishes its epochs on QP0. The dispatch does not wait
    // for the peer before its puts: the previous Return handshake of this rank
    // already saw the peer's return epoch, which the peer publishes after it
    // gathered this rank's dispatch rows.
    LIQUID_TRACE_MARK(2);
#endif
    if (returning) {
        ends = reinterpret_cast<__gm__ int32_t*>(base + 4096) + peer * w.Experts();
    }
    const int dest = returning ? w.rank : peer;
    const int begin = dest * w.local;
    const int first = begin ? AscendC::ReadGmByPassDCache(ends + begin - 1) : 0;
    const int count = AscendC::ReadGmByPassDCache(ends + begin + w.local - 1) - first;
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
    const int offset = returning ? w.Return() : w.Inbox();
    const int capacity = returning ? w.slots : 16 * w.slots;
    const int src = returning ? peer * w.slots : first;
    const int dst = returning ? first : w.rank * w.slots;
    for (int i = 0; i < count; i += 128) {
        const int n = count - i < 128 ? count - i : 128;
        MegaMoeUrma::Put(base, offset + (dst + i) * w.width, codes + (src + i) * w.width, n * w.width, peer);
        MegaMoeUrma::Put(base, offset + capacity * w.width + (dst + i) * 4, scales + (src + i) * 4, n * 4, peer);
    }
    LIQUID_TRACE_MARK(3);
    // The epoch goes out on the same ordered queue behind the payload, and
    // no later kernel of a short batch rewrites the source buffers, so the
    // queue is not drained here.
    LIQUID_TRACE_MARK(4);
#ifdef DEEPEP_LIQUID_STATIC
    // Publish only after the payload is visible. Even empty edges advance
    // all three epochs. Kernel completion joins the 15 incoming edges.
    PeerHandshakeQp(base, w.rank, peer);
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

#ifdef DEEPEP_LIQUID_STATIC
namespace liquid256 {
extern "C" __global__ __aicore__ void LiquidSendRest(__gm__ uint8_t* base, __gm__ int32_t* ends,
    __gm__ uint8_t* codes, Wire w LIQUID_TRACE_PARAM)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C310_VEC__
    AscendC::InitSocState();
    PostDispatchRest(base, ends, codes, w, get_block_idx() LIQUID_TRACE_ARG);
#endif
}
}

extern "C" void liquid_send_rest(void* stream, uint8_t* base, int32_t* ends, uint8_t* codes,
                                 int rank, int slots, int width, int local, int capacitySlots LIQUID_TRACE_HOST_PARAM)
{
    liquid256::Wire w{rank, slots, width, local, capacitySlots};
    liquid256::LiquidSendRest<<<15, nullptr, stream>>>(base, ends, codes, w LIQUID_TRACE_ARG);
}
#endif

namespace liquid256 {
#ifdef DEEPEP_LIQUID_STATIC
// With at most 80 slots, a warp can scan the entire input in three steps.
// Produce the packed position of each original slot, including masked slots.
template <typename Index>
__simt_vf__ __aicore__ LAUNCH_BOUND(threads) inline void RouteSmall(
    __gm__ const Index* ids, __gm__ int32_t* inverse, __gm__ int32_t* ends, int experts, int slots)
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
            if (slot) inverse[item] = prefix;
            else ends[key] = prefix;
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
__simd_callee__ inline void CountBank(AscendC::Reg::RegTensor<uint16_t>& counts, AscendC::Reg::RegTensor<uint32_t>& bank,
                                      AscendC::Reg::RegTensor<uint32_t>& keys, uint32_t index, AscendC::Reg::MaskReg& words)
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
    using namespace AscendC;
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
        Simt::VF_CALL<RouteSmall<Index>>(Simt::Dim3{threads}, ids, inverse, ends, experts, slots);
    } else {
        auto* histogram = reinterpret_cast<__ubuf__ int32_t*>(0);
        using namespace AscendC;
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

// The route counts of this rank for the experts of one destination, written
// into a private buffer and sent to the peer's prefix inbox.
__aicore__ inline void SendRouteCounts(__gm__ uint8_t* base, const int (&keys)[8], __gm__ int32_t* buffer,
                                       Wire w, int dest)
{
    const int experts = 16 * w.local;
    const int begin = dest * w.local;
    const int start = begin ? (begin - 1) / 8 * 8 : 0;
    const int n = begin + w.local - start;
    for (int i = 0; i < n; ++i) {
        int total = 0;
#pragma unroll
        for (int s = 0; s < 8; ++s) total += keys[s] <= start + i;
        buffer[i] = total;
    }
    // The stores above stay in the data cache of this core. Write their lines
    // back before the PUT reads them.
    const uint64_t firstLine = reinterpret_cast<uint64_t>(buffer) & ~63ULL;
    const uint32_t lineBytes = (reinterpret_cast<uint64_t>(buffer) + n * 4 - firstLine + 63) / 64 * 64;
    GlobalTensor<uint8_t> lines;
    lines.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(firstLine), lineBytes);
    for (uint32_t i = 0; i < lineBytes; i += 64) {
        AscendC::DataCacheCleanAndInvalid<uint8_t, AscendC::CacheLine::SINGLE_CACHE_LINE,
                                         AscendC::DcciDst::CACHELINE_OUT>(lines[i]);
    }
    asc_sync_data_barrier(DSB_DDR);
    MegaMoeUrma::Put(base, 4096 + (w.rank * experts + start) * 4, reinterpret_cast<__gm__ uint8_t*>(buffer), n * 4,
                     dest);
}

// A batch of one token per rank routes, quantizes and dispatches in one
// launch. Blocks 0 to 14 own the peer edges of LiquidSend and block 15 the
// rows of this rank. Each reads the eight ids, quantizes the token when a
// route reaches its destination into a private scratch row and sends that
// row by address, so no packed copy and no barrier stand between routing,
// quantization and sending. Blocks 16 to 55 write the routing tables the
// later kernels read. The inbox layout is the one LiquidSend produces.
extern "C" __global__ __aicore__ void LiquidShortDispatch(
    __gm__ bfloat16_t* x, __gm__ float* smooth, __gm__ uint8_t* scratch, __gm__ const int32_t* ids,
    __gm__ int32_t* inverse, __gm__ int32_t* ends, __gm__ int8_t* packed, __gm__ float* packedScale,
    __gm__ uint8_t* base, Wire w LIQUID_TRACE_PARAM)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C310_VEC__
    const int block = GetBlockIdx();
    InitSocState();
    const int experts = 16 * w.local;
    constexpr int slots = 8;
    int keys[slots];
#pragma unroll
    for (int s = 0; s < slots; ++s) {
        const int id = ids[s];
        keys[s] = id >= 0 && id < experts ? id : experts;
    }
    if (block >= 16) {
        LIQUID_TRACE_SCOPE(TraceStage::Route, block);
        // Later kernels read the ends of every expert and the rank of every
        // slot. These blocks stay off the sending path.
        const int helper = block - 16;
        constexpr int helpers = blocks - 16;
        for (int e = helper; e < experts; e += helpers) {
            int total = 0;
#pragma unroll
            for (int s = 0; s < slots; ++s) total += keys[s] <= e;
            AscendC::WriteGmBypassDCache(ends + e, total);
        }
        if (helper < slots) {
            int rank = 0;
#pragma unroll
            for (int j = 0; j < slots; ++j) rank += keys[j] < keys[helper] || (keys[j] == keys[helper] && j < helper);
            AscendC::WriteGmBypassDCache(inverse + helper, rank);
        }
        { LIQUID_TRACE_SCOPE(TraceStage::Pack, block); }
        return;
    }
    const bool local = block == 15;
    const int dest = local ? w.rank : MegaMoeUrma::PeerForOwner(w.rank, block);
    // Scratch holds, per block, one quantized row, one scale per slot and the
    // route counts for the destination's experts.
    auto* codesScratch = scratch + block * slots * w.width;
    auto* scaleScratch = reinterpret_cast<__gm__ float*>(scratch + 16 * slots * w.width) + block * slots;
    auto* prefixScratch = reinterpret_cast<__gm__ int32_t*>(scratch + 16 * slots * (w.width + 4))
                         + block * (w.local + 8);
    int first = 0;
    int count = 0;
    int rows[slots];
    {
        LIQUID_TRACE_SCOPE(TraceStage::Route, block);
        const int firstExpert = dest * w.local;
    #pragma unroll
        for (int s = 0; s < slots; ++s) first += keys[s] < firstExpert;
    #pragma unroll
        for (int s = 0; s < slots; ++s) {
            int rank = 0;
    #pragma unroll
            for (int j = 0; j < slots; ++j) rank += keys[j] < keys[s] || (keys[j] == keys[s] && j < s);
            const bool mine = keys[s] >= firstExpert && keys[s] < firstExpert + w.local;
            rows[s] = mine ? rank - first : -1;
            count += mine;
        }
    }
    if (count == 0 && !local) {
        // An empty edge still sends its route counts and advances both epochs.
        { LIQUID_TRACE_SCOPE(TraceStage::Pack, block); }
        LIQUID_TRACE_SCOPE(TraceStage::Dispatch, block);
        LIQUID_TRACE_MARK(2);
        SendRouteCounts(base, keys, prefixScratch, w, dest);
        LIQUID_TRACE_MARK(3);
        LIQUID_TRACE_MARK(4);
        PeerHandshakeQp(base, w.rank, dest);
        return;
    }
    {
        LIQUID_TRACE_SCOPE(TraceStage::Pack, block);
        TPipe pipe;
        TQue<QuePosition::VECIN, 1> inputs;
        TQue<QuePosition::VECOUT, 1> outputs;
        TBuf<TPosition::VECCALC> scratchRow;
        pipe.InitBuffer(inputs, 1, w.width * sizeof(bfloat16_t));
        pipe.InitBuffer(outputs, 1, w.width + 32);
        pipe.InitBuffer(scratchRow, 2 * w.width * sizeof(float));
        GlobalTensor<bfloat16_t> gX;
        GlobalTensor<float> gSmooth, gScales, gRowScale;
        GlobalTensor<int8_t> gCodes, gScratchCodes;
        gX.SetGlobalBuffer(x);
        gSmooth.SetGlobalBuffer(smooth);
        if (local) {
            gCodes.SetGlobalBuffer(packed);
            gScales.SetGlobalBuffer(packedScale);
        } else {
            gScratchCodes.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(codesScratch));
            gRowScale.SetGlobalBuffer(scaleScratch);
        }
        auto* values = reinterpret_cast<__ubuf__ float*>(scratchRow.Get<float>().GetPhyAddr());
        DataCopy(scratchRow.Get<float>()[w.width], gSmooth, w.width);
        auto in = inputs.AllocTensor<bfloat16_t>();
        DataCopy(in, gX, w.width);
        inputs.EnQue(in);
        // The counts go out while the token row is on its way to UB.
        if (!local) SendRouteCounts(base, keys, prefixScratch, w, dest);
        auto data = inputs.DeQue<bfloat16_t>();
        auto out = outputs.AllocTensor<int8_t>();
        row_quant::SmoothRow(reinterpret_cast<__ubuf__ bfloat16_t*>(data.GetPhyAddr()), values + w.width, values,
                             reinterpret_cast<__ubuf__ int8_t*>(out.GetPhyAddr()), w.width / 64);
        inputs.FreeTensor(data);
        outputs.EnQue(out);
        auto ready = outputs.DeQue<int8_t>();
        // Rows go to their positions in the destination's segment, which
        // makes them contiguous in the scratch and on the wire.
#pragma unroll
        for (int s = 0; s < slots; ++s) {
            if (rows[s] < 0) continue;
            if (local) {
                DataCopy(gCodes[(first + rows[s]) * w.width], ready, w.width);
                DataCopyPad(gScales[first + rows[s]], ready[w.width].ReinterpretCast<float>(), {1U, 4U, 0U, 0U, 0U});
            } else {
                DataCopy(gScratchCodes[rows[s] * w.width], ready, w.width);
                DataCopyPad(gRowScale[rows[s]], ready[w.width].ReinterpretCast<float>(), {1U, 4U, 0U, 0U, 0U});
            }
        }
        outputs.FreeTensor(ready);
    }
    if (local) return;
    {
        LIQUID_TRACE_SCOPE(TraceStage::Dispatch, block);
        // The scratch row and scales were stored by MTE3 and must be in GM
        // before the PUTs read them.
        LIQUID_TRACE_MARK(2);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
        MegaMoeUrma::Put(base, w.Inbox() + w.rank * w.slots * w.width, codesScratch, count * w.width, dest);
        MegaMoeUrma::Put(base, w.Inbox() + 16 * w.slots * w.width + w.rank * w.slots * 4,
                         reinterpret_cast<__gm__ uint8_t*>(scaleScratch), count * 4, dest);
        LIQUID_TRACE_MARK(3);
        LIQUID_TRACE_MARK(4);
        PeerHandshakeQp(base, w.rank, dest);
    }
#endif
}

extern "C" void liquid_short_dispatch(void* stream, bfloat16_t* x, float* smooth, uint8_t* scratch,
    int32_t* ids, int32_t* inverse, int32_t* ends, int8_t* packed, float* packedScale, uint8_t* base,
    int rank, int slots, int width, int local, int capacitySlots LIQUID_TRACE_HOST_PARAM)
{
    LiquidShortDispatch<<<blocks, nullptr, stream>>>(
        x, smooth, scratch, ids, inverse, ends, packed, packedScale, base,
        Wire{rank, slots, width, local, capacitySlots} LIQUID_TRACE_ARG);
}
#endif


// For each (expert, source), assign the intersection of its source-major
// wire interval and its expert-major GMM interval. Only valid rows get a map.
// With `gather`, the warp copies the rows it just mapped as well: it knows
// both offsets, so no barrier and no second pass are needed.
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
        // Spreading the sources of one expert over warps balances a hot expert.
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
        for (int i = lane; i < count; i += 32) {
            index[row + i] = src * slots + first - sendBase + i;
            expertId[row + i] = e;
        }
        if constexpr (gather) {
            // Rows of this rank sit in the packed buffer at their route
            // position; rows of a peer sit in its inbox segment.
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
    Wire w LIQUID_TRACE_PARAM)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C310_VEC__
    LIQUID_TRACE_SCOPE(TraceStage::Map, get_block_idx());
    auto* summaries = reinterpret_cast<__gm__ int32_t*>(base + 4096);
    Simt::VF_CALL<BuildMap<false>>(Simt::Dim3{threads}, summaries, ends, groups, index, expert, stats, w.rank,
                                   w.slots, w.local, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0);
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
            const bool local = mapped >= localBegin && mapped < localBegin + w.slots;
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
#ifdef DEEPEP_LIQUID_STATIC
        if (w.slots > shortSlots) {
            const int head = groups[gmm::HeadExperts(w.local) - 1];
            GatherRuns(q, s, srcQ, srcS, dstQ, dstS, ends, index, w, 0, head, get_block_idx(), blocks);
            return;
        }
#endif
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
                           int rank, int slots, int width, int local, int capacitySlots LIQUID_TRACE_HOST_PARAM)
{
    liquid256::Wire w{rank, slots, width, local, capacitySlots};
    liquid256::LiquidMap<<<liquid256::blocks, nullptr, stream>>>(base, ends, groups, index, expert, stats, w LIQUID_TRACE_ARG);
}

// Build the map and gather the dispatch rows in one launch: the gather of
// every block reads the map of every other block, so a hard barrier stands
// between the two.
#ifdef DEEPEP_LIQUID_STATIC
namespace liquid256 {
extern "C" __schedmode__(1) __global__ __aicore__ void LiquidMapGather(
    __gm__ uint8_t* base, __gm__ int32_t* ends, __gm__ int64_t* groups, __gm__ int32_t* index,
    __gm__ int32_t* expert, __gm__ int32_t* stats, __gm__ uint32_t* srcQ, __gm__ float* srcS,
    __gm__ uint32_t* dstQ, __gm__ float* dstS, Wire w LIQUID_TRACE_PARAM)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C310_VEC__
    LIQUID_TRACE_SCOPE(TraceStage::Map, get_block_idx());
    InitSocState();
    auto* summaries = reinterpret_cast<__gm__ int32_t*>(base + 4096);
    auto* inbox = base + w.Inbox();
    auto* q = reinterpret_cast<__gm__ uint32_t*>(inbox);
    auto* s = reinterpret_cast<__gm__ float*>(inbox + 16 * w.slots * w.width);
    if (w.slots == 8) {
        // A batch of one token per rank: the warp that maps an (expert,
        // source) pair copies its rows at once, so the launch needs neither
        // the barrier nor the second SIMT pass.
        Simt::VF_CALL<BuildMap<true>>(Simt::Dim3{threads}, summaries, ends, groups, index, expert, stats, w.rank,
                                      w.slots, w.local, q, s, srcQ, srcS, dstQ, dstS, w.width);
        return;
    }
    Simt::VF_CALL<BuildMap<false>>(Simt::Dim3{threads}, summaries, ends, groups, index, expert, stats, w.rank,
                                   w.slots, w.local, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0);
    // Every one of the 56 AIVs of the die takes part in this barrier.
    AscendC::SyncAll<true>();
    if (w.slots > shortSlots) {
        // Large batches gather the head rows here; the MIX kernel gathers the rest.
        GatherRuns(q, s, srcQ, srcS, dstQ, dstS, ends, index, w, 0, groups[gmm::HeadExperts(w.local) - 1],
                   get_block_idx(), blocks);
    } else {
        // Short batches copy one row per block with SIMT threads.
        Simt::VF_CALL<MoveRows<Gather>>(Simt::Dim3{threads}, q, s, srcQ, srcS, dstQ, dstS, ends,
                                         groups, index, w.rank, w.slots, w.local, w.width / 4);
    }
#endif
}
}  // namespace liquid256
#endif

extern "C" void liquid_map_gather(void* stream, uint8_t* base, int32_t* ends, int64_t* groups, int32_t* index,
    int32_t* expert, int32_t* stats, uint32_t* srcQ, float* srcS, uint32_t* dstQ, float* dstS,
    int rank, int slots, int width, int local, int capacitySlots LIQUID_TRACE_HOST_PARAM)
{
    liquid256::Wire w{rank, slots, width, local, capacitySlots};
    liquid256::LiquidMapGather<<<liquid256::blocks, nullptr, stream>>>(
        base, ends, groups, index, expert, stats, srcQ, srcS, dstQ, dstS, w LIQUID_TRACE_ARG);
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
    const int cut = begin + expertIds[end - 1] + (peer < source);
    return cut ? ReadGmBypassDCache(prefix + cut - 1) - first : 0;
}

// One UDMA PUT carries at most this many return rows.
constexpr int returnPutRows = 256;

// Post rows of one peer to the return inbox in bounded PUTs.
__aicore__ inline void PutReturnRows(__gm__ uint8_t* base, int inbox, int dstRow, __gm__ int8_t* src, int rows,
                                     int width, int peer)
{
    while (rows > 0) {
        const int step = rows < returnPutRows ? rows : returnPutRows;
        MegaMoeUrma::Put(base, inbox + dstRow * width, reinterpret_cast<__gm__ uint8_t*>(src), step * width, peer);
        dstRow += step;
        src += step * width;
        rows -= step;
    }
}

// The epilogue of MIX feeds the return links while Cube and AIV0 still work
// on FC2. AIV1 quantizes consecutive pieces of the rows and posts each piece
// as soon as it is complete. The first piece is small so that the links start
// early; a piece never crosses the FC2 FIX boundary of its rows.
__aicore__ inline void ReturnEpilogue(__gm__ uint8_t* base, __gm__ int32_t* dot, __gm__ float* channels,
    __gm__ float* rowScales, __gm__ int32_t* expertIds, __gm__ int64_t* groups, __gm__ int32_t* destinations,
    __gm__ int8_t* codes, __gm__ float* scales, __gm__ int32_t* completion, Wire w LIQUID_TRACE_PARAM)
{
    const int worker = get_block_idx();
    const int workers = get_block_num();
    const int rows = groups[w.local - 1];
    auto* arrivals = completion + gmm::secondDownCounter * gmm::readyStride;
    auto* decisions = arrivals + gmm::decisionWord;
    auto* ready = completion + gmm::secondReturnCounter * gmm::readyStride;
    const int first = gmm::ReturnFirstPiece(w.width);
    // Rows of later quarters are left to the launch after MIX.
    const int limit = groups[gmm::returnQuarters * gmm::FixQuarter(w.local) - 1];
    int row = 0;
    int pieces = 0;
    int fixed = 0;
#ifdef DEEPEP_LIQUID_TRACE
    int64_t lastDone = 0;
#endif
    while (row < rows && row < limit && pieces < gmm::decisionSlots) {
        int want = row + (pieces ? gmm::returnPiece : first);
        if (want > limit) want = limit;
        const int end = want < rows ? want : rows;
        // Wait, once each and in order, for the FIX flags of the quarters that
        // contain the rows of this piece. After waiting, rows below the end
        // of quarter `fixed` are complete. The wait runs on the MTE2 pipe:
        // the scalar unit must not reach the arrival barrier below before
        // this core's own Cube has been seen, or the barrier would let a
        // worker read column tiles that slower Cubes have not written yet.
        while (fixed == 0 || (fixed < gmm::returnQuarters && groups[fixed * gmm::FixQuarter(w.local) - 1] < end)) {
            asc_sync_intra_wait(PIPE_MTE2, gmm::firstFixFlag + 2 * fixed);
            SetFlag<HardEvent::MTE2_S>(0);
            WaitFlag<HardEvent::MTE2_S>(0);
            ++fixed;
        }
        // Worker 0 reads the number of weight producers that are done and
        // stops the epilogue once too many of them have finished: a piece
        // quantized after the Cube is idle delays the 56-AIV launch. The
        // decision of a piece has a word of its own, so a slow reader can
        // never mistake it for the decision of a later piece.
        AtomicAdd(arrivals, 1);
        while (ReadGmBypassDCache(arrivals) < workers * (pieces + 1)) {}
        if (worker == 0) {
            const bool late = ReadGmBypassDCache(completion + gmm::cubeIssueCounter * gmm::readyStride) > gmm::cubeIssueLimit;
            WriteGmBypassDCache(decisions + pieces, late ? 2 : 1);
        }
        while (ReadGmBypassDCache(decisions + pieces) == 0) {}
        if (ReadGmBypassDCache(decisions + pieces) == 2) break;
        SetFlag<HardEvent::S_MTE2>(0);
        WaitFlag<HardEvent::S_MTE2>(0);
#ifdef DEEPEP_LIQUID_TRACE
        if (pieces == 0) {
            auto* record = trace + (static_cast<int>(TraceStage::ReturnQuant) * TraceSpan::lanes + blocks + worker) *
                           TraceSpan::words;
            asc_store_dev(record + 2, asc_get_system_cycle());
        }
#endif
        row_quant::ProjectRows<Return>(dot, channels, rowScales, expertIds, nullptr, codes, scales,
                                       destinations, row, end, w.width, worker, workers);
        SetFlag<HardEvent::MTE3_S>(0);
        WaitFlag<HardEvent::MTE3_S>(0);
#ifdef DEEPEP_LIQUID_TRACE
        lastDone = asc_get_system_cycle();
#endif
        AtomicAdd(ready, 1);
        if (worker < 15) {
            const int peer = MegaMoeUrma::PeerForOwner(w.rank, worker);
            const int begin = w.rank * w.local;
            auto* prefix = reinterpret_cast<__gm__ int32_t*>(base + 4096) + peer * w.Experts();
            const int first = begin ? ReadGmBypassDCache(prefix + begin - 1) : 0;
            const int sent = ReturnPrefix(prefix, expertIds, destinations, first, begin, peer, w.slots, row);
            const int limit = ReturnPrefix(prefix, expertIds, destinations, first, begin, peer, w.slots, end);
            while (ReadGmBypassDCache(ready) < workers * (pieces + 1)) {}
            if (limit > sent) {
                PutReturnRows(base, w.Return(), first + sent, codes + (peer * w.slots + sent) * w.width,
                              limit - sent, w.width, peer);
            }
#ifdef DEEPEP_LIQUID_TRACE
            auto* record = trace + (static_cast<int>(TraceStage::ReturnQuant) * TraceSpan::lanes + blocks + worker) *
                           TraceSpan::words;
            asc_store_dev(record + 4, asc_get_system_cycle());
#endif
        }
        row = end;
        ++pieces;
    }
    // Worker 0 publishes the first row the epilogue did not return. A piece is
    // clipped to the rows whose FIX the Cube publishes and to the rows of
    // this rank, so its size cannot be derived from the piece count.
    if (worker == 0) WriteGmBypassDCache(decisions + gmm::decisionSlots, row);
#ifdef DEEPEP_LIQUID_TRACE
    auto* record = trace + (static_cast<int>(TraceStage::ReturnQuant) * TraceSpan::lanes + blocks + worker) *
                   TraceSpan::words;
    if (pieces == 0) asc_store_dev(record + 2, asc_get_system_cycle());
    asc_store_dev(record + 3, lastDone);
    asc_store_dev(record + 5, static_cast<int64_t>(row * (worker + 1) / workers - row * worker / workers));
#endif
}
#endif

// Continue the QP0 stream started by the epilogue cuts. All scales are sent
// together once the last code for this peer is available.
extern "C" __schedmode__(1) __global__ __aicore__ void LiquidReturn(
    __gm__ uint8_t* base, __gm__ int32_t* dot, __gm__ float* channels, __gm__ float* rowScales,
    __gm__ int32_t* expertIds, __gm__ int64_t* groups, __gm__ int32_t* destinations,
    __gm__ int8_t* codes, __gm__ float* scales, __gm__ int32_t* completion, Wire w LIQUID_TRACE_PARAM)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C310_VEC__
    InitSocState();
    const int owner = GetBlockIdx();
    const int peer = owner < 15 ? MegaMoeUrma::PeerForOwner(w.rank, owner) : w.rank;
    const int begin = w.rank * w.local;
    auto* prefix = reinterpret_cast<__gm__ int32_t*>(base + 4096) + peer * w.Experts();
    const int first = owner < 15 && begin ? ReadGmBypassDCache(prefix + begin - 1) : 0;
    const int total = owner < 15 ? ReadGmBypassDCache(prefix + begin + w.local - 1) - first : 0;
    // Rows before this offset were returned by the epilogue; AIV1 worker 0
    // wrote it behind the decision words of the epilogue's arrival row.
    const int head = ReadGmBypassDCache(
        completion + gmm::secondDownCounter * gmm::readyStride + gmm::decisionWord + gmm::decisionSlots);
    const int remaining = groups[w.local - 1] - head;
    int sent = owner < 15 ? ReturnPrefix(prefix, expertIds, destinations, first, begin, peer, w.slots, head) : 0;
    // Pieces of at most two epilogue pieces keep the links fed after MIX.
    int parts = (remaining + 2 * gmm::returnPiece - 1) / (2 * gmm::returnPiece);
    parts = parts < 1 ? 1 : (parts > 4 ? 4 : parts);
#ifdef DEEPEP_LIQUID_TRACE
    int64_t firstReady = 0;
    int64_t firstPosted = 0;
    int64_t scaleStart = 0;
    int64_t scaleEnd = 0;
#endif
    {
        LIQUID_TRACE_SCOPE(TraceStage::ReturnQuant, owner);
#ifdef DEEPEP_LIQUID_TRACE
        asc_store_dev(timer.record + 2, static_cast<int64_t>(parts));
#endif
        int row = head;
        for (int part = 1; part <= parts; ++part) {
            const int end = head + (part * remaining + parts - 1) / parts;
#ifdef DEEPEP_LIQUID_TRACE
            const int mark = 3 + (part - 1) * 5;
            const int rows = end - row;
            asc_store_dev(timer.record + mark + 4,
                          static_cast<int64_t>(rows * (owner + 1) / blocks - rows * owner / blocks));
            timer.mark(mark);
#endif
            row_quant::ProjectRows<Return>(dot, channels, rowScales, expertIds, nullptr, codes, scales,
                                           destinations, row, end, w.width);
            row = end;
            LIQUID_TRACE_MARK(mark + 1);
            // Every AIV participates, including empty stripes and empty ranks.
            SyncAll();
            LIQUID_TRACE_MARK(mark + 2);
            if (owner < 15) {
#ifdef DEEPEP_LIQUID_TRACE
                if (part == 1) firstReady = asc_get_system_cycle();
#endif
                const int limit = sent == total || part == parts ? total :
                    ReturnPrefix(prefix, expertIds, destinations, first, begin, peer, w.slots, end);
                if (limit > sent) {
                    PutReturnRows(base, w.Return(), first + sent, codes + (peer * w.slots + sent) * w.width,
                                  limit - sent, w.width, peer);
                }
                // Include peers whose entire payload was posted by the epilogue cuts.
                if (total && limit == total && (part == 1 || sent < total)) {
#ifdef DEEPEP_LIQUID_TRACE
                    scaleStart = asc_get_system_cycle();
#endif
                    MegaMoeUrma::Put(base, w.Return() + w.slots * w.width + first * 4,
                        reinterpret_cast<__gm__ uint8_t*>(scales + peer * w.slots), total * 4, peer);
#ifdef DEEPEP_LIQUID_TRACE
                    scaleEnd = asc_get_system_cycle();
#endif
                }
                sent = limit;
#ifdef DEEPEP_LIQUID_TRACE
                if (part == 1) firstPosted = asc_get_system_cycle();
#endif
            }
            LIQUID_TRACE_MARK(mark + 3);
        }
    }
    if (owner < 15) {
#ifdef DEEPEP_LIQUID_TRACE
        TraceSpan timer(trace, TraceStage::Return, owner);
        // The first two marks delimit the first submission opportunity,
        // including for an empty edge. Word five identifies the overlap.
        asc_store_dev(timer.record + 3, timer.start);
        timer.start = firstReady;
        asc_store_dev(timer.record + 2, firstPosted);
        asc_store_dev(timer.record + 5, static_cast<int64_t>(parts));
        asc_store_dev(timer.record + 6, scaleEnd);
        asc_store_dev(timer.record + 7, scaleStart);
#endif
        // Publish behind both payloads on QP0 before draining the local
        // queue. Even empty edges retire the prefix and release the peer.
        const uint64_t sequence = ReadGmBypassDCache(LocalEpoch(base, peer));
        PublishEpoch(base, w.rank, peer, returnSignal);
        LIQUID_TRACE_MARK(8);
        MegaMoeUrma::Quiet(peer);
        LIQUID_TRACE_MARK(4);
        MegaMoeUrma::WaitStartAtLeast(base + peer * signalStride + returnSignal, sequence);
    }
#endif
}

extern "C" void liquid_return(void* stream, uint8_t* base, int32_t* dot, float* channels, float* rowScales,
    int32_t* expertIds, int64_t* groups, int32_t* destinations, int8_t* codes, float* scales,
    int32_t* completion, int rank, int slots, int width, int local, int capacitySlots LIQUID_TRACE_HOST_PARAM)
{
    Wire w{rank, slots, width, local, capacitySlots};
    LiquidReturn<<<blocks, nullptr, stream>>>(
        base, dot, channels, rowScales, expertIds, groups, destinations, codes, scales, completion,
        w LIQUID_TRACE_ARG);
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
// Keep the partial sum in FP32 registers. Signed shifts extend each packed
// byte before conversion. BF16 rounding precedes weighting for every slot.
constexpr AscendC::Reg::CastTrait widenCode = {AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::UNKNOWN,
    AscendC::Reg::MaskMergeMode::ZEROING, AscendC::RoundMode::UNKNOWN};

template <bool masked>
__simd_vf__ inline void CombineRow(__ubuf__ int8_t* codes, __ubuf__ bfloat16_t* dst, int active, int width)
{
    using namespace AscendC::Reg;
    auto mask = CreateMask<float, MaskPattern::ALL>();
    auto* meta = reinterpret_cast<__ubuf__ float*>(codes + 8 * width);
    // Load the scale and the route weight of every active slot once, for all
    // channel vectors of the row.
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
            RegTensor<int32_t> code;
            RegTensor<int8_t> packed;
            RegTensor<float> value;
            // The cast extends each signed byte to a lane; no shifts are needed.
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
extern "C" __schedmode__(1) __global__ __aicore__ void LiquidGmmActivation(
    __gm__ int8_t* x, __gm__ uint8_t* packed, __gm__ int64_t* ends,
    __gm__ int32_t* dot, __gm__ float* channels, __gm__ float* rowScales, __gm__ int32_t* expertIds,
    __gm__ float* smooth, __gm__ int8_t* codes, __gm__ float* scales, __gm__ int32_t* completion,
    __gm__ uint8_t* base, __gm__ int32_t* prefix, __gm__ uint32_t* localQ, __gm__ float* localS,
    __gm__ int32_t* index, __gm__ uint8_t* down,
    __gm__ float* downChannels, Wire w LIQUID_TRACE_PARAM)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
#if defined(__DAV_C310_CUBE__) || defined(__DAV_C310_VEC__)
    asc_init();
    const int experts = w.local;
    const int n = w.local == 24 ? 2560 : 3072;
    const int k = w.width;
    auto* gathered = completion + gatherCounter * readyStride;
    auto* received = completion + peerCounter * readyStride;
    auto* receivedMiddle = completion + (gmm::returnCounter + 1) * readyStride;
#ifdef __DAV_C310_VEC__
    if (get_subblockid() == 1 && get_block_idx() <= gmm::cubeIssueCounter) {
        AscendC::WriteGmBypassDCache(completion + get_block_idx() * gmm::readyStride, 0);
        // The epilogue keeps one decision word per piece on its arrival row.
        if (get_block_idx() == gmm::secondDownCounter) {
            for (int i = 1; i <= gmm::decisionSlots; ++i)
                AscendC::WriteGmBypassDCache(completion + gmm::secondDownCounter * gmm::readyStride + gmm::decisionWord + i - 1, 0);
        }
    }
#endif
    AscendC::SyncAll<false>();
#ifdef __DAV_C310_VEC__
    if (get_subblockid() == 1) {
        const int worker = get_block_idx();
        const int workers = get_block_num();
        // AIV1 gathers the middle cut as soon as its signal arrives and the
        // last half once the tail signal arrives, while AIV0 expands the FC1
        // weights and Cube consumes the head.
#ifdef DEEPEP_LIQUID_TRACE
        auto* record = trace + (static_cast<int>(TraceStage::Gather) * TraceSpan::lanes + worker) * TraceSpan::words;
        asc_store_dev(record + 4, asc_get_system_cycle());
#endif
        auto* inbox = base + w.Inbox();
        auto* q = reinterpret_cast<__gm__ uint32_t*>(inbox);
        auto* s = reinterpret_cast<__gm__ float*>(inbox + 16 * w.slots * w.width);
        int begin = ends[HeadExperts(experts) - 1];
        const int middle = ends[MiddleExperts(experts) - 1];
        if (worker < 15) {
            WaitDispatchCut(base, w, worker, middleSignal LIQUID_TRACE_ARG);
            AscendC::AtomicAdd(receivedMiddle, 1);
        }
        while (AscendC::ReadGmBypassDCache(receivedMiddle) < senders) {}
        AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(0);
#ifdef DEEPEP_LIQUID_TRACE
        asc_store_dev(record + 2, asc_get_system_cycle());
#endif
        GatherRuns(q, s, localQ, localS, reinterpret_cast<__gm__ uint32_t*>(x), rowScales,
                   prefix, index, w, begin, middle, worker, workers);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
        AscendC::AtomicAdd(gathered, 1);
#ifdef DEEPEP_LIQUID_TRACE
        asc_store_dev(record + 5, asc_get_system_cycle());
#endif
        begin = middle;
        if (worker < 15) {
            WaitDispatchCut(base, w, worker, tailSignal LIQUID_TRACE_ARG);
            AscendC::AtomicAdd(received, 1);
        }
        while (AscendC::ReadGmBypassDCache(received) < senders) {}
        AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(0);
        GatherRuns(q, s, localQ, localS, reinterpret_cast<__gm__ uint32_t*>(x), rowScales,
                   prefix, index, w, begin, ends[experts - 1], worker, workers);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
        AscendC::AtomicAdd(gathered + readyStride, 1);
#ifdef DEEPEP_LIQUID_TRACE
        asc_store_dev(record + 3, asc_get_system_cycle());
#endif
        Activate(dot, ends, experts, n / 2, k, channels, rowScales, expertIds, smooth, codes, scales,
                 completion LIQUID_TRACE_ARG);
        if (worker < 15) DrainDispatch(w, worker LIQUID_TRACE_ARG);
        LIQUID_TRACE_SCOPE(TraceStage::ReturnQuant, blocks + worker);
        ReturnEpilogue(base, dot, downChannels, scales, expertIds, ends, index, x, rowScales,
                       completion, w LIQUID_TRACE_ARG);
        return;
    }
#endif
    uint32_t sequence = 0;
    RunGmm<2, Pass::Up>(x, packed, nullptr, ends, dot, experts, n, k, completion, sequence LIQUID_TRACE_ARG);
    RunGmm<2, Pass::Down>(codes, down, nullptr, ends, dot, experts, k, n / 2, completion,
                          sequence LIQUID_TRACE_ARG);
#endif
}
}  // namespace liquid256::gmm

extern "C" void liquid_gmm_activation(void* stream, int8_t* x, uint8_t* packed,
    int64_t* ends, int32_t* dot, float* channels, float* rowScales, int32_t* expertIds, float* smooth,
    int8_t* codes, float* scales, int32_t* completion, uint8_t* base, int32_t* prefix,
    uint32_t* localQ, float* localS, int32_t* index, uint8_t* down, float* downChannels,
    int rank, int slots, int width, int local, int capacitySlots LIQUID_TRACE_HOST_PARAM)
{
    liquid256::gmm::LiquidGmmActivation<<<28, nullptr, stream>>>(x, packed, ends, dot, channels,
        rowScales, expertIds, smooth, codes, scales, completion, base, prefix, localQ, localS, index,
        down, downChannels, liquid256::Wire{rank, slots, width, local, capacitySlots} LIQUID_TRACE_ARG);
}

#endif
