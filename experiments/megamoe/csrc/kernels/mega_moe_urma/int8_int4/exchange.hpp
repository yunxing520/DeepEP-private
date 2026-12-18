#pragma once

#include <kernel_operator.h>
#include "pipeline_timer.hpp"
#include <simt_api/device_functions.h>
#if defined(__NPU_DEVICE__)
#include "kernels/mega_moe_urma/common/mega_moe_transport.hpp"
#endif

namespace liquid256 {
// Routing in one kernel, ported from DeepEP-gpt6.3. Each slot gets the position it will have
// after sorting by expert (masked slots last), and ends[e] is the number of rows up to expert e.
constexpr int routeShortSlots = 10 * 8;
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
constexpr int maxExperts = 640;
constexpr int stripeUnit = 1 << 16;
constexpr int countMask = stripeUnit - 1;
static_assert(blocks * routeStripe >= 512 * 8);
static_assert(512 * 8 < stripeUnit / 2);

template <typename Index>
__simt_vf__ __aicore__ LAUNCH_BOUND(threads) inline void RouteLarge(
    __gm__ const Index* ids, __gm__ int32_t* inverse, __gm__ int32_t* ends,
    __ubuf__ int32_t* histogram, int experts, int slots)
{
    const int tid = Simt::GetThreadIdx<0>();
    const int lane = tid % 32;
    const int warp = tid / 32;
    const int first = Simt::GetBlockIdx() * routeStripe;
    auto* keys = histogram + maxExperts + 1;
    for (int e = tid; e <= experts; e += threads) histogram[e] = 0;
    Simt::ThreadBarrier();
    for (int j = tid; j < slots; j += threads) {
        const Index id = ids[j];
        const int key = id >= 0 && id < experts ? static_cast<int>(id) : experts;
        Simt::AtomicAdd(histogram + key, j < first ? stripeUnit + 1 : 1);
        if (j >= first && j < first + routeStripe) keys[j - first] = key;
    }
    Simt::ThreadBarrier();
    // Each warp reduces its own prefix. Distribute expert ends across
    // blocks so each GM position has exactly one writer.
    constexpr int warps = threads / 32;
    for (int e = Simt::GetBlockIdx() * warps + warp; e < experts; e += blocks * warps) {
        int total = 0;
        for (int j = lane; j <= e; j += 32) total += histogram[j] & countMask;
        const int end = Simt::WarpReduceAddSync(total);
        if (lane == 0) ends[e] = end;
    }
    for (int i = warp; i < routeStripe && first + i < slots; i += warps) {
        const int key = keys[i];
        int count = 0;
        for (int e = lane; e < key; e += 32) count += histogram[e] & countMask;
        for (int j = lane; j < i; j += 32) count += keys[j] == key;
        const int row = Simt::WarpReduceAddSync(count) + histogram[key] / stripeUnit;
        if (lane == 0) inverse[first + i] = row;
    }
}

template <typename Index>
__global__ __aicore__ void LiquidRoute(__gm__ Index* ids, __gm__ int32_t* inverse,
                                       __gm__ int32_t* ends, int experts, int slots)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C310_VEC__
    if (slots <= routeShortSlots) {
        Simt::VF_CALL<RouteSmall<Index>>(Simt::Dim3{threads}, ids, inverse, ends, experts, slots);
    } else {
        auto* histogram = reinterpret_cast<__ubuf__ int32_t*>(0);
        Simt::VF_CALL<RouteLarge<Index>>(Simt::Dim3{threads}, ids, inverse, ends, histogram, experts, slots);
    }
#endif
}

extern "C" void liquid_route(void* stream, int32_t* ids, int32_t* inverse, int32_t* ends,
                             int experts, int slots, int bytes)
{
    if (bytes == 8) {
        LiquidRoute<int64_t><<<blocks, nullptr, stream>>>(
            reinterpret_cast<int64_t*>(ids), inverse, ends, experts, slots);
    } else {
        LiquidRoute<int32_t><<<blocks, nullptr, stream>>>(ids, inverse, ends, experts, slots);
    }
}

// Metadata is a matrix of exclusive expert ends, indexed [source, global expert].
// Each rank sends only its local row. No payload depends on a host split list.
struct Wire {
    int rank;
    int slots;
    int width;
    int local;

    __aicore__ inline int Experts() const { return 16 * local; }
    __aicore__ inline int Inbox() const { return 4096 + 16 * Experts() * 4; }
    __aicore__ inline int Return() const { return Inbox() + 16 * slots * (width + 4); }
};

// Per-forward words of the fused dispatch kernel (see liquid256::fused). The reduce kernel, the last
// kernel of a forward, zeroes them for the next one.
constexpr int flagWords = 64;

extern "C" __global__ __aicore__ void LiquidBarrier(__gm__ uint8_t* base, int rank, __gm__ int64_t* trace, int slot)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    mega_timer::init(trace); mega_timer::mark(trace, slot, 0);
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

    mega_timer::mark(trace, slot, 1);
}

// One AIV owns both directions of a peer edge, after DeepEP-gpt6.3. The first 2 KiB of the
// workspace hold the incoming sequences, one slot per peer; the per-peer local counters follow.
// Both sides of an edge advance to the same sequence before either continues, so the three
// barrier kernels become handshakes inside the send kernel.
__aicore__ inline uint64_t StartSequence(__gm__ uint8_t* base, int peer)
{
    constexpr uint32_t stride = MegaMoeUrma::kSignalSlotBytes;
    static_assert(2 * 16 * stride <= 4096);
    auto* epoch = reinterpret_cast<__gm__ uint64_t*>(base + (16 + peer) * stride);
    const uint64_t sequence = AscendC::ReadGmByPassDCache(epoch) + 1ULL;
    AscendC::WriteGmByPassDCache(epoch, sequence);
    return sequence;
}

// A plain send does not close with a handshake. Once its transfer is complete at the peer it
// writes this forward's sequence into the second word of its slot there; the receiver waits for
// that word before it reads the summaries or the payload of the source. The next forward's start
// publication clears the word again.
__aicore__ inline void PublishReady(__gm__ uint8_t* base, int rank, int peer, uint64_t sequence,
                                     AscendC::LocalTensor<uint64_t> signal)
{
    constexpr uint32_t stride = MegaMoeUrma::kSignalSlotBytes;
    signal.SetValue(0, sequence);
    signal.SetValue(1, sequence);
    signal.SetValue(2, 0U);
    signal.SetValue(3, 0U);
    const int eventId = 0;
    AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(eventId);
    AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(eventId);
    auto* remoteSlot = reinterpret_cast<__gm__ uint64_t*>(aclshmem_ptr(base + rank * stride, peer));
    AscendC::GlobalTensor<uint64_t> done;
    done.SetGlobalBuffer(remoteSlot);
    done.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
    AscendC::DataCopy(done, signal, MegaMoeUrma::kSignalCopyBytes / sizeof(uint64_t));
    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(eventId);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(eventId);
}

__aicore__ inline void PeerHandshake(__gm__ uint8_t* base, int rank, int peer, AscendC::LocalTensor<uint64_t> signal)
{
    constexpr uint32_t stride = MegaMoeUrma::kSignalSlotBytes;
    static_assert(2 * 16 * stride <= 4096);
    const uint64_t sequence = StartSequence(base, peer);
    MegaMoeUrma::PublishDone(base, rank * stride, peer, sequence, signal, 0);
    MegaMoeUrma::WaitStartAtLeast(base + peer * stride, sequence);
}

extern "C" __global__ __aicore__ void LiquidSend(__gm__ uint8_t* base, __gm__ int32_t* ends,
    __gm__ uint8_t* codes, __gm__ uint8_t* scales, Wire w, int returning, int handshake,
    __gm__ int32_t* flags, int chunks, int waiters, int per, __gm__ int64_t* trace, int slot)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    mega_timer::init(trace); mega_timer::mark(trace, slot, 0);
#ifdef __DAV_C310_VEC__
    AscendC::InitSocState();
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> storage;
    pipe.InitBuffer(storage, MegaMoeUrma::kSignalCopyBytes);
    const auto signal = storage.Get<uint64_t>();
    // The flags of one chunk are copied in and checked from UB: waiting on the copy stalls the
    // block without issuing instructions, and a busy loop here slowed the epilogue by half.
    AscendC::TBuf<AscendC::TPosition::VECCALC> flagStorage;
    pipe.InitBuffer(flagStorage, 256);
    const auto flagLocal = flagStorage.Get<int32_t>();
    AscendC::GlobalTensor<int32_t> gFlags;
    gFlags.SetGlobalBuffer(flags);
    const int peer = MegaMoeUrma::PeerForOwner(w.rank, get_block_idx());
    // handshake: 0 none (a barrier kernel ran before), 1 a start handshake and, after a plain send,
    // a readiness word at the peer, 2 a start handshake and a closing handshake.
    uint64_t sequence = 0;
    // A peer may only overwrite the inbox of the previous forward once its last consumer retired.
    if (handshake && !returning) {
        sequence = StartSequence(base, peer);
        MegaMoeUrma::PublishDone(base, w.rank * MegaMoeUrma::kSignalSlotBytes, peer, sequence, signal, 0);
        MegaMoeUrma::WaitStartAtLeast(base + peer * MegaMoeUrma::kSignalSlotBytes, sequence);
    }
    if (returning) {
        ends = reinterpret_cast<__gm__ int32_t*>(base + 4096) + peer * w.Experts();
    }
    const int dest = returning ? w.rank : peer;
    const int begin = dest * w.local;
    const int firstAll = begin ? AscendC::ReadGmByPassDCache(ends + begin - 1) : 0;
    if (!returning) {
        MegaMoeUrma::Put(base, 4096 + w.rank * w.Experts() * 4,
                         reinterpret_cast<__gm__ uint8_t*>(ends), w.Experts() * 4, peer);
    }
    const int offset = returning ? w.Return() : w.Inbox();
    const int capacity = returning ? w.slots : 16 * w.slots;
    // A chunked return walks the local experts in chunks of `per`. Every chunk waits for the flags
    // of its epilogue rows, and its puts are issued without a quiet in between, so the transfer of
    // a chunk overlaps the epilogue of the next. A plain send is one pass over the whole range.
    const bool chunked = returning && flags != nullptr;
    // Marks for the pipeline timer: point 2 is reached once the start handshake is done, point 3 once
    // every transfer of this block is complete, so [0, 2), [2, 3) and [3, 1) split the launch.
    mega_timer::mark(trace, slot, 2);
    const int passes = chunked ? chunks : 1;
    int total = 0;
    for (int pass = 0; pass < passes; ++pass) {
        int from = begin;
        int stop = begin + w.local;
        if (chunked) {
            from = begin + pass * per;
            stop = from + per < stop ? from + per : stop;
            bool ready = false;
            while (!ready) {
                const int eventId = 0;
                DataCopy(flagLocal, gFlags[pass * 64], 64);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(eventId);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(eventId);
                ready = true;
                for (int b = 0; b < waiters; ++b) ready = ready && flagLocal.GetValue(b) != 0;
                // At most 64 epilogue blocks flag one chunk, so the loop above may only read the first 64.
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(eventId);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(eventId);
            }
            // Fine mode: the rows of this chunk are ready.
            if (pass == 0) mega_timer::put(trace, slot, 1, mega_timer::now());
        }
        const int first = from ? AscendC::ReadGmByPassDCache(ends + from - 1) : 0;
        const int count = AscendC::ReadGmByPassDCache(ends + stop - 1) - first;
        const int src = returning ? peer * w.slots + first - firstAll : first;
        const int dst = returning ? first : w.rank * w.slots;
        for (int i = 0; i < count; i += 128) {
            const int n = count - i < 128 ? count - i : 128;
            MegaMoeUrma::Put(base, offset + (dst + i) * w.width, codes + (src + i) * w.width, n * w.width, peer);
            MegaMoeUrma::Put(base, offset + capacity * w.width + (dst + i) * 4, scales + (src + i) * 4, n * 4, peer);
        }
        total += count;
    }
    // Fine mode: every transfer is queued; what follows is waiting for the card and the peer.
    mega_timer::put(trace, slot, 2, mega_timer::now());
    if (!returning || total) MegaMoeUrma::Quiet(peer);
    mega_timer::mark(trace, slot, 3);
    // The payload is visible at the peer. A plain send in mode 1 only publishes its readiness; every
    // other send closes with a handshake, so both sides may continue as if a barrier had passed.
    if (handshake && (handshake == 2 || returning)) PeerHandshake(base, w.rank, peer, signal);
    if (handshake == 1 && !returning) PublishReady(base, w.rank, peer, sequence, signal);
    // Every block is past the flags, so the next forward may reuse them.
    if (returning && flags != nullptr && get_block_idx() == 0) {
        for (int i = 0; i < chunks * 64; ++i) AscendC::WriteGmByPassDCache(flags + i, static_cast<int32_t>(0));
    }
#endif
    mega_timer::mark(trace, slot, 1);
}
}  // namespace liquid256

extern "C" void liquid_barrier(void* stream, uint8_t* base, int rank, int64_t* trace, int slot)
{
    liquid256::LiquidBarrier<<<1, nullptr, stream>>>(base, rank, trace, slot);
}

extern "C" void liquid_send(void* stream, uint8_t* base, int32_t* ends, uint8_t* codes,
                             uint8_t* scales, int rank, int slots, int width, int local, int returning,
                             int handshake, int32_t* flags, int chunks, int waiters, int per,
                             int64_t* trace, int slot)
{
    liquid256::Wire w{rank, slots, width, local};
    liquid256::LiquidSend<<<15, nullptr, stream>>>(
        base, ends, codes, scales, w, returning, handshake, flags, chunks, waiters, per, trace, slot);
}

namespace liquid256 {
// For each (expert, source), assign the intersection of its source-major
// wire interval and its expert-major GMM interval. Only valid rows get a map.
__simt_vf__ __aicore__ LAUNCH_BOUND(threads) inline void BuildMap(
    __gm__ int32_t* summaries, __gm__ int32_t* selfEnds, __gm__ int64_t* groupEnds,
    __gm__ int32_t* index, __gm__ int32_t* expertId, __gm__ int32_t* inverse, __gm__ const int32_t* permutation,
    __gm__ int64_t* groupRel, __gm__ int32_t* compactStore, __gm__ int32_t* stats, int rank, int slots, int local,
    int perChunk, int chunkStride, int worker, int workers)
{
    const int lane = Simt::GetThreadIdx<0>() % 32;
    const int experts = local * 16;
    const int base = rank * local;
    for (int pair = worker * 8 + Simt::GetThreadIdx<0>() / 32;
         pair < local * 16; pair += workers * 8) {
        const int e = pair / 16;
        const int src = pair % 16;
        // With chunking, rows of one chunk of experts stay compact so each chunk is a matrix of its own.
        const int chunkFirst = perChunk ? e / perChunk * perChunk : 0;
        int part = 0;
        int beforeChunk = 0;
        int mine = 0;
        if (lane < 16) {
            auto* ends = lane == rank ? selfEnds : summaries + lane * experts;
            const int before = base ? ends[base - 1] : 0;
            const int stop = base + e + (lane < src);
            part = stop ? ends[stop - 1] - before : 0;
            const int chunkStop = base + chunkFirst;
            beforeChunk = chunkStop ? ends[chunkStop - 1] - before : 0;
            mine = ends[base + e] - (base + e ? ends[base + e - 1] : 0);
        }
        const int row = Simt::WarpReduceAddSync(part);
        const int chunkRow = perChunk ? Simt::WarpReduceAddSync(beforeChunk) : 0;
        // Rows of this expert from every source. The receive statistics of the layer accumulate
        // here, which removes the torch ops that used to follow the reduce kernel.
        const int total = Simt::WarpReduceAddSync(mine);
        auto* ends = src == rank ? selfEnds : summaries + src * experts;
        const int first = base + e ? ends[base + e - 1] : 0;
        const int count = ends[base + e] - first;
        const int sendBase = base ? ends[base - 1] : 0;
        if (src == 15 && lane == 0) {
            groupEnds[e] = row + count;
            if (perChunk) groupRel[e] = row + count - chunkRow;
            if (stats != nullptr) stats[e] += total;
        }
        const int compact = perChunk ? (chunkFirst / perChunk) * chunkStride + row - chunkRow : row;
        for (int i = lane; i < count; i += 32) {
            const int wire = src * slots + first - sendBase + i;
            index[row + i] = wire;
            expertId[compact + i] = e;
            if (perChunk) compactStore[compact + i] = wire;
        }
    }
    // Sorted position -> slot inverts to slot -> sorted position for the final gather.
    // With the routing kernel the inverse map already exists, so no permutation is given.
    for (int j = worker * threads + Simt::GetThreadIdx<0>();
         permutation != nullptr && j < slots; j += workers * threads) {
        inverse[permutation[j]] = j;
    }
}

extern "C" __global__ __aicore__ void LiquidMap(__gm__ uint8_t* base, __gm__ int32_t* ends,
    __gm__ int64_t* groups, __gm__ int32_t* index, __gm__ int32_t* expert, __gm__ int32_t* inverse,
    __gm__ const int32_t* permutation, Wire w, __gm__ int64_t* groupRel, __gm__ int32_t* compactStore,
    __gm__ int32_t* stats, int perChunk, int chunkStride, int wait, __gm__ int64_t* trace, int slot)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    mega_timer::init(trace); mega_timer::mark(trace, slot, 0);
#ifdef __DAV_C310_VEC__
    // A plain send publishes the readiness of its source in the second word of the source's slot.
    // The summaries of that source are complete only once the word holds this forward's sequence,
    // which the start handshake left in the local counter of the source. Point 2 is that moment.
    if (wait) {
        constexpr uint32_t stride = MegaMoeUrma::kSignalSlotBytes;
        for (uint32_t src = 0; src < 16U; ++src) {
            if (src == static_cast<uint32_t>(w.rank)) continue;
            const uint64_t sequence =
                AscendC::ReadGmByPassDCache(reinterpret_cast<__gm__ uint64_t*>(base + (16 + src) * stride));
            auto* ready = reinterpret_cast<__gm__ uint64_t*>(base + src * stride) + 1;
            while (AscendC::ReadGmByPassDCache(ready) != sequence) {
            }
        }
    }
    mega_timer::mark(trace, slot, 2);
    auto* summaries = reinterpret_cast<__gm__ int32_t*>(base + 4096);
    Simt::VF_CALL<BuildMap>(Simt::Dim3{threads}, summaries, ends, groups, index, expert, inverse, permutation,
                            groupRel, compactStore, stats, w.rank, w.slots, w.local, perChunk, chunkStride,
                            AscendC::GetBlockIdx(), blocks);
#endif

    mega_timer::mark(trace, slot, 1);
}

// Gather into GMM order, scatter back to the original source segments, then
// restore the local TopK slot order. Q and scale always share the same index.
enum Move { Gather, Scatter, Unpack };
template <int phase>
__simt_vf__ __aicore__ LAUNCH_BOUND(threads) inline void MoveRows(
    __gm__ uint32_t* wireQ, __gm__ float* wireS, __gm__ uint32_t* srcQ, __gm__ float* srcS,
    __gm__ uint32_t* dstQ, __gm__ float* dstS, __gm__ int32_t* ends, __gm__ int64_t* groups,
    __gm__ int32_t* index, int rank, int slots, int local, int width, int perChunk, int chunkStride)
{
    const int tid = Simt::GetThreadIdx<0>();
    const int begin = rank ? ends[rank * local - 1] : 0;
    const int end = ends[(rank + 1) * local - 1];
    const int rows = phase == Unpack ? ends[16 * local - 1] : static_cast<int>(groups[local - 1]);
    // Eight rows are in flight per block, one per 32 threads. With a single row per block the copy
    // is bound by the load latency of its successive rows, not by bandwidth.
    constexpr int lanes = 32;
    constexpr int inFlight = threads / lanes;
    const int part = tid / lanes;
    const int lane = tid % lanes;
    for (int row = Simt::GetBlockIdx() * inFlight + part; row < rows; row += blocks * inFlight) {
        const int mapped = index[row];
        int from = row;
        int to = row;
        bool remote = false;
        if constexpr (phase == Gather) {
            remote = mapped / slots != rank;
            from = remote ? mapped : begin + mapped % slots;
            if (perChunk) {
                int e = 0;
                while (groups[e] <= row) ++e;
                const int c = e / perChunk;
                to = c * chunkStride + static_cast<int>(row - (c ? groups[c * perChunk - 1] : 0));
            }
        } else if constexpr (phase == Scatter) {
            to = mapped;
        } else {
            remote = row < begin || row >= end;
            from = remote ? row : rank * slots + row - begin;
            to = mapped;
        }
        auto* q = remote ? wireQ : srcQ;
        auto* s = remote ? wireS : srcS;
        if (lane == 0) dstS[to] = s[from];
        // Load four stripes per thread before any store so the loads overlap.
        constexpr int stripe = 4;
        for (int first = lane; first < width; first += lanes * stripe) {
            uint32_t values[stripe];
#pragma unroll
            for (int k = 0; k < stripe; ++k) {
                const int i = first + k * lanes;
                values[k] = i < width ? q[from * width + i] : 0u;
            }
#pragma unroll
            for (int k = 0; k < stripe; ++k) {
                const int i = first + k * lanes;
                if (i < width) dstQ[to * width + i] = values[k];
            }
        }
    }
}

// Ported from DeepEP-gpt6.3 (GatherRuns). The map is expert-major with consecutive rows from the
// same source, so a run inside an eight-row stripe is copied in one piece and never crosses a
// source boundary. Four on-chip banks keep the loads of a stripe ahead of its stores.
#if defined(DEEPEP_LIQUID_STATIC) && defined(__DAV_C310_VEC__)
__aicore__ inline void GatherRuns(__gm__ uint32_t* wireQ, __gm__ float* wireS,
    __gm__ uint32_t* localQ, __gm__ float* localS, __gm__ uint32_t* dstQ, __gm__ float* dstS,
    __gm__ int32_t* ends, __gm__ int64_t* groups, __gm__ int32_t* index, Wire w)
{
    constexpr int rowsPerStripe = 8;
    constexpr int banks = 4;
    constexpr int bankBytes = rowsPerStripe * (4096 + sizeof(float));
    static_assert(banks * bankBytes <= 248 * 1024);
    AscendC::InitSocState();
    const int rows = static_cast<int>(groups[w.local - 1]);
    const int localBegin = w.rank * w.slots;
    const int first = w.rank ? ends[w.rank * w.local - 1] : 0;
    AscendC::GlobalTensor<uint32_t> codesOut;
    AscendC::GlobalTensor<float> scalesOut;
    codesOut.SetGlobalBuffer(dstQ);
    scalesOut.SetGlobalBuffer(dstS);
    for (int bank = 0; bank < banks; ++bank) AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(bank);
    int bank = 0;
    for (int start = static_cast<int>(AscendC::GetBlockIdx()) * rowsPerStripe; start < rows;
         start += static_cast<int>(AscendC::GetBlockNum()) * rowsPerStripe) {
        const int stop = start + rowsPerStripe < rows ? start + rowsPerStripe : rows;
        for (int row = start; row < stop;) {
            const int mapped = index[row];
            const bool local = mapped >= localBegin && mapped < localBegin + w.slots;
            const int from = local ? first + mapped - localBegin : mapped;
            const int available = w.slots - mapped % w.slots;
            int count = 1;
            while (row + count < stop && count < available && index[row + count] == mapped + count) ++count;
            AscendC::GlobalTensor<uint32_t> codesIn;
            AscendC::GlobalTensor<float> scalesIn;
            codesIn.SetGlobalBuffer(local ? localQ : wireQ);
            scalesIn.SetGlobalBuffer(local ? localS : wireS);
            const int words = w.width / 4;
            const AscendC::LocalTensor<uint32_t> codes(AscendC::TPosition::VECCALC, bank * bankBytes,
                                                       rowsPerStripe * words);
            const AscendC::LocalTensor<float> scales(AscendC::TPosition::VECCALC, bank * bankBytes + rowsPerStripe * w.width,
                                                     rowsPerStripe);
            const AscendC::DataCopyExtParams scaleCopy{1U, static_cast<uint32_t>(count * sizeof(float)), 0U, 0U, 0U};
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(bank);
            AscendC::DataCopy(codes, codesIn[from * words], count * words);
            AscendC::DataCopyPad(scales, scalesIn[from], scaleCopy, {false, 0U, 0U, 0.0f});
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(bank);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(bank);
            AscendC::DataCopy(codesOut[row * words], codes, count * words);
            AscendC::DataCopyPad(scalesOut[row], scales, scaleCopy);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(bank);
            bank = (bank + 1) % banks;
            row += count;
        }
    }
    for (int i = 0; i < banks; ++i) AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(i);
}
#endif

extern "C" __global__ __aicore__ void LiquidMove(__gm__ uint8_t* base, __gm__ uint32_t* srcQ,
    __gm__ float* srcS, __gm__ uint32_t* dstQ, __gm__ float* dstS, __gm__ int32_t* ends,
    __gm__ int64_t* groups, __gm__ int32_t* index, Wire w, int phase, int perChunk, int chunkStride, __gm__ int64_t* trace, int slot)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    mega_timer::init(trace); mega_timer::mark(trace, slot, 0);
#ifdef __DAV_C310_VEC__
    const int capacity = phase == Unpack ? w.slots : 16 * w.slots;
    auto* data = base + (phase == Unpack ? w.Return() : w.Inbox());
    auto* q = reinterpret_cast<__gm__ uint32_t*>(data);
    auto* s = reinterpret_cast<__gm__ float*>(data + capacity * w.width);
    if (phase == Gather) {
        // Large batches without expert chunks take the vector gather. The SIMT version keeps the
        // chunked layout, the small batches and the hidden widths above 4096.
        if (perChunk == 0 && w.slots > routeShortSlots && w.width <= 4096) {
            GatherRuns(q, s, srcQ, srcS, dstQ, dstS, ends, groups, index, w);
            mega_timer::mark(trace, slot, 1);
            return;
        }
        Simt::VF_CALL<MoveRows<Gather>>(Simt::Dim3{threads}, q, s, srcQ, srcS, dstQ, dstS, ends,
                                         groups, index, w.rank, w.slots, w.local, w.width / 4, perChunk, chunkStride);
    } else if (phase == Scatter) {
        Simt::VF_CALL<MoveRows<Scatter>>(Simt::Dim3{threads}, q, s, srcQ, srcS, dstQ, dstS, ends,
                                          groups, index, w.rank, w.slots, w.local, w.width / 4, perChunk, chunkStride);
    } else {
        Simt::VF_CALL<MoveRows<Unpack>>(Simt::Dim3{threads}, q, s, srcQ, srcS, dstQ, dstS, ends,
                                         groups, index, w.rank, w.slots, w.local, w.width / 4, perChunk, chunkStride);
    }
#endif

    mega_timer::mark(trace, slot, 1);
}
}  // namespace liquid256

extern "C" void liquid_map(void* stream, uint8_t* base, int32_t* ends, int64_t* groups,
                           int32_t* index, int32_t* expert, int32_t* inverse, int32_t* permutation,
                           int rank, int slots, int width, int local,
                           int64_t* groupRel, int32_t* compactStore, int32_t* stats, int perChunk, int chunkStride,
                           int wait, int64_t* trace, int slot)
{
    liquid256::Wire w{rank, slots, width, local};
    liquid256::LiquidMap<<<liquid256::blocks, nullptr, stream>>>(
        base, ends, groups, index, expert, inverse, permutation, w, groupRel, compactStore, stats, perChunk, chunkStride,
        wait, trace, slot);
}

extern "C" void liquid_move(void* stream, uint8_t* base, uint32_t* srcQ, float* srcS, uint32_t* dstQ,
                            float* dstS, int32_t* ends, int64_t* groups, int32_t* index,
                            int rank, int slots, int width, int local, int phase, int perChunk, int chunkStride, int64_t* trace, int slot)
{
    liquid256::Wire w{rank, slots, width, local};
    liquid256::LiquidMove<<<liquid256::blocks, nullptr, stream>>>(
        base, srcQ, srcS, dstQ, dstS, ends, groups, index, w, phase, perChunk, chunkStride, trace, slot);
}
namespace liquid256 {
// Combine ported from DeepEP-gpt6.3 (LiquidCombine). One token's valid contributions are loaded
// together with their scales and TopK weights, the partial sum stays in FP32 registers, and
// BF16 rounding precedes the weighting of every slot. Local experts bypass the wire.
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

// A queue entry holds eight Q rows, eight independently fetched FP32 scales (one 32-byte block
// each) and a contiguous row of TopK weights.
constexpr int metaBytes = 9 * 32;

__aicore__ inline int LoadContributions(const ReturnRows& src, int token,
                                        AscendC::TQue<AscendC::QuePosition::VECIN, 2>& inputs)
{
    auto codes = inputs.AllocTensor<int8_t>();
    auto meta = codes[8 * src.length].ReinterpretCast<float>();
    AscendC::GlobalTensor<float> weights;
    weights.SetGlobalBuffer(src.weights + token * 8);
    AscendC::DataCopy(meta[64], weights, 8);
    int active = 0;
    for (int s = 0; s < 8; ++s) {
        const int j = src.inverse[token * 8 + s];
        if (j >= src.valid) continue;
        const bool local = j >= src.begin && j < src.end;
        const int row = local ? j + src.localOffset : j;
        AscendC::GlobalTensor<int8_t> data;
        AscendC::GlobalTensor<float> scale;
        data.SetGlobalBuffer((local ? src.localQ : src.remoteQ) + row * src.width + src.column);
        scale.SetGlobalBuffer((local ? src.localScale : src.remoteScale) + row);
        AscendC::DataCopy(codes[s * src.length], data, src.length);
        AscendC::DataCopyPad(meta[s * 8], scale, {1U, 4U, 0U, 0U, 0U}, {false, 0U, 0U, 0.0f});
        active |= 1 << s;
    }
    inputs.EnQue(codes);
    return active;
}

#ifdef __DAV_C310_VEC__
constexpr AscendC::Reg::CastTrait toFloat = {AscendC::Reg::RegLayout::UNKNOWN, AscendC::Reg::SatMode::NO_SAT,
                                             AscendC::Reg::MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_RINT};
constexpr AscendC::Reg::CastTrait toBf16 = {AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::NO_SAT,
                                            AscendC::Reg::MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_RINT};
constexpr AscendC::Reg::CastTrait fromBf16 = {AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::UNKNOWN,
                                              AscendC::Reg::MaskMergeMode::ZEROING, AscendC::RoundMode::UNKNOWN};

__simd_callee__ inline void RoundBF16(AscendC::Reg::RegTensor<float>& v, AscendC::Reg::MaskReg& mask)
{
    using namespace AscendC::Reg;
    RegTensor<bfloat16_t> rounded;
    Cast<bfloat16_t, float, toBf16>(rounded, v, mask);
    Cast<float, bfloat16_t, fromBf16>(v, rounded, mask);
}

// Keep the partial sum in FP32 registers. Signed shifts extend each packed byte before conversion.
template <bool masked>
__simd_vf__ inline void CombineRow(__ubuf__ int8_t* codes, __ubuf__ bfloat16_t* dst, int active, int width)
{
    using namespace AscendC;
    using namespace AscendC::Reg;
    auto mask = CreateMask<float, MaskPattern::ALL>();
    auto* meta = reinterpret_cast<__ubuf__ float*>(codes + 8 * width);
    for (uint16_t v = 0; v < width / 64; ++v) {
        RegTensor<float> sum;
        Duplicate(sum, 0.0f);
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            if (masked && !(active & (1 << s))) continue;
            RegTensor<int32_t> code;
            RegTensor<float> value, scale, weight;
            LoadAlign<int8_t, LoadDist::DIST_UNPACK4_B8>(reinterpret_cast<RegTensor<int8_t>&>(code),
                                                         codes + s * width + v * 64);
            LoadAlign<float, LoadDist::DIST_BRC_B32>(scale, meta + s * 8);
            LoadAlign<float, LoadDist::DIST_BRC_B32>(weight, meta + 64 + s);
            ShiftLefts(code, code, static_cast<int16_t>(24), mask);
            ShiftRights(code, code, static_cast<int16_t>(24), mask);
            Cast<float, int32_t, toFloat>(value, code, mask);
            Mul(value, value, scale, mask);
            RoundBF16(value, mask);
            Mul(value, value, weight, mask);
            Add(sum, sum, value, mask);
        }
        RegTensor<bfloat16_t> rounded;
        Cast<bfloat16_t, float, toBf16>(rounded, sum, mask);
        StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(dst + v * 64, rounded, mask);
    }
}
#endif

extern "C" __global__ __aicore__ void LiquidReduceUrma(__gm__ uint8_t* base, __gm__ int8_t* localQ,
    __gm__ float* localS, __gm__ int32_t* inverse, __gm__ int32_t* ends, __gm__ float* weights,
    __gm__ bfloat16_t* y, __gm__ int32_t* flags, Wire w, int rows, __gm__ int64_t* trace, int slot)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    mega_timer::init(trace); mega_timer::mark(trace, slot, 0);
    AscendC::InitSocState();
    // The fused dispatch kernel counts its per-forward words up from zero; this is the last kernel
    // before it, so the words are free to be cleared here.
    if (flags != nullptr && AscendC::GetBlockIdx() == 0) {
        for (int i = 0; i < flagWords; ++i) AscendC::WriteGmByPassDCache(flags + i, static_cast<int32_t>(0));
    }
#ifdef __DAV_C310_VEC__
    const int tokens = w.slots / 8;
    // For short batches, partition 64-channel vectors across AIVs. Each shard owns a disjoint
    // output interval and walks all eight slots.
    const int shards = tokens < blocks / 8 ? 8 : (tokens < blocks ? blocks / tokens : 1);
    const int shard = AscendC::GetBlockIdx() % shards;
    const int first = AscendC::GetBlockIdx() / shards;
    const bool fineMode = mega_timer::fine(slot);
    mega_timer::Meter meter;
    if (first < tokens) {
        const int stride = AscendC::GetBlockNum() / shards;
        const int vectors = w.width / 64;
        const int column = (shard * vectors / shards) * 64;
        const int width = ((shard + 1) * vectors / shards) * 64 - column;
        const int begin = w.rank ? ends[w.rank * w.local - 1] : 0;
        auto* inbox = base + w.Return();
        ReturnRows src{reinterpret_cast<__gm__ int8_t*>(inbox),
                       reinterpret_cast<__gm__ float*>(inbox + w.slots * w.width),
                       localQ, localS, inverse, weights, begin, ends[(w.rank + 1) * w.local - 1],
                       ends[w.Experts() - 1], w.rank * w.slots - begin, w.width, column, width};
        AscendC::TPipe pipe;
        AscendC::TQue<AscendC::QuePosition::VECIN, 2> inputs;
        AscendC::TQue<AscendC::QuePosition::VECOUT, 2> outputs;
        pipe.InitBuffer(inputs, 2, 8 * width + metaBytes);
        pipe.InitBuffer(outputs, 2, width * sizeof(bfloat16_t));
        AscendC::GlobalTensor<bfloat16_t> dst;
        dst.SetGlobalBuffer(y);
        int active = LoadContributions(src, first, inputs);
        for (int token = first; token < tokens; token += stride) {
            const int current = active;
            if (token + stride < tokens) active = LoadContributions(src, token + stride, inputs);
            auto codes = inputs.DeQue<int8_t>();
            auto out = outputs.AllocTensor<bfloat16_t>();
            auto* q = reinterpret_cast<__ubuf__ int8_t*>(codes.GetPhyAddr());
            auto* yRow = reinterpret_cast<__ubuf__ bfloat16_t*>(out.GetPhyAddr());
            if (fineMode) meter.open();
            if (current == 255) CombineRow<false>(q, yRow, current, width);
            else CombineRow<true>(q, yRow, current, width);
            if (fineMode) meter.close();
            inputs.FreeTensor(codes);
            outputs.EnQue(out);
            auto ready = outputs.DeQue<bfloat16_t>();
            AscendC::DataCopy(dst[token * w.width + column], ready, width);
            outputs.FreeTensor(ready);
        }
    }
    mega_timer::report(trace, slot, meter);
#endif

    mega_timer::mark(trace, slot, 1);
}
}  // namespace liquid256

extern "C" void liquid_reduce_urma(void* stream, uint8_t* base, int8_t* localQ, float* localS,
                                   int32_t* inverse, int32_t* ends, float* weights, bfloat16_t* y, int32_t* flags,
                                   int rank, int slots, int width, int local, int rows, int64_t* trace, int slot)
{
    liquid256::Wire w{rank, slots, width, local};
    liquid256::LiquidReduceUrma<<<liquid256::blocks, nullptr, stream>>>(
        base, localQ, localS, inverse, ends, weights, y, flags, w, rows, trace, slot);
}

namespace liquid256::fused {
// Dispatch and the first matmul in one kernel: 28 blocks of one Cube and two vector cores each.
// Fifteen vector cores (the second of blocks 0..14) own one peer each: they do the start handshake
// and issue the transfers of their peer in slices between the weight tiles they expand, and every
// chunk of rows they finish is signalled to the peer only after a Quiet of the queue. The other 41
// vector cores expand weights and, whenever a chunk of local experts has arrived from every
// source, gather its rows into the matmul buffer. A producer may fill the L1 slots only with the
// weights of a chunk that is gathered, because a producer blocked on a full slot cannot gather the
// rows its Cube is waiting for. There is no end-of-dispatch handshake: the next forward's start
// handshake keeps a peer from overwriting the inbox before its last reader has retired.
using namespace AscendC;
constexpr int senders = 15;
constexpr int workers = 56 - senders;
// Per-forward int32 words of a local array; the reduce kernel of the previous forward zeroes them.
// edge: the sequence of this forward once the start handshake with that peer passed. done: vector
// cores that gathered the chunk. map: vector cores that built the map.
constexpr int edgeBase = 0, doneBase = 16, mapWord = 24;
constexpr uint32_t stride = 128;
#ifdef __NPU_DEVICE__
static_assert(stride == MegaMoeUrma::kSignalSlotBytes);
// The rows go out as relaxed puts, which the adapter pipelines. A signal is a strongly ordered
// put: it is ordered after every relaxed put of the queue before it, so the receiver sees it only
// once the rows are there. (A strongly ordered atomic did not stay behind the rows, and strongly
// ordered rows were sent one after the other instead of together.)
inline constexpr aclshmemx_udma_op_config_t kUrmaOrdered{1U, 0U, 0U, ACLSHMEMX_UDMA_ODR_SO};

__aicore__ inline void PutOrdered(__gm__ uint8_t* symmetricBase, uint64_t dstOffset, __gm__ uint8_t* src,
                                 uint32_t bytes, uint32_t peer)
{
    if (bytes == 0U) return;
    aclshmemx_udma_qp_put_nbi<uint8_t, PIPE_S, kUrmaOrdered>(symmetricBase + dstOffset, src, nullptr, bytes, peer,
                                                             MegaMoeUrma::kCommunicationQp, 0U);
}
#endif
// Bytes 32..39 of a rank's slot at the peer carry its sequence once the row ends are on their way,
// bytes 64 + 8c once the rows of chunk c are.
constexpr uint32_t endsWord = 32, chunkWord = 64;
constexpr uint32_t gatherBase = 2 * (gmm::inputBytes + gmm::halfBytes);
constexpr int gatherBanks = 2;
// Weight tiles between two polls of a source: one per tile finds a chunk's signals as soon as
// they are there; one per task found them up to one task late, and the Cube waited at the gates.
constexpr int ticksPerAsk = 1;
// Rows of unused space between the row ranges of two chunks in the matmul buffer, so that a Cube
// block loading the rows of one chunk does not read into the rows of the next.
constexpr int guardRows = 32;
// Row ends of the sixteen sources and of this rank, copied in for the map (up to 28 local experts).
constexpr uint32_t summariesOffset = gatherBase + gatherBanks * 8 * (4096 + 8 * sizeof(float));
// One (expert, source) pair of the map stages its rows here before they are written with one copy.
constexpr uint32_t stageOffset = summariesOffset + 17 * 448 * sizeof(int32_t);
constexpr uint32_t signalOffset = 240 * 1024;
static_assert(stageOffset + 4096 * sizeof(int32_t) <= signalOffset);

__aicore__ inline int32_t Read(__gm__ int32_t* word)
{
    return AscendC::ReadGmByPassDCache(word);
}

// Every wait of the kernel gives up after this many polls, so a lost signal shows as a message
// with the number of the wait instead of a launch that never returns.
constexpr int patience = 40000000;

__aicore__ inline void Tick(int& polls, int what)
{
    if (++polls > patience) aclshmemi_kernel_abort("LiquidDispatchGmm: wait %d timed out\n", what);
}

// The map of BuildMap in scalar form: one vector core takes every `workers`-th (expert, source) pair.
// The row ends of the sources are copied into UB once (MTE, past the data cache). The rows of one
// pair are contiguous, so each output is written with one padded copy, and the count is published
// only after the copies completed (MTE3 -> S).
__aicore__ inline void BuildMapScalar(__gm__ int32_t* summaries, __gm__ int32_t* selfEnds,
                                      __gm__ int64_t* groupEnds, __gm__ int32_t* index, __gm__ int32_t* expertId,
                                      __gm__ int32_t* stats, int rank, int slots, int local, int worker, int workers)
{
    const int experts = local * 16;
    const int base = rank * local;
    LocalTensor<int32_t> all(TPosition::VECCALC, summariesOffset, 17 * experts);
    LocalTensor<int32_t> stage(TPosition::VECCALC, stageOffset, 4096);
    GlobalTensor<int32_t> source;
    GlobalTensor<int32_t> indexOut;
    GlobalTensor<int32_t> expertOut;
    source.SetGlobalBuffer(summaries);
    indexOut.SetGlobalBuffer(index);
    expertOut.SetGlobalBuffer(expertId);
    DataCopy(all, source, 16 * experts);
    source.SetGlobalBuffer(selfEnds);
    DataCopy(all[16 * experts], source, experts);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(7);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(7);
    // Row end e of a source; the local ends follow the sixteen remote ones.
#define END(source_, e_) all.GetValue(((source_) == rank ? 16 : (source_)) * experts + (e_))
    for (int pair = worker; pair < local * 16; pair += workers) {
        const int e = pair / 16;
        const int src = pair % 16;
        int row = 0;
        int total = 0;
        for (int source = 0; source < 16; ++source) {
            const int before = base ? END(source, base - 1) : 0;
            // Rows of the experts before e, and of e itself from the sources before src.
            const int stop = base + e + (source < src);
            row += stop ? END(source, stop - 1) - before : 0;
            const int first = base + e ? END(source, base + e - 1) : 0;
            total += END(source, base + e) - first;
        }
        const int first = base + e ? END(src, base + e - 1) : 0;
        const int count = END(src, base + e) - first;
        const int sendBase = base ? END(src, base - 1) : 0;
        if (src == 15) {
            AscendC::WriteGmByPassDCache(groupEnds + e, static_cast<int64_t>(row + count));
            if (stats != nullptr) {
                AscendC::WriteGmByPassDCache(stats + e, AscendC::ReadGmByPassDCache(stats + e) + total);
            }
        }
        if (count == 0) continue;
        for (int i = 0; i < count; ++i) stage.SetValue(i, src * slots + first - sendBase + i);
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(0);
        AscendC::DataCopyPad(indexOut[row], stage, {1U, static_cast<uint32_t>(count * sizeof(int32_t)), 0U, 0U, 0U});
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
        for (int i = 0; i < count; ++i) stage.SetValue(i, e);
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(0);
        AscendC::DataCopyPad(expertOut[row], stage, {1U, static_cast<uint32_t>(count * sizeof(int32_t)), 0U, 0U, 0U});
    }
    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
#undef END
}

// One vector core, one peer: the start handshake, then the rows of the destination's experts in
// chunks, a slice at a time.
struct Sender {
    __gm__ uint8_t* base;
    __gm__ int32_t* flags;
    __gm__ int32_t* ends;
    __gm__ uint8_t* codes;
    __gm__ uint8_t* scales;
    Wire w;
    int peer;
    int chunks;
    int slice;
    uint64_t sequence = 0;
    int chunk = 0;
    int issued = 0;
    int first = 0;
    int count = 0;
    int place = 0;
    int firstAll = 0;
    int per = 0;
    // Chunks whose rows are issued and chunks whose signal is at the peer.
    int complete = 0;
    int signalled = 0;
    bool endsSignalled = false;

    __aicore__ inline void Begin(__gm__ int64_t* trace, int slot)
    {
        LocalTensor<uint64_t> signal(TPosition::VECCALC, signalOffset, 4);
        sequence = StartSequence(base, peer);
        MegaMoeUrma::PublishDone(base, w.rank * stride, peer, sequence, signal, 0);
        MegaMoeUrma::WaitStartAtLeast(base + peer * stride, sequence);
        // The workers compare the chunk signals of this peer with the sequence of the edge.
        AscendC::WriteGmByPassDCache(flags + edgeBase + peer, static_cast<int32_t>(sequence));
        MegaMoeUrma::Put(base, 4096 + w.rank * w.Experts() * 4, reinterpret_cast<__gm__ uint8_t*>(ends),
                         w.Experts() * 4, peer);
        const int begin = peer * w.local;
        firstAll = begin ? AscendC::ReadGmByPassDCache(ends + begin - 1) : 0;
        per = (w.local + chunks - 1) / chunks;
        Load();
    }

    __aicore__ inline void Load()
    {
        const int begin = peer * w.local;
        const int from = begin + chunk * per;
        const int stop = from + per < begin + w.local ? from + per : begin + w.local;
        first = from ? AscendC::ReadGmByPassDCache(ends + from - 1) : 0;
        count = AscendC::ReadGmByPassDCache(ends + stop - 1) - first;
        // The rows keep their place inside the segment of this destination.
        place = first - firstAll;
    }

    // A signal is a strongly ordered put behind the rows it covers, so it reaches the peer after
    // them. Its value is written to the unused half of this rank's counter slot for the peer, a
    // GM word the queue may read.
    __aicore__ inline void PutSignal(uint32_t byte, int word)
    {
        __gm__ uint64_t* scratch = reinterpret_cast<__gm__ uint64_t*>(base + (16 + peer) * stride + 64 + word * 8);
        AscendC::WriteGmByPassDCache(scratch, sequence);
        asc_sync_data_barrier(DSB_DDR);
        PutOrdered(base, w.rank * stride + byte, reinterpret_cast<__gm__ uint8_t*>(scratch), 8, peer);
    }

    __aicore__ inline void Signal()
    {
        if (!endsSignalled) {
            PutSignal(endsWord, 0);
            endsSignalled = true;
        }
        for (; signalled < complete; ++signalled) PutSignal(chunkWord + signalled * 8, signalled < 8 ? signalled : 0);
    }

    // Issues at most `budget` rows. Returns false once every chunk is on its way and signalled.
    __aicore__ inline bool Issue(int budget)
    {
        while (chunk < chunks) {
            if (issued == count) {
                ++complete;
                ++chunk;
                issued = 0;
                if (chunk < chunks) Load();
                continue;
            }
            if (budget <= 0) break;
            const int rest = count - issued;
            const int part = rest < slice ? rest : slice;
            const int rows = part < budget ? part : budget;
            MegaMoeUrma::Put(base, w.Inbox() + (w.rank * w.slots + place + issued) * w.width,
                             codes + (first + issued) * w.width, rows * w.width, peer);
            MegaMoeUrma::Put(base, w.Inbox() + 16 * w.slots * w.width + (w.rank * w.slots + place + issued) * 4,
                             scales + (first + issued) * 4, rows * 4, peer);
            issued += rows;
            budget -= rows;
        }
        if (signalled < complete) Signal();
        return chunk < chunks;
    }

    __aicore__ inline void idle()
    {
        Issue(slice);
    }

    // Between two weight tiles: the rows of one slice go out.
    __aicore__ inline void step()
    {
        Issue(slice);
    }
};

// One chunk of local experts: the rows of GatherRuns between the row ends of that chunk.
__aicore__ inline void GatherChunk(__gm__ uint32_t* wireQ, __gm__ float* wireS, __gm__ uint32_t* localQ,
                                   __gm__ float* localS, __gm__ uint32_t* dstQ, __gm__ float* dstS,
                                   __gm__ int32_t* ends, __gm__ int64_t* groups, __gm__ int32_t* index, Wire w,
                                   int chunk, int per, int worker, int count)
{
    constexpr int rowsPerStripe = 8;
    constexpr int banks = gatherBanks;
    // The weight pipeline of the same core (Produce) signals the MTE2, MTE3 and V pipes with
    // events 0 and 1; the gather takes 4 and up, so no wait of one is answered by a flag of the other.
    constexpr int event = 4;
    const int bankBytes = rowsPerStripe * (w.width + 8 * static_cast<int>(sizeof(float)));
    const int rowFirst = chunk ? static_cast<int>(AscendC::ReadGmByPassDCache(groups + chunk * per - 1)) : 0;
    const int last = (chunk + 1) * per < w.local ? (chunk + 1) * per - 1 : w.local - 1;
    const int rows = static_cast<int>(AscendC::ReadGmByPassDCache(groups + last));
    const int localBegin = w.rank * w.slots;
    const int first = w.rank ? AscendC::ReadGmByPassDCache(ends + w.rank * w.local - 1) : 0;
    // The index of the chunk is copied into UB once and read from there: one bypass read per row
    // cost more than the whole gather of the chunk.
    LocalTensor<int32_t> indexLocal(TPosition::VECCALC, stageOffset, rows - rowFirst);
    GlobalTensor<int32_t> indexIn;
    indexIn.SetGlobalBuffer(index + rowFirst);
    AscendC::DataCopyPad(indexLocal, indexIn, {1U, static_cast<uint32_t>((rows - rowFirst) * sizeof(int32_t)), 0U, 0U, 0U},
                         {false, 0U, 0U, 0U});
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);
    GlobalTensor<uint32_t> codesOut;
    GlobalTensor<float> scalesOut;
    codesOut.SetGlobalBuffer(dstQ);
    scalesOut.SetGlobalBuffer(dstS);
    for (int bank = 0; bank < banks; ++bank) AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(event + bank);
    int bank = 0;
    for (int start = rowFirst + worker * rowsPerStripe; start < rows; start += count * rowsPerStripe) {
        const int stop = start + rowsPerStripe < rows ? start + rowsPerStripe : rows;
        for (int row = start; row < stop;) {
            const int mapped = indexLocal.GetValue(row - rowFirst);
            const bool local = mapped >= localBegin && mapped < localBegin + w.slots;
            const int from = local ? first + mapped - localBegin : mapped;
            const int available = w.slots - mapped % w.slots;
            int run = 1;
            while (row + run < stop && run < available &&
                   static_cast<int>(indexLocal.GetValue(row + run - rowFirst)) == mapped + run) {
                ++run;
            }
            GlobalTensor<uint32_t> codesIn;
            GlobalTensor<uint32_t> scaleSource;
            codesIn.SetGlobalBuffer(local ? localQ : wireQ);
            scaleSource.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(local ? localS : wireS));
            const int words = w.width / 4;
            const LocalTensor<uint32_t> codes(TPosition::VECCALC, gatherBase + bank * bankBytes,
                                               rowsPerStripe * words);
            // Two aligned blocks of sixteen scales cover a run that starts at any four-byte
            // boundary; the run is then moved to the start of the buffer in UB.
            const LocalTensor<uint32_t> scaleBits(TPosition::VECCALC, gatherBase + bank * bankBytes + rowsPerStripe * w.width,
                                                   16);
            const DataCopyExtParams scaleCopy{1U, static_cast<uint32_t>(run * sizeof(float)), 0U, 0U, 0U};
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(event + bank);
            AscendC::DataCopy(codes, codesIn[from * words], run * words);
            AscendC::DataCopy(scaleBits, scaleSource[from & ~7], 16);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);
            const int offset = from & 7;
            uint32_t values[rowsPerStripe];
            for (int i = 0; i < run; ++i) values[i] = scaleBits.GetValue(offset + i);
            for (int i = 0; i < run; ++i) scaleBits.SetValue(i, values[i]);
            AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(0);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(0);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(event + bank);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(event + bank);
            // The rows of a chunk start behind the bands of the chunks before it.
            AscendC::DataCopy(codesOut[(row + chunk * guardRows) * words], codes, run * words);
            AscendC::DataCopyPad(scalesOut[row], scaleBits.ReinterpretCast<float>(), scaleCopy);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(event + bank);
            bank = (bank + 1) % banks;
            row += run;
        }
    }
    for (int i = 0; i < banks; ++i) AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(event + i);
}

// Vector core of a block without a sender: expands weights and gathers the chunks that arrived.
struct Worker {
    __gm__ uint8_t* base;
    __gm__ int32_t* flags;
    __gm__ int32_t* ends;
    __gm__ int64_t* groups;
    __gm__ int32_t* index;
    __gm__ int32_t* expert;
    __gm__ int32_t* stats;
    __gm__ uint8_t* codes;
    __gm__ uint8_t* scales;
    __gm__ int8_t* rx;
    __gm__ float* rxS;
    __gm__ int64_t* trace;
    int slot;
    Wire w;
    int id;
    int chunks;
    int per;
    int next = 0;
    bool built = false;
    bool mapped = false;
    bool counted = false;
    // Sources whose signal for the chunk being waited for was seen, and the next source to ask.
    uint32_t seen = 0;
    int cursor = 0;
    int ticks = 0;

    __aicore__ inline bool Ready(int src, int chunk)
    {
        const uint64_t sequence = static_cast<uint32_t>(Read(flags + edgeBase + src));
        if (sequence == 0U) return false;
        auto* signal = reinterpret_cast<__gm__ uint64_t*>(base + src * stride + chunkWord + chunk * 8);
        return AscendC::ReadGmByPassDCache(signal) >= sequence;
    }

    // Called between two weight tiles; one source of the next chunk is asked once per task, and the
    // chunk is gathered as soon as its last source signalled, while the Cube still works on the
    // chunk before.
    __aicore__ inline void step()
    {
        if (next == chunks || !built || !mapped) return;
        if (++ticks < ticksPerAsk) return;
        ticks = 0;
        const int src = cursor;
        cursor = (cursor + 1) & 15;
        if (src == w.rank || (seen & (1U << src))) return;
        if (!Ready(src, next)) return;
        seen |= 1U << src;
        // Every other source has signalled: the bits of all sixteen minus this rank.
        if (seen == (0xFFFFU & ~(1U << w.rank))) {
            Gather(next);
            seen = 0;
        }
    }

    // chunk < 0 asks for the row ends of every source.
    __aicore__ inline bool Arrived(int chunk)
    {
        const uint32_t byte = chunk < 0 ? endsWord : chunkWord + chunk * 8;
        for (int src = 0; src < 16; ++src) {
            if (src == w.rank) continue;
            // Zero until the start handshake with that peer has passed in this forward.
            const uint64_t sequence = static_cast<uint32_t>(Read(flags + edgeBase + src));
            auto* signal = reinterpret_cast<__gm__ uint64_t*>(base + src * stride + byte);
            if (sequence == 0U || AscendC::ReadGmByPassDCache(signal) < sequence) return false;
        }
        return true;
    }

    __aicore__ inline void Build()
    {
        BuildMapScalar(reinterpret_cast<__gm__ int32_t*>(base + 4096), ends, groups, index, expert, stats, w.rank,
                        w.slots, w.local, id, workers);
        // The map is in GM (the copies completed), so the count may follow.
        AscendC::AtomicAdd(flags + mapWord, 1);
        built = true;
        mega_timer::mark(trace, slot, 2);
    }

    __aicore__ inline void Gather(int chunk)
    {
        __gm__ uint8_t* data = base + w.Inbox();
        GatherChunk(reinterpret_cast<__gm__ uint32_t*>(data),
                    reinterpret_cast<__gm__ float*>(data + 16 * w.slots * w.width),
                    reinterpret_cast<__gm__ uint32_t*>(codes), reinterpret_cast<__gm__ float*>(scales),
                    reinterpret_cast<__gm__ uint32_t*>(rx), rxS, ends, groups, index, w, chunk, per, id, workers);
        // The rows are in GM (the copies above are complete), so the count may follow.
        AscendC::AtomicAdd(flags + doneBase + chunk, 1);
        ++next;
        // Marks: the first chunk is gathered, then the last one.
        if (next == 1) mega_timer::mark(trace, slot, 2);
        if (next == chunks) mega_timer::mark(trace, slot, 3);
    }

    // One attempt to advance the gathering; never blocks.
    __aicore__ inline void idle()
    {
        if (!counted && Read(flags + doneBase) >= workers) {
            counted = true;
            mega_timer::mark(trace, slot, 2);
        }
        if (next == chunks) return;
        if (!built) {
            if (!Arrived(-1)) return;
            Build();
            return;
        }
        if (!mapped) {
            if (Read(flags + mapWord) < workers) return;
            mapped = true;
        }
        if (!Arrived(next)) return;
        Gather(next);
        seen = 0;
    }
};

#ifdef __DAV_C310_VEC__
template <class Peer>
__aicore__ inline void ProduceTasks(__gm__ uint8_t* packed, __gm__ uint8_t* params, __gm__ int32_t* flags,
                                    __gm__ int64_t* groups, uint32_t experts, uint32_t columns, uint32_t kGroups,
                                    int chunks, int per, Peer& peer)
{
    // The row ends exist once the map is built.
    int polls = 0;
    while (Read(flags + mapWord) < workers) {
        Tick(polls, 3);
        peer.idle();
    }
    uint32_t task = get_block_idx();
    uint32_t sequence = 0;
    uint32_t begin = 0;
    int gated = -1;
    for (uint32_t e = 0; e < experts; ++e) {
        const uint32_t end = AscendC::ReadGmBypassDCache(groups + e);
        const uint32_t tasks = (end - begin + gmm::tile - 1) / gmm::tile * columns;
        // The rows of a chunk are gathered before its weights are produced (see the top of the namespace).
        const int chunk = static_cast<int>(e) / per < chunks - 1 ? static_cast<int>(e) / per : chunks - 1;
        if (chunk != gated) {
            gated = chunk;
            polls = 0;
            while (Read(flags + doneBase + chunk) < workers) {
                Tick(polls, 6);
                peer.idle();
            }
        }
        for (; task < tasks; task += get_block_num()) {
            const uint32_t col = task % columns;
            for (uint32_t g = 0; g < kGroups; ++g, ++sequence) {
                gmm::Produce(packed, params, (e * columns + col) * kGroups + g, sequence);
                peer.step();
            }
        }
        task -= tasks;
        begin = end;
    }
}
#endif
}  // namespace liquid256::fused

extern "C" __global__ __aicore__ void LiquidDispatchGmm(
    __gm__ uint8_t* base, __gm__ int32_t* flags, __gm__ int32_t* ends, __gm__ uint8_t* codes, __gm__ uint8_t* scales,
    __gm__ uint8_t* packed, __gm__ uint8_t* params, __gm__ int64_t* groups, __gm__ int32_t* index,
    __gm__ int32_t* expert, __gm__ int32_t* stats, __gm__ int8_t* rx, __gm__ float* rxS, __gm__ int32_t* dot,
    liquid256::Wire w, int chunks, int slice, int start, uint32_t n, uint32_t k, __gm__ int64_t* trace, int slot)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    mega_timer::init(trace);
    mega_timer::mark(trace, slot, 0);
#if defined(__DAV_C310_CUBE__) || defined(__DAV_C310_VEC__)
    asc_init();
    constexpr uint32_t tile = liquid256::gmm::tile;
    constexpr uint32_t stages = liquid256::gmm::stages;
    const uint32_t columns = n / tile;
    const uint32_t kGroups = k / tile;
    const int per = (w.local + chunks - 1) / chunks;
#ifdef __DAV_C310_CUBE__
    using namespace liquid256::fused;
    for (uint32_t slot = 0; slot < stages; ++slot) {
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(slot);
        asc_sync_intra_arrive(PIPE_MTE1, liquid256::gmm::PeerFlag(0, liquid256::gmm::emptyFlag + slot));
        asc_sync_intra_arrive(PIPE_MTE1, liquid256::gmm::PeerFlag(1, liquid256::gmm::emptyFlag + slot));
    }
    for (uint32_t bank = 0; bank < 2; ++bank) AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(bank);
    AscendC::SetFlag<AscendC::HardEvent::FIX_M>(0);
    asc_set_l0c_copy_nz_para(1, 0, 0);
    // The row ends are the map, which the vector side builds once the row ends of every source arrived.
    int polls = 0;
    while (Read(flags + mapWord) < workers) {
        Tick(polls, 3);
    }
    mega_timer::mark(trace, slot, 2);
    uint32_t task = get_block_idx();
    uint32_t sequence = 0;
    uint32_t begin = 0;
    bool first = true;
    for (uint32_t e = 0; e < w.local; ++e) {
        const uint32_t end = AscendC::ReadGmBypassDCache(groups + e);
        const uint32_t tasks = (end - begin + tile - 1) / tile * columns;
        const int chunk = static_cast<int>(e) / per < chunks - 1 ? static_cast<int>(e) / per : chunks - 1;
        for (; task < tasks; task += get_block_num()) {
            const uint32_t row = begin + task / columns * tile;
            const uint32_t col = task % columns;
            const uint32_t m = end - row < tile ? end - row : tile;
            // The rows of this expert are in the matmul buffer once every worker gathered its chunk.
            polls = 0;
            while (AscendC::ReadGmBypassDCache(flags + doneBase + chunk) < workers) {
                Tick(polls, 4);
            }
            // Mark: the first task of the block starts.
            first = false;
            // Mark: the first task of the block starts.
            first = false;
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(0);
            for (uint32_t g = 0; g < kGroups; ++g, ++sequence) {
                // The rows of a chunk start behind the bands of the chunks before it.
                liquid256::gmm::Consume(rx + (row + chunk * guardRows) * k + g * tile, k, m, sequence, g == 0);
            }
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(0);
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(0);
            asc_copy_l0c2gm(dot + row * n + col * tile, reinterpret_cast<__cc__ int32_t*>(0),
                tile, m, n, (m + 15) / 16 * 16, asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
                asc_unit_flag_mode::DISABLE, QuantMode_t::NoQuant, asc_relu_pre_mode::NONE, false, true, false, false);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(0);
        }
        task -= tasks;
        begin = end;
    }
    AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(0);
    for (uint32_t bank = 0; bank < 2; ++bank) AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(bank);
    for (uint32_t slot = 0; slot < stages; ++slot) AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(slot);
    // The vector cores of the block leave once every result of the block is in GM.
    asc_sync_intra_arrive(PIPE_FIX, liquid256::gmm::PeerFlag(0, 7));
    asc_sync_intra_arrive(PIPE_FIX, liquid256::gmm::PeerFlag(1, 7));
#else
    using namespace liquid256::fused;
    AscendC::InitSocState();
    for (uint32_t bank = 0; bank < 2; ++bank) {
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(bank);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(bank);
    }
    const uint32_t block = get_block_idx();
    const uint32_t sub = get_subblockid();
    if (block < senders && sub == 1) {
        Sender sender{base, flags, ends, codes, scales, w, static_cast<int>(MegaMoeUrma::PeerForOwner(w.rank, block)),
                      chunks, slice};
        sender.Begin(trace, slot);
        // The row ends and the first chunk go out before the first weight tile.
        sender.Issue(start);
        sender.Signal();
        // Marks: the row ends and the first rows are on their way, then everything is.
        mega_timer::mark(trace, slot, 2);
        ProduceTasks(packed, params, flags, groups, w.local, columns, kGroups, chunks, per, sender);
        while (sender.Issue(0)) {
        }
        mega_timer::mark(trace, slot, 3);
        // Every request is issued; the queue drains while the Cube of this block finishes.
        MegaMoeUrma::Quiet(sender.peer);
    } else {
        const int id = block < senders ? static_cast<int>(block)
                                       : static_cast<int>(2 * (block - senders) + sub) + senders;
        Worker worker{base,      flags,  ends,   groups, index,  expert, stats, codes,
                      scales,    rx,     rxS,    trace,  slot,   w,      id,    chunks, per};
        ProduceTasks(packed, params, flags, groups, w.local, columns, kGroups, chunks, per, worker);
        // The Cube of this block may be done while a late chunk still waits for its gatherer.
        int polls = 0;
        while (worker.next < chunks) {
            Tick(polls, 5);
            worker.idle();
        }
    }
    for (uint32_t bank = 0; bank < 2; ++bank) {
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(bank);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(bank);
    }
    for (uint32_t slot = 0; slot < stages; ++slot) {
        asc_sync_intra_wait(PIPE_MTE3, liquid256::gmm::emptyFlag + slot);
    }
    asc_sync_intra_wait(PIPE_V, 7);
    AscendC::SetFlag<AscendC::HardEvent::V_S>(0);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(0);
#endif

    mega_timer::mark(trace, slot, 1);
#endif
}

extern "C" void liquid_dispatch_gmm(void* stream, uint8_t* base, int32_t* flags, int32_t* ends, uint8_t* codes,
                                     uint8_t* scales, uint8_t* packed, uint8_t* params, int64_t* groups,
                                     int32_t* index, int32_t* expert, int32_t* stats, int8_t* rx, float* rxS,
                                     int32_t* dot, int rank, int slots, int width, int local, int chunks, int slice,
                                     int start, int n, int k, int64_t* trace, int slot)
{
    liquid256::Wire w{rank, slots, width, local};
    LiquidDispatchGmm<<<28, nullptr, stream>>>(
        base, flags, ends, codes, scales, packed, params, groups, index, expert, stats, rx, rxS, dot, w, chunks, slice,
        start, n, k, trace, slot);
}
