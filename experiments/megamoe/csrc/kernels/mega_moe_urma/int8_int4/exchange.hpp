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
__aicore__ inline void PeerHandshake(__gm__ uint8_t* base, int rank, int peer, AscendC::LocalTensor<uint64_t> signal)
{
    constexpr uint32_t stride = MegaMoeUrma::kSignalSlotBytes;
    static_assert(2 * 16 * stride <= 4096);
    auto* epoch = reinterpret_cast<__gm__ uint64_t*>(base + (16 + peer) * stride);
    const uint64_t sequence = AscendC::ReadGmByPassDCache(epoch) + 1ULL;
    AscendC::WriteGmByPassDCache(epoch, sequence);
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
    // A peer may only overwrite the inbox of the previous forward once its last consumer retired.
    if (handshake && !returning) PeerHandshake(base, w.rank, peer, signal);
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
    if (!returning || total) MegaMoeUrma::Quiet(peer);
    mega_timer::mark(trace, slot, 3);
    // The payload is visible at the peer, so both sides may continue as if a barrier had passed.
    if (handshake) PeerHandshake(base, w.rank, peer, signal);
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
    int perChunk, int chunkStride)
{
    const int lane = Simt::GetThreadIdx<0>() % 32;
    const int experts = local * 16;
    const int base = rank * local;
    for (int pair = Simt::GetBlockIdx() * 8 + Simt::GetThreadIdx<0>() / 32;
         pair < local * 16; pair += blocks * 8) {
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
    for (int j = Simt::GetBlockIdx() * threads + Simt::GetThreadIdx<0>();
         permutation != nullptr && j < slots; j += blocks * threads) {
        inverse[permutation[j]] = j;
    }
}

extern "C" __global__ __aicore__ void LiquidMap(__gm__ uint8_t* base, __gm__ int32_t* ends,
    __gm__ int64_t* groups, __gm__ int32_t* index, __gm__ int32_t* expert, __gm__ int32_t* inverse,
    __gm__ const int32_t* permutation, Wire w, __gm__ int64_t* groupRel, __gm__ int32_t* compactStore,
    __gm__ int32_t* stats, int perChunk, int chunkStride, __gm__ int64_t* trace, int slot)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    mega_timer::init(trace); mega_timer::mark(trace, slot, 0);
#ifdef __DAV_C310_VEC__
    auto* summaries = reinterpret_cast<__gm__ int32_t*>(base + 4096);
    Simt::VF_CALL<BuildMap>(Simt::Dim3{threads}, summaries, ends, groups, index, expert, inverse, permutation,
                            groupRel, compactStore, stats, w.rank, w.slots, w.local, perChunk, chunkStride);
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
                           int64_t* trace, int slot)
{
    liquid256::Wire w{rank, slots, width, local};
    liquid256::LiquidMap<<<liquid256::blocks, nullptr, stream>>>(
        base, ends, groups, index, expert, inverse, permutation, w, groupRel, compactStore, stats, perChunk, chunkStride,
        trace, slot);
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
// Vector gather-sum. Each block takes token rows striped by block index. A pass covers
// slotStep slot rows over the whole hidden width, and passes run in slot order, so every FP32
// rounding matches the former SIMT version.
constexpr int slotStep = 4;

class ReduceVec {
public:
    __aicore__ inline ReduceVec(__gm__ const uint8_t* data, __gm__ const int8_t* localQ, __gm__ const float* localS,
                                __gm__ const int32_t* inverse, __gm__ const int32_t* ends, __gm__ const float* weights,
                                __gm__ bfloat16_t* output, int rank, int slots, int local, int rows, int width)
        : wireQ_(reinterpret_cast<__gm__ const int8_t*>(data)),
          wireS_(reinterpret_cast<__gm__ const float*>(data + slots * width)),
          localQ_(localQ), localS_(localS), inverse_(inverse), weights_(weights), output_(output),
          rows_(rows), width_(width)
    {
        begin_ = rank ? ends[rank * local - 1] : 0;
        end_ = ends[(rank + 1) * local - 1];
        total_ = ends[16 * local - 1];
        home_ = rank * slots - begin_;
    }

    __aicore__ inline void Process()
    {
        // value_ is the FP32 slot rows and then the weighted terms; out_ is the BF16 round trip
        // and finally the output staging.
        pipe_.InitBuffer(codes_, slotStep * width_);
        pipe_.InitBuffer(value_, slotStep * width_ * 4);
        pipe_.InitBuffer(sum_, width_ * 4);
        pipe_.InitBuffer(out_, width_ * 2);
        pipe_.InitBuffer(mid_, width_ * 2);
        const bool active = static_cast<int>(GetBlockIdx()) < rows_;
        for (int row = GetBlockIdx(); row < rows_; row += GetBlockNum()) {
            for (int pass = 0; pass < 2; ++pass) {
                const int firstSlot = row * 8 + pass * slotStep;
                int sources = 0;
                int origin[slotStep];
                LocalTensor<int8_t> codes = codes_.Get<int8_t>();
                for (int slot = firstSlot; slot < firstSlot + slotStep; ++slot) {
                    // Masked slots sort after every valid row and contribute zero.
                    const int j = inverse_[slot];
                    if (j >= total_) continue;
                    const bool remote = j < begin_ || j >= end_;
                    GlobalTensor<int8_t> src;
                    src.SetGlobalBuffer(const_cast<__gm__ int8_t*>(
                        (remote ? wireQ_ : localQ_) + static_cast<int64_t>(remote ? j : home_ + j) * width_));
                    DataCopyPad(codes[sources * width_], src, {1U, static_cast<uint32_t>(width_), 0U, 0U, 0U},
                                {false, 0U, 0U, 0U});
                    scales_[sources] = remote ? wireS_[j] : localS_[home_ + j];
                    origin[sources] = slot;
                    ++sources;
                }
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                const LocalTensor<float> value = value_.Get<float>();
                const LocalTensor<float> sum = sum_.Get<float>();
                const LocalTensor<bfloat16_t> rounded = out_.Get<bfloat16_t>();
                if (pass == 0) Duplicate(sum, 0.0f, width_);
                const LocalTensor<half> mid = mid_.Get<half>();
                for (int s = 0; s < sources; ++s) {
                    // int8 -> float goes through half: the direct vector cast is wrong on this device.
                    Cast(mid, codes[s * width_], RoundMode::CAST_NONE, width_);
                    Cast(value[s * width_], mid, RoundMode::CAST_NONE, width_);
                    // Vector scalars must come from a local variable, not a GM expression.
                    const float scale = scales_[s];
                    Muls(value[s * width_], value[s * width_], scale, width_);
                    Cast(rounded, value[s * width_], RoundMode::CAST_RINT, width_);
                    Cast(value[s * width_], rounded, RoundMode::CAST_NONE, width_);
                    const float weight = weights_[origin[s]];
                    Muls(value[s * width_], value[s * width_], weight, width_);
                    Add(sum, sum, value[s * width_], width_);
                }
                SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
                if (pass == 1) {
                    Cast(rounded, sum, RoundMode::CAST_RINT, width_);
                    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                    GlobalTensor<bfloat16_t> dst;
                    dst.SetGlobalBuffer(output_ + static_cast<int64_t>(row) * width_);
                    DataCopyPad(dst, rounded, {1U, static_cast<uint32_t>(width_) * 2U, 0U, 0U, 0U});
                    SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
                }
                // The next pass overwrites the code buffer.
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
            }
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        }
    }

private:
    TPipe pipe_;
    TBuf<TPosition::VECCALC> codes_, value_, sum_, out_, mid_;
    __gm__ const int8_t* wireQ_;
    __gm__ const float* wireS_;
    __gm__ const int8_t* localQ_;
    __gm__ const float* localS_;
    __gm__ const int32_t* inverse_;
    __gm__ const float* weights_;
    __gm__ bfloat16_t* output_;
    float scales_[slotStep];
    int rows_, width_;
    int begin_, end_, total_, home_;
};

extern "C" __global__ __aicore__ void LiquidReduceUrma(__gm__ uint8_t* base, __gm__ int8_t* localQ,
    __gm__ float* localS, __gm__ int32_t* inverse, __gm__ int32_t* ends, __gm__ float* weights,
    __gm__ bfloat16_t* y, Wire w, int rows, __gm__ int64_t* trace, int slot)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    mega_timer::init(trace); mega_timer::mark(trace, slot, 0);
    AscendC::InitSocState();
    liquid256::ReduceVec(base + w.Return(), localQ, localS, inverse, ends, weights, y, w.rank, w.slots, w.local, rows,
                         w.width)
        .Process();

    mega_timer::mark(trace, slot, 1);
}
}  // namespace liquid256

extern "C" void liquid_reduce_urma(void* stream, uint8_t* base, int8_t* localQ, float* localS,
                                   int32_t* inverse, int32_t* ends, float* weights, bfloat16_t* y,
                                   int rank, int slots, int width, int local, int rows, int64_t* trace, int slot)
{
    liquid256::Wire w{rank, slots, width, local};
    liquid256::LiquidReduceUrma<<<liquid256::blocks, nullptr, stream>>>(
        base, localQ, localS, inverse, ends, weights, y, w, rows, trace, slot);
}
