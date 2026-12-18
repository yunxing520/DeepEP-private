#pragma once

#ifndef DEEPEP_LIQUID_DISPATCH_GATHER_ROWS
#define DEEPEP_LIQUID_DISPATCH_GATHER_ROWS 1
#endif

#ifndef DEEPEP_LIQUID_DISPATCH_HALF_PRODUCER
#define DEEPEP_LIQUID_DISPATCH_HALF_PRODUCER 0
#endif

#ifndef DEEPEP_LIQUID_DISPATCH_HALF_QUANTUM
#define DEEPEP_LIQUID_DISPATCH_HALF_QUANTUM 1
#endif

// exchange.hpp and liquid_fragment.hpp precede this isolated opt-in entry.
namespace liquid256::dispatch_fragment {
using namespace AscendC;
using namespace fragment;
constexpr bool halfProducer = DEEPEP_LIQUID_DISPATCH_HALF_PRODUCER != 0;
constexpr uint32_t halfQuantum = DEEPEP_LIQUID_DISPATCH_HALF_QUANTUM;
static_assert(halfQuantum == 1 || halfQuantum == 4 || halfQuantum == 16);

enum Plane { MetaRx, MetaTx, PacketRx, PacketTx, BaseRx, BaseTx };
template <uint32_t H, uint32_t L>
struct Tail {
    static constexpr uint64_t live = 4096 + 16 * (16 * L) * 4 + 17ULL * 512 * 8 * (H + 4);
    static constexpr uint64_t start = (live + 127) / 128 * 128;
    static constexpr uint64_t allocated = (live + (2 << 20) - 1) / (2 << 20) * (2 << 20);
    static_assert(start + 6 * 16 * 128 <= allocated - 8192);
    __aicore__ static inline uint64_t Offset(uint32_t plane, uint32_t peer)
    { return start + (plane * 16 + peer) * 128; }
    __aicore__ static inline __gm__ uint64_t* Flag(__gm__ uint8_t* base, uint32_t plane, uint32_t peer)
    { return reinterpret_cast<__gm__ uint64_t*>(base + Offset(plane, peer)); }
};

template <uint32_t H, uint32_t L>
__global__ __aicore__ void LiquidDispatchReset(__gm__ uint8_t* base)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C310_VEC__
    InitSocState();
    for (uint32_t line = get_block_idx(); line < 6 * 16; line += 28)
        WriteGmBypassDCache(Tail<H, L>::Flag(base, line / 16, line % 16), uint64_t{0});
#endif
}

template <uint32_t H, uint32_t L>
__global__ __aicore__ void LiquidDispatchMetadata(__gm__ uint8_t* base, __gm__ int32_t* ends, Wire w)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C310_VEC__
    InitSocState();
    using T = Tail<H, L>;
    const uint32_t peer = MegaMoeUrma::PeerForOwner(w.rank, get_block_idx());
    TPipe pipe;
    TBuf<TPosition::VECCALC> storage;
    pipe.InitBuffer(storage, MegaMoeUrma::kSignalCopyBytes);
    auto signal = storage.Get<uint64_t>();
    // Epoch 1 of the old three-phase protocol protects both active layouts.
    PeerHandshake(base, w.rank, peer, signal);
    const uint64_t sequence = ReadGmBypassDCache(T::Flag(base, MetaTx, peer)) + 1;
    WriteGmBypassDCache(T::Flag(base, MetaTx, peer), sequence);
    const uint64_t packets = ReadGmBypassDCache(T::Flag(base, PacketTx, peer));
    WriteGmBypassDCache(T::Flag(base, BaseTx, peer), packets);
    const uint32_t begin = peer * L;
    const uint32_t start = begin ? (begin - 1) / 8 * 8 : 0;
    MegaMoeUrma::Put(base, 4096 + (w.rank * w.Experts() + start) * 4,
        reinterpret_cast<__gm__ uint8_t*>(ends + start), (begin + L - start) * 4, peer);
    MegaMoeUrma::Put(base, T::Offset(BaseRx, w.rank),
        reinterpret_cast<__gm__ uint8_t*>(T::Flag(base, BaseTx, peer)), 8, peer);
    // SO is an add. Metadata carries the separate cumulative packet base.
    MegaMoeUrma::PublishOrdered(base, T::Offset(MetaRx, w.rank), peer, 1);
    MegaMoeUrma::Quiet(peer);
    while (ReadGmBypassDCache(T::Flag(base, MetaRx, peer)) < sequence) {}
#endif
}

__aicore__ inline __gm__ uint32_t* WorkerFlag(__gm__ uint32_t* flags, uint32_t capacity, uint32_t worker)
{ return flags + (capacity * 88 + worker) * flagStride; }

#ifdef __DAV_C310_VEC__
struct FragmentCursor {
    uint32_t expert = 0, row = 0, id = 0;
    __aicore__ inline bool Peek(__gm__ int64_t* ends, uint32_t experts, Fragment& f)
    {
        while (expert < experts) {
            const uint32_t end = ReadGmBypassDCache(ends + expert);
            if (row == end) { ++expert; continue; }
            f = {expert, row, end - row < 256 ? end - row : 256, id};
            return true;
        }
        return false;
    }
    __aicore__ inline void Advance(const Fragment& f) { row += f.rows; ++id; }
};

// This cursor is independent of the activation/return cursors. Its phase order
// and modulo-28 assignment must match MatmulBatch on AIC and AIV0 exactly.
template <uint32_t H, uint32_t I>
struct WeightCursor {
    Cursor first, second;
    Batch batch;
    uint32_t state = 0, firstBatches = 0, phase = 0, task = 0, group = 0, sequence = 0;
    uint32_t bases[2] = {0, 0};
    bool loaded = false;
    __aicore__ inline uint32_t Columns() const { return (phase == 0 ? 2 * I : H) / 256; }
    __aicore__ inline uint32_t Groups() const { return (phase == 0 ? H : I) / 256; }
    __aicore__ inline bool Load(__gm__ int64_t* ends, uint32_t experts)
    {
        while (state != 2) {
            if (state == 0) {
                if (first.Next(ends, experts, batch)) {
                    phase = 0; ++firstBatches; state = 1;
                } else {
                    state = 2;
                    if (firstBatches == 0) return false;
                    second.Next(ends, experts, batch); phase = 1;
                }
            } else {
                state = 0;
                if (firstBatches <= 1) continue;
                second.Next(ends, experts, batch); phase = 1;
            }
            task = (get_block_idx() + cores - bases[phase] % cores) % cores;
            group = 0; loaded = true;
            return true;
        }
        return false;
    }
    __aicore__ inline bool Peek(__gm__ int64_t* ends, uint32_t experts, Fragment& f,
                                uint32_t& column, uint32_t& weightTile)
    {
        while (!loaded || task >= batch.count * Columns()) {
            if (loaded) bases[phase] += batch.count * Columns();
            loaded = false;
            if (!Load(ends, experts)) return false;
        }
        f = batch.items[task / Columns()];
        column = task % Columns();
        weightTile = (f.expert * Columns() + column) * Groups() + group;
        return true;
    }
    __aicore__ inline void Advance()
    {
        ++sequence;
        if (++group == Groups()) { group = 0; task += cores; }
    }
};

struct HalfWeightProducer {
    static constexpr uint32_t bytes = 2 * (gmm::inputBytes + gmm::halfBytes);
    TBuf<TPosition::VECCALC> storage;
    TEventID inputEmpty[2], inputReady[2], outputEmpty[2], outputReady[2];
    __aicore__ inline void Init(TPipe& pipe)
    {
        pipe.InitBuffer(storage, bytes);
        // Reserve before Projector's automatic queues and use the actual arena.
        for (uint32_t bank = 0; bank < 2; ++bank) {
            inputEmpty[bank] = pipe.AllocEventID<HardEvent::V_MTE2>();
            inputReady[bank] = pipe.AllocEventID<HardEvent::MTE2_V>();
            outputEmpty[bank] = pipe.AllocEventID<HardEvent::MTE3_V>();
            outputReady[bank] = pipe.AllocEventID<HardEvent::V_MTE3>();
            SetFlag<HardEvent::V_MTE2>(inputEmpty[bank]);
            SetFlag<HardEvent::MTE3_V>(outputEmpty[bank]);
        }
    }
    __aicore__ inline void Produce(__gm__ uint8_t* packed, __gm__ uint8_t* params,
                                   uint32_t tile, uint32_t sequence)
    {
        const uint32_t bank = sequence % 2, slot = sequence % gmm::stages;
        auto* arena = reinterpret_cast<__ubuf__ uint8_t*>(storage.Get<uint8_t>().GetPhyAddr());
        auto* input = arena + bank * gmm::inputBytes;
        auto* output = arena + 2 * gmm::inputBytes + bank * gmm::halfBytes;
        auto* l1 = reinterpret_cast<__cbuf__ uint8_t*>(slot * gmm::tileBytes + gmm::halfBytes);
        WaitFlag<HardEvent::V_MTE2>(inputEmpty[bank]);
        copy_gm_to_ubuf_align_v2(input, packed + (2 * tile + 1) * gmm::packedBytes,
            0, 1, gmm::packedBytes, 0, 0, false, 0, 0, 0);
        copy_gm_to_ubuf_align_v2(input + gmm::packedBytes, params + tile * gmm::metaBytes,
            0, 1, gmm::metaBytes, 0, 0, false, 0, 0, 0);
        SetFlag<HardEvent::MTE2_V>(inputReady[bank]);
        WaitFlag<HardEvent::MTE2_V>(inputReady[bank]);
        WaitFlag<HardEvent::MTE3_V>(outputEmpty[bank]);
        gmm::ExpandK128(input, output);
        SetFlag<HardEvent::V_MTE2>(inputEmpty[bank]);
        SetFlag<HardEvent::V_MTE3>(outputReady[bank]);
        WaitFlag<HardEvent::V_MTE3>(outputReady[bank]);
        // All older producer1 fragments passed readiness checks. A wait here
        // only depends on an already-produced older local Cube task.
        asc_sync_intra_wait(PIPE_MTE3, gmm::emptyFlag + slot);
        copy_ubuf_to_cbuf(l1, output, 0, 1, gmm::halfBytes / 32, 0, 0);
        SetFlag<HardEvent::MTE3_V>(outputEmpty[bank]);
        asc_sync_intra_arrive(PIPE_MTE3, gmm::PeerFlag(1, slot));
    }
    __aicore__ inline void Drain(TPipe& pipe)
    {
        for (uint32_t bank = 0; bank < 2; ++bank) {
            WaitFlag<HardEvent::V_MTE2>(inputEmpty[bank]);
            WaitFlag<HardEvent::MTE3_V>(outputEmpty[bank]);
        }
        for (uint32_t slot = 0; slot < gmm::stages; ++slot)
            asc_sync_intra_wait(PIPE_MTE3, gmm::emptyFlag + slot);
        for (uint32_t bank = 0; bank < 2; ++bank) {
            pipe.ReleaseEventID<HardEvent::V_MTE2>(inputEmpty[bank]);
            pipe.ReleaseEventID<HardEvent::MTE2_V>(inputReady[bank]);
            pipe.ReleaseEventID<HardEvent::MTE3_V>(outputEmpty[bank]);
            pipe.ReleaseEventID<HardEvent::V_MTE3>(outputReady[bank]);
        }
    }
};

template <uint32_t H, uint32_t L>
struct Sender {
    using T = Tail<H, L>;
    uint32_t peer = 0, first = 0, count = 0, sent = 0;
    bool owner = false;
    __aicore__ inline void Init(__gm__ int32_t* ends, Wire w)
    {
        owner = get_block_idx() < 15;
        if (!owner) return;
        peer = MegaMoeUrma::PeerForOwner(w.rank, get_block_idx());
        const uint32_t begin = peer * L;
        first = begin ? ReadGmBypassDCache(ends + begin - 1) : 0;
        count = ReadGmBypassDCache(ends + begin + L - 1) - first;
    }
    __aicore__ inline bool Done() const { return !owner || sent == count; }
    __aicore__ inline void Step(__gm__ uint8_t* base, __gm__ int8_t* codes, __gm__ float* scales, Wire w)
    {
        if (Done()) return;
        const uint32_t n = count - sent < 128 ? count - sent : 128;
        const uint32_t dst = w.rank * w.slots + sent;
        MegaMoeUrma::Put(base, w.Inbox() + dst * H,
            reinterpret_cast<__gm__ uint8_t*>(codes + (first + sent) * H), n * H, peer);
        MegaMoeUrma::Put(base, w.Inbox() + 16 * w.slots * H + dst * 4,
            reinterpret_cast<__gm__ uint8_t*>(scales + first + sent), n * 4, peer);
        MegaMoeUrma::PublishOrdered(base, T::Offset(PacketRx, w.rank), peer, 1);
        const uint64_t packets = ReadGmBypassDCache(T::Flag(base, PacketTx, peer)) + 1;
        WriteGmBypassDCache(T::Flag(base, PacketTx, peer), packets);
        sent += n;
    }
};

template <uint32_t H, uint32_t I, uint32_t L>
struct Cooperative {
    using T = Tail<H, L>;
    static constexpr uint32_t gatherRows = DEEPEP_LIQUID_DISPATCH_GATHER_ROWS;
    static_assert(gatherRows == 1 || gatherRows == 8);
    Projector<H, I> projection;
    HalfWeightProducer weights;
    WeightCursor<H, I> weightCursor;
    uint32_t readyFragment = 0, readyPhase = 0;
    bool checkedReady = false;
    TBuf<TPosition::VECCALC> gather;
    TEventID copyEvent;
    FragmentCursor input, activation, returning;
    __aicore__ inline void Init(__gm__ float* smooth)
    {
        if constexpr (halfProducer) weights.Init(projection.pipe);
        // Allocate the gather bank before TQue arenas. Reserve the manual event from
        // the same TPipe so automatic queues cannot reuse its event ID.
        projection.pipe.InitBuffer(gather, H * gatherRows + (gatherRows * 4 + 31) / 32 * 32);
        copyEvent = projection.pipe.template AllocEventID<HardEvent::MTE2_MTE3>();
        projection.Init(smooth);
    }
    __aicore__ inline bool WeightStep(__gm__ int64_t* ends, uint32_t experts,
        __gm__ uint8_t* w1, __gm__ uint8_t* p1, __gm__ uint8_t* w2, __gm__ uint8_t* p2,
        __gm__ uint32_t* flags, uint32_t capacity)
    {
        for (uint32_t quantum = 0; quantum < halfQuantum; ++quantum) {
            Fragment f;
            uint32_t column, tile;
            if (!weightCursor.Peek(ends, experts, f, column, tile)) return false;
            if (!checkedReady || readyFragment != f.id || readyPhase != weightCursor.phase) {
                for (uint32_t worker = 0; worker < cores && worker < f.rows; ++worker) {
                    auto* flag = weightCursor.phase == 0 ? InputFlag(flags, capacity, f.id, worker) :
                                                          ActFlag(flags, capacity, f.id, worker);
                    if (ReadGmBypassDCache(flag) != 1) return true;
                }
                readyFragment = f.id; readyPhase = weightCursor.phase; checkedReady = true;
            }
            weights.Produce(weightCursor.phase == 0 ? w1 : w2, weightCursor.phase == 0 ? p1 : p2,
                            tile, weightCursor.sequence);
            weightCursor.Advance();
        }
        return true;
    }
    __aicore__ inline bool InputReady(__gm__ uint8_t* base, uint32_t mapped, Wire w)
    {
        const uint32_t source = mapped / w.slots;
        if (source == w.rank) return true;
        const uint64_t previous = ReadGmBypassDCache(T::Flag(base, BaseRx, source));
        return ReadGmBypassDCache(T::Flag(base, PacketRx, source)) >= previous + (mapped % w.slots) / 128 + 1;
    }
    __aicore__ inline bool GatherStep(__gm__ uint8_t* base, __gm__ int8_t* packed,
        __gm__ float* packedScale, __gm__ int32_t* selfEnds, __gm__ int64_t* ends,
        __gm__ int32_t* index, __gm__ int8_t* x, __gm__ float* xs, Wire w,
        __gm__ uint32_t* flags, uint32_t capacity, uint32_t experts)
    {
        Fragment f;
        if (!input.Peek(ends, experts, f)) return false;
        const uint32_t worker = get_block_idx();
        const uint32_t end = f.row + f.rows;
        for (uint32_t stripe = f.row + worker * gatherRows; stripe < end; stripe += cores * gatherRows) {
            const uint32_t stop = stripe + gatherRows < end ? stripe + gatherRows : end;
            for (uint32_t row = stripe; row < stop; ++row)
                if (!InputReady(base, ReadGmBypassDCache(index + row), w)) return true;
        }
        GlobalTensor<int8_t> srcQ, dstQ;
        GlobalTensor<float> srcS, dstS;
        dstQ.SetGlobalBuffer(x); dstS.SetGlobalBuffer(xs);
        auto q = gather.template Get<int8_t>();
        auto s = q[H * gatherRows].template ReinterpretCast<float>();
        const uint32_t localFirst = w.rank ? ReadGmBypassDCache(selfEnds + w.rank * L - 1) : 0;
        for (uint32_t stripe = f.row + worker * gatherRows; stripe < end; stripe += cores * gatherRows) {
            const uint32_t stop = stripe + gatherRows < end ? stripe + gatherRows : end;
            for (uint32_t row = stripe; row < stop;) {
            const uint32_t mapped = ReadGmBypassDCache(index + row);
            const uint32_t remainingSource = w.slots - mapped % w.slots;
            const uint32_t remainingPacket = 128 - mapped % w.slots % 128;
            const uint32_t available = remainingSource < remainingPacket ? remainingSource : remainingPacket;
            uint32_t count = 1;
            while (row + count < stop && count < available &&
                   ReadGmBypassDCache(index + row + count) == mapped + count) ++count;
            const bool local = mapped / w.slots == w.rank;
            const uint32_t from = local ? localFirst + mapped % w.slots : mapped;
            srcQ.SetGlobalBuffer(local ? packed : reinterpret_cast<__gm__ int8_t*>(base + w.Inbox()));
            srcS.SetGlobalBuffer(local ? packedScale : reinterpret_cast<__gm__ float*>(base + w.Inbox() + 16 * w.slots * H));
            srcQ.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
            srcS.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
            const DataCopyExtParams scaleCopy{1U, count * 4U, 0U, 0U, 0U};
            DataCopy(q, srcQ[from * H], count * H);
            DataCopyPad(s, srcS[from], scaleCopy, {false, 0U, 0U, 0.0f});
            SetFlag<HardEvent::MTE2_MTE3>(copyEvent);
            WaitFlag<HardEvent::MTE2_MTE3>(copyEvent);
            DataCopy(dstQ[row * H], q, count * H);
            DataCopyPad(dstS[row], s, scaleCopy);
            SetFlag<HardEvent::MTE3_S>(3);
            WaitFlag<HardEvent::MTE3_S>(3);
            row += count;
            }
        }
        // AIC waits min(rows, cores) flags, including workers with no stripe.
        if (worker < f.rows) WriteGmBypassDCache(InputFlag(flags, capacity, f.id, worker), uint32_t{1});
        input.Advance(f);
        return true;
    }
    template <uint32_t phase, uint32_t N, uint32_t W>
    __aicore__ inline bool ProjectStep(FragmentCursor& cursor, __gm__ int64_t* ends, uint32_t experts,
        __gm__ int32_t* dot, __gm__ float* channels, __gm__ float* rowScale,
        __gm__ int8_t* codes, __gm__ float* scale, __gm__ int32_t* index,
        __gm__ uint32_t* flags, uint32_t capacity)
    {
        Fragment f;
        if (!cursor.Peek(ends, experts, f)) return false;
        if (get_block_idx() < f.rows) {
            for (uint32_t col = 0; col < N / 256; ++col)
                if (ReadGmBypassDCache(TileFlag(flags, f.id, phase, col)) != 1) return true;
            Batch batch;
            batch.count = 1; batch.items[0] = f;
            projection.template Run<phase, N, W>(batch, dot, channels, rowScale, codes, scale, index, flags, capacity);
        }
        cursor.Advance(f);
        return true;
    }
};
#endif

template <uint32_t H, uint32_t I, uint32_t L>
__global__ __aicore__ void LiquidDispatchMix(__gm__ uint8_t* symmetric,
    __gm__ int8_t* packed, __gm__ float* packedScale, __gm__ int32_t* selfEnds,
    __gm__ int8_t* x, __gm__ float* xs, __gm__ int64_t* ends,
    __gm__ uint8_t* w1, __gm__ uint8_t* p1, __gm__ float* s1,
    __gm__ uint8_t* w2, __gm__ uint8_t* p2, __gm__ float* s2, __gm__ float* smooth,
    __gm__ int32_t* d1, __gm__ int32_t* d2, __gm__ int8_t* act, __gm__ float* actScale,
    __gm__ int8_t* output, __gm__ float* outputScale, __gm__ int32_t* index,
    __gm__ uint32_t* flags, uint32_t capacity, uint32_t experts, int rank, int slots)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
#if defined(__DAV_C310_CUBE__) || defined(__DAV_C310_VEC__)
    InitSocState(); asc_init();
#ifdef __DAV_C310_VEC__
    const bool cooperative = get_subblockid() == 1;
    if (cooperative) {
        for (uint32_t line = get_block_idx(); line < capacity * 88 + cores; line += cores)
            WriteGmBypassDCache(flags + line * flagStride, uint32_t{0});
    }
#endif
    SyncAll<false>();
#ifdef __DAV_C310_CUBE__
    for (uint32_t slot = 0; slot < gmm::stages; ++slot) {
        SetFlag<HardEvent::MTE1_MTE2>(slot);
        if constexpr (halfProducer) {
            asc_sync_intra_arrive(PIPE_MTE1, gmm::PeerFlag(0, gmm::emptyFlag + slot));
            asc_sync_intra_arrive(PIPE_MTE1, gmm::PeerFlag(1, gmm::emptyFlag + slot));
        } else
            asc_sync_intra_arrive(PIPE_MTE1, gmm::emptyFlag + slot);
    }
    for (uint32_t bank = 0; bank < 2; ++bank) SetFlag<HardEvent::M_MTE1>(bank);
    SetFlag<HardEvent::FIX_M>(0);
    asc_set_l0c_copy_nz_para(1, 0, 0);
#else
    if (cooperative) {
        Wire wire{rank, slots, H, L};
        Sender<H, L> sender;
        sender.Init(selfEnds, wire);
        Cooperative<H, I, L> work;
        work.Init(smooth);
        bool input = true, activation = true, returning = true;
        bool producing = halfProducer;
        while (!sender.Done() || input || activation || returning || producing) {
            sender.Step(symmetric, packed, packedScale, wire);
            if (input) input = work.GatherStep(symmetric, packed, packedScale, selfEnds, ends, index,
                                               x, xs, wire, flags, capacity, experts);
            if (activation) activation = work.template ProjectStep<0, 2 * I, I>(work.activation, ends, experts,
                d1, s1, xs, act, actScale, nullptr, flags, capacity);
            if (returning) returning = work.template ProjectStep<1, H, H>(work.returning, ends, experts,
                d2, s2, actScale, output, outputScale, index, flags, capacity);
            if constexpr (halfProducer)
                if (producing) producing = work.WeightStep(ends, experts, w1, p1, w2, p2, flags, capacity);
        }
        if constexpr (halfProducer) work.weights.Drain(work.projection.pipe);
        work.projection.pipe.template ReleaseEventID<HardEvent::MTE2_MTE3>(work.copyEvent);
        WriteGmBypassDCache(WorkerFlag(flags, capacity, get_block_idx()), uint32_t{1});
        if (sender.owner) {
            // No worker may be stranded in a completion wait before its gather
            // flags are published. Only QP owners Quiet and advance epoch 2.
            for (uint32_t worker = 0; worker < cores; ++worker) Wait(WorkerFlag(flags, capacity, worker));
            MegaMoeUrma::Quiet(sender.peer);
            TBuf<TPosition::VECCALC> signal;
            work.projection.pipe.InitBuffer(signal, MegaMoeUrma::kSignalCopyBytes);
            PeerHandshake(symmetric, rank, sender.peer, signal.Get<uint64_t>());
        }
        return;
    }
    for (uint32_t bank = 0; bank < 2; ++bank) {
        SetFlag<HardEvent::V_MTE2>(bank);
        SetFlag<HardEvent::MTE3_V>(bank);
    }
#endif
    Cursor first, second;
    Batch b1, b2;
    uint32_t batch = 0, base1 = 0, base2 = 0, sequence = 0;
    while (first.Next(ends, experts, b1)) {
        MatmulBatch<0, 2 * I, H, true, halfProducer>(b1, x, w1, p1, d1, flags, capacity, base1, sequence);
        if (batch++) {
            second.Next(ends, experts, b2);
            MatmulBatch<1, H, I, false, halfProducer>(b2, act, w2, p2, d2, flags, capacity, base2, sequence);
        }
    }
    if (batch) {
        second.Next(ends, experts, b2);
        MatmulBatch<1, H, I, false, halfProducer>(b2, act, w2, p2, d2, flags, capacity, base2, sequence);
    }
#ifdef __DAV_C310_CUBE__
    WaitFlag<HardEvent::FIX_M>(0);
    for (uint32_t bank = 0; bank < 2; ++bank) WaitFlag<HardEvent::M_MTE1>(bank);
    for (uint32_t slot = 0; slot < gmm::stages; ++slot) WaitFlag<HardEvent::MTE1_MTE2>(slot);
#else
    for (uint32_t bank = 0; bank < 2; ++bank) {
        WaitFlag<HardEvent::V_MTE2>(bank);
        WaitFlag<HardEvent::MTE3_V>(bank);
    }
    for (uint32_t slot = 0; slot < gmm::stages; ++slot) asc_sync_intra_wait(PIPE_MTE3, gmm::emptyFlag + slot);
#endif
#endif
}
}  // namespace liquid256::dispatch_fragment

extern "C" void liquid_dispatch_reset(void* stream, uint8_t* base, int h)
{
    using namespace liquid256::dispatch_fragment;
    if (h == 4096) LiquidDispatchReset<4096, 40><<<28, nullptr, stream>>>(base);
    else LiquidDispatchReset<3840, 24><<<28, nullptr, stream>>>(base);
}

extern "C" void liquid_dispatch_metadata(void* stream, uint8_t* base, int32_t* ends,
    int rank, int slots, int width, int local)
{
    liquid256::Wire wire{rank, slots, width, local};
    using namespace liquid256::dispatch_fragment;
    if (width == 4096) LiquidDispatchMetadata<4096, 40><<<15, nullptr, stream>>>(base, ends, wire);
    else LiquidDispatchMetadata<3840, 24><<<15, nullptr, stream>>>(base, ends, wire);
}

extern "C" void liquid_dispatch_mix(void* stream, uint8_t* symmetric,
    int8_t* packed, float* packedScale, int32_t* selfEnds, int8_t* x, float* xs, int64_t* ends,
    uint8_t* w1, uint8_t* p1, float* s1, uint8_t* w2, uint8_t* p2, float* s2, float* smooth,
    int32_t* d1, int32_t* d2, int8_t* act, float* actScale, int8_t* output, float* outputScale,
    int32_t* index, uint32_t* flags, int capacity, int experts, int rank, int slots, int h)
{
    using namespace liquid256::dispatch_fragment;
    if (h == 4096) LiquidDispatchMix<4096, 1536, 40><<<28, nullptr, stream>>>(symmetric, packed, packedScale, selfEnds,
        x, xs, ends, w1, p1, s1, w2, p2, s2, smooth, d1, d2, act, actScale, output, outputScale,
        index, flags, capacity, experts, rank, slots);
    else LiquidDispatchMix<3840, 1280, 24><<<28, nullptr, stream>>>(symmetric, packed, packedScale, selfEnds,
        x, xs, ends, w1, p1, s1, w2, p2, s2, smooth, d1, d2, act, actScale, output, outputScale,
        index, flags, capacity, experts, rank, slots);
}
