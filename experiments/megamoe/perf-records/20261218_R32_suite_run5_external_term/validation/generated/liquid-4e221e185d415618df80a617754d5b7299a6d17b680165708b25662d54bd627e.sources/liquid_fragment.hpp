#pragma once

// liquid.hpp and liquid_gmm.hpp precede this file in the compilation unit.
// AIV0 supplies full K256 weights; AIV1 owns whole-row activations/returns.
namespace liquid256::fragment {
constexpr uint32_t batchSize = 4;
constexpr uint32_t cores = 28;
constexpr uint32_t phase0Cores = 17;
constexpr uint32_t phase1Cores = 11;
static_assert(phase0Cores + phase1Cores == cores);
constexpr uint32_t maxColumns = 16;
constexpr uint32_t flagStride = 32;  // a single writer per 128-byte line
constexpr uint32_t fullInputBytes = gmm::tileBytes / 2 + gmm::metaBytes;
static_assert(2 * (fullInputBytes + gmm::tileBytes) <= 248 * 1024);

struct Fragment { uint32_t expert, row, rows, id; };
struct Batch { Fragment items[batchSize]; uint32_t count = 0; };

struct Cursor {
    uint32_t expert = 0, row = 0, id = 0;
    __aicore__ inline bool Next(__gm__ int64_t* ends, uint32_t experts, Batch& batch)
    {
        batch.count = 0;
        while (expert < experts && batch.count < batchSize) {
            const uint32_t end = AscendC::ReadGmBypassDCache(ends + expert);
            if (row == end) { ++expert; continue; }
            const uint32_t rows = end - row < 256 ? end - row : 256;
            batch.items[batch.count++] = {expert, row, rows, id++};
            row += rows;
        }
        return batch.count != 0;
    }
};

// Each fragment contains at least one row, so count <= current total rows.
// ActFlag keeps its capacity-based origin, including for sparse invocations.
__aicore__ inline void ResetActiveFlags(__gm__ uint32_t* flags, uint32_t capacity,
    __gm__ int64_t* ends, uint32_t experts)
{
    const uint64_t rows = experts == 0 ? 0 :
        static_cast<uint64_t>(AscendC::ReadGmBypassDCache(ends + experts - 1));
    const uint32_t used = rows < capacity ? static_cast<uint32_t>(rows) : capacity;
    if (used == capacity) {
        const uint32_t lines = capacity * (32 + cores);
        for (uint32_t line = get_block_idx(); line < lines; line += cores)
            AscendC::WriteGmBypassDCache(flags + line * flagStride, uint32_t{0});
        return;
    }
    for (uint32_t line = get_block_idx(); line < used * 32; line += cores)
        AscendC::WriteGmBypassDCache(flags + line * flagStride, uint32_t{0});
    for (uint32_t line = get_block_idx(); line < used * cores; line += cores)
        AscendC::WriteGmBypassDCache(flags + (capacity * 32 + line) * flagStride, uint32_t{0});
}

__aicore__ inline __gm__ uint32_t* TileFlag(__gm__ uint32_t* flags, uint32_t id, uint32_t phase, uint32_t col)
{ return flags + (id * 32 + phase * maxColumns + col) * flagStride; }

__aicore__ inline __gm__ uint32_t* ActFlag(__gm__ uint32_t* flags, uint32_t capacity, uint32_t id, uint32_t worker)
{ return flags + (capacity * 32 + id * cores + worker) * flagStride; }

__aicore__ inline __gm__ uint32_t* InputFlag(__gm__ uint32_t* flags, uint32_t capacity, uint32_t id, uint32_t worker)
{ return flags + (capacity * 60 + id * cores + worker) * flagStride; }

__aicore__ inline void Wait(__gm__ uint32_t* flag)
{ while (AscendC::ReadGmBypassDCache(flag) != 1) {} }

#ifdef __DAV_C310_VEC__
using namespace AscendC::Reg;
__simd_vf__ inline void ExpandK256(__ubuf__ uint8_t* input, __ubuf__ uint8_t* output)
{
    auto bytes = CreateMask<uint8_t, MaskPattern::ALL>();
    auto pairs = CreateMask<uint16_t, MaskPattern::ALL>();
    auto* params = reinterpret_cast<__ubuf__ uint16_t*>(input + gmm::tileBytes / 2);
    RegTensor<uint8_t> low, high, nibbles;
    RegTensor<int8_t> shifts;
    RegTensor<uint16_t> meta, step, offset, byteMask, signBits;
    Duplicate<uint8_t, MaskMergeMode::ZEROING>(low, 0, bytes);
    Duplicate<uint8_t, MaskMergeMode::ZEROING>(high, 4, bytes);
    Select(reinterpret_cast<RegTensor<uint8_t>&>(shifts), low, high, pairs);
    Duplicate<uint8_t, MaskMergeMode::ZEROING>(nibbles, 15, bytes);
    Duplicate<uint16_t, MaskMergeMode::ZEROING>(byteMask, 255, pairs);
    Duplicate<uint16_t, MaskMergeMode::ZEROING>(signBits, 0x8080, pairs);
    for (uint16_t i = 0; i < 32; ++i) {
        auto metadata = CreateAddrReg<uint16_t>(i, 8);
        auto src = CreateAddrReg<uint8_t>(i, 128);
        auto dst = CreateAddrReg<uint8_t>(i, 256);
        LoadAlign<uint16_t, LoadDist::DIST_E2B_B16>(meta, params, metadata);
        And(step, meta, byteMask, pairs);
        ShiftRights(offset, meta, static_cast<int16_t>(8), pairs);
        Muls(offset, offset, static_cast<uint16_t>(257), pairs);
        gmm::ExpandPlane<0>(input, output, src, dst, step, offset, shifts, nibbles, signBits, bytes, pairs);
        gmm::ExpandPlane<1>(input, output, src, dst, step, offset, shifts, nibbles, signBits, bytes, pairs);
        gmm::ExpandPlane<2>(input, output, src, dst, step, offset, shifts, nibbles, signBits, bytes, pairs);
        gmm::ExpandPlane<3>(input, output, src, dst, step, offset, shifts, nibbles, signBits, bytes, pairs);
        gmm::ExpandPlane<4>(input, output, src, dst, step, offset, shifts, nibbles, signBits, bytes, pairs);
        gmm::ExpandPlane<5>(input, output, src, dst, step, offset, shifts, nibbles, signBits, bytes, pairs);
        gmm::ExpandPlane<6>(input, output, src, dst, step, offset, shifts, nibbles, signBits, bytes, pairs);
        gmm::ExpandPlane<7>(input, output, src, dst, step, offset, shifts, nibbles, signBits, bytes, pairs);
    }
}

__aicore__ inline void Produce(__gm__ uint8_t* packed, __gm__ uint8_t* params, uint32_t tile, uint32_t sequence)
{
    const uint32_t bank = sequence % 2, slot = sequence % gmm::stages;
    auto* input = reinterpret_cast<__ubuf__ uint8_t*>(bank * fullInputBytes);
    auto* output = reinterpret_cast<__ubuf__ uint8_t*>(2 * fullInputBytes + bank * gmm::tileBytes);
    auto* l1 = reinterpret_cast<__cbuf__ uint8_t*>(slot * gmm::tileBytes);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(bank);
    copy_gm_to_ubuf_align_v2(input, packed + tile * (gmm::tileBytes / 2),
                            0, 1, gmm::tileBytes / 2, 0, 0, false, 0, 0, 0);
    copy_gm_to_ubuf_align_v2(input + gmm::tileBytes / 2, params + tile * gmm::metaBytes,
                            0, 1, gmm::metaBytes, 0, 0, false, 0, 0, 0);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(bank);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(bank);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(bank);
    ExpandK256(input, output);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(bank);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(bank);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(bank);
    asc_sync_intra_wait(PIPE_MTE3, gmm::emptyFlag + slot);
    copy_ubuf_to_cbuf(l1, output, 0, 1, gmm::tileBytes / 32, 0, 0);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(bank);
    asc_sync_intra_arrive(PIPE_MTE3, slot);
}
#endif

#ifdef __DAV_C310_CUBE__
__aicore__ inline void Consume(__gm__ int8_t* x, uint32_t k, uint32_t m, uint32_t sequence, bool first)
{
    const uint32_t slot = sequence % gmm::stages, mBlocks = (m + 15) / 16;
    auto* a = reinterpret_cast<__cbuf__ int8_t*>((gmm::stages + slot) * gmm::tileBytes);
    auto* b = reinterpret_cast<__cbuf__ int8_t*>(slot * gmm::tileBytes);
    auto* acc = reinterpret_cast<__cc__ int32_t*>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(slot);
    asc_set_gm2l1_nz_para(1, 1, mBlocks * 16, 0);
    asc_copy_gm2l1_nd2nz(a, x, k, asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, m, 256, 0, false);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(slot);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(slot);
    asc_sync_intra_wait(PIPE_MTE1, slot);
    for (uint32_t part = 0; part < 2; ++part) {
        auto* left = reinterpret_cast<__ca__ int8_t*>(part * gmm::halfBytes);
        auto* right = reinterpret_cast<__cb__ int8_t*>(part * gmm::halfBytes);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(part);
        asc_copy_l12l0a(left, a, 0, part * 4, mBlocks, 4, mBlocks, mBlocks);
        asc_copy_l12l0b(right, b, 0, part * 4, 16, 4, 16, 16);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(part);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(part);
        asc_mmad(acc, left, right, m, 128, 256, asc_unit_flag_mode::DISABLE, true, false, first && part == 0);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(part);
    }
    asc_sync_intra_arrive(PIPE_MTE1, gmm::emptyFlag + slot);
    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(slot);
}

__aicore__ inline void PublishFix(__gm__ uint32_t* pending)
{
    if (pending == nullptr) return;
    // FIX_M protects accumulator reuse; FIX_S separately prevents an early
    // scalar publication before the GM result is visible to other AIVs.
    AscendC::SetFlag<AscendC::HardEvent::FIX_S>(3);
    AscendC::WaitFlag<AscendC::HardEvent::FIX_S>(3);
    AscendC::WriteGmBypassDCache(pending, uint32_t{1});
}
#endif

#if defined(__DAV_C310_CUBE__) || defined(__DAV_C310_VEC__)
template <uint32_t phase, uint32_t n, uint32_t k, bool streaming = false, bool halfProducer = false>
__aicore__ inline void MatmulBatch(const Batch& batch, __gm__ int8_t* x,
    __gm__ uint8_t* packed, __gm__ uint8_t* params, __gm__ int32_t* dot,
    __gm__ uint32_t* flags, uint32_t capacity, uint32_t& base, uint32_t& sequence)
{
    constexpr uint32_t columns = n / 256, groups = k / 256;
#ifdef __DAV_C310_CUBE__
    __gm__ uint32_t* pending = nullptr;
    uint32_t readyFragment = UINT32_MAX;
#endif
    constexpr uint32_t phaseCores = phase == 0 ? phase0Cores : phase1Cores;
    const uint32_t block = phase == 0 ? get_block_idx() : get_block_idx() - phase0Cores;
    const uint32_t first = (block + phaseCores - base % phaseCores) % phaseCores;
    for (uint32_t task = first; task < batch.count * columns; task += phaseCores) {
        const Fragment f = batch.items[task / columns];
        const uint32_t col = task % columns;
#ifdef __DAV_C310_CUBE__
        PublishFix(pending);
        if constexpr (streaming && phase == 0) {
            for (uint32_t worker = 0; worker < cores && worker < f.rows; ++worker)
                Wait(InputFlag(flags, capacity, f.id, worker));
        }
        if constexpr (phase == 1) {
            if (readyFragment != f.id) {
                for (uint32_t worker = 0; worker < phase0Cores && worker < f.rows; ++worker)
                    Wait(ActFlag(flags, capacity, f.id, worker));
                readyFragment = f.id;
            }
        }
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(0);
#endif
        for (uint32_t g = 0; g < groups; ++g, ++sequence) {
#ifdef __DAV_C310_VEC__
            if constexpr (halfProducer)
                gmm::Produce(
                    packed, params, (f.expert * columns + col) * groups + g, sequence);
            else
                Produce(packed, params, (f.expert * columns + col) * groups + g, sequence);
#else
            if constexpr (halfProducer)
                gmm::Consume(
                    x + f.row * k + g * 256, k, f.rows, sequence, g == 0);
            else
                Consume(x + f.row * k + g * 256, k, f.rows, sequence, g == 0);
#endif
        }
#ifdef __DAV_C310_CUBE__
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(0);
        AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(0);
        asc_copy_l0c2gm(dot + f.row * n + col * 256, reinterpret_cast<__cc__ int32_t*>(0),
            256, f.rows, n, (f.rows + 15) / 16 * 16, asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
            asc_unit_flag_mode::DISABLE, QuantMode_t::NoQuant, asc_relu_pre_mode::NONE, false, true, false, false);
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(0);
        pending = TileFlag(flags, f.id, phase, col);
#endif
    }
#ifdef __DAV_C310_CUBE__
    PublishFix(pending);
#endif
    base += batch.count * columns;
}
template <uint32_t phase, uint32_t n, uint32_t k, bool streaming = false, bool halfProducer = false>
__aicore__ inline void SerialMatmulBatch(const Batch& batch, __gm__ int8_t* x,
    __gm__ uint8_t* packed, __gm__ uint8_t* params, __gm__ int32_t* dot,
    __gm__ uint32_t* flags, uint32_t capacity, uint32_t& base, uint32_t& sequence)
{
    constexpr uint32_t columns = n / 256, groups = k / 256;
#ifdef __DAV_C310_CUBE__
    __gm__ uint32_t* pending = nullptr;
#endif
    const uint32_t first = (get_block_idx() + cores - base % cores) % cores;
    for (uint32_t task = first; task < batch.count * columns; task += cores) {
        const Fragment f = batch.items[task / columns];
        const uint32_t col = task % columns;
#ifdef __DAV_C310_CUBE__
        PublishFix(pending);
        if constexpr (streaming && phase == 0) {
            for (uint32_t worker = 0; worker < cores && worker < f.rows; ++worker)
                Wait(InputFlag(flags, capacity, f.id, worker));
        }
        if constexpr (phase == 1) {
            for (uint32_t worker = 0; worker < cores && worker < f.rows; ++worker)
                Wait(ActFlag(flags, capacity, f.id, worker));
        }
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(0);
#endif
        for (uint32_t g = 0; g < groups; ++g, ++sequence) {
#ifdef __DAV_C310_VEC__
            if constexpr (halfProducer)
                gmm::Produce(
                    packed, params, (f.expert * columns + col) * groups + g, sequence);
            else
                Produce(packed, params, (f.expert * columns + col) * groups + g, sequence);
#else
            if constexpr (halfProducer)
                gmm::Consume(
                    x + f.row * k + g * 256, k, f.rows, sequence, g == 0);
            else
                Consume(x + f.row * k + g * 256, k, f.rows, sequence, g == 0);
#endif
        }
#ifdef __DAV_C310_CUBE__
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(0);
        AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(0);
        asc_copy_l0c2gm(dot + f.row * n + col * 256, reinterpret_cast<__cc__ int32_t*>(0),
            256, f.rows, n, (f.rows + 15) / 16 * 16, asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
            asc_unit_flag_mode::DISABLE, QuantMode_t::NoQuant, asc_relu_pre_mode::NONE, false, true, false, false);
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(0);
        pending = TileFlag(flags, f.id, phase, col);
#endif
    }
#ifdef __DAV_C310_CUBE__
    PublishFix(pending);
#endif
    base += batch.count * columns;
}
#endif

#ifdef __DAV_C310_VEC__
template <uint32_t H, uint32_t I>
struct Projector {
    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECIN, 2> inputs;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 2> outputs;
    AscendC::TBuf<AscendC::TPosition::VECCALC> scratch;
    __aicore__ inline void Init(__gm__ float* smooth)
    {
        static_assert(2 * I <= H);
        pipe.InitBuffer(inputs, 2, H * 8);
        pipe.InitBuffer(outputs, 2, H + 32);
        pipe.InitBuffer(scratch, H * 8);
        AscendC::GlobalTensor<float> gSmooth;
        gSmooth.SetGlobalBuffer(smooth);
        AscendC::DataCopy(scratch.template Get<float>()[H], gSmooth, I);
    }

    template <uint32_t phase, uint32_t N, uint32_t W, bool split = true>
    __aicore__ inline void Run(const Batch& batch, __gm__ int32_t* dot, __gm__ float* channels,
        __gm__ float* rowScales, __gm__ int8_t* codes, __gm__ float* scales,
        __gm__ int32_t* destinations, __gm__ uint32_t* flags, uint32_t capacity)
    {
        AscendC::GlobalTensor<int32_t> gDot;
        AscendC::GlobalTensor<float> gChannels, gScales;
        AscendC::GlobalTensor<int8_t> gCodes;
        gDot.SetGlobalBuffer(dot); gChannels.SetGlobalBuffer(channels);
        gCodes.SetGlobalBuffer(codes); gScales.SetGlobalBuffer(scales);
        constexpr uint32_t phaseCores = split ? (phase == 0 ? phase0Cores : phase1Cores) : cores;
        const uint32_t worker = split && phase == 1 ? get_block_idx() - phase0Cores : get_block_idx();
        for (uint32_t fragment = 0; fragment < batch.count; ++fragment) {
            const Fragment f = batch.items[fragment];
            if (worker >= f.rows) continue;
            for (uint32_t col = 0; col < N / 256; ++col) Wait(TileFlag(flags, f.id, phase, col));
            const uint32_t first = f.row + worker, end = f.row + f.rows;
            row_quant::LoadProjection(inputs, gDot, gChannels, first, f.expert, N);
            for (uint32_t row = first; row < end; row += phaseCores) {
                if (row + phaseCores < end)
                    row_quant::LoadProjection(inputs, gDot, gChannels, row + phaseCores, f.expert, N);
                union { uint32_t bits; float value; } rowScale;
                rowScale.bits = AscendC::ReadGmBypassDCache(reinterpret_cast<__gm__ uint32_t*>(rowScales + row));
                const uint32_t target = destinations == nullptr ? row : AscendC::ReadGmBypassDCache(destinations + row);
                auto data = inputs.template DeQue<int32_t>();
                auto out = outputs.template AllocTensor<int8_t>();
                auto* dots = reinterpret_cast<__ubuf__ int32_t*>(data.GetPhyAddr());
                auto* values = reinterpret_cast<__ubuf__ float*>(scratch.template Get<float>().GetPhyAddr());
                auto* q = reinterpret_cast<__ubuf__ int8_t*>(out.GetPhyAddr());
                row_quant::ProjectRow<phase == 0 ? Activation : Return>(
                    dots, reinterpret_cast<__ubuf__ float*>(dots + N), values + H, values,
                    q, reinterpret_cast<__ubuf__ float*>(q + W), rowScale.value, W / 64);
                inputs.FreeTensor(data);
                outputs.EnQue(out);
                auto ready = outputs.template DeQue<int8_t>();
                AscendC::DataCopy(gCodes[target * W], ready, W);
                AscendC::DataCopyPad(gScales[target], ready[W].template ReinterpretCast<float>(), {1U, 4U, 0U, 0U, 0U});
                outputs.FreeTensor(ready);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(3);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(3);
            if constexpr (phase == 0)
                AscendC::WriteGmBypassDCache(ActFlag(flags, capacity, f.id, worker), uint32_t{1});
        }
    }
};
#endif

// Ends are stable for the invocation and already satisfy the integer buffer contract.
// Read fresh per worker: no host synchronization, load label or cross-call route cache.
__aicore__ inline bool UseSplit(__gm__ int64_t* ends, uint32_t experts)
{
    if (experts > 0) {
        const int64_t total = AscendC::ReadGmBypassDCache(ends + experts - 1);
        const int64_t first = AscendC::ReadGmBypassDCache(ends);
        if (total > 0 && first >= 0 && first <= total &&
            5 * static_cast<uint64_t>(first) >= 2 * static_cast<uint64_t>(total)) return true;
    }
    uint64_t previous = 0, maximum = 0;
    for (uint32_t expert = 0; expert < experts; ++expert) {
        const int64_t end = AscendC::ReadGmBypassDCache(ends + expert);
        if (end < 0 || static_cast<uint64_t>(end) < previous) return false;
        const uint64_t current = static_cast<uint64_t>(end);
        const uint64_t rows = current - previous;
        if (rows > maximum) maximum = rows;
        previous = current;
    }
    return previous > 0 && 5 * maximum >= 2 * previous;
}

template <uint32_t H, uint32_t I>
__global__ __aicore__ void LiquidFragment(__gm__ int8_t* x, __gm__ float* xs, __gm__ int64_t* ends, __gm__ uint8_t* w1, __gm__ uint8_t* p1, __gm__ float* s1, __gm__ uint8_t* w2, __gm__ uint8_t* p2, __gm__ float* s2, __gm__ float* smooth, __gm__ int32_t* d1, __gm__ int32_t* d2, __gm__ int8_t* act, __gm__ float* actScale, __gm__ int8_t* output, __gm__ float* outputScale, __gm__ int32_t* destinations, __gm__ uint32_t* flags)
{
    constexpr uint32_t capacity = 25;
    constexpr uint32_t experts = 24;
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
#if defined(__DAV_C310_CUBE__) || defined(__DAV_C310_VEC__)
    AscendC::InitSocState();
    asc_init();
#ifdef __DAV_C310_VEC__
    const bool projector = get_subblockid() == 1;
    if (projector) {
        ResetActiveFlags(flags, capacity, ends, experts);
    }
#endif
    // Invocation-only local join: no rank barrier or global join in the hot loop.
    AscendC::SyncAll<false>();
#ifdef __DAV_C310_CUBE__
    for (uint32_t slot = 0; slot < gmm::stages; ++slot) {
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(slot);
        asc_sync_intra_arrive(PIPE_MTE1, gmm::emptyFlag + slot);
    }
    for (uint32_t bank = 0; bank < 2; ++bank) AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(bank);
    AscendC::SetFlag<AscendC::HardEvent::FIX_M>(0);
    asc_set_l0c_copy_nz_para(1, 0, 0);
#else
    Projector<H, I> projection;
    if (projector) projection.Init(smooth);
    else {
        for (uint32_t bank = 0; bank < 2; ++bank) {
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(bank);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(bank);
        }
    }
#endif
    if (UseSplit(ends, experts)) {
    Cursor cursor;
    Batch active;
    uint32_t base = 0, sequence = 0;
    if (get_block_idx() < phase0Cores) {
        while (cursor.Next(ends, experts, active)) {
#ifdef __DAV_C310_VEC__
            if (projector) projection.template Run<0, 2 * I, I>(active, d1, s1, xs, act, actScale, nullptr, flags, capacity);
            else
#endif
                MatmulBatch<0, 2 * I, H>(active, x, w1, p1, d1, flags, capacity, base, sequence);
        }
    } else {
        while (cursor.Next(ends, experts, active)) {
#ifdef __DAV_C310_VEC__
            if (projector) projection.template Run<1, H, H>(active, d2, s2, actScale, output, outputScale, destinations, flags, capacity);
            else
#endif
                MatmulBatch<1, H, I>(active, act, w2, p2, d2, flags, capacity, base, sequence);
        }
    }
    } else {
    Cursor first, second;
    Batch b1, b2;
    uint32_t batch = 0, base1 = 0, base2 = 0, sequence = 0;
    while (first.Next(ends, experts, b1)) {
#ifdef __DAV_C310_VEC__
        if (projector) projection.template Run<0, 2 * I, I, false>(b1, d1, s1, xs, act, actScale, nullptr, flags, capacity);
        else
#endif
            SerialMatmulBatch<0, 2 * I, H>(b1, x, w1, p1, d1, flags, capacity, base1, sequence);
        if (batch++) {
            second.Next(ends, experts, b2);
#ifdef __DAV_C310_VEC__
            if (projector) projection.template Run<1, H, H, false>(b2, d2, s2, actScale, output, outputScale, destinations, flags, capacity);
            else
#endif
                SerialMatmulBatch<1, H, I>(b2, act, w2, p2, d2, flags, capacity, base2, sequence);
        }
    }
    if (batch) {
        second.Next(ends, experts, b2);
#ifdef __DAV_C310_VEC__
        if (projector) projection.template Run<1, H, H, false>(b2, d2, s2, actScale, output, outputScale, destinations, flags, capacity);
        else
#endif
            SerialMatmulBatch<1, H, I>(b2, act, w2, p2, d2, flags, capacity, base2, sequence);
    }
    }
#ifdef __DAV_C310_CUBE__
    AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(0);
    for (uint32_t bank = 0; bank < 2; ++bank) AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(bank);
    for (uint32_t slot = 0; slot < gmm::stages; ++slot) AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(slot);
#else
    if (!projector) {
        for (uint32_t bank = 0; bank < 2; ++bank) {
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(bank);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(bank);
        }
        for (uint32_t slot = 0; slot < gmm::stages; ++slot) asc_sync_intra_wait(PIPE_MTE3, gmm::emptyFlag + slot);
    }
#endif
#endif
}
}  // namespace liquid256::fragment

extern "C" void liquid_fragment(void* stream, int8_t* x, float* xs, int64_t* ends,
    uint8_t* w1, uint8_t* p1, float* s1, uint8_t* w2, uint8_t* p2, float* s2, float* smooth,
    int32_t* d1, int32_t* d2, int8_t* act, float* actScale, int8_t* output, float* outputScale,
    int32_t* destinations, uint32_t* flags, int capacity, int experts, int h)
{
    liquid256::fragment::LiquidFragment<3840, 1280><<<28, nullptr, stream>>>(x, xs, ends, w1, p1, s1,
        w2, p2, s2, smooth, d1, d2, act, actScale, output, outputScale, destinations, flags);
}
