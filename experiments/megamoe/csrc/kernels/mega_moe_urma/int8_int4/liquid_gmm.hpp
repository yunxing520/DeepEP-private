#pragma once

#include <kernel_operator.h>
#include <c_api/asc_simd.h>
#include "liquid_trace.hpp"

namespace liquid256::gmm {
constexpr uint32_t tile = 256;
constexpr uint32_t tileBytes = tile * tile;
constexpr uint32_t halfBytes = tileBytes / 2;
constexpr uint32_t packedBytes = halfBytes / 2;
constexpr uint32_t metaBytes = groupsPerTile * tile * 2;
template <bool single>
struct WeightLayout {
    static constexpr uint32_t outputBytes = single ? tileBytes : halfBytes;
    static constexpr uint32_t packedSize = outputBytes / 2;
    // In the standalone GMM each producer owns half of K. K256 shares
    // parameters between producers, K64 splits the four groups into two pairs.
    static constexpr uint32_t paramBytes = single || groupK == 256 ? metaBytes : metaBytes / 2;
    static constexpr uint32_t inputBytes = packedSize + paramBytes;
};
// A full K256 tile needs 34 KiB before expansion and 64 KiB after.
// Three packed inputs and two expanded outputs occupy 230 KiB on AIV0.
template <uint32_t banks, bool single>
constexpr uint32_t outputBanks = single ? 2 : banks;
constexpr uint32_t stages = 4;
constexpr uint32_t emptyFlag = 4;
// Four row waves. Shrink a heavy peer's head to the first expert.
constexpr int parts = 4;
constexpr int headDivisor = 8;
// Switch to one expert above twice the balanced stripe size over 16 peers.
constexpr int headLoadDivisor = 16 * headDivisor / 2;
// Deliver eight case3 experts for the first 80 column tiles on balanced routes.
__aicore__ inline int MiddleExperts(int experts) { return experts == 24 ? 8 : experts / 4 + 1; }

// The second wire boundary follows the first two case3 waves.
__aicore__ inline int SecondExperts(int experts) { return experts == 24 ? 14 : 21; }

struct Boundary {
    int expert;
    int row;
};

// Round up to an existing M tile boundary. Never insert an extra weight
// expansion or split a row across waves. Empty waves still signal completion.
__aicore__ inline Boundary WaveEnd(__gm__ int64_t* ends, int experts, int wave)
{
    const int rows = ends[experts - 1];
    if (wave == parts - 1) return {experts, rows};
    // When the first eight experts carry 1/3 to 3/8 of the rows, use
    // 8/6/5/5 experts. The second gather then overlaps a longer FC1 wave.
    if (experts == 24 && rows >= 3072 && ends[7] * 3 >= rows && ends[7] * 8 <= rows * 3) {
        constexpr int boundaries[] = {8, 14, 19};
        const int count = boundaries[wave];
        return {count, static_cast<int>(ends[count - 1])};
    }
    const int target = ((wave + 1) * rows + parts - 1) / parts;
    int e = 0;
    while (e + 1 < experts && ends[e] < target) ++e;
    const int begin = e ? ends[e - 1] : 0;
    const int aligned = begin + (target - begin + tile - 1) / tile * tile;
    if (aligned >= ends[e]) return {e + 1, static_cast<int>(ends[e])};
    return {e, aligned};
}

__aicore__ inline int HeadRows(__gm__ int64_t* ends, int experts)
{
    // BuildMap supplies the common prefix, including locally packed rows.
    const int rows = ends[experts];
    return rows < 512 ? rows : 512;
}

static_assert(2 * stages * tileBytes <= 512 * 1024);

static_assert(tileBytes * sizeof(int32_t) <= 256 * 1024);

// One producer expands all eight K32 planes, or two producers expand four each.
// Bit 4 selects the producer on the Cube side of an intra-block event.
__aicore__ inline uint32_t PeerFlag(uint32_t producer, uint32_t id)
{
    return (producer << 4) | id;
}

#ifdef __DAV_C310_VEC__
using namespace AscendC::Reg;

template <uint16_t plane>
__simd_callee__ inline void ExpandPlane(
    __ubuf__ uint8_t* input, __ubuf__ uint8_t* output, AddrReg& src, AddrReg& dst,
    RegTensor<uint16_t>& step, RegTensor<uint16_t>& offset, RegTensor<int8_t>& shifts,
    RegTensor<uint8_t>& nibbles, RegTensor<uint16_t>& signBits, MaskReg& bytes, MaskReg& pairs)
{
    RegTensor<uint8_t> packed;
    RegTensor<uint16_t> value;
    LoadAlign<uint8_t, LoadDist::DIST_US_B8>(packed, input + plane * tile * 16, src);
    ShiftRight(packed, packed, shifts, bytes);
    And(packed, packed, nibbles, bytes);
    // prepare_int8_int4_weights verifies both products fit in their own byte.
    value = offset;
    MulAddDst(value, reinterpret_cast<RegTensor<uint16_t>&>(packed), step, pairs);
    Xor(value, value, signBits, pairs);
    StoreAlign<uint8_t, StoreDist::DIST_NORM_B8>(output + plane * tile * 32,
        reinterpret_cast<RegTensor<uint8_t>&>(value), dst, bytes);
}

__simd_callee__ inline void LoadParams(__ubuf__ uint16_t* params, AddrReg& metadata,
                                      RegTensor<uint16_t>& step, RegTensor<uint16_t>& offset,
                                      RegTensor<uint16_t>& byteMask, MaskReg& pairs)
{
    RegTensor<uint16_t> meta;
    LoadAlign<uint16_t, LoadDist::DIST_E2B_B16>(meta, params, metadata);
    And(step, meta, byteMask, pairs);
    ShiftRights(offset, meta, static_cast<int16_t>(8), pairs);
    Muls(offset, offset, static_cast<uint16_t>(257), pairs);
}

// One byte pairs the same column of two K32 planes. Eight channels now
// fill a single 256-byte load and share a broadcast of their G64 parameters.
template <bool single>
__simd_vf__ inline void ExpandG64(__ubuf__ uint8_t* input, __ubuf__ uint8_t* output)
{
    constexpr uint16_t groups = single ? 4 : 2;
    constexpr uint32_t planeBytes = tile * 32;
    auto* params = reinterpret_cast<__ubuf__ uint16_t*>(input + WeightLayout<single>::packedSize);
    auto bytes = CreateMask<uint8_t, MaskPattern::ALL>();
    auto pairs = CreateMask<uint16_t, MaskPattern::ALL>();
    RegTensor<uint8_t> nibbles;
    RegTensor<uint16_t> byteMask, signBits;
    Duplicate(nibbles, uint8_t(15), bytes);
    Duplicate(byteMask, uint16_t(255), pairs);
    Duplicate(signBits, uint16_t(0x8080), pairs);
    for (uint16_t i = 0; i < tile / 8; ++i) {
        auto metadata = CreateAddrReg<uint16_t>(i, 8);
        auto row = CreateAddrReg<uint8_t>(i, 256);
#pragma unroll
        for (uint16_t group = 0; group < groups; ++group) {
            RegTensor<uint8_t> packed, low, high;
            RegTensor<uint16_t> step, first, second;
            LoadAlign<uint8_t, LoadDist::DIST_NORM>(packed, input + group * planeBytes, row);
            LoadParams(params + group * tile, metadata, step, first, byteMask, pairs);
            second = first;
            And(low, packed, nibbles, bytes);
            ShiftRights(high, packed, int16_t(4), bytes);
            MulAddDst(first, reinterpret_cast<RegTensor<uint16_t>&>(low), step, pairs);
            MulAddDst(second, reinterpret_cast<RegTensor<uint16_t>&>(high), step, pairs);
            Xor(first, first, signBits, pairs);
            Xor(second, second, signBits, pairs);
            auto* dst = output + group * 2 * planeBytes;
            StoreAlign<uint8_t, StoreDist::DIST_NORM_B8>(dst, reinterpret_cast<RegTensor<uint8_t>&>(first), row, bytes);
            StoreAlign<uint8_t, StoreDist::DIST_NORM_B8>(dst + planeBytes,
                reinterpret_cast<RegTensor<uint8_t>&>(second), row, bytes);
        }
    }
}

template <bool single>
__simd_vf__ inline void ExpandG256(__ubuf__ uint8_t* input, __ubuf__ uint8_t* output)
{
    auto bytes = CreateMask<uint8_t, MaskPattern::ALL>();
    auto pairs = CreateMask<uint16_t, MaskPattern::ALL>();
    auto* params = reinterpret_cast<__ubuf__ uint16_t*>(input + WeightLayout<single>::packedSize);
    RegTensor<uint8_t> low, high, nibbles;
    RegTensor<int8_t> shifts;
    RegTensor<uint16_t> step, offset, byteMask, signBits;
    Duplicate<uint8_t, MaskMergeMode::ZEROING>(low, 0, bytes);
    Duplicate<uint8_t, MaskMergeMode::ZEROING>(high, 4, bytes);
    Select(reinterpret_cast<RegTensor<uint8_t>&>(shifts), low, high, pairs);
    Duplicate<uint8_t, MaskMergeMode::ZEROING>(nibbles, 15, bytes);
    Duplicate<uint16_t, MaskMergeMode::ZEROING>(byteMask, 255, pairs);
    Duplicate<uint16_t, MaskMergeMode::ZEROING>(signBits, 0x8080, pairs);
    for (uint16_t i = 0; i < tile / 8; ++i) {
        auto metadata = CreateAddrReg<uint16_t>(i, 8);
        auto src = CreateAddrReg<uint8_t>(i, 128);
        auto dst = CreateAddrReg<uint8_t>(i, 256);
        // K256 reuses the same parameters across all planes.
        LoadParams(params, metadata, step, offset, byteMask, pairs);
        ExpandPlane<0>(input, output, src, dst, step, offset, shifts, nibbles, signBits, bytes, pairs);
        ExpandPlane<1>(input, output, src, dst, step, offset, shifts, nibbles, signBits, bytes, pairs);
        ExpandPlane<2>(input, output, src, dst, step, offset, shifts, nibbles, signBits, bytes, pairs);
        ExpandPlane<3>(input, output, src, dst, step, offset, shifts, nibbles, signBits, bytes, pairs);
        if constexpr (single) {
            ExpandPlane<4>(input, output, src, dst, step, offset, shifts, nibbles, signBits, bytes, pairs);
            ExpandPlane<5>(input, output, src, dst, step, offset, shifts, nibbles, signBits, bytes, pairs);
            ExpandPlane<6>(input, output, src, dst, step, offset, shifts, nibbles, signBits, bytes, pairs);
            ExpandPlane<7>(input, output, src, dst, step, offset, shifts, nibbles, signBits, bytes, pairs);
        }
    }
}

template <uint32_t banks, bool single>
__aicore__ inline void LoadWeight(__gm__ uint8_t* packed, __gm__ uint8_t* params,
                                  uint32_t weightTile, uint32_t sequence, asc_load_l2_cache_mode policy)
{
    using Layout = WeightLayout<single>;
    const uint32_t producer = single ? 0 : get_subblockid();
    const uint32_t bank = sequence % banks;
    auto* input = reinterpret_cast<__ubuf__ uint8_t*>(bank * Layout::inputBytes);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(bank);
    asc_copy_gm2ub_align(input, packed + (2 * weightTile + producer) * packedBytes,
                         1, Layout::packedSize, 0, 0, false, policy, 0, 0);
    const uint32_t paramOffset = weightTile * metaBytes + (groupK == 64 ? producer * Layout::paramBytes : 0);
    asc_copy_gm2ub_align(input + Layout::packedSize, params + paramOffset,
                         1, Layout::paramBytes, 0, 0, false, policy, 0, 0);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(bank);
}

template <uint32_t banks, bool single>
__aicore__ inline void Produce(uint32_t sequence)
{
    using Layout = WeightLayout<single>;
    const uint32_t producer = single ? 0 : get_subblockid();
    constexpr uint32_t outputs = outputBanks<banks, single>;
    const uint32_t source = sequence % banks;
    const uint32_t bank = sequence % outputs;
    static_assert(banks * Layout::inputBytes + outputs * Layout::outputBytes <= 248 * 1024);
    const uint32_t slot = sequence % stages;
    auto* input = reinterpret_cast<__ubuf__ uint8_t*>(source * Layout::inputBytes);
    auto* output = reinterpret_cast<__ubuf__ uint8_t*>(banks * Layout::inputBytes + bank * Layout::outputBytes);
    auto* l1 = reinterpret_cast<__cbuf__ uint8_t*>(slot * tileBytes + producer * halfBytes);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(source);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(bank);
    if constexpr (groupK == 64) {
        ExpandG64<single>(input, output);
    } else {
        ExpandG256<single>(input, output);
    }
    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(source);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(bank);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(bank);
    asc_sync_intra_wait(PIPE_MTE3, emptyFlag + slot);
    copy_ubuf_to_cbuf(l1, output, 0, 1, Layout::outputBytes / 32, 0, 0);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(bank);
    asc_sync_intra_arrive(PIPE_MTE3, PeerFlag(producer, slot));
}
#endif

#ifdef __DAV_C310_CUBE__
__aicore__ inline void LoadActivation(__gm__ int8_t* x, uint32_t k, uint32_t m, uint32_t sequence)
{
    const uint32_t slot = sequence % stages;
    const uint32_t mBlocks = (m + 15) / 16;
    auto* a = reinterpret_cast<__cbuf__ int8_t*>((stages + slot) * tileBytes);
    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(slot);
    asc_set_gm2l1_nz_para(1, 1, mBlocks * 16, 0);
    asc_copy_gm2l1_nd2nz(a, x, k, asc_load_l2_cache_mode::NORMAL_LAST_VICTIM, m, tile, 0, false);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(slot);
}

template <bool single>
__aicore__ inline void Consume(uint32_t k, uint32_t m, uint32_t sequence, uint32_t group)
{
    const uint32_t slot = sequence % stages;
    const uint32_t mBlocks = (m + 15) / 16;
    auto* a = reinterpret_cast<__cbuf__ int8_t*>((stages + slot) * tileBytes);
    auto* b = reinterpret_cast<__cbuf__ int8_t*>(slot * tileBytes);
    auto* acc = reinterpret_cast<__cc__ int32_t*>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(slot);
    for (uint32_t part = 0; part < 2; ++part) {
        auto* left = reinterpret_cast<__ca__ int8_t*>(part * halfBytes);
        auto* right = reinterpret_cast<__cb__ int8_t*>(part * halfBytes);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(part);
        asc_copy_l12l0a(left, a, 0, part * 4, mBlocks, 4, mBlocks, mBlocks);
        if (!single || part == 0) asc_sync_intra_wait(PIPE_MTE1, PeerFlag(part, slot));
        asc_copy_l12l0b(right, b, 0, part * 4, 16, 4, 16, 16);
        if (!single || part == 1) asc_sync_intra_arrive(PIPE_MTE1, PeerFlag(single ? 0 : part, emptyFlag + slot));
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(part);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(part);
        // Only the last K128 product releases this tile to the NZ-to-ND store.
        const bool finalProduct = (group + 1) * tile == k && part == 1;
        const auto flag = finalProduct ? asc_unit_flag_mode::ENABLE_UPDATE : asc_unit_flag_mode::ENABLE_KEEP;
        asc_mmad(acc, left, right, m, 128, tile, flag, true, false, group == 0 && part == 0);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(part);
    }
    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(slot);
}
#endif

// The AIV1-to-Cube inputs use 0..7. The reverse FIX signals use
// 8..14. Inter-core event IDs are local to the issuing engine type.
constexpr int headFlag = 0;
constexpr int gatherFlag = headFlag + 1;
constexpr int activationFlag = gatherFlag + 3;
constexpr int sendFlag = activationFlag + parts;
constexpr int upFlag = 8;
constexpr int downFlag = upFlag + parts;
constexpr int sharedWave = parts - 2;
static_assert(activationFlag + parts <= upFlag && downFlag + parts <= 16);

struct Projection {
    __gm__ int8_t* input;
    __gm__ uint8_t* packed;
    __gm__ uint8_t* params;
    uint32_t n;
    uint32_t k;
    uint32_t stride;
    uint32_t task;
#ifdef DEEPEP_LIQUID_TRACE
    int issued = 0;
#endif
};

#if defined(__DAV_C310_CUBE__) || defined(__DAV_C310_VEC__)
// Keep all bank credits and the K-tile sequence live across both projections.
template <uint32_t banks, bool single>
__aicore__ inline void OpenRing()
{
#ifdef __DAV_C310_CUBE__
    for (uint32_t slot = 0; slot < stages; ++slot) {
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(slot);
        asc_sync_intra_arrive(PIPE_MTE1, PeerFlag(0, emptyFlag + slot));
        if constexpr (!single) asc_sync_intra_arrive(PIPE_MTE1, PeerFlag(1, emptyFlag + slot));
    }
    for (uint32_t bank = 0; bank < 2; ++bank) AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(bank);
    AscendC::SetMMRowMajor();
    asc_set_l0c_copy_nz_para(1, 0, 0);
#else
    for (uint32_t bank = 0; bank < banks; ++bank) {
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(bank);
    }
    for (uint32_t bank = 0; bank < outputBanks<banks, single>; ++bank) {
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(bank);
    }
#endif
}

template <uint32_t banks, bool single>
__aicore__ inline void CloseRing()
{
#ifdef __DAV_C310_CUBE__
    AscendC::SetFlag<AscendC::HardEvent::FIX_S>(0);
    AscendC::WaitFlag<AscendC::HardEvent::FIX_S>(0);
    AscendC::SetMMColumnMajor();
    for (uint32_t bank = 0; bank < 2; ++bank) AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(bank);
    for (uint32_t slot = 0; slot < stages; ++slot) AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(slot);
#else
    for (uint32_t bank = 0; bank < banks; ++bank) {
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(bank);
    }
    for (uint32_t bank = 0; bank < outputBanks<banks, single>; ++bank) {
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(bank);
    }
    for (uint32_t slot = 0; slot < stages; ++slot) asc_sync_intra_wait(PIPE_MTE3, emptyFlag + slot);
#endif
}

#ifdef __DAV_C310_CUBE__
__aicore__ inline void WaitInput(int flag)
{
    asc_sync_intra_wait(PIPE_MTE2, PeerFlag(1, flag));
#ifdef DEEPEP_LIQUID_TRACE
    // In diagnostic builds record the release of MTE2, not just issue
    // of its asynchronous wait instruction.
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);
#endif
}

// A single epilogue row spans columns written by multiple Cubes. Join
// their FIX queues on hardware before notifying either vector lane.
__aicore__ inline void PublishProjection(int flag)
{
    asc_sync_inter_arrive(PIPE_FIX, flag);
    asc_sync_inter_wait(PIPE_FIX, flag);
    asc_sync_intra_arrive(PIPE_FIX, PeerFlag(1, flag));
}
#endif

enum class Pass { Standalone, Up, Down };

template <uint32_t banks, Pass pass>
__aicore__ inline void RunGmm(Projection& projection, __gm__ int64_t* ends, __gm__ int32_t* dot,
    int experts, Boundary first, Boundary last, int wave,
    uint32_t& sequence LIQUID_TRACE_PARAM, __gm__ int32_t* activeExperts = nullptr, bool linear = false)
{
    constexpr bool single = pass != Pass::Standalone;
    const uint32_t n = projection.n;
    const uint32_t k = projection.k;
    auto* x = projection.input;
    auto* packed = projection.packed;
    auto* params = projection.params;
    auto& task = projection.task;
    const uint32_t columns = n / tile;
    const uint32_t groups = k / tile;
#ifdef DEEPEP_LIQUID_TRACE
    const auto phase = n == 2560 || n == 3072 ? TraceStage::Gmm1 : TraceStage::Gmm2;
#ifdef __DAV_C310_CUBE__
    LIQUID_TRACE_SCOPE(phase, get_block_idx());
#else
    LIQUID_TRACE_SCOPE(phase, 28 + get_block_idx() * 2 + get_subblockid());
#endif
    const int mark = 173 + 4 * wave;
    if constexpr (single) {
        timer.mark(mark);
        if (!wave && pass == Pass::Up) {
            asc_store_dev(timer.record + 189, static_cast<int64_t>(0));
            asc_store_dev(timer.record + 190, static_cast<int64_t>(0));
        }
    }
#endif
#ifdef __DAV_C310_CUBE__
    if constexpr (pass == Pass::Down) WaitInput(activationFlag + wave);
    if constexpr (pass == Pass::Up) {
        if (wave == 0) WaitInput(headFlag);
        if (wave == 1 || wave == 2) WaitInput(gatherFlag + wave);
    }
    const int head = pass == Pass::Up && !wave ? HeadRows(ends, experts) : 0;
    bool gathering = pass == Pass::Up && !wave;
#endif
    if constexpr (single) LIQUID_TRACE_MARK(mark + 1);
    uint32_t begin = first.row;
    uint32_t taskStride = get_block_num();
    uint32_t stopTask = (last.expert - first.expert) * columns;
    if constexpr (pass == Pass::Down) {
        if (linear) {
            // One FC1 column consumes fifteen weight tiles, one FC2 column five.
            // Give more FC2 work to the lanes with just eight FC1 columns.
            // Prefixes over 28 physical cores partition 120/90/75/75 FC2
            // columns. Total cost over both layers is 190 or 195 K tiles.
            constexpr uint8_t boundaries[parts][29] = {
                {0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60, 64, 69, 74, 79, 84, 89, 94, 99, 104, 108, 112, 116, 120},
                {0, 3, 6, 9, 12, 15, 18, 20, 22, 24, 26, 28, 30, 32, 34, 36, 38, 42, 46, 50, 54, 58, 62, 66, 70, 75, 80, 85, 90},
                {0, 2, 4, 6, 8, 10, 12, 15, 18, 21, 24, 27, 30, 33, 36, 39, 42, 45, 48, 51, 54, 57, 60, 63, 66, 69, 71, 73, 75},
                {0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 36, 39, 42, 45, 48, 50, 52, 54, 56, 58, 60, 62, 64, 66, 69, 72, 75}
            };
            const int lane = get_block_idx();
            task = boundaries[wave][lane];
            stopTask = boundaries[wave][lane + 1];
            taskStride = 1;
        }
    }
    for (int outer = first.expert; outer < experts && begin < last.row; ++outer) {
        // Short projections can jump directly to the next nonempty expert.
        if (activeExperts) outer = activeExperts[begin];
        const uint32_t end = linear || ends[outer] >= last.row ? last.row : ends[outer];
        const uint32_t rowTiles = (end - begin + tile - 1) / tile;
        const uint32_t tasks = linear ? stopTask : rowTiles * columns;
        for (; task < tasks; task += taskStride) {
            const uint32_t col = task % columns;
            const int e = linear ? first.expert + task / columns : outer;
#ifdef __DAV_C310_CUBE__
            const uint32_t row = linear ? (e ? ends[e - 1] : 0) : begin + task / columns * tile;
            const uint32_t rowEnd = linear ? ends[e] : end;
            const uint32_t m = rowEnd - row < tile ? rowEnd - row : tile;
            if (gathering && row + m > head) {
                LIQUID_TRACE_MARK(189);
                WaitInput(gatherFlag);
                LIQUID_TRACE_MARK(190);
                gathering = false;
            }
            LoadActivation(x + row * k, k, m, sequence);
#else
            const uint32_t startTile = (e * columns + col) * groups;
            // Keep a hot expert's shared weights across M tiles and waves.
            const uint32_t expertBegin = e ? ends[e - 1] : 0;
            const auto policy = !linear && ends[e] - expertBegin > tile ? asc_load_l2_cache_mode::NORMAL_LAST_VICTIM
                                                             : asc_load_l2_cache_mode::NOTALLOC_KEEP;
            LoadWeight<banks, single>(packed, params, startTile, sequence, policy);
            constexpr uint32_t ahead = banks == 3 ? 2 : 1;
            if constexpr (ahead == 2) {
                if (groups > 1) LoadWeight<banks, single>(packed, params, startTile + 1, sequence + 1, policy);
            }
#endif
            // Preload the next K tile on both sides of the MIX group.
            for (uint32_t g = 0; g < groups; ++g, ++sequence) {
#ifdef __DAV_C310_VEC__
                if (g + ahead < groups)
                    LoadWeight<banks, single>(packed, params, startTile + g + ahead, sequence + ahead, policy);
                Produce<banks, single>(sequence);
#else
                if (g + 1 < groups) LoadActivation(x + row * k + (g + 1) * tile, k, m, sequence + 1);
                Consume<single>(k, m, sequence, g);
#endif
            }
#ifdef __DAV_C310_CUBE__
            // FC1 writes 2I columns into an H-wide row. Once SwiGLU has
            // consumed the entire part, FC2 can overwrite exactly those rows.
            const uint32_t stride = projection.stride;
            asc_copy_l0c2gm(dot + row * stride + col * tile, reinterpret_cast<__cc__ int32_t*>(0),
                tile, m, stride, (m + 15) / 16 * 16, asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
                asc_unit_flag_mode::ENABLE_UPDATE, QuantMode_t::NoQuant, asc_relu_pre_mode::NONE, false, true, false, false);
#endif
#ifdef DEEPEP_LIQUID_TRACE
            // At most ceil((256 + 40) * 16 / 28) = 170 tasks per lane.
            timer.mark(3 + projection.issued++);
#endif
        }
        task -= tasks;
        begin = end;
    }
#ifdef __DAV_C310_CUBE__
    if constexpr (pass == Pass::Up) {
        // A core assigned only head rows still consumes the second event.
        if (gathering) WaitInput(gatherFlag);
        PublishProjection(upFlag + wave);
    }
    if constexpr (pass == Pass::Down) {
        if (wave + 1 < parts) PublishProjection(downFlag + wave);
        if (wave == sharedWave) asc_sync_intra_arrive(PIPE_FIX, PeerFlag(0, downFlag + wave));
    }
#endif
#ifdef DEEPEP_LIQUID_TRACE
    asc_store_dev(timer.record + 2, static_cast<int64_t>(projection.issued));
    asc_store_dev(timer.record + 191, static_cast<int64_t>(single ? parts : 1));
    if constexpr (single) {
        timer.mark(mark + 2);
        asc_store_dev(timer.record + mark + 3, static_cast<int64_t>(projection.issued));
    }
#endif
}
#endif

template <uint32_t banks>
__global__ __aicore__ void LiquidGmm(
    __gm__ int8_t* x, __gm__ uint8_t* packed, __gm__ uint8_t* params, __gm__ int64_t* ends,
    __gm__ int32_t* dot, uint32_t experts, uint32_t n, uint32_t k LIQUID_TRACE_PARAM)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
#if defined(__DAV_C310_CUBE__) || defined(__DAV_C310_VEC__)
    asc_init();
    uint32_t sequence = 0;
    Projection projection{x, packed, params, n, k, n, static_cast<uint32_t>(get_block_idx())};
    OpenRing<banks, false>();
    RunGmm<banks, Pass::Standalone>(projection, ends, dot, experts, {0, 0},
        {static_cast<int>(experts), static_cast<int>(ends[experts - 1])}, 0, sequence LIQUID_TRACE_ARG);
    CloseRing<banks, false>();
#endif
}

}  // namespace liquid256::gmm

extern "C" void liquid_gmm(void* stream, int8_t* x, uint8_t* packed, uint8_t* params,
                           int64_t* ends, int32_t* dot, int experts, int n, int k LIQUID_TRACE_HOST_PARAM)
{
    if (experts == 40) {
        liquid256::gmm::LiquidGmm<4><<<28, nullptr, stream>>>(x, packed, params, ends, dot, experts, n, k LIQUID_TRACE_ARG);
    } else {
        liquid256::gmm::LiquidGmm<3><<<28, nullptr, stream>>>(x, packed, params, ends, dot, experts, n, k LIQUID_TRACE_ARG);
    }
}
