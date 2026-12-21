#pragma once

#include <kernel_operator.h>
#include <c_api/asc_simd.h>
#include "liquid_trace.hpp"

namespace liquid256::gmm {
constexpr uint32_t tile = 256;
constexpr uint32_t tileBytes = tile * tile;
constexpr uint32_t halfBytes = tileBytes / 2;
constexpr uint32_t packedBytes = halfBytes / 2;
// One (step, offset) pair per row and per K64 group. A tile holds its four groups as
// [group][row]; group g covers the K32 planes 2g and 2g + 1.
constexpr uint32_t groupsPerTile = 4;
constexpr uint32_t metaBytes = tile * 2 * groupsPerTile;
template <bool single>
struct WeightLayout {
    static constexpr uint32_t outputBytes = single ? tileBytes : halfBytes;
    static constexpr uint32_t packedSize = outputBytes / 2;
    // A producer loads only the two groups of the planes it expands.
    static constexpr uint32_t metaLoad = metaBytes / (single ? 1 : 2);
    static constexpr uint32_t inputBytes = packedSize + metaLoad;
};
constexpr uint32_t stages = 4;
constexpr uint32_t emptyFlag = 4;
// The first two activation parts are gathered before the MIX launch.
constexpr int parts = 8;
// The first dispatch cut holds an eighth of the experts of a destination, so
// it crosses the fabric in about half the time of a quarter; the second cut
// runs to the middle of the second quarter and leaves right behind the first,
// so that the Cube has enough rows to work on while the tail is in flight.
// The FIX flags of FC2 stay on quarter boundaries.
constexpr int headParts = 1;
__aicore__ inline int HeadExperts(int experts) { return headParts * experts / parts; }
__aicore__ inline int MiddleExperts(int experts) { return 3 * HeadExperts(experts); }
__aicore__ inline int FixQuarter(int experts) { return experts / 4; }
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

// Group g holds the K32 planes 2g and 2g + 1, and its 256 pairs form one row of the tile
// metadata: [group][row]. On the device an address register takes its index from the vector
// loop that encloses the load, the one over the row blocks here, so every group keeps a load
// site of its own and only the base differs.
template <int group>
__simd_callee__ inline void ExpandGroup(
    __ubuf__ uint8_t* input, __ubuf__ uint8_t* output, __ubuf__ uint16_t* params, uint16_t i,
    AddrReg& src, AddrReg& dst, RegTensor<int8_t>& shifts, RegTensor<uint8_t>& nibbles,
    RegTensor<uint16_t>& byteMask, RegTensor<uint16_t>& signBits, MaskReg& bytes, MaskReg& pairs)
{
    RegTensor<uint16_t> meta, step, offset;
    auto metadata = CreateAddrReg<uint16_t>(i, 8);
    // Eight (step, offset) pairs, each broadcast to 16 packed K pairs.
    LoadAlign<uint16_t, LoadDist::DIST_E2B_B16>(meta, params + group * tile, metadata);
    And(step, meta, byteMask, pairs);
    ShiftRights(offset, meta, static_cast<int16_t>(8), pairs);
    Muls(offset, offset, static_cast<uint16_t>(257), pairs);
    ExpandPlane<2 * group>(input, output, src, dst, step, offset, shifts, nibbles, signBits, bytes, pairs);
    ExpandPlane<2 * group + 1>(input, output, src, dst, step, offset, shifts, nibbles, signBits, bytes, pairs);
}

template <bool single>
__simd_vf__ inline void ExpandWeight(__ubuf__ uint8_t* input, __ubuf__ uint8_t* output)
{
    auto bytes = CreateMask<uint8_t, MaskPattern::ALL>();
    auto pairs = CreateMask<uint16_t, MaskPattern::ALL>();
    auto* params = reinterpret_cast<__ubuf__ uint16_t*>(input + WeightLayout<single>::packedSize);
    RegTensor<uint8_t> low, high, nibbles;
    RegTensor<int8_t> shifts;
    RegTensor<uint16_t> byteMask, signBits;
    Duplicate<uint8_t, MaskMergeMode::ZEROING>(low, 0, bytes);
    Duplicate<uint8_t, MaskMergeMode::ZEROING>(high, 4, bytes);
    Select(reinterpret_cast<RegTensor<uint8_t>&>(shifts), low, high, pairs);
    Duplicate<uint8_t, MaskMergeMode::ZEROING>(nibbles, 15, bytes);
    Duplicate<uint16_t, MaskMergeMode::ZEROING>(byteMask, 255, pairs);
    Duplicate<uint16_t, MaskMergeMode::ZEROING>(signBits, 0x8080, pairs);
    for (uint16_t i = 0; i < tile / 8; ++i) {
        auto src = CreateAddrReg<uint8_t>(i, 128);
        auto dst = CreateAddrReg<uint8_t>(i, 256);
        ExpandGroup<0>(input, output, params, i, src, dst, shifts, nibbles, byteMask, signBits, bytes, pairs);
        ExpandGroup<1>(input, output, params, i, src, dst, shifts, nibbles, byteMask, signBits, bytes, pairs);
        if constexpr (single) {
            ExpandGroup<2>(input, output, params, i, src, dst, shifts, nibbles, byteMask, signBits, bytes, pairs);
            ExpandGroup<3>(input, output, params, i, src, dst, shifts, nibbles, byteMask, signBits, bytes, pairs);
        }
    }
}

// In the MIX kernel every tile is stored as its 32 KiB of packed weights
// followed by its 2 KiB of metadata, and the single producer reads both with
// one command. The standalone kernel takes the packed weights and the
// metadata from two arrays; each of its two producers loads the two groups
// of the planes it expands, which are adjacent in each array.
template <uint32_t banks, bool single>
__aicore__ inline void LoadWeight(__gm__ uint8_t* packed, __gm__ uint8_t* params,
                                  uint32_t weightTile, uint32_t sequence, asc_load_l2_cache_mode policy)
{
    using Layout = WeightLayout<single>;
    const uint32_t producer = single ? 0 : get_subblockid();
    const uint32_t bank = sequence % banks;
    auto* input = reinterpret_cast<__ubuf__ uint8_t*>(bank * Layout::inputBytes);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(bank);
    if constexpr (single) {
        asc_copy_gm2ub_align(input, packed + weightTile * (tileBytes / 2 + metaBytes), 1,
                             Layout::packedSize + Layout::metaLoad, 0, 0, false, policy, 0, 0);
    } else {
        asc_copy_gm2ub_align(input, packed + (2 * weightTile + producer) * packedBytes,
                             1, Layout::packedSize, 0, 0, false, policy, 0, 0);
        copy_gm_to_ubuf_align_v2(input + Layout::packedSize,
                                 params + weightTile * metaBytes + producer * Layout::metaLoad,
                                 0, 1, Layout::metaLoad, 0, 0, false, 0, 0, 0);
    }
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(bank);
}

template <uint32_t banks, bool single>
__aicore__ inline void Produce(uint32_t sequence)
{
    using Layout = WeightLayout<single>;
    const uint32_t producer = single ? 0 : get_subblockid();
    const uint32_t bank = sequence % banks;
    static_assert(banks * (Layout::inputBytes + Layout::outputBytes) <= 248 * 1024);
    const uint32_t slot = sequence % stages;
    auto* input = reinterpret_cast<__ubuf__ uint8_t*>(bank * Layout::inputBytes);
    auto* output = reinterpret_cast<__ubuf__ uint8_t*>(banks * Layout::inputBytes + bank * Layout::outputBytes);
    auto* l1 = reinterpret_cast<__cbuf__ uint8_t*>(slot * tileBytes + producer * halfBytes);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(bank);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(bank);
    ExpandWeight<single>(input, output);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(bank);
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

constexpr int readyStride = 128 / sizeof(int32_t);
constexpr int firstFixFlag = 8;
constexpr int gatherCounter = parts;
constexpr int peerCounter = gatherCounter + 2;
constexpr int activationCounter = peerCounter + 1;
constexpr int downCounter = activationCounter + parts;
constexpr int returnCounter = downCounter + 1;
// The second return cut of the epilogue takes the two counters after the
// middle dispatch counter.
constexpr int secondDownCounter = returnCounter + 2;
constexpr int secondReturnCounter = returnCounter + 3;
// Every weight producer adds one when the Cube has taken its last FC2 tile.
// The second epilogue cut is left to the full launch once too many of them
// have, because it would then outlive the Cube and delay the next launch.
constexpr int cubeIssueCounter = returnCounter + 4;
// Stop starting pieces once every weight producer is done: the Cube then
// only drains its queued tiles and its FIX.
constexpr int cubeIssueLimit = 27;
// AIV1 blocks of the MIX launch.
constexpr int returnWorkers = 28;
// The first return piece of the epilogue is small; later pieces are larger.
constexpr int firstPiece = 8 * returnWorkers;
constexpr int returnPiece = 16 * returnWorkers;
// Wide rows cost more to quantize and their Cube works longer, so a small
// first piece that starts the links early pays off there. Narrow rows start
// with the regular piece.
__aicore__ inline int ReturnFirstPiece(int width)
{
    return width > 3840 ? firstPiece : returnPiece;
}
// The epilogue keeps one decision word per piece behind the arrival count.
constexpr int decisionWord = 4;
constexpr int decisionSlots = 12;
// Quarters of experts whose FIX the Cube publishes to AIV1 in FC2.
constexpr int returnQuarters = 3;
static_assert(cubeIssueCounter < 28);

#ifdef __DAV_C310_VEC__
// AIV1 consumes complete row ranges. Every Cube publishes one FIX event per
// part, including empty ranges, before it can wait for any FC2 inputs.
__aicore__ inline void Activate(__gm__ int32_t* dot, __gm__ int64_t* ends, int experts, int width, int dotStride,
    __gm__ float* channels, __gm__ float* rowScales, __gm__ int32_t* expertIds, __gm__ float* smooth,
    __gm__ int8_t* codes, __gm__ float* scales, __gm__ int32_t* completion LIQUID_TRACE_PARAM)
{
    const int worker = get_block_idx();
    const int workers = get_block_num();
    int row = 0;
    LIQUID_TRACE_SCOPE(TraceStage::ActivationQuant, worker);
    for (int part = 0; part < parts; ++part) {
        asc_sync_intra_wait(PIPE_MTE2, firstFixFlag + part);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);
        LIQUID_TRACE_MARK(20 + part);
        auto* ready = completion + part * readyStride;
        AscendC::AtomicAdd(ready, 1);
        while (AscendC::ReadGmBypassDCache(ready) < workers) {}
        AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(0);
        const int end = ends[(part + 1) * experts / parts - 1];
#ifdef DEEPEP_LIQUID_TRACE
        const int rows = end - row;
        asc_store_dev(timer.record + 28 + part,
                      static_cast<int64_t>(rows * (worker + 1) / workers - rows * worker / workers));
#endif
        LIQUID_TRACE_MARK(3 + 2 * part);
        row_quant::ProjectRows<Activation>(dot, channels, rowScales, expertIds, smooth, codes, scales,
                                            nullptr, row, end, width, worker, workers, dotStride);
        // Every stripe, including an empty one, contributes once. FC2 reads
        // only the completed part. Its weight producer never waits here.
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
        AscendC::AtomicAdd(ready + activationCounter * readyStride, 1);
        LIQUID_TRACE_MARK(4 + 2 * part);
        row = end;
    }
#ifdef DEEPEP_LIQUID_TRACE
    asc_store_dev(timer.record + 2, static_cast<int64_t>(parts));
#endif
}
#endif

enum class Pass { Standalone, Up, Down };

template <uint32_t banks, Pass pass>
__aicore__ inline void RunGmm(
    __gm__ int8_t* x, __gm__ uint8_t* packed, __gm__ uint8_t* params, __gm__ int64_t* ends,
    __gm__ int32_t* dot, uint32_t experts, uint32_t n, uint32_t k, __gm__ int32_t* completion,
    uint32_t& sequence LIQUID_TRACE_PARAM)
{
#if defined(__DAV_C310_CUBE__) || defined(__DAV_C310_VEC__)
    constexpr bool single = pass != Pass::Standalone;
#ifdef DEEPEP_LIQUID_TRACE
    // AIV1 handles the FC1 epilogue while AIV0 streams both sets of weights.
    const auto phase = n == 2560 || n == 3072 ? TraceStage::Gmm1 : TraceStage::Gmm2;
    int issued = 0;
#ifdef __DAV_C310_CUBE__
    LIQUID_TRACE_SCOPE(phase, get_block_idx());
#else
    LIQUID_TRACE_SCOPE(phase, 28 + get_block_idx() * 2 + get_subblockid());
#endif
#endif
    // The two projections share one continuous ring. Keep the live slot
    // credits and bank indices across the boundary, including partial rings.
    if constexpr (pass != Pass::Down) {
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
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(bank);
        }
#endif
    }
    // LiquidMap completes before this launch. The prefixes are immutable
    // within the kernel, so adjacent ends can share a cache line.
    const uint32_t columns = n / tile;
    const uint32_t groups = k / tile;
#ifdef __DAV_C310_CUBE__
    uint32_t part = 0;
#endif
    uint32_t task = get_block_idx();
    uint32_t begin = 0;
    for (uint32_t e = 0; e < experts; ++e) {
#ifdef __DAV_C310_CUBE__
        if constexpr (pass == Pass::Up) {
            if (e == HeadExperts(experts) || e == MiddleExperts(experts)) {
                // The middle quarter is available before the last half.
                const int cut = e == HeadExperts(experts) ? 0 : 1;
                LIQUID_TRACE_MARK(186 + 2 * cut);
                auto* ready = completion + (gatherCounter + cut) * readyStride;
                while (AscendC::ReadGmBypassDCache(ready) < get_block_num()) {}
                AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(0);
                AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(0);
                LIQUID_TRACE_MARK(187 + 2 * cut);
            }
        }
        if constexpr (pass == Pass::Down) {
            if (e == part * experts / parts) {
                // FC1 FIX signals have all been issued by this Cube. No
                // FC2 reader can block the producer of an earlier stripe.
                LIQUID_TRACE_MARK(174 + 2 * part);
                auto* ready = completion + (activationCounter + part) * readyStride;
                while (AscendC::ReadGmBypassDCache(ready) < get_block_num()) {}
                AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(0);
                AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(0);
                LIQUID_TRACE_MARK(175 + 2 * part);
                ++part;
            }
        }
#endif
        const uint32_t end = ends[e];
        const uint32_t rowTiles = (end - begin + tile - 1) / tile;
        const uint32_t tasks = rowTiles * columns;
        for (; task < tasks; task += get_block_num()) {
            const uint32_t row = begin + task / columns * tile;
            const uint32_t col = task % columns;
#ifdef __DAV_C310_CUBE__
            const uint32_t m = end - row < tile ? end - row : tile;
            LoadActivation(x + row * k, k, m, sequence);
#else
            const uint32_t startTile = (e * columns + col) * groups;
            // Keep the weights of an expert with more than one M tile in L2:
            // they are reused by its later tiles and, in the MIX kernel, by
            // later waves. Experts with a single tile stream through.
            const uint32_t expertBegin = e ? static_cast<uint32_t>(ends[e - 1]) : 0;
            const auto policy = static_cast<uint32_t>(ends[e]) - expertBegin > tile
                                   ? asc_load_l2_cache_mode::NORMAL_LAST_VICTIM
                                   : asc_load_l2_cache_mode::NOTALLOC_KEEP;
            LoadWeight<banks, single>(packed, params, startTile, sequence, policy);
#endif
            // Preload the next K tile on both sides of the MIX group.
            for (uint32_t g = 0; g < groups; ++g, ++sequence) {
#ifdef __DAV_C310_VEC__
                if (g + 1 < groups) {
                    LoadWeight<banks, single>(packed, params, startTile + g + 1, sequence + 1, policy);
                }
                Produce<banks, single>(sequence);
#else
                if (g + 1 < groups) LoadActivation(x + row * k + (g + 1) * tile, k, m, sequence + 1);
                Consume<single>(k, m, sequence, g);
#endif
            }
#ifdef __DAV_C310_CUBE__
            // FC1 writes 2I columns into an H-wide row. Once SwiGLU has
            // consumed the entire part, FC2 can overwrite exactly those rows.
            const uint32_t stride = pass == Pass::Up ? k : n;
            asc_copy_l0c2gm(dot + row * stride + col * tile, reinterpret_cast<__cc__ int32_t*>(0),
                tile, m, stride, (m + 15) / 16 * 16, asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
                asc_unit_flag_mode::ENABLE_UPDATE, QuantMode_t::NoQuant, asc_relu_pre_mode::NONE, false, true, false, false);
#endif
#ifdef DEEPEP_LIQUID_TRACE
            // At most ceil((256 + 40) * 16 / 28) = 170 tasks per lane.
            if (issued < 170) timer.mark(3 + issued);
            ++issued;
#endif
        }
#ifdef __DAV_C310_CUBE__
        if constexpr (pass == Pass::Up) {
            if (e + 1 == (part + 1) * experts / parts) {
                asc_sync_intra_arrive(PIPE_FIX, PeerFlag(1, firstFixFlag + part));
                ++part;
            }
        }
        if constexpr (pass == Pass::Down) {
            // FC2 input readiness implies AIV1 already consumed the first
            // FC1 flag. Reuse it after FIX commits the first quarter.
            if (e + 1 == FixQuarter(experts))
                asc_sync_intra_arrive(PIPE_FIX, PeerFlag(1, firstFixFlag));
            // FC2 of a later quarter has consumed the SwiGLU parts of that
            // quarter, so AIV1 has retired the matching FC1 flag already.
            if (e + 1 == 2 * FixQuarter(experts))
                asc_sync_intra_arrive(PIPE_FIX, PeerFlag(1, firstFixFlag + 2));
            if (e + 1 == 3 * FixQuarter(experts))
                asc_sync_intra_arrive(PIPE_FIX, PeerFlag(1, firstFixFlag + 4));
            if (e + 1 == 4 * FixQuarter(experts))
                asc_sync_intra_arrive(PIPE_FIX, PeerFlag(1, firstFixFlag + 6));
        }
#endif
        task -= tasks;
        begin = end;
    }
#ifdef DEEPEP_LIQUID_TRACE
    asc_store_dev(timer.record + 2, static_cast<int64_t>(issued));
    asc_store_dev(timer.record + 191, static_cast<int64_t>(1));
    if constexpr (pass == Pass::Down) asc_store_dev(timer.record + 190, static_cast<int64_t>(parts));
#endif
    if constexpr (pass == Pass::Up) return;
#ifdef __DAV_C310_CUBE__
    AscendC::SetFlag<AscendC::HardEvent::FIX_S>(0);
    AscendC::WaitFlag<AscendC::HardEvent::FIX_S>(0);
    AscendC::SetMMColumnMajor();
    for (uint32_t bank = 0; bank < 2; ++bank) AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(bank);
    for (uint32_t slot = 0; slot < stages; ++slot) AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(slot);
#else
    for (uint32_t bank = 0; bank < banks; ++bank) {
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(bank);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(bank);
    }
    for (uint32_t slot = 0; slot < stages; ++slot) asc_sync_intra_wait(PIPE_MTE3, emptyFlag + slot);
    if constexpr (pass == Pass::Down) AscendC::AtomicAdd(completion + cubeIssueCounter * readyStride, 1);
#endif
#endif
}

template <uint32_t banks>
__global__ __aicore__ void LiquidGmm(
    __gm__ int8_t* x, __gm__ uint8_t* packed, __gm__ uint8_t* params, __gm__ int64_t* ends,
    __gm__ int32_t* dot, uint32_t experts, uint32_t n, uint32_t k LIQUID_TRACE_PARAM)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
#if defined(__DAV_C310_CUBE__) || defined(__DAV_C310_VEC__)
    asc_init();
#endif
    uint32_t sequence = 0;
    RunGmm<banks, Pass::Standalone>(x, packed, params, ends, dot, experts, n, k, nullptr, sequence LIQUID_TRACE_ARG);
}

}  // namespace liquid256::gmm

extern "C" void liquid_gmm(void* stream, int8_t* x, uint8_t* packed, uint8_t* params,
                           int64_t* ends, int32_t* dot, int experts, int n, int k LIQUID_TRACE_HOST_PARAM)
{
    if (experts == 40) {
        liquid256::gmm::LiquidGmm<4><<<28, nullptr, stream>>>(x, packed, params, ends, dot, experts, n, k LIQUID_TRACE_ARG);
    } else {
        liquid256::gmm::LiquidGmm<2><<<28, nullptr, stream>>>(x, packed, params, ends, dot, experts, n, k LIQUID_TRACE_ARG);
    }
}
