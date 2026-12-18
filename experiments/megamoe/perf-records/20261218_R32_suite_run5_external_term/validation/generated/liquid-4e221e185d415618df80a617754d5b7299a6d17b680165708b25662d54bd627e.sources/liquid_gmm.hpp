#pragma once

#include <kernel_operator.h>
#include <c_api/asc_simd.h>

namespace liquid256::gmm {
constexpr uint32_t tile = 256;
constexpr uint32_t tileBytes = tile * tile;
constexpr uint32_t halfBytes = tileBytes / 2;
constexpr uint32_t packedBytes = halfBytes / 2;
constexpr uint32_t metaBytes = tile * 2;
constexpr uint32_t inputBytes = packedBytes + metaBytes;
constexpr uint32_t stages = 3;
constexpr uint32_t emptyFlag = 4;
static_assert(2 * stages * tileBytes <= 512 * 1024);
static_assert(2 * (inputBytes + halfBytes) <= 248 * 1024);
static_assert(tileBytes * sizeof(int32_t) <= 256 * 1024);

// Each AIV owns four contiguous K32 planes of [K32, N256, 32].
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
    Mul(value, reinterpret_cast<RegTensor<uint16_t>&>(packed), step, pairs);
    Add(value, value, offset, pairs);
    Xor(value, value, signBits, pairs);
    StoreAlign<uint8_t, StoreDist::DIST_NORM_B8>(output + plane * tile * 32,
        reinterpret_cast<RegTensor<uint8_t>&>(value), dst, bytes);
}

__simd_vf__ inline void ExpandK128(__ubuf__ uint8_t* input, __ubuf__ uint8_t* output)
{
    auto bytes = CreateMask<uint8_t, MaskPattern::ALL>();
    auto pairs = CreateMask<uint16_t, MaskPattern::ALL>();
    auto* params = reinterpret_cast<__ubuf__ uint16_t*>(input + packedBytes);
    RegTensor<uint8_t> low, high, nibbles;
    RegTensor<int8_t> shifts;
    RegTensor<uint16_t> meta, step, offset, byteMask, signBits;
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
        // Eight (step, offset) pairs, each broadcast to 16 packed K pairs.
        LoadAlign<uint16_t, LoadDist::DIST_E2B_B16>(meta, params, metadata);
        And(step, meta, byteMask, pairs);
        ShiftRights(offset, meta, static_cast<int16_t>(8), pairs);
        Muls(offset, offset, static_cast<uint16_t>(257), pairs);
        ExpandPlane<0>(input, output, src, dst, step, offset, shifts, nibbles, signBits, bytes, pairs);
        ExpandPlane<1>(input, output, src, dst, step, offset, shifts, nibbles, signBits, bytes, pairs);
        ExpandPlane<2>(input, output, src, dst, step, offset, shifts, nibbles, signBits, bytes, pairs);
        ExpandPlane<3>(input, output, src, dst, step, offset, shifts, nibbles, signBits, bytes, pairs);
    }
}

__aicore__ inline void Produce(__gm__ uint8_t* packed, __gm__ uint8_t* params,
                               uint32_t weightTile, uint32_t sequence)
{
    const uint32_t producer = get_subblockid();
    const uint32_t bank = sequence % 2;
    const uint32_t slot = sequence % stages;
    auto* input = reinterpret_cast<__ubuf__ uint8_t*>(bank * inputBytes);
    auto* output = reinterpret_cast<__ubuf__ uint8_t*>(2 * inputBytes + bank * halfBytes);
    auto* l1 = reinterpret_cast<__cbuf__ uint8_t*>(slot * tileBytes + producer * halfBytes);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(bank);
    copy_gm_to_ubuf_align_v2(input, packed + (2 * weightTile + producer) * packedBytes,
                             0, 1, packedBytes, 0, 0, false, 0, 0, 0);
    copy_gm_to_ubuf_align_v2(input + packedBytes, params + weightTile * metaBytes,
                             0, 1, metaBytes, 0, 0, false, 0, 0, 0);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(bank);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(bank);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(bank);
    ExpandK128(input, output);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(bank);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(bank);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(bank);
    asc_sync_intra_wait(PIPE_MTE3, emptyFlag + slot);
    copy_ubuf_to_cbuf(l1, output, 0, 1, halfBytes / 32, 0, 0);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(bank);
    asc_sync_intra_arrive(PIPE_MTE3, PeerFlag(producer, slot));
}
#endif

#ifdef __DAV_C310_CUBE__
__aicore__ inline void Consume(__gm__ int8_t* x, uint32_t k, uint32_t m, uint32_t sequence, bool first)
{
    const uint32_t slot = sequence % stages;
    const uint32_t mBlocks = (m + 15) / 16;
    auto* a = reinterpret_cast<__cbuf__ int8_t*>((stages + slot) * tileBytes);
    auto* b = reinterpret_cast<__cbuf__ int8_t*>(slot * tileBytes);
    auto* acc = reinterpret_cast<__cc__ int32_t*>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(slot);
    asc_set_gm2l1_nz_para(1, 1, mBlocks * 16, 0);
    asc_copy_gm2l1_nd2nz(a, x, k, asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, m, tile, 0, false);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(slot);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(slot);
    for (uint32_t part = 0; part < 2; ++part) {
        auto* left = reinterpret_cast<__ca__ int8_t*>(part * halfBytes);
        auto* right = reinterpret_cast<__cb__ int8_t*>(part * halfBytes);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(part);
        asc_copy_l12l0a(left, a, 0, part * 4, mBlocks, 4, mBlocks, mBlocks);
        asc_sync_intra_wait(PIPE_MTE1, PeerFlag(part, slot));
        asc_copy_l12l0b(right, b, 0, part * 4, 16, 4, 16, 16);
        asc_sync_intra_arrive(PIPE_MTE1, PeerFlag(part, emptyFlag + slot));
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(part);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(part);
        asc_mmad(acc, left, right, m, 128, tile, asc_unit_flag_mode::DISABLE, true, false, first && part == 0);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(part);
    }
    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(slot);
}
#endif

extern "C" __global__ __aicore__ void LiquidGmm1(__gm__ int8_t* x, __gm__ uint8_t* packed, __gm__ uint8_t* params, __gm__ int64_t* ends, __gm__ int32_t* dot)
{
    constexpr uint32_t experts = 24;
    constexpr uint32_t n = 2560;
    constexpr uint32_t k = 3840;
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
#if defined(__DAV_C310_CUBE__) || defined(__DAV_C310_VEC__)
    asc_init();
#ifdef __DAV_C310_CUBE__
    for (uint32_t slot = 0; slot < stages; ++slot) {
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(slot);
        asc_sync_intra_arrive(PIPE_MTE1, PeerFlag(0, emptyFlag + slot));
        asc_sync_intra_arrive(PIPE_MTE1, PeerFlag(1, emptyFlag + slot));
    }
    for (uint32_t bank = 0; bank < 2; ++bank) AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(bank);
    AscendC::SetFlag<AscendC::HardEvent::FIX_M>(0);
    asc_set_l0c_copy_nz_para(1, 0, 0);
#else
    for (uint32_t bank = 0; bank < 2; ++bank) {
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(bank);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(bank);
    }
#endif
    // All three peers walk the same device prefixes on every replay. Empty
    // experts consume neither a task ID nor a slot, including an empty rank.
    const uint32_t columns = n / tile;
    const uint32_t groups = k / tile;
    uint32_t task = get_block_idx();
    uint32_t sequence = 0;
    uint32_t begin = 0;
    for (uint32_t e = 0; e < experts; ++e) {
        const uint32_t end = AscendC::ReadGmBypassDCache(ends + e);
        const uint32_t tasks = (end - begin + tile - 1) / tile * columns;
        for (; task < tasks; task += get_block_num()) {
            const uint32_t row = begin + task / columns * tile;
            const uint32_t col = task % columns;
#ifdef __DAV_C310_CUBE__
            const uint32_t m = end - row < tile ? end - row : tile;
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(0);
#endif
            for (uint32_t g = 0; g < groups; ++g, ++sequence) {
#ifdef __DAV_C310_VEC__
                Produce(packed, params, (e * columns + col) * groups + g, sequence);
#else
                Consume(x + row * k + g * tile, k, m, sequence, g == 0);
#endif
            }
#ifdef __DAV_C310_CUBE__
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(0);
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(0);
            asc_copy_l0c2gm(dot + row * n + col * tile, reinterpret_cast<__cc__ int32_t*>(0),
                tile, m, n, (m + 15) / 16 * 16, asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
                asc_unit_flag_mode::DISABLE, QuantMode_t::NoQuant, asc_relu_pre_mode::NONE, false, true, false, false);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(0);
#endif
        }
        task -= tasks;
        begin = end;
    }
#ifdef __DAV_C310_CUBE__
    AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(0);
    for (uint32_t bank = 0; bank < 2; ++bank) AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(bank);
    for (uint32_t slot = 0; slot < stages; ++slot) AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(slot);
#else
    for (uint32_t bank = 0; bank < 2; ++bank) {
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(bank);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(bank);
    }
    for (uint32_t slot = 0; slot < stages; ++slot) asc_sync_intra_wait(PIPE_MTE3, emptyFlag + slot);
#endif
#endif
}

extern "C" __global__ __aicore__ void LiquidGmm2(__gm__ int8_t* x, __gm__ uint8_t* packed, __gm__ uint8_t* params, __gm__ int64_t* ends, __gm__ int32_t* dot)
{
    constexpr uint32_t experts = 24;
    constexpr uint32_t n = 3840;
    constexpr uint32_t k = 1280;
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
#if defined(__DAV_C310_CUBE__) || defined(__DAV_C310_VEC__)
    asc_init();
#ifdef __DAV_C310_CUBE__
    for (uint32_t slot = 0; slot < stages; ++slot) {
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(slot);
        asc_sync_intra_arrive(PIPE_MTE1, PeerFlag(0, emptyFlag + slot));
        asc_sync_intra_arrive(PIPE_MTE1, PeerFlag(1, emptyFlag + slot));
    }
    for (uint32_t bank = 0; bank < 2; ++bank) AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(bank);
    AscendC::SetFlag<AscendC::HardEvent::FIX_M>(0);
    asc_set_l0c_copy_nz_para(1, 0, 0);
#else
    for (uint32_t bank = 0; bank < 2; ++bank) {
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(bank);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(bank);
    }
#endif
    // All three peers walk the same device prefixes on every replay. Empty
    // experts consume neither a task ID nor a slot, including an empty rank.
    const uint32_t columns = n / tile;
    const uint32_t groups = k / tile;
    uint32_t task = get_block_idx();
    uint32_t sequence = 0;
    uint32_t begin = 0;
    for (uint32_t e = 0; e < experts; ++e) {
        const uint32_t end = AscendC::ReadGmBypassDCache(ends + e);
        const uint32_t tasks = (end - begin + tile - 1) / tile * columns;
        for (; task < tasks; task += get_block_num()) {
            const uint32_t row = begin + task / columns * tile;
            const uint32_t col = task % columns;
#ifdef __DAV_C310_CUBE__
            const uint32_t m = end - row < tile ? end - row : tile;
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(0);
#endif
            for (uint32_t g = 0; g < groups; ++g, ++sequence) {
#ifdef __DAV_C310_VEC__
                Produce(packed, params, (e * columns + col) * groups + g, sequence);
#else
                Consume(x + row * k + g * tile, k, m, sequence, g == 0);
#endif
            }
#ifdef __DAV_C310_CUBE__
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(0);
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(0);
            asc_copy_l0c2gm(dot + row * n + col * tile, reinterpret_cast<__cc__ int32_t*>(0),
                tile, m, n, (m + 15) / 16 * 16, asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
                asc_unit_flag_mode::DISABLE, QuantMode_t::NoQuant, asc_relu_pre_mode::NONE, false, true, false, false);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(0);
#endif
        }
        task -= tasks;
        begin = end;
    }
#ifdef __DAV_C310_CUBE__
    AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(0);
    for (uint32_t bank = 0; bank < 2; ++bank) AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(bank);
    for (uint32_t slot = 0; slot < stages; ++slot) AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(slot);
#else
    for (uint32_t bank = 0; bank < 2; ++bank) {
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(bank);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(bank);
    }
    for (uint32_t slot = 0; slot < stages; ++slot) asc_sync_intra_wait(PIPE_MTE3, emptyFlag + slot);
#endif
#endif
}
}  // namespace liquid256::gmm

extern "C" void liquid_gmm(void* stream, int8_t* x, uint8_t* packed, uint8_t* params,
                           int64_t* ends, int32_t* dot, int experts, int n, int k)
{
    if (n == 2560) liquid256::gmm::LiquidGmm1<<<28, nullptr, stream>>>(x, packed, params, ends, dot);
    else liquid256::gmm::LiquidGmm2<<<28, nullptr, stream>>>(x, packed, params, ends, dot);
}
