#pragma once
#include "liquid_gmm.hpp"
#include "liquid_pipeline_timer.hpp"

namespace liquid256::gmm {
// Identical mathematical work and synchronization to LiquidGmm. Observe the
// previous FIX completion only at the next already-existing FIX_M wait.
extern "C" __global__ __aicore__ void LiquidGmmPipeline(
    __gm__ int8_t* x, __gm__ uint8_t* packed, __gm__ uint8_t* params, __gm__ int64_t* ends,
    __gm__ int32_t* dot, uint32_t experts, uint32_t n, uint32_t k, __gm__ int64_t* trace)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
#if defined(__DAV_C310_CUBE__) || defined(__DAV_C310_VEC__)
    asc_init();
#ifdef __DAV_C310_CUBE__
    const uint32_t lane = get_block_idx() * 3;
#else
    const uint32_t lane = get_block_idx() * 3 + get_subblockid() + 1;
#endif
    pipeline::PipelineTimer<true> timer(trace, lane, get_block_idx() < DEEPEP_PIPELINE_CORES);
    const auto kernelStart = timer.cycle();
    int64_t pendingStart = 0;
    uint64_t pendingTag = 0;
    bool pending = false;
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
            const uint64_t tag = (uint64_t{e} << 32) | (uint64_t{row} << 16) | col;
            const auto tileStart = timer.cycle();
#ifdef __DAV_C310_CUBE__
            const uint32_t m = end - row < tile ? end - row : tile;
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(0);
            const auto ready = timer.cycle();
            if (pending) timer.record(3, pendingStart, ready, pendingTag);
            timer.record(1, tileStart, ready, tag);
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
            const auto complete = timer.cycle();
            timer.record(2, ready, complete, tag);
            pendingStart = complete;
            pendingTag = tag;
            pending = true;
            asc_copy_l0c2gm(dot + row * n + col * tile, reinterpret_cast<__cc__ int32_t*>(0),
                tile, m, n, (m + 15) / 16 * 16, asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
                asc_unit_flag_mode::DISABLE, QuantMode_t::NoQuant, asc_relu_pre_mode::NONE, false, true, false, false);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(0);
#else
            timer.record(4, tileStart, timer.cycle(), tag);
#endif
        }
        task -= tasks;
        begin = end;
    }
#ifdef __DAV_C310_CUBE__
    AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(0);
    if (pending) timer.record(3, pendingStart, timer.cycle(), pendingTag);
    for (uint32_t bank = 0; bank < 2; ++bank) AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(bank);
    for (uint32_t slot = 0; slot < stages; ++slot) AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(slot);
#else
    for (uint32_t bank = 0; bank < 2; ++bank) {
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(bank);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(bank);
    }
    for (uint32_t slot = 0; slot < stages; ++slot) asc_sync_intra_wait(PIPE_MTE3, emptyFlag + slot);
#endif
    timer.record(0, kernelStart, timer.cycle(), 0);
    timer.flush();
#endif
}
}  // namespace liquid256::gmm

extern "C" void liquid_gmm_pipeline(void* stream, int8_t* x, uint8_t* packed, uint8_t* params,
    int64_t* ends, int32_t* dot, int experts, int n, int k, int64_t* trace)
{
    liquid256::gmm::LiquidGmmPipeline<<<28, nullptr, stream>>>(x, packed, params, ends, dot, experts, n, k, trace);
}
