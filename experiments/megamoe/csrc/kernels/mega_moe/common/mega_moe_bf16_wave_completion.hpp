// Copyright (c) 2026, Lu Lu
// Modified by xixing 2026

#pragma once

#include "kernel_operator.h"
#include <c_api/asc_simd.h>

namespace MegaMoeBF16Impl::Wave {

// Two credits overlap the next Gate/Up write with the preceding epilogue.
// AIV0 returns each credit after the epilogue retires; GM addresses are distinct.
struct GateUpCompletion {
    static constexpr uint32_t kStages = 2, kFull = 12, kEmpty = 14;
    // 初始化消费者跟踪的完成序号。
    __aicore__ static inline void InitConsumer()
    {
        for (uint32_t i = 0; i < kStages; ++i) asc_sync_intra_arrive(PIPE_MTE3, kEmpty + i);
    }
    // 等待循环槽位可供本轮生产者写入。
    __aicore__ static inline void Acquire(uint32_t sequence)
    {
        asc_sync_intra_wait(PIPE_FIX, kEmpty + sequence % kStages);
    }
    // 向消费者发布当前槽位已就绪。
    __aicore__ static inline void Publish(uint32_t sequence)
    {
        asc_sync_intra_arrive(PIPE_FIX, kFull + sequence % kStages);
    }
    // 在读取前等待对应波次的生产者完成。
    __aicore__ static inline void Wait(uint32_t sequence)
    {
        asc_sync_intra_wait(PIPE_MTE2, kFull + sequence % kStages);
    }
    // 消费完成后归还槽位，允许下轮覆盖。
    __aicore__ static inline void Release(uint32_t sequence)
    {
        asc_sync_intra_arrive(PIPE_MTE3, kEmpty + sequence % kStages);
    }
    // 等待当前波次所有已交付的投影分块完成消费。
    __aicore__ static inline void Drain()
    {
        for (uint32_t i = 0; i < kStages; ++i) asc_sync_intra_wait(PIPE_FIX, kEmpty + i);
        AscendC::SyncFunc<AscendC::HardEvent::FIX_S>();
    }
};
}  // namespace MegaMoeBF16Impl::Wave
