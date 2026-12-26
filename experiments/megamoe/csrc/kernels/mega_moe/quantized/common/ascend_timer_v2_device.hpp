// Copyright (c) 2026, Lu Lu
// Modified by SimpleBright_Man 2026

#ifndef DEEPEP_OPTIMIZED_ASCEND_DEEPEP_MEGA_MOE_ASCEND_TIMER_V2_DEVICE_H
#define DEEPEP_OPTIMIZED_ASCEND_DEEPEP_MEGA_MOE_ASCEND_TIMER_V2_DEVICE_H

#include "../../common/ascend_timer_v2.hpp"

namespace OptimizedAscendTimer = AscendTimer;

class OptimizedAscendTimerDevice {
    static constexpr int DynamicTraceGroups = 32;
    static constexpr bool TraceAiv0 = true;

public:
    // 根据计时区地址和核号初始化时间戳写入位置。
    __aicore__ inline void Init(GM_ADDR timerAddr)
    {
#ifdef DEEPEP_MEGAMOE_TIMER
        timerAddr_ = timerAddr;
#else
        timerAddr_ = nullptr;
        coreId_ = -1;
        return;
#endif
        if (timerAddr_ == nullptr) {
            coreId_ = -1;
            return;
        }
        waveId_ = activeWaveId_ = OptimizedAscendTimer::NO_WAVE;
        activeType_ = activeIndex_ = waitType_ = waitIndex_ = -1;
        expert_ = -1;
        tileActive_ = false;
        int blockId = AscendC::GetBlockIdx();
        int taskRatio = AscendC::GetTaskRation();
        if (taskRatio <= 0) {
            coreId_ = -1;
            return;
        }
        // A MIX_AIC_1_2 launch has one AIC and two AIV lanes per logical
        // group.  GetTaskRation() is engine-local: it is 1 on AIC and 2 on
        // AIV, so deriving the group width from it maps AIC block 1 to slot 2
        // (which the host decodes as group 0 / AIV1).  Keep the published
        // [AIC, AIV0, AIV1] layout independent of the current engine.
        constexpr int coresPerGroup = 3;
        if ASCEND_IS_AIV {
            int groupId = blockId / taskRatio;
            coreId_ = groupId * coresPerGroup + AscendC::GetSubBlockIdx() + 1;
        } else {
            coreId_ = blockId * coresPerGroup;
        }
        for (int typeId = 0; typeId < OptimizedAscendTimer::DYNAMIC_TYPE_COUNT; ++typeId) {
            dynamicCounts_[typeId] = 0;
        }
    }

    // 检查当前核是否启用了打点。
    __aicore__ inline bool Enabled() const
    {
        return timerAddr_ != nullptr && coreId_ >= 0 && coreId_ < OptimizedAscendTimer::N_CORE_COUNT;
    }

    // 检查是否需要记录动态迭代次数。
    __aicore__ inline bool DynamicEnabled() const
    {
        return Enabled() && coreId_ < DynamicTraceGroups * 3 && (TraceAiv0 || coreId_ % 3 != 1);
    }

    // 由调度层指定实际服务的 Wave，不能从本核任务序号反推。
    __aicore__ inline void SetWave(int64_t waveId)
    {
        if (Enabled()) {
            waveId_ = waveId;
        }
    }

    // 标记后续事件所属的行切片。
    __aicore__ inline void SetSlice(int expert, uint32_t rowStart, uint32_t rows)
    {
        if (!Enabled()) {
            return;
        }
        expert_ = expert;
        sliceRow_ = rowStart;
        rowStart_ = rowStart;
        rows_ = rows;
        nTile_ = -1;
    }

    // 清除上一切片的计时上下文。
    __aicore__ inline void ClearSlice()
    {
        if (Enabled()) {
            expert_ = -1;
        }
    }

    // 只观察 Scalar 推进；异步搬运的完成由算法原有依赖保证，timer 不排空流水。
    __aicore__ inline bool StartTile(OptimizedAscendTimer::DynamicTimingType type, uint32_t m, uint32_t n,
                                     uint32_t rows, uint32_t tileN = 256U)
    {
        if (!DynamicEnabled() || expert_ < 0) {
            return false;
        }
        tileActive_ = true;
        rowStart_ = sliceRow_ + m;
        rows_ = rows;
        // 完整 token 行没有 N tile；沿用 -1 元数据，解析端不把它误标为第 0 列块。
        // Use routed logical N128 or the selected shared N192/N224/N256 width.
        nTile_ = n == static_cast<uint32_t>(-1) ? -1 : static_cast<int>(n / tileN);
        activeType_ = static_cast<int>(type);
        activeWaveId_ = waveId_;
        activeIndex_ = BeginRaw(activeType_, AscendC::GetSystemCycle());
        return true;
    }

    // 写入当前分块的结束时间。
    __aicore__ inline void EndTile()
    {
        if (!Enabled() || !tileActive_) {
            return;
        }
        EndRaw(activeType_, activeIndex_, AscendC::GetSystemCycle());
        activeType_ = activeIndex_ = -1;
        tileActive_ = false;
    }

    // 记录当前阶段的起始时刻。
    __aicore__ inline void Start(OptimizedAscendTimer::FixedTiming type)
    {
        int timingId = static_cast<int>(type);
        if (!Enabled() || timingId < 0 || timingId >= OptimizedAscendTimer::FIXED_TIMING_COUNT) {
            return;
        }
        WriteWave(timingId, OptimizedAscendTimer::NO_WAVE);
        WriteStart(timingId, AscendC::GetSystemCycle());
    }

    // 保存指定阶段的结束时间。
    __aicore__ inline void End(OptimizedAscendTimer::FixedTiming type)
    {
        int timingId = static_cast<int>(type);
        if (!Enabled() || timingId < 0 || timingId >= OptimizedAscendTimer::FIXED_TIMING_COUNT) {
            return;
        }
        WriteEnd(timingId, AscendC::GetSystemCycle());
    }

    // 旁路观察已有生命周期边界，不改变活动tile状态，不增加任何流水同步。
    __aicore__ inline int BeginBoundary(OptimizedAscendTimer::DynamicTimingType type)
    {
        if (!DynamicEnabled()) {
            return -1;
        }
        int index = BeginRaw(static_cast<int>(type), AscendC::GetSystemCycle());
        if (index >= 0) {
            WriteWave(DynamicTimingIndex(static_cast<int>(type), index), waveId_);
        }
        return index;
    }
    // 记录阶段边界的结束时刻。
    __aicore__ inline void EndBoundary(OptimizedAscendTimer::DynamicTimingType type, int index)
    {
        if (Enabled() && index >= 0) {
            EndRaw(static_cast<int>(type), index, AscendC::GetSystemCycle());
        }
    }

    // 每次 slice 独立记录；依赖等待会把当前执行段拆成真实的前后两段。
    __aicore__ inline void StartSpan(OptimizedAscendTimer::DynamicTimingType type)
    {
        if (!DynamicEnabled()) {
            return;
        }
        activeType_ = static_cast<int>(type);
        activeWaveId_ = waveId_;
        activeIndex_ = BeginRaw(activeType_, AscendC::GetSystemCycle());
    }

    // 完成当前时间段的记录。
    __aicore__ inline void EndSpan(OptimizedAscendTimer::DynamicTimingType type)
    {
        if (!Enabled() || activeType_ != static_cast<int>(type)) {
            return;
        }
        EndRaw(activeType_, activeIndex_, AscendC::GetSystemCycle());
        activeType_ = -1;
        activeIndex_ = -1;
    }

    // 记录等待依赖的开始时刻。
    __aicore__ inline bool BeginWait(OptimizedAscendTimer::DynamicTimingType type)
    {
        if (!Enabled() || activeType_ < 0 || waitType_ >= 0) {
            return false;
        }
        // GM flag 轮询已通过原有同步确认数据就绪；此处不新增 PIPE_ALL，
        // 避免把其他流水排空时间误计为数据依赖等待。
        int64_t cycle = AscendC::GetSystemCycle();
        waitType_ = static_cast<int>(type);
        if (tileActive_) {
            // 一个 tile 最多一次输入等待；无等待的 tile 在 WAIT 数组中保留空槽。
            waitIndex_ = activeIndex_;
            dynamicCounts_[waitType_] = dynamicCounts_[activeType_];
            if (waitIndex_ >= 0) {
                WriteMetadata(waitType_, waitIndex_);
                WriteWave(DynamicTimingIndex(waitType_, waitIndex_), activeWaveId_);
                WriteStart(DynamicTimingIndex(waitType_, waitIndex_), cycle);
            }
        } else {
            EndRaw(activeType_, activeIndex_, cycle);
            waitIndex_ = BeginRaw(waitType_, cycle);
        }
        return true;
    }

    // 在依赖满足时写入等待结束时刻。
    __aicore__ inline void EndWait()
    {
        if (!Enabled() || waitType_ < 0) {
            return;
        }
        int64_t cycle = AscendC::GetSystemCycle();
        EndRaw(waitType_, waitIndex_, cycle);
        waitType_ = -1;
        waitIndex_ = -1;
        if (tileActive_) {
            // 覆盖等待前的起点，不生成“准备工作冒充 tile”的区间。
            if (activeIndex_ >= 0) {
                WriteStart(DynamicTimingIndex(activeType_, activeIndex_), cycle);
            }
        } else {
            activeIndex_ = BeginRaw(activeType_, cycle);
        }
    }

    // 将各阶段实际迭代次数写回打点区。
    __aicore__ inline void FlushDynamicCounts()
    {
        if (!Enabled()) {
            return;
        }
        for (int typeId = 0; typeId < OptimizedAscendTimer::DYNAMIC_TYPE_COUNT; ++typeId) {
            int32_t index = OptimizedAscendTimer::N_TIMING_COUNTER +
                            coreId_ * OptimizedAscendTimer::DYNAMIC_ITER_PER_CORE_ALIGN + typeId;
            WriteValue(index, dynamicCounts_[typeId]);
        }
    }

private:
    GM_ADDR timerAddr_ = nullptr;
    int coreId_ = -1;
    int64_t waveId_ = OptimizedAscendTimer::NO_WAVE;
    int64_t activeWaveId_ = OptimizedAscendTimer::NO_WAVE;
    int dynamicCounts_[OptimizedAscendTimer::DYNAMIC_TYPE_COUNT]{};
    int activeType_ = -1;
    int activeIndex_ = -1;
    int waitType_ = -1;
    int waitIndex_ = -1;
    bool tileActive_ = false;
    int expert_ = -1;
    int nTile_ = -1;
    uint32_t sliceRow_ = 0;
    uint32_t rowStart_ = 0;
    uint32_t rows_ = 0;

    // 保存事件所属的波次和任务信息。
    __aicore__ inline void WriteMetadata(int typeId, int index)
    {
        if (expert_ < 0) {
            return;
        }
        int offset =
            OptimizedAscendTimer::TASK_METADATA_OFFSET +
            ((coreId_ * OptimizedAscendTimer::DYNAMIC_TYPE_COUNT + typeId) * OptimizedAscendTimer::MAX_DYNAMIC_ITER +
             index) *
                2;
        WriteValue(offset, static_cast<int64_t>((static_cast<uint64_t>(expert_ + 1) << 32) | rowStart_));
        WriteValue(offset + 1, static_cast<int64_t>((static_cast<uint64_t>(nTile_ + 1) << 32) | rows_));
    }

    // 开始一个原始时钟区间。
    __aicore__ inline int BeginRaw(int typeId, int64_t cycle)
    {
        int index = dynamicCounts_[typeId]++;
        // 即使溢出也保留实际计数，主机必须报错，不能静默输出截断流水。
        if (index >= OptimizedAscendTimer::MAX_DYNAMIC_ITER) {
            return -1;
        }
        WriteMetadata(typeId, index);
        WriteWave(DynamicTimingIndex(typeId, index), activeWaveId_);
        WriteStart(DynamicTimingIndex(typeId, index), cycle);
        return index;
    }

    // 结束原始时钟区间并写入记录。
    __aicore__ inline void EndRaw(int typeId, int index, int64_t cycle)
    {
        if (index >= 0) {
            WriteEnd(DynamicTimingIndex(typeId, index), cycle);
        }
    }

    // 将动态迭代编号换算成时间戳索引。
    __aicore__ inline int DynamicTimingIndex(int typeId, int taskIndex) const
    {
        return OptimizedAscendTimer::FIXED_TIMING_COUNT + typeId * OptimizedAscendTimer::MAX_DYNAMIC_ITER + taskIndex;
    }

    // 计算当前核和事件对应的记录槽。
    __aicore__ inline int32_t BufferIndex(int timingId) const
    {
        return coreId_ * OptimizedAscendTimer::N_TIMING_COUNTER_PER_CORE_ALIGN + timingId * 2;
    }

    // 向计时区的指定槽写入数值。
    __aicore__ inline void WriteValue(int32_t index, int64_t value) const
    {
        AscendC::GlobalTensor<int64_t> timer;
        timer.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(timerAddr_));
        timer(index) = value;
    }

    // 记录当前事件所属的波次。
    __aicore__ inline void WriteWave(int timingId, int64_t waveId)
    {
        WriteValue(
            OptimizedAscendTimer::WAVE_ID_OFFSET + coreId_ * OptimizedAscendTimer::WAVE_ID_PER_CORE_ALIGN + timingId,
            waveId);
    }

    // 写入区间起始时钟。
    __aicore__ inline void WriteStart(int timingId, int64_t cycle)
    {
        int32_t index = BufferIndex(timingId);
        if (index >= 0 && index + 1 < OptimizedAscendTimer::N_TIMING_COUNTER) {
            WriteValue(index, cycle);
        }
    }

    // 写入区间结束时钟。
    __aicore__ inline void WriteEnd(int timingId, int64_t cycle)
    {
        int32_t index = BufferIndex(timingId);
        if (index >= 0 && index + 1 < OptimizedAscendTimer::N_TIMING_COUNTER) {
            WriteValue(index + 1, cycle);
        }
    }
};

class OptimizedAscendTimerTileScope {
public:
    // 进入分块时启动计时。
    __aicore__ inline OptimizedAscendTimerTileScope(OptimizedAscendTimerDevice* timer,
                                                    OptimizedAscendTimer::DynamicTimingType type, uint32_t m,
                                                    uint32_t n, uint32_t rows, uint32_t tileN = 256U)
        : timer_(timer != nullptr && timer->StartTile(type, m, n, rows, tileN) ? timer : nullptr)
    {
    }
    // 离开分块时结束计时。
    __aicore__ inline ~OptimizedAscendTimerTileScope()
    {
        if (timer_ != nullptr) {
            timer_->EndTile();
        }
    }

private:
    OptimizedAscendTimerDevice* timer_;
};

// Prologue 区间保留已有资源析构边界，但不额外强制异步流水完成。
// 声明在资源之前，使原有析构先于 EndSpan；导出为 ISSUE/观察区间。
class OptimizedAscendTimerSpanScope {
public:
    // 为一段流水记录起点。
    __aicore__ inline OptimizedAscendTimerSpanScope(OptimizedAscendTimerDevice* timer,
                                                    OptimizedAscendTimer::DynamicTimingType type)
        : timer_(timer), type_(type)
    {
        if (timer_ != nullptr) {
            timer_->StartSpan(type_);
        }
    }
    // 退出作用域时补齐流水终点。
    __aicore__ inline ~OptimizedAscendTimerSpanScope()
    {
        if (timer_ != nullptr) {
            timer_->EndSpan(type_);
        }
    }

private:
    OptimizedAscendTimerDevice* timer_;
    OptimizedAscendTimer::DynamicTimingType type_;
};

// 作用域只包围已有的依赖等待，不改变等待条件和 flag 发布顺序。
class OptimizedAscendTimerWaitScope {
public:
    // 进入等待区间时记录时间。
    __aicore__ inline OptimizedAscendTimerWaitScope(OptimizedAscendTimerDevice* timer,
                                                    OptimizedAscendTimer::DynamicTimingType type)
        : timer_(timer != nullptr && timer->BeginWait(type) ? timer : nullptr)
    {
    }
    // 退出等待区间时写入结束时间。
    __aicore__ inline ~OptimizedAscendTimerWaitScope()
    {
        if (timer_ != nullptr) {
            timer_->EndWait();
        }
    }

private:
    OptimizedAscendTimerDevice* timer_;
};

#endif  // DEEPEP_OPTIMIZED_ASCEND_DEEPEP_MEGA_MOE_ASCEND_TIMER_V2_DEVICE_H
