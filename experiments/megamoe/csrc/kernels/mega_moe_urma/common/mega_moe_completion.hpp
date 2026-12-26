// Copyright (c) 2026, Lu Lu
// Modified by SimpleBrightMan 2026

#pragma once

#include "kernel_operator.h"
#include <c_api/asc_simd.h>
#include "kernels/mega_moe_urma/mega_moe_urma_tiling.hpp"
#include "kernels/mega_moe_urma/common/mega_moe_compute_contract.hpp"
#include "kernels/mega_moe_urma/common/mega_moe_route_views.hpp"
#include "kernels/mega_moe_urma/common/mega_moe_timer.hpp"

// FIX ownership, task cursors and completion consumption.

namespace MegaMoeUrma {
// Protocol source: Yancy/DeepEP (source revision was not recorded).
// AIC and its paired AIV1 exchange ownership of the FIX output mailbox.
// B supply uses AIV0 full4..7, empty8..11; these channels use AIV1 full12,
// empty14. One low-UB mailbox stays owned until activation/scatter completes.
struct RoutedFixChannel {
    static constexpr uint32_t Slots = 1U, Full = 12U, Empty = 14U, Aiv1Target = 16U;
    // 初始化消费者跟踪的完成序号。
    __aicore__ static inline void InitConsumer()
    {
        for (uint32_t i = 0; i < Slots; ++i) asc_sync_intra_arrive(PIPE_MTE3, Aiv1Target | (Empty + i));
    }
    // 等待循环槽位可供本轮生产者写入。
    __aicore__ static inline void Acquire(uint32_t sequence)
    {
        asc_sync_intra_wait(PIPE_FIX, Aiv1Target | (Empty + sequence % Slots));
    }
    // 向消费者发布当前槽位已就绪。
    __aicore__ static inline void Publish(uint32_t sequence)
    {
        asc_sync_intra_arrive(PIPE_FIX, Aiv1Target | (Full + sequence % Slots));
    }
    // 在读取前等待对应波次的生产者完成。
    __aicore__ static inline void Wait(uint32_t sequence)
    {
        asc_sync_intra_wait(PIPE_MTE2, Full + sequence % Slots);
        // S must not publish a ready flag before the MTE2 hardware wait passes.
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(static_cast<AscendC::TEventID>(0U));
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(static_cast<AscendC::TEventID>(0U));
    }
    // 消费完成后归还槽位，允许下轮覆盖。
    __aicore__ static inline void Release(uint32_t sequence)
    {
        asc_sync_intra_arrive(PIPE_MTE3, Aiv1Target | (Empty + sequence % Slots));
    }
    // 等待输出分块都被消费后回收生产者事件。
    __aicore__ static inline void DrainProducer()
    {
        for (uint32_t i = 0; i < Slots; ++i) asc_sync_intra_wait(PIPE_FIX, Aiv1Target | (Empty + i));
        AscendC::SetFlag<AscendC::HardEvent::FIX_S>(static_cast<AscendC::TEventID>(0U));
        AscendC::WaitFlag<AscendC::HardEvent::FIX_S>(static_cast<AscendC::TEventID>(0U));
    }
};

}  // namespace MegaMoeUrma

#if defined(__NPU_DEVICE__)
#define URMA_CURSOR_INLINE __aicore__ inline
#else
#define URMA_CURSOR_INLINE inline
#endif
namespace MegaMoeUrma {
struct RoutedCompletionItem {
    bool gmm1 = false;
    uint32_t group = 0U, tile = 0U;
    uint64_t logicalTile = 0U;
    Fragment fragment{};
};

// Production ownership iterator, independent of storage access. Tests compare
// this cursor against a naive complete-task enumeration, including idle cores.
template <class Plan, uint32_t CubeCores = kAic, uint32_t CommCores = 0U>
class OwnedTileSequence {
public:
    // 建立当前核负责的分块序列。
    URMA_CURSOR_INLINE OwnedTileSequence(const Plan& p, uint32_t core) : plan_(p), core_(core) {}
    // 找到下一个由本核负责的计算分块。
    URMA_CURSOR_INLINE bool Next(RoutedCompletionItem& item)
    {
        while (step_ < plan_.TaskCount()) {
            if (!active_) {
                const auto task = plan_.Task(step_);
                const auto batch = plan_.Batch(task.batchIndex);
                gmm1_ = task.stage == ComputeBatchStage::Gmm1;
                begin_ = batch.fragmentBegin;
                end_ = begin_ + batch.fragmentCount;
                tiles_ = plan_.Tiles(gmm1_);
                if (begin_ == end_ || tiles_ == 0U) {
                    ++step_;
                    continue;
                }
                const auto first = plan_.Group(begin_);
                base_ = gmm1_ ? first.gmm1TileBegin : first.gmm2TileBegin;
                group_ = begin_;
                tile_ = FirstOwnedGroupTile(base_, group_, gmm1_, core_, CubeCores, CommCores, tiles_);
                active_ = true;
            }
            while (group_ < end_) {
                if (tile_ < tiles_) {
                    item.gmm1 = gmm1_;
                    item.group = group_;
                    item.tile = tile_;
                    item.fragment = plan_.Group(group_);
                    item.logicalTile = (gmm1_ ? item.fragment.gmm1TileBegin : item.fragment.gmm2TileBegin) + tile_;
                    tile_ += CubeCores;
                    return true;
                }
                ++group_;
                if (group_ < end_) {
                    const uint64_t groupTileBegin = base_ + static_cast<uint64_t>(group_ - begin_) * tiles_;
                    tile_ = FirstOwnedGroupTile(groupTileBegin, group_, gmm1_, core_, CubeCores, CommCores, tiles_);
                }
            }
            active_ = false;
            ++step_;
        }
        return false;
    }

private:
    const Plan& plan_;
    uint32_t core_, step_ = 0U, begin_ = 0U, end_ = 0U, group_ = 0U, tile_ = 0U, tiles_ = 0U;
    uint64_t base_ = 0U;
    bool active_ = false, gmm1_ = false;
};
}  // namespace MegaMoeUrma
#undef URMA_CURSOR_INLINE

namespace MegaMoeUrma {
#if defined(__NPU_DEVICE__)
#define URMA_OUTPUT_INLINE __aicore__ inline
#else
#define URMA_OUTPUT_INLINE inline
#endif

// Backend::Arm captures only work already enqueued. At most one pending
// completion owns FIX_S1. Submit the next ready tile BEFORE AfterSubmit;
// flush BEFORE any blocking dependency wait and at kernel termination.
template <class Backend>
class DeferredOutput {
public:
    // 记录尚未交给下游的输出分块。
    URMA_OUTPUT_INLINE explicit DeferredOutput(Backend& backend) : backend_(backend) {}

    // 在下一步依赖该输出之前确认写回完成。
    URMA_OUTPUT_INLINE void BeforeDependency(bool ready)
    {
        if (!ready) Flush();
    }

    // 提交后登记当前分块及后续需要发送的完成信号。
    URMA_OUTPUT_INLINE void AfterSubmit(bool gmm1, uint64_t tile, const TraceMeta& meta)
    {
        Flush();
        backend_.Arm();
        pending_ = true;
        gmm1_ = gmm1;
        tile_ = tile;
        meta_ = meta;
    }

    // 发布暂存的输出完成信息。
    URMA_OUTPUT_INLINE void Flush()
    {
        if (!pending_) return;
        backend_.Complete(gmm1_, tile_, meta_);
        pending_ = false;
    }

private:
    Backend& backend_;
    bool pending_ = false;
    bool gmm1_ = false;
    uint64_t tile_ = 0U;
    TraceMeta meta_{};
};

#undef URMA_OUTPUT_INLINE
}  // namespace MegaMoeUrma

namespace MegaMoeUrma {
#if defined(__NPU_DEVICE__)
#define URMA_TILE_INLINE __aicore__ inline
#else
#define URMA_TILE_INLINE inline
#endif

// One captured FIX fence. Same-type work may be submitted before retiring
// it. Type changes, unsatisfied input dependencies and final exit must Flush.
template <class Backend>
class TileCompletion {
public:
    // 跟踪单个计算块从提交到完成的状态。
    URMA_TILE_INLINE explicit TileCompletion(Backend& backend) : backend_(backend) {}
    // 切换计算阶段前结清已有依赖。
    URMA_TILE_INLINE void BeforeStage(bool gmm1)
    {
        if (pending_ && gmm1_ != gmm1) Flush();
    }
    // 在下一步依赖该输出之前确认写回完成。
    URMA_TILE_INLINE void BeforeDependency(bool ready)
    {
        if (!ready) Flush();
    }
    // 提交后登记当前分块及后续需要发送的完成信号。
    URMA_TILE_INLINE void AfterSubmit(bool gmm1, uint64_t tile, const TraceMeta& meta)
    {
        // The old fence was captured before the tile just submitted.
        Flush();
        backend_.Arm();
        pending_ = true;
        gmm1_ = gmm1;
        tile_ = tile;
        meta_ = meta;
    }
    // 发布暂存的输出完成信息。
    URMA_TILE_INLINE void Flush()
    {
        if (!pending_) return;
        backend_.Complete(gmm1_, tile_, meta_);
        pending_ = false;
    }

private:
    Backend& backend_;
    bool pending_ = false, gmm1_ = false;
    uint64_t tile_ = 0U;
    TraceMeta meta_{};
};
#undef URMA_TILE_INLINE
}  // namespace MegaMoeUrma

namespace MegaMoeUrma {
template <class S>
struct DeviceRoutePlanView {
    const Arguments& a;
    // 返回当前计算批内的任务数量。
    __aicore__ inline uint32_t TaskCount() const
    {
        return a.config.computeTaskCount;
    }
    // 按任务序号查找对应的计算描述。
    __aicore__ inline ComputeBatchTask Task(uint32_t i) const
    {
        const auto* p = reinterpret_cast<const __gm__ ComputeBatchTask*>(a.computeTasks) + i;
        return {p->stage, p->batchIndex};
    }
    // 取得当前任务所属的计算批。
    __aicore__ inline ComputeBatch Batch(uint32_t i) const
    {
        const auto* p = reinterpret_cast<const __gm__ ComputeBatch*>(a.computeBatches) + i;
        return {p->fragmentBegin, p->fragmentCount};
    }
    // 返回当前计算范围覆盖的分块数。
    __aicore__ inline uint32_t Tiles(bool g1) const
    {
        return g1 ? Gmm1ComputeTileCount<S>(kComputeTileM) : ComputeTileCount(kComputeTileM, S::kHidden);
    }
    // 定位计算任务所属的路由组。
    __aicore__ inline Fragment Group(uint32_t group) const
    {
        return RuntimeFragment<S>(a, group);
    }
};
template <class S>
class OwnedRouteTileCursor {
public:
    // 从本核被分配的首个路由分块开始遍历。
    __aicore__ OwnedRouteTileCursor(const Arguments& a, uint32_t core) : plan_{a}, sequence_(plan_, core) {}
    // 找到下一个由本核负责的计算分块。
    __aicore__ inline bool Next(RoutedCompletionItem& item)
    {
        return sequence_.Next(item);
    }

private:
    DeviceRoutePlanView<S> plan_;
    OwnedTileSequence<DeviceRoutePlanView<S>, S::kCubeCores, CommunicationWorkers<S>()> sequence_;
};
// 记录已提交的路由计算及重排进度。
__aicore__ inline __gm__ int32_t* RoutedIssued(const Arguments& a, uint32_t core)
{
    return reinterpret_cast<__gm__ int32_t*>(a.gmmIssued + uint64_t(core) * kFlagBytes);
}

class RoutedCompletionProducer {
public:
    // 建立路由计算完成事件的发布端。
    __aicore__ RoutedCompletionProducer(const Arguments& a, uint32_t core) : a_(a), core_(core) {}
    // 等待循环槽位可供本轮生产者写入。
    __aicore__ inline void Acquire()
    {
        RoutedFixChannel::Acquire(sequence_);
    }
    // 提交当前分块的完成信号并推进生产序号。
    __aicore__ inline void Commit()
    {
        RoutedFixChannel::Publish(sequence_);
        // Issued only means the FIX full has been enqueued. The consumer must
        // wait for that hardware event before setting any compute-ready flag.
        AscendC::WriteGmByPassDCache(RoutedIssued(a_, core_), static_cast<int32_t>(++sequence_));
    }
    // 确保所有已提交的分块都完成交接。
    template <class TimerT>
    __aicore__ inline void Finish(TimerT& timer)
    {
        const auto start = timer.TraceBegin();
        RoutedFixChannel::DrainProducer();
        // AIC final completion remains visible in the unified GMM envelope.
        timer.TraceEnd(TraceEvent::Gmm2Drain, start);
    }

private:
    const Arguments& a_;
    uint32_t core_, sequence_ = 0U;
};

template <class S>
class RoutedCompletionConsumer {
public:
    // 建立消费计算完成事件的向量侧状态。
    __aicore__ RoutedCompletionConsumer(const Arguments& a, uint32_t core) : a_(a), core_(core), cursor_(a, core) {}
    // 初始化消费者的分块游标和写回完成状态。
    __aicore__ inline void Init()
    {
        RoutedFixChannel::InitConsumer();
    }
    // Caller closes Pack/scale/Reorder DMA lifetimes before invoking this.
    // Route summary must be acquired before using cursor/Done/IssuedCount.
    __aicore__ inline bool Done()
    {
        Prepare();
        return exhausted_;
    }
    // 返回已提交但需要跟踪的任务数量。
    __aicore__ inline uint32_t IssuedCount()
    {
        Prepare();
        if (exhausted_) return 0U;
        if (consumed_ >= issued_) issued_ = static_cast<uint32_t>(AscendC::ReadGmByPassDCache(RoutedIssued(a_, core_)));
        return consumed_ < issued_ ? issued_ - consumed_ : 0U;
    }
    // 检查下一项任务是否为第一层投影。
    __aicore__ inline bool NextIsGmm1()
    {
        Prepare();
        return !exhausted_ && next_.gmm1;
    }
    // IssuedCount captured the budget; this method does not poll GM again.
    template <class TimerT>
    __aicore__ inline void CompleteIssuedOne(RoutedCompletionItem& item, TimerT& timer)
    {
        Prepare();
        const auto start = timer.TraceBegin();
        RoutedFixChannel::Wait(consumed_);
        item = next_;
        // Both stages go directly to same-core UB consumers. There is no
        // intermediate per-tile GM-ready write. Activation/Reorder publish
        // their downstream group-ready counts after final MTE3 completion.
        ++consumed_;
        prepared_ = false;
        TraceMeta m;
        m.fragment = item.group;
        m.expert = item.fragment.expert;
        m.row = item.fragment.rowBegin;
        m.rows = item.fragment.rows;
        m.tileN = uint64_t(item.tile) * (item.gmm1 ? kGmm1LogicalTileN : kComputeTileN);
        m.columns = item.gmm1 ? kGmm1LogicalTileN : kComputeTileN;
        timer.TraceEnd(item.gmm1 ? TraceEvent::Gmm1TileDrain : TraceEvent::Gmm2Drain, start, m);
    }
    // 回收已经完成的分块并释放其占用的槽位。
    __aicore__ inline void ReleaseCompleted()
    {
        RoutedFixChannel::Release(consumed_ - 1U);
    }

private:
    // 准备跟踪下一批输出分块的完成状态。
    __aicore__ inline void Prepare()
    {
        if (!prepared_ && !exhausted_) {
            exhausted_ = !cursor_.Next(next_);
            prepared_ = !exhausted_;
        }
    }
    const Arguments& a_;
    uint32_t core_, consumed_ = 0U, issued_ = 0U;
    OwnedRouteTileCursor<S> cursor_;
    RoutedCompletionItem next_{};
    bool prepared_ = false, exhausted_ = false;
};
}  // namespace MegaMoeUrma

#if defined(__NPU_DEVICE__)
#define URMA_COMPLETION_INLINE __aicore__ inline
#else
#define URMA_COMPLETION_INLINE inline
#endif

namespace MegaMoeUrma {
// Bound one cooperative turn to the single hardware UB ownership credit. An issued
// tile can still be waiting on hardware: never grow this batch while waiting,
// and never cross into GMM1 when a Reorder batch is already in progress.
constexpr uint32_t kDirectReorderBatch = 1U;
// 按已提交的次序处理重排任务的完成信息。
template <class Consumer, class Work, class TimerT>
URMA_COMPLETION_INLINE uint32_t ConsumeIssuedReorders(Consumer& completion, Work& work, TimerT& timer)
{
    const uint32_t available = completion.IssuedCount();
    if (!available) return 0U;
    const uint32_t limit = available < kDirectReorderBatch ? available : kDirectReorderBatch;
    work.Before();
    uint32_t count = 0U;
    while (count < limit) {
        if (count && completion.NextIsGmm1()) break;
        RoutedCompletionItem item;
        completion.CompleteIssuedOne(item, timer);  // real hardware wait; retain UB ownership
        ++count;
        if (item.gmm1) {
            work.Activate(item, timer);
            completion.ReleaseCompleted();
            break;
        }
        const uint32_t slot = work.ReorderAsync(item, timer);
        // PIPE_MTE3 arrival is ordered after DataCopyPad; release UB mailbox
        // to AIC before draining the previous tile's MTE3->GM completion.
        completion.ReleaseCompleted();
        work.CommitPrevAndTrack(item.group, slot);
    }
    return count;
}
}  // namespace MegaMoeUrma
#undef URMA_COMPLETION_INLINE
