// Copyright (c) 2026, Lu Lu
// Modified by SimpleBrightMan 2026

#pragma once

#include <cstdint>
#include "kernel_operator.h"
#include "shmem.h"
#include <c_api/asc_simd.h>
#include <hcomm/hcomm.h>
#include "kernels/mega_moe_urma/mega_moe_urma_tiling.hpp"
#include "kernels/mega_moe_urma/common/mega_moe_compute_contract.hpp"

// RO/SO transport, peer handshake and local completion accounting.

namespace MegaMoeUrma {
inline constexpr aclshmemx_udma_op_config_t kUrmaRO{1U, 0U, 0U, ACLSHMEMX_UDMA_ODR_RO};

// Defaults/capacity only. Kernel calls pass the active Config::world.
constexpr uint32_t kWorldSize = 16U;
constexpr uint32_t kSignalSlotBytes = 128U;
constexpr uint32_t kSignalCopyBytes = 32U;
constexpr uint32_t kMaxPutBytes = 256U * 1024U * 1024U;
constexpr uint32_t kCommunicationQp = 0U;

// One AIV1 owns QP0 for each remote peer. Dispatch submissions precede Combine.
// The SO atomic API uses QP0; all payloads must use that same ordered queue.
// 将通信核的连续编号映射到对端 rank，跳过本卡。
__aicore__ inline uint32_t PeerForOwner(uint32_t rank, uint32_t owner)
{
    return owner < rank ? owner : owner + 1U;
}

// dstOffset names a LOCAL symmetric-window address; SHMEM translates it for
// peer. Do not pass an already translated MTE peer pointer to this function.
// The caller completes local GM producers before submitting and retains src
// unchanged until Quiet(peer, qp) returns. This transport deliberately has no GET.
// 用本地对称地址提交异步写，由 SHMEM 完成远端地址转换。
__aicore__ inline void Put(__gm__ uint8_t* symmetricBase, uint64_t dstOffset, __gm__ uint8_t* src, uint32_t bytes,
                           uint32_t peer)
{
    if (bytes == 0U) return;
    if (bytes > kMaxPutBytes) {
        AscendC::printf("MegaMoE URMA PUT exceeds 256 MiB: bytes=%u peer=%u\n", bytes, peer);
        trap();
        return;
    }
    aclshmemx_udma_qp_put_nbi<uint8_t, PIPE_S, kUrmaRO>(symmetricBase + dstOffset, src, nullptr, bytes, peer,
                                                        kCommunicationQp, 0U);
}

// The receiver resets this invocation's slots before publishing its start.
// SO is ordered after every preceding RO/SO on this PE/QP. Ordinary NO PUTs
// would not provide this guarantee. This is async and has no per-CV quiet.
// 在载荷所在的 QP 上有序发布完成序号，确保先前写入对接收卡可见。
__aicore__ inline void PublishOrdered(__gm__ uint8_t* symmetricBase, uint64_t signalOffset, uint32_t peer,
                                      uint64_t epoch)
{
    aclshmemx_udma_atomic_add<uint64_t, ACLSHMEMX_UDMA_OP_CONFIG_SO>(
        reinterpret_cast<__gm__ uint64_t*>(symmetricBase + signalOffset), epoch, peer);
}

// Blocking completion of all local submissions, including the final SO flag.
// The one-owner rule also applies here: no second worker may poll the same CQ.
// 等待该对端的通信队列完成已提交请求，使发送缓冲区可以复用。
__aicore__ inline void Quiet(uint32_t peer)
{
    aclshmemx_udma_qp_quiet(peer, kCommunicationQp);
}

// Direct UBC_CTP WQE transport on the widest discovered plane (1 QP per remote peer).
struct DirectUrmaLane {
    static constexpr uint32_t kWqeBytes = 64U;
    // DW0: tokenEn=1 (bit 28), rmtJettyType=1 (bit 29); DW1: opcode=WRITE(3) at w0[47:40].
    static constexpr uint64_t kWriteHeaderBase = 0x0000030030000000ULL;
    // SQE flag byte at w0[23:16]: odr=flag[2:0], fence=flag[3] (bit 19), se=flag[4] (bit 20), cqe=flag[5] (bit 21).
    static constexpr uint64_t kFlagOdrRo = static_cast<uint64_t>(ACLSHMEMX_UDMA_ODR_RO) << 16;
    static constexpr uint64_t kFlagOdrSo = static_cast<uint64_t>(ACLSHMEMX_UDMA_ODR_SO) << 16;
    static constexpr uint64_t kFlagFence = 1ULL << 19;
    static constexpr uint64_t kFlagCqe = 1ULL << 21;

    uint64_t sqVa = 0;
    uint64_t sqDoorbell = 0;
    uint64_t cqVa = 0;
    uint64_t cqDoorbell = 0;
    __gm__ uint32_t* sqHeadPtr = nullptr;
    __gm__ uint32_t* sqTailPtr = nullptr;
    __gm__ uint32_t* cqHeadPtr = nullptr;
    __gm__ uint32_t* cqTailPtr = nullptr;
    uint32_t sqDepth = 0;
    uint32_t cqDepth = 0;
    uint32_t cqeBytes = 0;
    uint32_t head = 0;
    uint32_t startHead = 0;
    uint32_t completions = 0;
    uint32_t completed = 0;
    uint32_t sinceCqe = 0;

    uint64_t tpToken = 0;
    uint64_t eid0 = 0;
    uint64_t eid1 = 0;
    uint64_t tokenValue = 0;
    uint64_t remoteBase = 0;

    // 绑定直连 HCOMM 通道，设置当前对端的发送队列和完成队列游标。
    __aicore__ inline void Init(uint64_t tableAddr, uint32_t peer, uint32_t qpIdx = 0U, uint32_t world = 0U)
    {
        auto* table = reinterpret_cast<__gm__ uint64_t*>(tableAddr);
        auto* ch = reinterpret_cast<__gm__ AscendC::ChannelEntity*>(asc_load_dev(table + qpIdx * world + peer));
        const auto sq = ch->sqContextAddr[AscendC::HCOMM_URMA_DEFAULT_QP_IDX].contextInfo.ubJfs;
        const auto cq = ch->cqContextAddr[AscendC::HCOMM_URMA_DEFAULT_QP_IDX].contextInfo.ubJfc;
        const auto remote = ch->remoteBufferAddr[0].bufferInfo.rma;

        sqVa = sq.sqVa;
        sqDoorbell = sq.dbVa;
        cqVa = cq.scqVa;
        cqDoorbell = cq.dbVa;
        sqHeadPtr = &ch->sqHead;
        sqTailPtr = &ch->sqTail;
        cqHeadPtr = &ch->cqHead;
        cqTailPtr = &ch->cqTail;
        sqDepth = sq.sqDepth;
        cqDepth = cq.cqDepth;
        cqeBytes = cq.cqeSize;

        head = asc_load_dev(sqHeadPtr);
        startHead = asc_load_dev(sqTailPtr);
        completions = asc_load_dev(cqHeadPtr);
        completed = asc_load_dev(cqTailPtr);
        sinceCqe = 0U;

        tpToken = static_cast<uint64_t>(sq.tpID & 0xFFFFFFU) | (1ULL << 24) |
                  (static_cast<uint64_t>(remote.protectionInfo.memInfo.ub.tokenId & 0xFFFFFU) << 32);
        tokenValue = remote.protectionInfo.memInfo.ub.tokenValue;
        remoteBase = remote.addr;
        eid0 = 0ULL;
        eid1 = 0ULL;
        for (uint32_t b = 0U; b < 8U; ++b) {
            eid0 |= static_cast<uint64_t>(sq.remoteEID[b]) << (8U * b);
            eid1 |= static_cast<uint64_t>(sq.remoteEID[b + 8U]) << (8U * b);
        }
    }

    // 检查下一条直连完成记录，成功时推进回收位置并检查硬件错误。
    __aicore__ inline bool PollOne()
    {
        if (completed == completions) return false;
        auto* cqe =
            reinterpret_cast<__gm__ uint32_t*>(cqVa + static_cast<uint64_t>(completed & (cqDepth - 1U)) * cqeBytes);
        const uint32_t hdr = asc_load_dev(cqe);
        const uint32_t expectedOwner = (completed & cqDepth) == 0U ? 1U : 0U;
        if (((hdr >> 2) & 1U) != expectedOwner) return false;
        if ((hdr >> 16) != 0U) {
            AscendC::printf("DirectUrma CQE error: hdr=0x%x completed=%u completions=%u\n", hdr, completed,
                            completions);
            trap();
            return false;
        }
        // CQE entry_idx (DW1[15:0]) is the 16-bit monotonic next-WQE-BB index.
        const uint32_t entryIdx = asc_load_dev(cqe + 1) & 0xFFFFU;
        uint32_t compHead = (startHead & ~0xFFFFU) | entryIdx;
        if (compHead < startHead) {
            compHead += 0x10000U;
        }
        ++completed;
        startHead = compHead;
        asc_store_dev(cqTailPtr, completed);
        asc_store_dev(sqTailPtr, compHead);
        asc_store_dev(reinterpret_cast<__gm__ uint32_t*>(cqDoorbell), completed & 0x00ffffffu);
        return true;
    }

    // 在提交直连请求前回收足够的队列空间，防止覆盖未完成的条目。
    __aicore__ inline void EnsureSpace(uint32_t needWqes, uint32_t needCqes)
    {
        while ((head - startHead) + needWqes + 4U >= sqDepth || (completions - completed) + needCqes >= cqDepth) {
            PollOne();
        }
    }

    // 将一次直连写的地址、长度和完成要求编码到发送队列。
    __aicore__ inline void WriteWqe(uint64_t dstOffset, uint64_t srcAddr, uint32_t bytes, bool ordered, bool cqe)
    {
        if (bytes == 0U) return;
        const uint32_t slotIdx = head & (sqDepth - 1U);
        const uint64_t owner = static_cast<uint64_t>((head & sqDepth) == 0U) << 31;
        uint64_t w0 = kWriteHeaderBase | (ordered ? kFlagOdrSo : kFlagOdrRo) | owner | slotIdx;
        if (cqe) {
            w0 |= kFlagCqe;
            ++completions;
            sinceCqe = 0U;
        } else {
            ++sinceCqe;
        }
        auto* wqe = reinterpret_cast<__gm__ uint64_t*>(sqVa + static_cast<uint64_t>(slotIdx) * kWqeBytes);
        asc_store_dev(wqe + 0, w0);
        asc_store_dev(wqe + 1, tpToken);
        asc_store_dev(wqe + 2, eid0);
        asc_store_dev(wqe + 3, eid1);
        asc_store_dev(wqe + 4, tokenValue);
        asc_store_dev(wqe + 5, remoteBase + dstOffset);
        asc_store_dev(wqe + 6, static_cast<uint64_t>(bytes));
        asc_store_dev(wqe + 7, srcAddr);
        ++head;
    }

    // 通知直连硬件处理已经填好的发送请求。
    __aicore__ inline void Commit()
    {
        asc_store_dev(sqHeadPtr, head);
        asc_store_dev(cqHeadPtr, completions);
        asc_sync_data_barrier(DSB_DDR);
        asc_store_dev(reinterpret_cast<__gm__ uint32_t*>(sqDoorbell), head);
        PollOne();
    }

    // 等待直连通道上的未完成请求全部回收。
    __aicore__ inline void Drain()
    {
        while (completed != completions) {
            PollOne();
        }
    }
};

// 由对应的通信核为直连通道收尾，保证后续阶段可复用源数据。
__aicore__ inline void DirectUrmaQuiet(const Arguments& a, uint32_t owner, uint32_t qpIdx = 0U)
{
    const uint32_t peer = PeerForOwner(a.config.rank, owner);
    if (a.directUrmaChannels != 0U) {
        DirectUrmaLane lane;
        lane.Init(a.directUrmaChannels, peer, qpIdx, a.config.world);
        lane.Drain();
    } else if (qpIdx == 0U) {
        Quiet(peer);
    }
}

// MTE publication is retained only for the invocation start/barrier handshake.
// Each (source peer, CV chunk, phase) owns a separate 128B destination slot.
// The caller supplies 32B of UB and a free event ID; no hidden TPipe/UB state
// is introduced. MTE3_S protects both publication and immediate UB reuse.
// 向对端的同步槽发布当前阶段完成序号。
__aicore__ inline void PublishDone(__gm__ uint8_t* symmetricBase, uint64_t signalOffset, uint32_t peer,
                                   uint64_t sequence, AscendC::LocalTensor<uint64_t> signalUb,
                                   AscendC::TEventID eventId)
{
    signalUb.SetValue(0, sequence);
    signalUb.SetValue(1, 0U);
    signalUb.SetValue(2, 0U);
    signalUb.SetValue(3, 0U);
    AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(eventId);
    AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(eventId);
    auto* remoteSlot = reinterpret_cast<__gm__ uint64_t*>(aclshmem_ptr(symmetricBase + signalOffset, peer));
    AscendC::GlobalTensor<uint64_t> done;
    done.SetGlobalBuffer(remoteSlot);
    done.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
    AscendC::DataCopy(done, signalUb, kSignalCopyBytes / sizeof(uint64_t));
    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(eventId);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(eventId);
}

// Local polling only: this is not a remote read/GET and may be used by AIC or
// AIV. ReadGmByPassDCache avoids a stale locally cached signal. Payload consumers
// must likewise use the stage's coherent/cache-bypassing input access policy.
// 等待本卡同步槽收到所需完成值，再放行后续操作。
__aicore__ inline void WaitLocalDone(__gm__ uint8_t* localSlot, uint64_t sequence)
{
    auto* value = reinterpret_cast<__gm__ uint64_t*>(localSlot);
    while (AscendC::ReadGmByPassDCache(value) != sequence) {
    }
}

// Empty peer edges may advance to the next invocation before the slow owner
// observes the old start. Accept a later start only here; CV data readiness
// still requires the exact epoch. Any nonempty edge prevents such advancement
// until its old payload has been consumed and locally reduced.
// 等待对端序号达到本轮目标，允许更快的对端已进入后续轮次。
__aicore__ inline void WaitStartAtLeast(__gm__ uint8_t* localSlot, uint64_t sequence)
{
    auto* value = reinterpret_cast<__gm__ uint64_t*>(localSlot);
    while (AscendC::ReadGmByPassDCache(value) < sequence) {
    }
}

// Only one local leader enters this function AFTER joining all local workers
// and their per-peer Quiet calls. All remote reads are of this rank's own flag
// slots. Each source rank owns one cache line in every destination rank.
// sequence must increase across phases and invocations; >= tolerates a fast
// peer reaching the next barrier before a slow peer observes this barrier.
// Protect returnY reuse after reduce with a final barrier or a next-invocation
// peer handshake whose publication follows completion of every local reducer.
// 组织各卡交换到达信号，确保同一阶段的资源可以安全复用。
__aicore__ inline void RankBarrier(__gm__ uint8_t* symmetricBase, uint64_t barrierOffset, uint32_t rank,
                                   uint64_t sequence, AscendC::LocalTensor<uint64_t> signalUb,
                                   AscendC::TEventID eventId, uint32_t world = kWorldSize)
{
    for (uint32_t peer = 0; peer < world; ++peer) {
        PublishDone(symmetricBase, barrierOffset + static_cast<uint64_t>(rank) * kSignalSlotBytes, peer, sequence,
                    signalUb, eventId);
    }
    for (uint32_t peer = 0; peer < world; ++peer) {
        auto* localSlot = reinterpret_cast<__gm__ uint64_t*>(symmetricBase + barrierOffset +
                                                             static_cast<uint64_t>(peer) * kSignalSlotBytes);
        while (AscendC::ReadGmByPassDCache(localSlot) < sequence) {
        }
    }
}

}  // namespace MegaMoeUrma

namespace MegaMoeUrma {

// 定位本卡跨核协作使用的完成标志。
__aicore__ inline __gm__ int32_t* LocalCompletionFlag(const Arguments& args, uint32_t index)
{
    return reinterpret_cast<__gm__ int32_t*>(args.localFlags + static_cast<uint64_t>(index) * kFlagBytes);
}

// 为指定对端和阶段定位独立的同步槽。
template <class S>
__aicore__ inline uint64_t PeerPhaseSlot(const Arguments& args, uint32_t phase, uint32_t source)
{
    return args.config.barrierOffset + (static_cast<uint64_t>(phase) * S::kEp + source) * kFlagBytes;
}

// AIC completion certifies contiguous scratch, not self returnY. Communication
// owners must also finish their self-CV stores before the aggregate bypass.
// 发布本卡矩阵计算完成信号，供回传流水检查。
__aicore__ inline void MarkCubeComplete(const Arguments& args)
{
    AscendC::AtomicAdd(LocalCompletionFlag(args, kLocalFlagAicDone), 1);
}

// 发布重排完成状态，避免通信核读取尚未写好的结果。
__aicore__ inline void MarkReorderComplete(const Arguments& args)
{
    AscendC::AtomicAdd(LocalCompletionFlag(args, kLocalFlagReorderDone), 1);
}

// Nonblocking: call once before each Combine quiet, then poll at the tail.
// Each peer has exactly one local observer. Once counted, it never reads that
// flag again in this invocation. Outbound completion alone is NOT incoming
// completion: inspect the peer-owned slot in this rank's symmetric window.
// These observations also permit single-slot route-inbox reuse: all peers
// publish finished only after acquiring their incoming summary, even for
// empty streams. Keep the observers and final local join before returning.
// 检查对端发往本卡的数据是否达到当前阶段的完成条件。
template <class S>
__aicore__ inline bool ObserveIncomingCompletion(const Arguments& args, uint32_t owner, bool& peerCounted,
                                                 bool& selfCounted)
{
    using namespace AscendC;
    if (!peerCounted) {
        const uint32_t peer = PeerForOwner(args.config.rank, owner);
        auto* finished = reinterpret_cast<__gm__ uint64_t*>(args.symmetric + PeerPhaseSlot<S>(args, 1U, peer));
        // Empty peer streams can finish a later invocation before this owner
        // observes the prior one. A later finished epoch also certifies the
        // current return data; per-CV payload flags still require exact epochs.
        if (ReadGmByPassDCache(finished) >= args.config.epoch) {
            AtomicAdd(LocalCompletionFlag(args, kLocalFlagIncomingDone), 1);
            peerCounted = true;
        }
    }
    // Only owner 0 contributes self. Empty AIC/AIV1 workloads still report.
    // All remote finished flags plus AIC28 alone must NOT bypass self reads:
    // scratch can be complete while the last AIV1's self scatter is pending.
    if (owner == 0U && !selfCounted &&
        ReadGmByPassDCache(LocalCompletionFlag(args, kLocalFlagAicDone)) == static_cast<int32_t>(S::kCubeCores) &&
        ReadGmByPassDCache(LocalCompletionFlag(args, kLocalFlagReorderDone)) ==
            static_cast<int32_t>(CommunicationWorkers<S>())) {
        AtomicAdd(LocalCompletionFlag(args, kLocalFlagIncomingDone), 1);
        selfCounted = true;
    }
    return peerCounted && (owner != 0U || selfCounted);
}

// The caller has already submitted SO finished and completed its final quiet.
// Only incoming observations remain; Reduce gets no additional timer/poll work.
// 为一个对端完成回传通知与接收同步，确保规约能读取结果。
template <class S>
__aicore__ inline void FinishCombinePeer(const Arguments& args, uint32_t owner, bool& peerCounted, bool& selfCounted)
{
    using namespace AscendC;
    while (!ObserveIncomingCompletion<S>(args, owner, peerCounted, selfCounted)) {
        const uint64_t start = GetSystemCycle();
        while (GetSystemCycle() - start < 200U) {
        }
    }
}

}  // namespace MegaMoeUrma
