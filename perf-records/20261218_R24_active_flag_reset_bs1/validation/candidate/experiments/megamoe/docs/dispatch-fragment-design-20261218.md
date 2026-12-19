# Dispatch 与 fragment 并行的设备合同

## 已确认的边界

当前 `UrmaPlan.run` 在 `LiquidSend → LiquidMap → LiquidMove` 完成后才进入 `LiquidFragment`。R1/R2 的 AIC/AIV0 与 AIV1 已有跨 fragment 计算/激活重叠，尚没有 dispatch 与权重展开重叠。基线 GMM 两 AIV 各展开 K128，而候选 AIV0 独自展开 K256；AIV1 激活和展开的资源平衡需要以新一轮真实 span 复验。

`MegaMoeUrma::Put` 是 SHMEM UDMA QP0 RO PUT，源数据必须存活至同一 owner 的 `Quiet`。`PublishOrdered` 的 SO atomic 与前面的 RO 有序；它是 add，不是 set。`PublishDone` 则用 SHMEM peer pointer 和 MTE 32 B 发布，适合启动/退出 handshake。每个 peer/QP 只能有一个 owner。

## 最小并行路径

保持 route 和 pack 的独立固定 shape 内核。新增 metadata 内核，先用现有 PeerHandshake 保护旧窗口重用，发布本次源专家 ends 与 packet counter base，用同一 QP 的 SO counter 标记 metadata 可读；按本次 metadata 完成 Map。随后一个 MIX kernel 同时推进 payload dispatch、gather、两层 GMM 和整行激活/返回。

这样 AIV0 一进入 MIX 就可以展开已知专家的 B tiles，AIC 在首次读 A 前等该 fragment 的 input-ready，AIV1 按有界轮次优先提交一个 payload quantum，再尝试 gather、激活和返回。metadata 的启动 join 与 payload/计算热循环分开；不在热循环加入全 rank 或全核 barrier。

## 新 flag 与布局

baseline 和候选可能复用同一 SymmBuffer。新 metadata/packet counters 必须放在 **最大 capacity 的 payload/return 区之外**，不能插到 Inbox 前或放在 active BS 的尾部；否则 baseline 会用 payload 覆写新 counter。首先只支持 capacity=512 的两 case，按固定最大布局预留尾区并核对与 ClockAlign 的工作区是否相交。

已核对 `int4_acceptance_clock.clock_region`：A5 使用 2 MiB 对齐分配的最后 8192 B。capacity=512 时，最大 payload 末尾到 A5 起点之间，case4 还有 1765376 B，case3 还有 733184 B；六个 flag 平面仅需 12288 B，可直接使用这段原有 padding，不改变 baseline Wire 或当前分配大小。实现前用 CPU 合同固定检查这些边界，其他 capacity 先拒绝。

可用六个 16×128 B 平面：metadata RX/TX、packet RX/TX、packet-base RX/TX。TX 是本 peer owner 的本地累计计数，RX 是对应源 peer 的 SO add(1) 结果。metadata 显式传递本次 packet base，接收方按 base+已就绪 chunk 判断，不用旧 replay 的较大 counter 提前读本次输入。空边也需完成本次 metadata/退出协议。

旧第一 4 KiB 的 PeerHandshake 次序保持每次调用三步：metadata 启动、MIX payload 完成、return 完成。新尾区在首次候选调用前单独初始化；初始化在初始 handshake 之前，保证远端看到 readiness 时尾区已清好。首次 flag 初始化和不同 BS/arm 的窗口切换要纳入 Golden。

## MIX 角色和依赖

- AIV0：沿用完整 K256 producer 和设备 fragment 任务序列；不等输入到达就准备 B。
- AIC：GMM1 在读取该 fragment 的 A 前等待所有实际参与 gather worker 的 input-ready；GMM2 沿用 activation-ready。FIX 完成后发布当前 tile flag。
- AIV1：15 个 QP owner 每轮最多提交一个 128-row quantum；每次 payload RO 后发布 SO packet counter，源 packed buffers 保持不变。其他 worker 也推进 gather。读取某源段前检查本次 packet base 和需要的 chunk；本地源直接绕过 wire。
- AIV1：只在当前 fragment 全部 GMM tile flags 就绪后执行整行投影；采用单 fragment 或单行的有界 quantum，分别推进 activation/return 游标，不阻塞等待未来 GMM2 的 tile。
- 调用末尾：先完成本 worker 所有 gather/activation/return，再由 QP owner Quiet 和完成 handshake，最后本地 join；禁止在还有本 worker input-ready 未发布时进入依赖计算完成的阻塞等待。

新增 input-ready 平面可把 scratch 从 capacity×60×128 B 扩为 capacity×88×128 B（32 tile flags + 28 activation workers + 28 gather workers）。每个 worker 对自己的 128 B flag line 单写；MTE3_S 后发布。每次 MIX 入口清本次 flags，且只有一个 invocation join。

## UB 与事件

当前 AIV0 producer 占 197632 B，AIV1 Projector case4 占 106560 B，两者位于不同子核。初版 AIV1 只承担通信/gather/投影，在 Projector 的 TPipe 前预留 gather arena，使用分开的 bank event 和 handshake event，避免自动 TQue 事件与手动 flag 复用。

如果随后让 AIV1 也展开 K128，半 K producer 占 99328 B，与 Projector 合计 205888 B，低于 248 KiB。必须共用一个 UB 分配器，手动 producer bank 与 TQue 自动事件分开，并在 AIC 等待 activation 时继续投影；不能直接调用阻塞 Produce 循环而饿死 activation。该资源方案另作一次尝试，保存失败/回退。

## 实现前测试与验收

先做 CPU 合同红测：新尾区不与最大 payload/ClockAlign 相交；SO counter/base 在不同 BS 和连续 replay 下不能误读旧包；空边推进；每行 gather/activation 的唯一 writer 和依赖闭环。再实现独立 opt-in 头文件和入口，基线保留。

NPU 顺序为编译 → BS1/448 独立整数 Golden（mask/空专家/变图路由/窗口切换）→ 同一 stream 冷 L2/64 KiB ICache/A5 的双方向均衡/P99 → 独立 AIC/AIV scalar trace，确认 dispatch 与 decode 区间有交集。所有 flag、UB、epoch 与 raw rank/replay 数据保存到新的 perf-record，提交和推送后再开展资源分配调整。

## R3 首版落地与已验证边界

新增独立 `liquid_dispatch_fragment.hpp`，通过 `DEEPEP_MEGAMOE_DISPATCH_OVERLAP=1` 选择。先执行 metadata 和现有 Map，再在 MIX 内让 AIV0 预展开、AIC 等当前 fragment 的输入、AIV1 分轮推进 payload/gather/activation/return projection。每个 worker 对自己的 fragment 行做 cyclic gather，确认参与的所有 packet 到齐后复制，MTE3_S 完成后发布 input-ready。

首版 return 只在 MIX 内形成原来的源 segment，SHMEM return 仍由原 `LiquidSend(returning=1)` 完成。metadata、MIX payload 退出、return 退出依次保留旧协议的三次 peer handshake。六个新累计 counter 平面只在首次候选调用前清零，跨 arm/BS 保持；接收阈值为 metadata 带来的 packet base 加本次 chunk 序号。

20 项 CPU 回归和四套固定形状二进制编译通过。2026-12-18 01:06:42～01:07:23 +08:00 完成两个 case 的 EP16 Golden，BS 序列 1/448/1，覆盖 mask、空专家、调用方预量化、累计统计和图内专家/slot 变化。双方向冷缓存 profile 和独立 dispatch/decode trace 仍进行中；这些正确性结果不构成性能验收。
