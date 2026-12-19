# 下一轮流水约束

原版 `stage/mega_moe_dispatch_combine.hpp::RunCooperativeAiv1` 每轮优先尝试 Dispatch，再推进一个 Pack quantum，按就绪 flag 尝试 Gather、激活和 Combine；没有“某阶段做完再处理另一阶段”的长循环。当前 GPT 的 `UrmaPlan.run` 仍串行执行 Send、Map、Gather，再进入 fragment kernel。因此 R1 的计算/激活交叠尚未覆盖 Dispatch。

均衡回退的待验证假设：基线 GMM 用两 AIV 各展开 K128；fragment 用 AIV0 独自展开 K256，AIV1 做整行激活/返回，权重展开并行度减少。均衡 BS448 的多数专家 fragment 较短，展开和逐 tile 同步的相对影响可能更大；这尚不是已定位的根因。先用固定形状真实 task span 复验，再考虑 AIV1 在激活和 K128 展开之间有界切换。

如果共享 AIV1：基线半 K producer 两 bank 占 99328 B；当前 case4 Projector 的输入、输出和 scratch 合计 106560 B，合计 205888 B，小于 248 KiB UB。需要在同一 TPipe 中显式保留 producer arena，并分开手动 HardEvent bank 与 TQue 自动事件；不能让两个 TPipe 都从 UB 0 分配，也不能在 AIC 等待激活时阻塞于未来 B tile 的空槽。

Dispatch 重叠需要先取得本次 metadata，才能构造正确的专家累计行数和 fragment；payload ready 与 metadata ready 应分别发布。每个 peer/QP 保持一个 owner，RO payload 与 SO 完成标志有序，源数据存活至 Quiet。仅有上一轮 metadata 的 GM 内容不足以启动本轮 GMM。跨 rank 和本地全核 join 不能放进 fragment 热循环。

cannbot 的 `shmem-ops-performance-optim/references/optimization-patterns.md` 提供逐 chunk signal、ping-pong、通信/计算错位推进，以及 NBI 完成前禁止复用缓冲和 event 的约束；`compute-optimization.md` 提供核数/任务数平衡和 async iterate 的适用条件。其 A2 的 20 AIC、MTE chunk 经验值不直接用于本机 28 AIC / 56 AIV 的 URMA 路径。

CostModel 37 条知识库中 `1528fd9f4520` 的 MIX_BALANCE/FIXPIPE/SYNC 经验用于提出 AIC/AIV 气泡假设；条目型号为 910B4，模型目录没有 950PR_9579 profile，因此不采用该条目或 950DT_9582 的预测时间作为本机收益。

用户指定小算子分支 `faca048f0c6dec0fb35f272541215cbdb790e546` 的 packet epoch 和分开的 Vector/MTE3 生命周期可借鉴。当前 GPT 的 PUT/Quiet 使用 SHMEM UDMA QP0，handshake 用 SHMEM 对称地址和 MTE；直接搬运引擎替换需要保持传输顺序与窗口重用契约。
