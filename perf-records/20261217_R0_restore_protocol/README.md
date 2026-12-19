# R0：完整基线恢复与新范式准备

本轮形成可复核的源码、负载、缓存和时钟准备。**未按范式验收 MegaMoE 性能；没有性能提升结论。** 持续优化目标截止北京时间 2026-12-18 11:00，后续最高优先级仍为跨 fragment 调度。

- 活动仓库从 `b3a8901` 恢复为完整 `11e40cd820562b91c76df56aa0f1e485cac39e6c`，新分支为 `perf/megamoe-fragment-overlap-20261217`。
- 838 份活动文件归档，未提交改动保存为 stash `03c44c81a72715b4caef9e9078622c30a4c497fb`。源码归档在 `/data03/rrh/code/improve/DeepEP-gpt/analysis/goal-20261217-restore/active-source-before.tar.gz`，SHA-256 `e3b1fe3978f03d9dd5e7822cc50b9ffbba89925e20be9e55ece435f28d1a8c12`。AGENTS、验收标准及记录约定已恢复。
- 新增均衡/P99 合成路由、实际负载指标、78 点扫描清单与完整 16 rank 样本汇总；保持每 token 8 个不同 expert。BS 1..512 已放行，保持容量和类型检查。
- 新增 A5 四时间戳校准、可更新的图内 deadline、完成时间端点与 64 KiB NOP kernel。时钟控制位于 capacity-sized SHMEM payload 之后，未改变现有 dispatch/return 布局。

## 已完成验证

- 8 项新增 CPU 测试通过，失败前置日志保留；原有 batch/capacity pytest 通过。
- case3 的 BS 1、448 和 case4 的 BS 1、11、16、24、448：EP16 独立 CPU 整数参考、eager、ACLGraph、变更路由、mask、调用方预量化输入、累积计数检查通过。详见 `accuracy/baseline-case*.log`。
- 16 rank 完成 8 次“L2 分核读 → 独立 D2D → 无关 CMO → 仅激活 CMO → 64 KiB NOP → A5 deadline → toy add → 完成端点”的 ACLGraph 检查。每次 toy add 恰好执行一次，每 rank 原始校准和 replay 记录完整。
- 实际设备 Ascend950PR_9579：28 AIC、56 AIV、L2 134217728 B；三块刷新 buffer 分别为 134227968 B，地址独立。
- 64 轮校准的最小 RTT 推导误差界为 0–1479 cycles。映射后的放行记录不能解释为物理跨卡同步精度；未进行频率漂移模型校准。
- AIC/AIV 二进制内分别确认 16384 条连续 4 B NOP，覆盖 65536 B。原始 ELF 与完整反汇编位于 `/data03/rrh/code/improve/DeepEP-gpt/profiling/goal-20261217/R0/clock-elf/`，摘要及哈希为 `validation/nop-audit.json`。

`clock-protocol-*` 的耗时为 toy add 的放行到完成端点间隔，包含端点 launch；**不是 MegaMoE 性能数据**。本轮没有使用旧 warm-cache 数字替代新范式结果。

## 对下一轮的约束

原版调度允许 AIC 计算、AIV0 权重展开、AIV1 通信/激活分别推进。当前 GPT 的两个 AIV 都参与 B 展开，而整段 GMM1、激活、GMM2 由单 stream 串行启动。下一轮把 N tiles 分布到全部 AIC，以 4-fragment 批和两深度序列推进；AIV1 仅在完整 fragment 的 N tiles 就绪后执行整行量化。

保留整个 K 的 INT32 累加、BF16 舍入、整行 amax、补偿除法、原 destinations 和 TopK 累加顺序。AIV0 全 K256 展开需要重新评估 Vector 吞吐和 UB；不把原版 FP8 数学路径替换进 W4A8。

MARLIN、QQQ、QServe 的融合展开/整数计算思路及 cannbot、CostModel 的事件/流水/负载知识已用于设计。当前知识库 37 条，950DT_9582 profile 与实际 950PR_9579 不同；未提供校准过的理论时间预测。本轮 ledger 明确记录模型和性能测量未完成。

## 未完成项

StaticKernel 的固定 shape 生成与实际启用证据；完整 MegaMoE 在相同准备流程下的 OFF/ON 性能；NPU P99 负载矩阵；78 点完整扫描；正式阶段 trace 与 CostModel 诊断；跨 fragment 候选代码；dispatch 与展开重叠及小消息通信优化。逐项状态见 `acceptance.md`。
