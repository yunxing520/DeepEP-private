# 论文与当前内核的对应关系

读取日期：2026-12-18。以下论文结论用于选择实现方向，不把 CUDA 论文中的速度比当作 Ascend 的预测或验收数据。

- MARLIN，arXiv [2408.11743](https://arxiv.org/html/2408.11743)，v1，2024-08-21。Kernel Design 的 “Dequantization and Tensor Cores” 强调按列执行 MMA，使下一 B operand 的 dequantization 与当前列的 Tensor Core math 流水。对应当前三 stage L1 B 和跨 fragment GMM1/SwiGLU/GMM2；下一步还需让 Dispatch 到达前的 B 准备实际并行，避免只在全部通信完成后开始这条流水。
- QQQ，arXiv [2406.09904](https://arxiv.org/html/2406.09904)，HTML v3，2024-07-31。Novel W4A8 GEMM 区分 per-channel 与 per-group 路径，FastFP16toINT8 的 scale 与 magic number 可用 FMA，并用位操作完成转换。当前 Liquid256 已用整数 step/offset、nibble 展开和 XOR 符号位直接产生 INT8；不能把另一种浮点转换或量化格式直接替换进精度合同。可借鉴减少展开指令、预先重排布局和有界流水。
- QServe，arXiv [2405.04532](https://arxiv.org/html/2405.04532)。论文指出 INT4 权重或 partial sums 的 dequantization 可能有 20–90% GPU runtime overhead，系统采用 W4A8、Compute-Aware Weight Reorder 和 Fast Dequantization。当前已保持 INT32 全 K 累加、离线 Liquid256 layout 与按 channel/row scaling 的精度规则；下一轮检查权重展开的并行度和访存重用，而不修改量化范围或累加精度。

cannbot 参考为本工作区 `external-repos/cannbot/vendor/cannbot-skills/community/ops/shmem-ops-performance-optim/references/compute-optimization.md` 与 `optimization-patterns.md`，已核对 chunk signal、ping-pong、compute/comm overlap 和事件/缓冲存活约束。文档的 A2 核数和 MTE 大小经验不套用到本机 URMA。

CostModel 知识库原件 SHA-256 `124e94d04ec609f9ea5cf3da581710c6bbe944d398770968beb3f3e5ad87598b`，37 条；条目 `1528fd9f4520` 用于提出 MIX_BALANCE、FIXPIPE 和同步气泡的假设。950PR_9579 没有匹配 profile，不能把 910B4 或 950DT_9582 的 predicted time 用作本机时间。具体下一轮设备合同见 `docs/dispatch-fragment-design-20261218.md`。
