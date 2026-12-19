# 逐项验收记录

| 要求 | 本轮实际结果与证据 | 结论 |
|---|---|---|
| 精度、mask、累计统计、重复图、更换专家 | 两 case Golden；所有 ABBA/BAAB 的独立整数参考与统计一致 | 已验证 |
| L2 三独立 buffer 全容量刷新 | environment.json：128 MiB、28 核、3 buffer、独立地址与库哈希 | 已执行 |
| 仅激活回装 L2 | script 的 CMO 只针对 device_x | 已执行 |
| 64 KiB NOP | R0 反汇编核验；本轮图内沿用同一库 | 已执行 |
| 同 stream ACLGraph，A5 校准与放行后直接算子 | 原始 64 次校准、stream ID、逐 replay release/completion 与 audit | 已执行 |
| SuperKernel 关 | 无 SK 包装或重复融合；environment 标记 false | 已执行 |
| StaticKernel 开 | 候选 H/I 部分模板固定；完整基线与通信 shape 尚有运行时参数 | 待验收 |
| 均衡与 P99 | 两 case、1/448、两方向完整样本；BS1 三目标有离散偏差 | 部分完成 |
| 原始 replay 保留、舍弃前三次 | 全部 8 个原样保存；汇总只用 3..7 | 已验证 |
| 阶段并行 | case4 BS448 两负载、16 rank 观测区间交集；无 engine busy 结论 | 已观测，利用率待补 |
| 完整性能收益 | 均衡回退，部分 P99 较快；真实算子 span 缺失 | 待验收 |
| 78 点扫描 | 只完成快测 | 待验收 |

结论：**未按范式验收，旧口径端点数据不用于验收；持续优化任务仍在进行。**
