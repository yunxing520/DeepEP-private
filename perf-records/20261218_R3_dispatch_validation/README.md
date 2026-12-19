# R3：dispatch MIX 双向冷缓存复验

四场会话全部通过独立整数参考、统计和图重放检查。1024 个原始 profiler archive、8192 组 rank/replay 边界及全部 raw span 已保存。**首版在全部快速点两方向回退，保留为失败尝试；未按范式验收。** 数字为按快照准备的诊断 task span，不给出完整验收结论。

每 replay 取 16 rank 最大 span，保留原始 0..7，汇总舍弃前三次，同类两个 arm 合并十个样本取 P50。正数为回退。

|case|BS|负载|ABBA 基线/候选 µs|变化|BAAB 基线/候选 µs|变化|
|---|---:|---|---:|---:|---:|---:|
|case3|1|balanced|166.177/216.029|+30.00%|155.772/209.137|+34.26%|
|case3|1|p99|200.481/221.551|+10.51%|189.679/212.922|+12.25%|
|case3|448|balanced|642.985/848.259|+31.93%|621.222/827.850|+33.26%|
|case3|448|p99|993.177/1204.880|+21.32%|973.686/1190.787|+22.30%|
|case4|1|balanced|198.831/239.610|+20.51%|191.002/231.712|+21.31%|
|case4|1|p99|236.718/264.333|+11.67%|228.041/260.286|+14.14%|
|case4|448|balanced|816.858/1055.925|+29.27%|799.607/1034.228|+29.34%|
|case4|448|p99|1211.417/1429.548|+18.01%|1200.294/1425.370|+18.75%|

span 从首个路由 task 开始，到最终 Combine 完成，排除准备与 FinishClock。按 replay 分开原版 dispatch/return 后，metadata 本身比原完整 dispatch 短，回退主要集中在 MIX；具体依赖和资源原因要用独立 trace 与后续候选对照确认。R3 保留旧 return 出口，AIV1 逐行 gather、逐 fragment 投影，优先评估合并连续行拷贝、减小 scalar 调度工作和调整 AIV 分工。

新的独立 trace 在已有 V_MTE3 完成处停止 decode 计时，排除随后的 L1 空槽等待，dispatch 计时只覆盖 PUT/SO 的 WQE 提交；这些区间不能当作网络/引擎利用率。首个 trace 使用4 replay，设备采集成功，但汇总要求至少5而失败，完整原始数据保留；随后补采8 replay。扩大 CPU trace 回归时一个旧 pytest 测试未能加载，原因是本机缺少 pytest；相关新 trace、fragment 和 pipeline 测试分别通过。

知识来源、哈希、37条知识库中选用的规则和实现对应见 validation/r3-knowledge-map.json。当前 CostModel 档案与实际950PR不一致，不提供校准预测。快照版本、线上3380004权限错误、官方StaticKernel流程、BS1 P99离散偏差和78点待完成项持续记录。

独立8 replay trace补采通过两case/两负载全部16 rank，512个rank/replay原始记录保存在32个rank归档。64个最后replay的rank/负载分组均有正的dispatch/decode交集，最小/最大区间见 diagnostics/trace-summary.json。生成源码与诊断二进制SHA保存在validation/generated-trace。入口已用CPU红绿测试验证：少于5 replay在NPU初始化前直接拒绝。

阶段预览最初把同名 LiquidSend 的 dispatch/return 混合取中位数，现已按每 replay 的任务顺序分开，并只统计 replay3..7；原始完整span和收益表不受影响。修正脚本与输出为validation/r3-task-breakdown-per-replay。rank0/均衡/BS448 case4 原dispatch165.804µs、metadata112.381µs、MIX770.320µs；case3原dispatch164.553µs、metadata113.819µs、MIX569.080µs。单rank各task中位数不能相加当作全rank关键路径。
