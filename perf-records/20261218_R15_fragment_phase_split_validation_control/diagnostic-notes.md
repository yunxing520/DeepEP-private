# 同场batch4→19/9的逐replay任务分解

同场控制本身已经是batch4的28核交替fragment实现。19/9分组在BS1全部8个case/load/order点改善4.04%～8.37%，BS448均衡回退2.44%～8.50%，BS448 P99回退9.10%～10.73%。本轮不采用，不能与serial pair跨轮混算。

额外分解逐arm/replay真实最慢rank的同一profiler任务，320条保留样本和16点全部通过校验。BS448的计算段从batch4约321.534～750.228µs增至19/9约378.948～872.053µs；dispatch/return变化相对小。分量中位数不能相加当总跨度，critical rank在不同arm/replay间可以不同；这是候选计算段回退的证据，内部资源原因仍待R16独立trace。

原始每条关键路径的完整任务、来源路径和数值见validation/r15-control-critical-task-analysis.json，分析脚本与stdout同次提交。未新增设备测量，没有内核利用率结论。**未按范式验收**，标准和未完成项仍以acceptance.md为准。
