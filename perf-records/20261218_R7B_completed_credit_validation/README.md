# R7B：完成credit后预取的冷缓存验证

候选源码见R7B completed credit隔离检查点；第二producer按Cube consumed progress最多提前三个L1槽，原硬件empty保留，credit不足返回通信/激活调度。本目录记录同版本实际NPU输出，失败/回退同样保留。统计首Route到finalCombine真实span，每replay取16rank最大值，丢前三，ABBA/BAAB同类两arm合并10个样本P50。正数为回退，比较R5C quantum16仅为跨会话同口径参考，当前各轮都与同场baseline直接AB。

|case|BS|load|order|基线P50 µs|R7B completed credit q16 P50 µs|变化|
|---|---:|---|---|---:|---:|---:|
|case4|1|balanced|abba|195.581|284.746|+45.59%|
|case4|1|p99|abba|234.498|298.761|+27.40%|
|case4|448|balanced|abba|813.187|1362.323|+67.53%|
|case4|448|p99|abba|1213.057|1933.800|+59.42%|
|case4|1|balanced|baab|188.387|280.505|+48.90%|
|case4|1|p99|baab|227.855|293.934|+29.00%|
|case4|448|balanced|baab|801.501|1348.507|+68.25%|
|case4|448|p99|baab|1199.778|1931.269|+60.97%|
|case3|1|balanced|abba|166.689|252.555|+51.51%|
|case3|1|p99|abba|201.403|250.398|+24.33%|
|case3|448|balanced|abba|643.340|946.047|+47.05%|
|case3|448|p99|abba|996.201|1493.084|+49.88%|
|case3|1|balanced|baab|159.823|243.782|+52.53%|
|case3|1|p99|baab|194.226|239.383|+23.25%|
|case3|448|balanced|baab|622.506|927.297|+48.96%|
|case3|448|p99|baab|979.205|1467.043|+49.82%|

完成点16/16，边界8192，保留A5组320，失败/不完整证据0。**未按范式验收。** 同stream完整准备任务审计、StaticKernel适用关系、BS1 P99整数偏差、78点扫描和half producer等待trace尚待完成；不把CPU/编译或旧热缓存数据作为验收。


完整准备8192组、A5保留320组、96 Golden rank样本零误差。快速点：0改善、16退化。候选只来自R7B检查点，metadata/trace未混入本轮。


完整准备8192组、A5保留320组、96 Golden rank样本零误差。快速点：0改善、16退化。候选只来自R7B检查点，metadata/trace未混入本轮。
