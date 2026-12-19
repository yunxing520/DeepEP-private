# R5C quantum16：双AIV半K128调度粒度冷缓存验证

源代码和方法见0dd000fb检查点；本轮WeightStep最多推进16个group，每个新fragment/phase仍保留全部就绪检查。本目录记录同版本实际NPU输出，失败/回退同样保留。统计首Route到finalCombine真实span，每replay取16rank最大值，丢前三，ABBA/BAAB同类两arm合并10个样本P50。正数为回退，比较R5B仅为跨会话同口径参考。

|case|BS|load|order|基线P50 µs|R5C q16 P50 µs|变化|
|---|---:|---|---|---:|---:|---:|
|case4|1|balanced|abba|196.356|291.630|+48.52%|
|case4|1|p99|abba|232.991|304.642|+30.75%|
|case4|448|balanced|abba|816.454|1322.097|+61.93%|
|case4|448|p99|abba|1215.013|1909.753|+57.18%|
|case4|1|balanced|baab|188.318|284.956|+51.32%|
|case4|1|p99|baab|227.678|297.384|+30.62%|
|case4|448|balanced|baab|803.105|1308.495|+62.93%|
|case4|448|p99|baab|1200.091|1888.173|+57.34%|
|case3|1|balanced|abba|166.134|250.572|+50.82%|
|case3|1|p99|abba|201.706|252.140|+25.00%|
|case3|448|balanced|abba|643.699|949.812|+47.56%|
|case3|448|p99|abba|993.673|1492.408|+50.19%|
|case3|1|balanced|baab|157.281|241.464|+53.52%|
|case3|1|p99|baab|191.635|243.133|+26.87%|
|case3|448|balanced|baab|621.988|929.922|+49.51%|
|case3|448|p99|baab|974.918|1482.388|+52.05%|

完成点16/16，边界8192，保留A5组320，失败/不完整证据0。**未按范式验收。** 同stream完整准备任务审计、StaticKernel适用关系、BS1 P99整数偏差、78点扫描和half producer等待trace尚待完成；不把CPU/编译或旧热缓存数据作为验收。


完整准备流程审计8192组、A5保留320组，max skew 0.001µs。96 Golden逐rank样本零误差。快速点：0改善、16退化；source=0dd000fb，仅HALF_QUANTUM=16，不混入其他候选。跨会话R5B比较仅供同口径参考，不是直接R5B/R5C AB。完整原始console另存gzip，避免Git文本归一化。
