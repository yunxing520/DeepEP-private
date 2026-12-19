# R5C quantum4：双AIV半K128调度粒度冷缓存验证

源代码和方法见0dd000fb检查点；本轮WeightStep最多推进4个group，每个新fragment/phase仍保留全部就绪检查。本目录记录同版本实际NPU输出，失败/回退同样保留。统计首Route到finalCombine真实span，每replay取16rank最大值，丢前三，ABBA/BAAB同类两arm合并10个样本P50。正数为回退，比较R5B仅为跨会话同口径参考。

|case|BS|load|order|基线P50 µs|R5C q4 P50 µs|变化|
|---|---:|---|---|---:|---:|---:|
|case4|1|balanced|abba|189.701|272.548|+43.67%|
|case4|1|p99|abba|227.690|283.418|+24.48%|
|case4|448|balanced|abba|801.376|1326.207|+65.49%|
|case4|448|p99|abba|1200.570|1887.508|+57.22%|
|case4|1|balanced|baab|189.947|270.930|+42.63%|
|case4|1|p99|baab|231.369|287.483|+24.25%|
|case4|448|balanced|baab|803.560|1329.562|+65.46%|
|case4|448|p99|baab|1202.627|1896.838|+57.72%|
|case3|1|balanced|abba|158.595|239.436|+50.97%|
|case3|1|p99|abba|192.477|237.255|+23.26%|
|case3|448|balanced|abba|625.587|918.250|+46.78%|
|case3|448|p99|abba|979.385|1461.852|+49.26%|
|case3|1|balanced|baab|158.183|242.286|+53.17%|
|case3|1|p99|baab|194.348|241.189|+24.10%|
|case3|448|balanced|baab|627.886|916.750|+46.01%|
|case3|448|p99|baab|981.565|1457.725|+48.51%|

完成点16/16，边界8192，保留A5组320，失败/不完整证据0。**未按范式验收。** 同stream完整准备任务审计、StaticKernel适用关系、BS1 P99整数偏差、78点扫描和half producer等待trace尚待完成；不把CPU/编译或旧热缓存数据作为验收。


完整准备流程审计8192组、A5保留320组，max skew 0.001µs。96 Golden逐rank样本零误差。快速点：0改善、16退化；source=0dd000fb，仅HALF_QUANTUM=4，不混入其他候选。跨会话R5B比较仅供同口径参考，不是直接R5B/R5C AB。完整原始console另存gzip，避免Git文本归一化。
