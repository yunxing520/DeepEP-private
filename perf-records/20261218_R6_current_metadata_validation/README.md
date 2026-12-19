# R6：当前quantum源码上的metadata MTE冷缓存验证

候选源码见c95ed7d9检查点；仅SHMEM peer-pointer counts/base/sequence MTE，gather8、单AIV全K256，bulk和return仍URMA；保留原握手与跨BS协议。本目录记录同版本实际NPU输出，失败/回退同样保留。统计首Route到finalCombine真实span，每replay取16rank最大值，丢前三，ABBA/BAAB同类两arm合并10个样本P50。正数为回退，比较R4仅为跨会话同口径参考，本轮与同场baseline直接AB。

|case|BS|load|order|基线P50 µs|R6 metadata P50 µs|变化|
|---|---:|---|---|---:|---:|---:|
|case4|1|balanced|abba|196.310|235.797|+20.11%|
|case4|1|p99|abba|234.220|264.877|+13.09%|
|case4|448|balanced|abba|815.123|1058.744|+29.89%|
|case4|448|p99|abba|1211.073|1503.429|+24.14%|
|case4|1|balanced|baab|188.195|227.208|+20.73%|
|case4|1|p99|baab|228.079|259.560|+13.80%|
|case4|448|balanced|baab|797.525|1044.184|+30.93%|
|case4|448|p99|baab|1197.388|1486.023|+24.11%|
|case3|1|balanced|abba|165.585|211.433|+27.69%|
|case3|1|p99|abba|199.048|218.928|+9.99%|
|case3|448|balanced|abba|637.286|798.251|+25.26%|
|case3|448|p99|abba|987.375|1233.530|+24.93%|
|case3|1|balanced|baab|157.144|205.000|+30.45%|
|case3|1|p99|baab|190.321|211.974|+11.38%|
|case3|448|balanced|baab|623.991|779.894|+24.98%|
|case3|448|p99|baab|976.507|1213.082|+24.23%|

完成点16/16，边界8192，保留A5组320，失败/不完整证据0。**未按范式验收。** 同stream完整准备任务审计、StaticKernel适用关系、BS1 P99整数偏差、78点扫描和half producer等待trace尚待完成；不把CPU/编译或旧热缓存数据作为验收。


完整准备8192组、A5保留320组、96 Golden rank样本零误差。快速点：0改善、16退化。
