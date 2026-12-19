# R9：按实际fragment初始化flags的冷缓存验证

候选源码见R9 active flags隔离检查点；按本次device Cursor只清实际Tile/Input/Act消费者flags和28 WorkerFlags，保留capacity地址布局及单次SyncAll；单AIV全K256/gather8，metadata/prefetch关闭。本目录记录同版本实际NPU输出，失败/回退同样保留。统计首Route到finalCombine真实span，每replay取16rank最大值，丢前三，ABBA/BAAB同类两arm合并10个样本P50。正数为回退，比较R4 gather8仅为跨会话同口径参考，当前各轮都与同场baseline直接AB。

|case|BS|load|order|基线P50 µs|R9 active flags single producer P50 µs|变化|
|---|---:|---|---|---:|---:|---:|
|case4|1|balanced|abba|197.370|249.190|+26.26%|
|case4|1|p99|abba|236.083|281.429|+19.21%|
|case4|448|balanced|abba|816.905|1071.086|+31.12%|
|case4|448|p99|abba|1213.841|1514.834|+24.80%|
|case4|1|balanced|baab|189.417|243.086|+28.33%|
|case4|1|p99|baab|228.291|272.630|+19.42%|
|case4|448|balanced|baab|801.780|1052.934|+31.32%|
|case4|448|p99|baab|1202.179|1503.017|+25.02%|
|case3|1|balanced|abba|168.166|226.127|+34.47%|
|case3|1|p99|abba|201.207|230.621|+14.62%|
|case3|448|balanced|abba|641.971|803.011|+25.09%|
|case3|448|p99|abba|996.168|1229.100|+23.38%|
|case3|1|balanced|baab|158.452|218.035|+37.60%|
|case3|1|p99|baab|192.250|224.056|+16.54%|
|case3|448|balanced|baab|625.053|784.180|+25.46%|
|case3|448|p99|baab|982.658|1220.749|+24.23%|

完成点16/16，边界8192，保留A5组320，失败/不完整证据0。**未按范式验收。** 同stream完整准备任务审计、StaticKernel适用关系、BS1 P99整数偏差、78点扫描和half producer等待trace尚待完成；不把CPU/编译或旧热缓存数据作为验收。


完整准备8192组、A5保留320组、96 Golden rank样本零误差。快速点：0改善、16退化。候选只来自R9检查点，metadata/trace/prefetch未混入本轮。
