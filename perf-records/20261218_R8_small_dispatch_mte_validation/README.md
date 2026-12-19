# R8：小batch dispatch SHMEM MTE冷缓存验证

候选源码见R8 small dispatch MTE隔离检查点；仅slots<=128将dispatch Q/scale走SHMEM peer-pointer MTE，8-row复用gather UB，整128-row逻辑packet完成后发布累计ready；大batch走URMA，metadata/prefetch关闭。本目录记录同版本实际NPU输出，失败/回退同样保留。统计首Route到finalCombine真实span，每replay取16rank最大值，丢前三，ABBA/BAAB同类两arm合并10个样本P50。正数为回退，比较R5C quantum16仅为跨会话同口径参考，当前各轮都与同场baseline直接AB。

|case|BS|load|order|基线P50 µs|R8 small dispatch MTE q16 P50 µs|变化|
|---|---:|---|---|---:|---:|---:|
|case4|1|balanced|abba|197.562|292.885|+48.25%|
|case4|1|p99|abba|236.672|303.807|+28.37%|
|case4|448|balanced|abba|816.814|1322.524|+61.91%|
|case4|448|p99|abba|1215.113|1905.825|+56.84%|
|case4|1|balanced|baab|188.403|283.981|+50.73%|
|case4|1|p99|baab|227.730|289.119|+26.96%|
|case4|448|balanced|baab|800.562|1304.592|+62.96%|
|case4|448|p99|baab|1204.142|1890.942|+57.04%|
|case3|1|balanced|abba|167.034|250.766|+50.13%|
|case3|1|p99|abba|200.069|250.287|+25.10%|
|case3|448|balanced|abba|643.012|951.321|+47.95%|
|case3|448|p99|abba|993.961|1498.350|+50.75%|
|case3|1|balanced|baab|157.973|239.786|+51.79%|
|case3|1|p99|baab|192.973|239.725|+24.23%|
|case3|448|balanced|baab|625.993|935.569|+49.45%|
|case3|448|p99|baab|978.178|1481.459|+51.45%|

完成点16/16，边界8192，保留A5组320，失败/不完整证据0。**未按范式验收。** 同stream完整准备任务审计、StaticKernel适用关系、BS1 P99整数偏差、78点扫描和half producer等待trace尚待完成；不把CPU/编译或旧热缓存数据作为验收。


完整准备8192组、A5保留320组、96 Golden rank样本零误差。快速点：0改善、16退化。候选只来自R8检查点，metadata/trace/prefetch未混入本轮。
