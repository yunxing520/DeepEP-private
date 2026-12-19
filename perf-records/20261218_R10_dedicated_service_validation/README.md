# R10：独立服务AIV与双producer的冷缓存验证

候选源码见R10 dedicated service隔离检查点；20个计算AIC及40个双K128 producer AIV，16个独立服务AIV执行dispatch/gather/SwiGLU/return，等待16个消费者flags；capacity*88布局及一次SyncAll保留，metadata/prefetch关闭。本目录记录同版本实际NPU输出，失败/回退同样保留。统计首Route到finalCombine真实span，每replay取16rank最大值，丢前三，ABBA/BAAB同类两arm合并10个样本P50。正数为回退，比较R4 gather8仅为跨会话同口径参考，当前各轮都与同场baseline直接AB。

|case|BS|load|order|基线P50 µs|R10 dedicated service 20/16 service P50 µs|变化|
|---|---:|---|---|---:|---:|---:|
|case4|1|balanced|abba|199.084|242.029|+21.57%|
|case4|1|p99|abba|235.676|264.515|+12.24%|
|case4|448|balanced|abba|819.061|1138.503|+39.00%|
|case4|448|p99|abba|1214.111|1654.186|+36.25%|
|case4|1|balanced|baab|189.819|236.649|+24.67%|
|case4|1|p99|baab|228.305|258.072|+13.04%|
|case4|448|balanced|baab|801.952|1124.742|+40.25%|
|case4|448|p99|baab|1201.002|1665.005|+38.63%|
|case3|1|balanced|abba|168.169|216.721|+28.87%|
|case3|1|p99|abba|198.620|225.073|+13.32%|
|case3|448|balanced|abba|641.363|989.816|+54.33%|
|case3|448|p99|abba|990.906|1376.435|+38.91%|
|case3|1|balanced|baab|157.551|208.774|+32.51%|
|case3|1|p99|baab|193.198|217.625|+12.64%|
|case3|448|balanced|baab|626.827|972.505|+55.15%|
|case3|448|p99|baab|981.665|1374.774|+40.05%|

完成点16/16，边界8192，保留A5组320，失败/不完整证据0。**未按范式验收。** 同stream完整准备任务审计、StaticKernel适用关系、BS1 P99整数偏差、78点扫描和half producer等待trace尚待完成；不把CPU/编译或旧热缓存数据作为验收。


完整准备8192组、A5保留320组、96 Golden rank样本零误差。快速点：0改善、16退化。候选只来自R10检查点，metadata/trace/prefetch未混入本轮。
