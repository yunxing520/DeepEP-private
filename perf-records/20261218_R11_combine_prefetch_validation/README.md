# R11：串行URMA下SIMD4/四行预取Combine冷缓存验证

候选源码见R11 Combine隔离检查点；仅最终Combine改SIMD4 ordered BF16和四行MTE2预取，两个输出bank保留独立MTE3生命周期；计算/SHMEM UDMA/epoch路径与串行baseline一致。本目录记录同版本实际NPU输出，失败/回退同样保留。统计首Route到finalCombine真实span，每replay取16rank最大值，丢前三，ABBA/BAAB同类两arm合并10个样本P50。正数为回退，全部比较同场baseline；完整原始Combine task时长也单列，不能把局部task收益代替总算子收益。

|case|BS|load|order|基线P50 µs|R11 SIMD4/prefetch4 P50 µs|变化|
|---|---:|---|---|---:|---:|---:|
|case4|1|balanced|abba|197.034|196.061|-0.49%|
|case4|1|p99|abba|236.195|235.005|-0.50%|
|case4|448|balanced|abba|814.484|809.062|-0.67%|
|case4|448|p99|abba|1216.002|1205.462|-0.87%|
|case4|1|balanced|baab|188.605|189.019|+0.22%|
|case4|1|p99|baab|230.596|228.794|-0.78%|
|case4|448|balanced|baab|804.843|796.735|-1.01%|
|case4|448|p99|baab|1204.567|1198.524|-0.50%|
|case3|1|balanced|abba|167.750|167.267|-0.29%|
|case3|1|p99|abba|203.046|201.471|-0.78%|
|case3|448|balanced|abba|643.947|636.951|-1.09%|
|case3|448|p99|abba|992.903|987.505|-0.54%|
|case3|1|balanced|baab|158.947|160.713|+1.11%|
|case3|1|p99|baab|193.108|195.448|+1.21%|
|case3|448|balanced|baab|629.789|620.938|-1.41%|
|case3|448|p99|baab|981.187|975.005|-0.63%|

完成点16/16，边界8192，保留A5组320，失败/不完整证据0。**未按范式验收。** 同stream完整准备任务审计、StaticKernel适用关系、BS1 P99整数偏差、78点扫描尚待完成；不把CPU/编译或旧热缓存数据作为验收。


完整准备8192组、A5保留320组、96 Golden rank零误差。总跨度快速点13改善、3退化。

|case|BS|load|order|基线Combine µs|候选Combine µs|局部变化|
|---|---:|---|---|---:|---:|---:|
|case3|1|balanced|abba|6.098|6.618|+8.54%|
|case3|1|balanced|baab|6.083|6.527|+7.29%|
|case3|1|p99|abba|6.136|6.640|+8.21%|
|case3|1|p99|baab|6.017|6.562|+9.08%|
|case3|448|balanced|abba|33.444|26.809|-19.84%|
|case3|448|balanced|baab|33.523|26.798|-20.06%|
|case3|448|p99|abba|32.995|26.835|-18.67%|
|case3|448|p99|baab|33.066|26.958|-18.47%|
|case4|1|balanced|abba|6.406|6.063|-5.35%|
|case4|1|balanced|baab|6.526|6.172|-5.41%|
|case4|1|p99|abba|6.449|6.114|-5.20%|
|case4|1|p99|baab|6.431|6.146|-4.45%|
|case4|448|balanced|abba|35.189|28.495|-19.02%|
|case4|448|balanced|baab|34.950|28.515|-18.41%|
|case4|448|p99|abba|34.886|28.432|-18.50%|
|case4|448|p99|baab|34.971|28.474|-18.58%|


R11冻结为78点探索候选，首批case3/ABBA/BS1～8在05:06启动；本记录不含运行中的扫描结果。1024个rank/arm报告进一步核对ABBA/BAAB实际candidate选择及全部generated header SHA。BS448八点均改善，BS1三个回退点保留；生产默认内核仍未更改。扫描脚本包含设备等待在内的11:00截止，优先全78点两case的ABBA首方向，再补BAAB。
