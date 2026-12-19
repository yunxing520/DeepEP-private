# R18 17/11分组冷缓存快测：control

本轮A为同场R17 cached 19/9分组fragment，B为cached 17/11分组。两个pair独立审计，不能跨轮混算。候选维持28 AIC及AIV0 K256/AIV1 SwiGLU/return、三slot L1、原SHMEM与flag协议，相对cached 19/9仅将两constexpr分组常量改为17/11，保留AIC当前fragment就绪缓存；实际symbolic AIC/AIV任务与行归属随组数改变，不混额外权重预取。dispatch单独执行，最终Combine baseline/prefetch2；计算反量化仍在被测调用内。只报告本轮真实Route→finalCombine跨度，16rank逐replay取最大值，舍弃前三，同类两arm合并10样本P50/P95。正数为回退。

|case|BS|load|order|基线P50 µs|R18 17/11 P50 µs|变化|
|---|---:|---|---|---:|---:|---:|
|case4|1|balanced|abba|192.608|189.728|-1.50%|
|case4|1|p99|abba|203.773|207.302|+1.73%|
|case4|448|balanced|abba|815.574|801.043|-1.78%|
|case4|448|p99|abba|1240.056|1117.693|-9.87%|
|case4|1|balanced|baab|190.839|190.685|-0.08%|
|case4|1|p99|baab|204.363|206.258|+0.93%|
|case4|448|balanced|baab|817.232|801.941|-1.87%|
|case4|448|p99|baab|1234.159|1120.927|-9.17%|
|case3|1|balanced|abba|164.815|161.856|-1.80%|
|case3|1|p99|abba|180.251|176.565|-2.05%|
|case3|448|balanced|abba|685.060|634.225|-7.42%|
|case3|448|p99|abba|1004.573|898.808|-10.53%|
|case3|1|balanced|baab|162.443|162.703|+0.16%|
|case3|1|p99|baab|180.363|177.997|-1.31%|
|case3|448|balanced|baab|686.305|633.846|-7.64%|
|case3|448|p99|baab|1006.877|901.469|-10.47%|

实际={'points': 16, 'golden': 96, 'profiler': 1024, 'rank_replay': 8192, 'preparation': 8192, 'a5': 320}，证据齐全=True，失败=0。**未按范式验收。** 在线revision、客户StaticKernel解释、P99整数离散和全78点尚待完成；CPU/编译/Golden不代替性能验收。原始日志、patch、标准字节保留；diff --check排除原件。
