# R15 分组并发冷缓存快测：control

本轮A为同场batch4 plain fragment，B为batch4的19/9分组并发。两个pair独立审计，不能跨轮混算。候选维持28 AIC及AIV0 K256/AIV1 SwiGLU/return、三slot L1、原SHMEM与flag协议，kernel变化为AIC及对应AIV按GMM1 19核/GMM2 9核划分并独立推进，不混额外权重预取。dispatch单独执行，最终Combine baseline/prefetch2；计算反量化仍在被测调用内。只报告本轮真实Route→finalCombine跨度，16rank逐replay取最大值，舍弃前三，同类两arm合并10样本P50/P95。正数为回退。

|case|BS|load|order|基线P50 µs|分组并发 P50 µs|变化|
|---|---:|---|---|---:|---:|---:|
|case4|1|balanced|abba|203.332|189.888|-6.61%|
|case4|1|p99|abba|224.239|205.477|-8.37%|
|case4|448|balanced|abba|831.995|855.960|+2.88%|
|case4|448|p99|abba|1146.829|1269.856|+10.73%|
|case4|1|balanced|baab|201.774|193.625|-4.04%|
|case4|1|p99|baab|221.904|204.647|-7.78%|
|case4|448|balanced|baab|828.590|848.831|+2.44%|
|case4|448|p99|baab|1149.799|1268.473|+10.32%|
|case3|1|balanced|abba|174.077|161.404|-7.28%|
|case3|1|p99|abba|189.394|177.301|-6.39%|
|case3|448|balanced|abba|657.365|710.731|+8.12%|
|case3|448|p99|abba|956.861|1043.965|+9.10%|
|case3|1|balanced|baab|173.424|164.296|-5.26%|
|case3|1|p99|baab|190.919|179.200|-6.14%|
|case3|448|balanced|baab|656.895|712.735|+8.50%|
|case3|448|p99|baab|940.965|1037.414|+10.25%|

实际={'points': 16, 'golden': 96, 'profiler': 1024, 'rank_replay': 8192, 'preparation': 8192, 'a5': 320}，证据齐全=True，失败=0。**未按范式验收。** 在线revision、客户StaticKernel解释、P99整数离散和全78点尚待完成；CPU/编译/Golden不代替性能验收。原始日志、patch、标准字节保留；diff --check排除原件。
