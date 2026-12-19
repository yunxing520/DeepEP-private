# R15 分组并发冷缓存快测：serial

本轮A为串行基线，B为batch4的19/9分组并发。两个pair独立审计，不能跨轮混算。候选维持28 AIC及AIV0 K256/AIV1 SwiGLU/return、三slot L1、原SHMEM与flag协议，kernel变化为AIC及对应AIV按GMM1 19核/GMM2 9核划分并独立推进，不混额外权重预取。dispatch单独执行，最终Combine baseline/prefetch2；计算反量化仍在被测调用内。只报告本轮真实Route→finalCombine跨度，16rank逐replay取最大值，舍弃前三，同类两arm合并10样本P50/P95。正数为回退。

|case|BS|load|order|基线P50 µs|分组并发 P50 µs|变化|
|---|---:|---|---|---:|---:|---:|
|case4|1|balanced|abba|190.909|192.558|+0.86%|
|case4|1|p99|abba|227.052|203.219|-10.50%|
|case4|448|balanced|abba|798.743|850.189|+6.44%|
|case4|448|p99|abba|1200.316|1269.169|+5.74%|
|case4|1|balanced|baab|190.725|192.847|+1.11%|
|case4|1|p99|baab|229.702|206.759|-9.99%|
|case4|448|balanced|baab|803.014|851.939|+6.09%|
|case4|448|p99|baab|1202.358|1276.708|+6.18%|
|case3|1|balanced|abba|158.080|162.685|+2.91%|
|case3|1|p99|abba|190.097|180.567|-5.01%|
|case3|448|balanced|abba|624.284|716.104|+14.71%|
|case3|448|p99|abba|974.419|1037.168|+6.44%|
|case3|1|balanced|baab|158.322|164.872|+4.14%|
|case3|1|p99|baab|192.964|182.863|-5.23%|
|case3|448|balanced|baab|626.085|721.467|+15.23%|
|case3|448|p99|baab|979.587|1053.111|+7.51%|

实际={'points': 16, 'golden': 96, 'profiler': 1024, 'rank_replay': 8192, 'preparation': 8192, 'a5': 320}，证据齐全=True，失败=0。**未按范式验收。** 在线revision、客户StaticKernel解释、P99整数离散和全78点尚待完成；CPU/编译/Golden不代替性能验收。原始日志、patch、标准字节保留；diff --check排除原件。
