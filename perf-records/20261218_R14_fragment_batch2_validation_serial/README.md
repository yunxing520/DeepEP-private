# R14 双fragment冷缓存快测：serial

本轮A为串行基线，B为batch2。两个pair独立审计，不能跨轮混算。候选维持28 AIC及AIV0 K256/AIV1 SwiGLU/return、三slot L1、原SHMEM与flag协议，唯一kernel变化为batch4→2，不混额外权重预取。dispatch单独执行，最终Combine baseline/prefetch2；计算反量化仍在被测调用内。只报告本轮真实Route→finalCombine跨度，16rank逐replay取最大值，舍弃前三，同类两arm合并10样本P50/P95。正数为回退。

|case|BS|load|order|基线P50 µs|双fragment P50 µs|变化|
|---|---:|---|---|---:|---:|---:|
|case4|1|balanced|abba|190.099|191.621|+0.80%|
|case4|1|p99|abba|225.073|209.952|-6.72%|
|case4|448|balanced|abba|801.638|813.289|+1.45%|
|case4|448|p99|abba|1200.675|1171.100|-2.46%|
|case4|1|balanced|baab|189.982|195.564|+2.94%|
|case4|1|p99|baab|227.267|213.944|-5.86%|
|case4|448|balanced|baab|802.061|814.550|+1.56%|
|case4|448|p99|baab|1200.597|1170.153|-2.54%|
|case3|1|balanced|abba|158.384|163.859|+3.46%|
|case3|1|p99|abba|188.971|183.316|-2.99%|
|case3|448|balanced|abba|619.302|647.308|+4.52%|
|case3|448|p99|abba|972.493|941.025|-3.24%|
|case3|1|balanced|baab|157.219|167.606|+6.61%|
|case3|1|p99|baab|190.032|184.642|-2.84%|
|case3|448|balanced|baab|622.886|651.361|+4.57%|
|case3|448|p99|baab|976.487|947.658|-2.95%|

实际={'points': 16, 'golden': 96, 'profiler': 1024, 'rank_replay': 8192, 'preparation': 8192, 'a5': 320}，证据齐全=True，失败=0。**未按范式验收。** 在线revision、客户StaticKernel解释、P99整数离散和全78点尚待完成；CPU/编译/Golden不代替性能验收。原始日志、patch、标准字节保留；diff --check排除原件。
