# R14 双fragment冷缓存快测：control

本轮A为同场batch4 plain fragment，B为batch2。两个pair独立审计，不能跨轮混算。候选维持28 AIC及AIV0 K256/AIV1 SwiGLU/return、三slot L1、原SHMEM与flag协议，唯一kernel变化为batch4→2，不混额外权重预取。dispatch单独执行，最终Combine baseline/prefetch2；计算反量化仍在被测调用内。只报告本轮真实Route→finalCombine跨度，16rank逐replay取最大值，舍弃前三，同类两arm合并10样本P50/P95。正数为回退。

|case|BS|load|order|基线P50 µs|双fragment P50 µs|变化|
|---|---:|---|---|---:|---:|---:|
|case4|1|balanced|abba|203.996|193.168|-5.31%|
|case4|1|p99|abba|225.035|211.862|-5.85%|
|case4|448|balanced|abba|830.409|816.172|-1.71%|
|case4|448|p99|abba|1147.197|1170.534|+2.03%|
|case4|1|balanced|baab|202.276|193.894|-4.14%|
|case4|1|p99|baab|224.731|211.113|-6.06%|
|case4|448|balanced|baab|828.997|813.967|-1.81%|
|case4|448|p99|baab|1153.643|1172.972|+1.68%|
|case3|1|balanced|abba|174.985|167.402|-4.33%|
|case3|1|p99|abba|192.587|185.551|-3.65%|
|case3|448|balanced|abba|662.468|654.527|-1.20%|
|case3|448|p99|abba|952.991|947.136|-0.61%|
|case3|1|balanced|baab|172.084|168.636|-2.00%|
|case3|1|p99|baab|191.583|184.721|-3.58%|
|case3|448|balanced|baab|659.216|652.832|-0.97%|
|case3|448|p99|baab|946.641|950.751|+0.43%|

实际={'points': 16, 'golden': 96, 'profiler': 1024, 'rank_replay': 8192, 'preparation': 8192, 'a5': 320}，证据齐全=True，失败=0。**未按范式验收。** 在线revision、客户StaticKernel解释、P99整数离散和全78点尚待完成；CPU/编译/Golden不代替性能验收。原始日志、patch、标准字节保留；diff --check排除原件。
