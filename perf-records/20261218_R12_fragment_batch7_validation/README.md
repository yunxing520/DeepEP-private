# R12 七fragment冷缓存快测

候选维持28 AIC及AIV0 K256/AIV1 SwiGLU/return，batch4→7，dispatch单独执行，最终Combine baseline/prefetch2；计算反量化仍在被测调用内。只报告本轮真实Route→finalCombine跨度，16rank逐replay取最大值，舍弃前三，同类两arm合并10样本P50/P95。正数为回退。

|case|BS|load|order|基线P50 µs|七fragment P50 µs|变化|
|---|---:|---|---|---:|---:|---:|
|case4|1|balanced|abba|196.517|218.432|+11.15%|
|case4|1|p99|abba|238.568|233.290|-2.21%|
|case4|448|balanced|abba|822.694|900.316|+9.44%|
|case4|448|p99|abba|1220.732|1218.931|-0.15%|
|case4|1|balanced|baab|188.767|211.365|+11.97%|
|case4|1|p99|baab|229.507|225.092|-1.92%|
|case4|448|balanced|baab|800.939|885.013|+10.50%|
|case4|448|p99|baab|1201.237|1208.274|+0.59%|
|case3|1|balanced|abba|165.840|188.804|+13.85%|
|case3|1|p99|abba|199.665|212.269|+6.31%|
|case3|448|balanced|abba|642.882|681.173|+5.96%|
|case3|448|p99|abba|993.824|980.295|-1.36%|
|case3|1|balanced|baab|157.700|179.957|+14.11%|
|case3|1|p99|baab|191.787|202.571|+5.62%|
|case3|448|balanced|baab|626.034|668.153|+6.73%|
|case3|448|p99|baab|980.293|978.886|-0.14%|

实际={'points': 16, 'golden': 96, 'profiler': 1024, 'rank_replay': 8192, 'preparation': 8192, 'a5': 320}，证据齐全=True，失败=0。**未按范式验收。** 在线revision、客户StaticKernel解释、P99整数离散和全78点尚待完成；CPU/编译/Golden不代替性能验收。原始日志、patch、标准字节保留；diff --check排除原件。
