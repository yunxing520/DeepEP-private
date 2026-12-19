# R17 分组并发冷缓存快测：serial

本轮A为串行基线，B为原19/9分组加AIC当前fragment就绪缓存。两个pair独立审计，不能跨轮混算。候选维持28 AIC及AIV0 K256/AIV1 SwiGLU/return、三slot L1、原SHMEM与flag协议，kernel唯一变化为AIC首次成功确认全部激活flags后复用当前fragment就绪状态，19/9核划分和AIV原流水不变，不混额外权重预取。dispatch单独执行，最终Combine baseline/prefetch2；计算反量化仍在被测调用内。只报告本轮真实Route→finalCombine跨度，16rank逐replay取最大值，舍弃前三，同类两arm合并10样本P50/P95。正数为回退。

|case|BS|load|order|基线P50 µs|R17就绪缓存 P50 µs|变化|
|---|---:|---|---|---:|---:|---:|
|case4|1|balanced|abba|187.420|189.339|+1.02%|
|case4|1|p99|abba|223.684|200.308|-10.45%|
|case4|448|balanced|abba|794.561|813.048|+2.33%|
|case4|448|p99|abba|1196.309|1234.420|+3.19%|
|case4|1|balanced|baab|187.693|190.699|+1.60%|
|case4|1|p99|baab|229.041|204.236|-10.83%|
|case4|448|balanced|baab|799.159|819.430|+2.54%|
|case4|448|p99|baab|1199.186|1233.565|+2.87%|
|case3|1|balanced|abba|157.728|162.019|+2.72%|
|case3|1|p99|abba|191.855|180.137|-6.11%|
|case3|448|balanced|abba|621.835|689.985|+10.96%|
|case3|448|p99|abba|976.240|993.361|+1.75%|
|case3|1|balanced|baab|157.016|162.776|+3.67%|
|case3|1|p99|baab|191.434|180.577|-5.67%|
|case3|448|balanced|baab|622.147|688.532|+10.67%|
|case3|448|p99|baab|974.250|997.714|+2.41%|

实际={'points': 16, 'golden': 96, 'profiler': 1024, 'rank_replay': 8192, 'preparation': 8192, 'a5': 320}，证据齐全=True，失败=0。**未按范式验收。** 在线revision、客户StaticKernel解释、P99整数离散和全78点尚待完成；CPU/编译/Golden不代替性能验收。原始日志、patch、标准字节保留；diff --check排除原件。
