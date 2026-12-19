# R18 17/11分组冷缓存快测：serial

本轮A为串行基线，B为cached 17/11分组。两个pair独立审计，不能跨轮混算。候选维持28 AIC及AIV0 K256/AIV1 SwiGLU/return、三slot L1、原SHMEM与flag协议，相对cached 19/9仅将两constexpr分组常量改为17/11，保留AIC当前fragment就绪缓存；实际symbolic AIC/AIV任务与行归属随组数改变，不混额外权重预取。dispatch单独执行，最终Combine baseline/prefetch2；计算反量化仍在被测调用内。只报告本轮真实Route→finalCombine跨度，16rank逐replay取最大值，舍弃前三，同类两arm合并10样本P50/P95。正数为回退。

|case|BS|load|order|基线P50 µs|R18 17/11 P50 µs|变化|
|---|---:|---|---|---:|---:|---:|
|case4|1|balanced|abba|191.355|189.016|-1.22%|
|case4|1|p99|abba|226.904|206.240|-9.11%|
|case4|448|balanced|abba|801.023|799.052|-0.25%|
|case4|448|p99|abba|1198.755|1116.127|-6.89%|
|case4|1|balanced|baab|190.925|193.500|+1.35%|
|case4|1|p99|baab|229.120|210.519|-8.12%|
|case4|448|balanced|baab|802.491|805.322|+0.35%|
|case4|448|p99|baab|1202.187|1123.271|-6.56%|
|case3|1|balanced|abba|157.906|161.072|+2.01%|
|case3|1|p99|abba|189.897|176.440|-7.09%|
|case3|448|balanced|abba|623.399|633.081|+1.55%|
|case3|448|p99|abba|977.296|896.637|-8.25%|
|case3|1|balanced|baab|157.810|163.788|+3.79%|
|case3|1|p99|baab|190.076|178.182|-6.26%|
|case3|448|balanced|baab|622.529|632.598|+1.62%|
|case3|448|p99|baab|971.788|898.563|-7.54%|

实际={'points': 16, 'golden': 96, 'profiler': 1024, 'rank_replay': 8192, 'preparation': 8192, 'a5': 320}，证据齐全=True，失败=0。**未按范式验收。** 在线revision、客户StaticKernel解释、P99整数离散和全78点尚待完成；CPU/编译/Golden不代替性能验收。原始日志、patch、标准字节保留；diff --check排除原件。
