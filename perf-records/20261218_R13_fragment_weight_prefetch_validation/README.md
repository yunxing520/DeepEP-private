# R13 权重预取冷缓存快测

本轮暂不采用。BS448均衡相对同场串行基线回退case3 4.48%～5.42%、case4 3.21%～3.77%；P99改善case3 2.81%～2.84%、case4 4.04%～4.74%，不能抵消均衡回退。BS1均衡回退5.41%～9.81%。本轮A为串行基线，B为fragment+预取组合，未加入plain fragment同场A，因此不能将相对串行的变化解释成预取的独立收益；R14已有独立同场batch4控制，下一轮继续分组并发。

候选维持28 AIC及AIV0 K256/AIV1 SwiGLU/return，四fragment及三slot L1不变，下一K256权重与metadata提前DMA，dispatch单独执行，最终Combine baseline/prefetch2；计算反量化仍在被测调用内。只报告本轮真实Route→finalCombine跨度，16rank逐replay取最大值，舍弃前三，同类两arm合并10样本P50/P95。正数为回退。

|case|BS|load|order|基线P50 µs|权重预取 P50 µs|变化|
|---|---:|---|---|---:|---:|---:|
|case4|1|balanced|abba|198.084|208.796|+5.41%|
|case4|1|p99|abba|238.112|232.733|-2.26%|
|case4|448|balanced|abba|818.995|845.323|+3.21%|
|case4|448|p99|abba|1216.096|1158.465|-4.74%|
|case4|1|balanced|baab|188.918|202.107|+6.98%|
|case4|1|p99|baab|231.144|230.344|-0.35%|
|case4|448|balanced|baab|807.929|838.356|+3.77%|
|case4|448|p99|baab|1207.594|1158.793|-4.04%|
|case3|1|balanced|abba|164.416|180.365|+9.70%|
|case3|1|p99|abba|196.046|195.108|-0.48%|
|case3|448|balanced|abba|632.428|666.731|+5.42%|
|case3|448|p99|abba|987.182|959.409|-2.81%|
|case3|1|balanced|baab|157.173|172.589|+9.81%|
|case3|1|p99|baab|189.178|190.602|+0.75%|
|case3|448|balanced|baab|625.371|653.371|+4.48%|
|case3|448|p99|baab|981.833|953.924|-2.84%|

实际={'points': 16, 'golden': 96, 'profiler': 1024, 'rank_replay': 8192, 'preparation': 8192, 'a5': 320}，证据齐全=True，失败=0。**未按范式验收。** 在线revision、客户StaticKernel解释、P99整数离散和全78点尚待完成；CPU/编译/Golden不代替性能验收。原始日志、patch、标准字节保留；diff --check排除原件。
