# R20 pooled AIV1：control，AIC 17/11

本轮A为同场R19 pooled quantum4 17/11，B为同17/11独立AIC/AIV0配28 AIV1共享projector。共享AIV1按单fragment执行activation n、return n−1及最终return；AIC/AIV0仍为batch4，当前/前一Fragment由原Cursor产生，两个phase均stride28、GMM2初次等全部min(rows,28) ActFlag；保留R17当前fragment成功就绪缓存。28总AIC、原K256权重、三L1槽、FIX发布、整行SwiGLU/quant、原flag分配与SHMEM不改。两个pair及两个core选择独立审计，不跨轮混算。dispatcher仍单独执行、最终Combine baseline/prefetch2；Route→finalCombine真实跨度逐replay取16rank最大，舍弃前三，同类两arm合并10样本P50/P95。正数为回退。

|case|BS|load|order|基线P50 µs|R20 quantum1 P50 µs|变化|
|---|---:|---|---|---:|---:|---:|
|case4|1|balanced|abba|228.995|197.443|-13.78%|
|case4|1|p99|abba|242.353|220.346|-9.08%|
|case4|448|balanced|abba|856.798|939.229|+9.62%|
|case4|448|p99|abba|1224.224|1379.071|+12.65%|
|case4|1|balanced|baab|224.481|198.354|-11.64%|
|case4|1|p99|baab|240.022|218.997|-8.76%|
|case4|448|balanced|baab|881.276|938.728|+6.52%|
|case4|448|p99|baab|1228.588|1377.269|+12.10%|
|case3|1|balanced|abba|194.230|175.215|-9.79%|
|case3|1|p99|abba|192.771|184.390|-4.35%|
|case3|448|balanced|abba|690.087|752.747|+9.08%|
|case3|448|p99|abba|1033.949|1105.744|+6.94%|
|case3|1|balanced|baab|194.267|176.550|-9.12%|
|case3|1|p99|baab|193.308|185.005|-4.29%|
|case3|448|balanced|baab|693.993|752.570|+8.44%|
|case3|448|p99|baab|998.562|1111.877|+11.35%|

实际={'points': 16, 'golden': 96, 'profiler': 1024, 'rank_replay': 8192, 'preparation': 8192, 'a5': 320}，证据齐全=True，失败=0。**未按范式验收。** 在线revision、客户StaticKernel API解释、P99整数离散及full78未完成。原始profiler/逐rank样本、代码patch和标准原件保存；不以CPU/Golden代替性能验收。
