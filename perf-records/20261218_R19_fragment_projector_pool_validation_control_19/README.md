# R19 pooled AIV1：control，AIC 19/9

本轮A为同场cached 19/9独立projector组，B为同19/9独立AIC/AIV0配28 AIV1共享projector。共享AIV1仅按原plain双Cursor执行activation batch n、return batch n−1及最终return，两个phase均stride28、GMM2初次等全部min(rows,28) ActFlag；保留R17当前fragment成功就绪缓存。28总AIC、原K256权重、三L1槽、FIX发布、整行SwiGLU/quant、原flag分配与SHMEM不改。两个pair及两个core选择独立审计，不跨轮混算。dispatcher仍单独执行、最终Combine baseline/prefetch2；Route→finalCombine真实跨度逐replay取16rank最大，舍弃前三，同类两arm合并10样本P50/P95。正数为回退。

|case|BS|load|order|基线P50 µs|R19 pooled P50 µs|变化|
|---|---:|---|---|---:|---:|---:|
|case4|1|balanced|abba|192.919|223.904|+16.06%|
|case4|1|p99|abba|203.825|232.923|+14.28%|
|case4|448|balanced|abba|816.967|887.845|+8.68%|
|case4|448|p99|abba|1236.443|1274.773|+3.10%|
|case4|1|balanced|baab|190.716|223.803|+17.35%|
|case4|1|p99|baab|206.620|235.802|+14.12%|
|case4|448|balanced|baab|820.629|888.746|+8.30%|
|case4|448|p99|baab|1242.866|1237.226|-0.45%|
|case3|1|balanced|abba|163.558|191.422|+17.04%|
|case3|1|p99|abba|177.832|190.997|+7.40%|
|case3|448|balanced|abba|685.291|698.307|+1.90%|
|case3|448|p99|abba|996.933|1006.591|+0.97%|
|case3|1|balanced|baab|162.947|193.245|+18.59%|
|case3|1|p99|baab|174.957|187.116|+6.95%|

实际={'points': 14, 'golden': 96, 'profiler': 944, 'rank_replay': 7424, 'preparation': 7424, 'a5': 290}，证据齐全=False，失败=35。**未按范式验收。** 在线revision、客户StaticKernel API解释、P99整数离散及full78未完成。原始profiler/逐rank样本、代码patch和标准原件保存；不以CPU/Golden代替性能验收。
