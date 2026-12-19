# R19 pooled AIV1：control，AIC 17/11

本轮A为同场cached 17/11独立projector组，B为同17/11独立AIC/AIV0配28 AIV1共享projector。共享AIV1仅按原plain双Cursor执行activation batch n、return batch n−1及最终return，两个phase均stride28、GMM2初次等全部min(rows,28) ActFlag；保留R17当前fragment成功就绪缓存。28总AIC、原K256权重、三L1槽、FIX发布、整行SwiGLU/quant、原flag分配与SHMEM不改。两个pair及两个core选择独立审计，不跨轮混算。dispatcher仍单独执行、最终Combine baseline/prefetch2；Route→finalCombine真实跨度逐replay取16rank最大，舍弃前三，同类两arm合并10样本P50/P95。正数为回退。

|case|BS|load|order|基线P50 µs|R19 pooled P50 µs|变化|
|---|---:|---|---|---:|---:|---:|
|case4|1|balanced|abba|192.396|224.099|+16.48%|
|case4|1|p99|abba|205.842|240.334|+16.76%|
|case4|448|balanced|abba|797.560|873.082|+9.47%|
|case4|448|p99|abba|1113.813|1236.460|+11.01%|
|case4|1|balanced|baab|189.176|227.367|+20.19%|
|case4|1|p99|baab|207.799|242.637|+16.77%|
|case4|448|balanced|baab|801.793|890.584|+11.07%|
|case4|448|p99|baab|1122.274|1249.998|+11.38%|
|case3|1|balanced|abba|161.638|194.817|+20.53%|
|case3|1|p99|abba|177.903|191.810|+7.82%|
|case3|448|balanced|abba|636.468|693.677|+8.99%|
|case3|448|p99|abba|898.056|997.173|+11.04%|
|case3|1|balanced|baab|162.226|195.374|+20.43%|
|case3|1|p99|baab|179.745|195.797|+8.93%|
|case3|448|balanced|baab|640.042|693.357|+8.33%|
|case3|448|p99|baab|904.580|1014.026|+12.10%|

实际={'points': 16, 'golden': 96, 'profiler': 1024, 'rank_replay': 8192, 'preparation': 8192, 'a5': 320}，证据齐全=True，失败=0。**未按范式验收。** 在线revision、客户StaticKernel API解释、P99整数离散及full78未完成。原始profiler/逐rank样本、代码patch和标准原件保存；不以CPU/Golden代替性能验收。
