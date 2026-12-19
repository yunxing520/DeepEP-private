# R21 independent AIV1 14/14：control，AIC 17/11

本轮A为同场cached 17/11独立projector组，B为同17/11独立AIC/AIV0配14/14 AIV1独立projector。14个AIV1执行全部activation、另外14个执行全部return，各自原Cursor独立推进，两个phase均stride14、GMM2初次等全部min(rows,14) ActFlag；保留R17当前fragment成功就绪缓存。28总AIC、原K256权重、三L1槽、FIX发布、整行SwiGLU/quant、原flag分配与SHMEM不改。两个pair及两个core选择独立审计，不跨轮混算。dispatcher仍单独执行、最终Combine baseline/prefetch2；Route→finalCombine真实跨度逐replay取16rank最大，舍弃前三，同类两arm合并10样本P50/P95。正数为回退。

|case|BS|load|order|基线P50 µs|R21 AIV1 14/14 P50 µs|变化|
|---|---:|---|---|---:|---:|---:|
|case4|1|balanced|abba|191.394|189.906|-0.78%|
|case4|1|p99|abba|209.327|208.354|-0.46%|
|case4|448|balanced|abba|800.353|798.777|-0.20%|

实际={'points': 3, 'golden': 96, 'profiler': 256, 'rank_replay': 1920, 'preparation': 1920, 'a5': 75}，证据齐全=False，失败=35。**未按范式验收。** 在线revision、客户StaticKernel API解释、P99整数离散及full78未完成。原始profiler/逐rank样本、代码patch和标准原件保存；不以CPU/Golden代替性能验收。
