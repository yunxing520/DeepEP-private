# R19 pooled AIV1：serial，AIC 17/11

本轮A为串行基线，B为同17/11独立AIC/AIV0配28 AIV1共享projector。共享AIV1仅按原plain双Cursor执行activation batch n、return batch n−1及最终return，两个phase均stride28、GMM2初次等全部min(rows,28) ActFlag；保留R17当前fragment成功就绪缓存。28总AIC、原K256权重、三L1槽、FIX发布、整行SwiGLU/quant、原flag分配与SHMEM不改。两个pair及两个core选择独立审计，不跨轮混算。dispatcher仍单独执行、最终Combine baseline/prefetch2；Route→finalCombine真实跨度逐replay取16rank最大，舍弃前三，同类两arm合并10样本P50/P95。正数为回退。

|case|BS|load|order|基线P50 µs|R19 pooled P50 µs|变化|
|---|---:|---|---|---:|---:|---:|
|case4|1|balanced|abba|191.095|224.292|+17.37%|
|case4|1|p99|abba|224.027|237.873|+6.18%|
|case4|448|balanced|abba|796.728|881.034|+10.58%|
|case4|448|p99|abba|1198.095|1233.458|+2.95%|
|case4|1|balanced|baab|188.427|227.283|+20.62%|
|case4|1|p99|baab|225.869|241.077|+6.73%|
|case4|448|balanced|baab|794.815|869.332|+9.38%|
|case4|448|p99|baab|1193.869|1232.219|+3.21%|
|case3|1|balanced|abba|158.019|193.579|+22.50%|
|case3|1|p99|abba|191.082|191.079|-0.00%|
|case3|448|balanced|abba|622.154|684.198|+9.97%|
|case3|448|p99|abba|978.109|993.322|+1.56%|
|case3|1|balanced|baab|157.959|194.814|+23.33%|
|case3|1|p99|baab|190.111|191.454|+0.71%|
|case3|448|balanced|baab|622.629|692.034|+11.15%|
|case3|448|p99|baab|976.278|989.764|+1.38%|

实际={'points': 16, 'golden': 96, 'profiler': 1024, 'rank_replay': 8192, 'preparation': 8192, 'a5': 320}，证据齐全=True，失败=0。**未按范式验收。** 在线revision、客户StaticKernel API解释、P99整数离散及full78未完成。原始profiler/逐rank样本、代码patch和标准原件保存；不以CPU/Golden代替性能验收。
