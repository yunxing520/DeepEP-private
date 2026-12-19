# R23 route adaptive：control，AIC 17/11

本轮A为冻结R22完整扫描adaptive plain28/cached 17/11，B仅增加稳定单调ends下首slot的40%热点快速判定，未达阈值回到原R22完整扫描，数学与双分支调度字节不变。所有MIX worker独立读取当前稳定ends，64位total/max按5*max>=2*total判定；非空且最热slot占比至少40%执行原cached17/11，否则执行原plain28双Cursor。串行Matmul字节一致，split ready-cache保留，Projector仅一份UB、原数学不变；保留R17当前fragment成功就绪缓存。28总AIC、原K256权重、三L1槽、FIX发布、整行SwiGLU/quant、原flag分配与SHMEM不改。两个pair独立审计，配置core17仅说明split分支的配额，实际分支另看独立MIX诊断，不跨轮混算。dispatcher仍单独执行、最终Combine baseline/prefetch2；Route→finalCombine真实跨度逐replay取16rank最大，舍弃前三，同类两arm合并10样本P50/P95。正数为回退。

|case|BS|load|order|基线P50 µs|R23 adaptive P50 µs|变化|
|---|---:|---|---|---:|---:|---:|
|case4|1|balanced|abba|262.358|262.656|+0.11%|
|case4|1|p99|abba|358.531|331.069|-7.66%|
|case4|448|balanced|abba|1077.187|1056.488|-1.92%|
|case4|448|p99|abba|1472.401|1366.030|-7.22%|
|case4|1|balanced|baab|260.995|268.445|+2.85%|
|case4|1|p99|baab|356.546|335.278|-5.96%|
|case4|448|balanced|baab|1060.569|1066.234|+0.53%|
|case4|448|p99|baab|1399.450|1379.182|-1.45%|
|case3|1|balanced|abba|237.871|236.969|-0.38%|
|case3|1|p99|abba|330.759|312.380|-5.56%|
|case3|448|balanced|abba|886.969|890.965|+0.45%|
|case3|448|p99|abba|1173.557|1160.334|-1.13%|
|case3|1|balanced|baab|237.743|238.023|+0.12%|
|case3|1|p99|baab|330.160|312.815|-5.25%|
|case3|448|balanced|baab|887.281|890.572|+0.37%|
|case3|448|p99|baab|1189.215|1171.209|-1.51%|

实际={'points': 16, 'golden': 96, 'profiler': 1024, 'rank_replay': 8192, 'preparation': 8192, 'a5': 320}，证据齐全=True，失败=0。**未按范式验收。** 在线revision、客户StaticKernel API解释、P99整数离散及full78未完成。原始profiler/逐rank样本、代码patch和标准原件保存；不以CPU/Golden代替性能验收。
