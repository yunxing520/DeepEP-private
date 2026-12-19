# R22 route adaptive：serial，AIC 17/11

本轮A为串行基线，B为依据当前稳定ends在plain28与cached17/11间切换。所有MIX worker独立读取当前稳定ends，64位total/max按5*max>=2*total判定；非空且最热slot占比至少40%执行原cached17/11，否则执行原plain28双Cursor。串行Matmul字节一致，split ready-cache保留，Projector仅一份UB、原数学不变；保留R17当前fragment成功就绪缓存。28总AIC、原K256权重、三L1槽、FIX发布、整行SwiGLU/quant、原flag分配与SHMEM不改。两个pair独立审计，配置core17仅说明split分支的配额，实际分支另看独立MIX诊断，不跨轮混算。dispatcher仍单独执行、最终Combine baseline/prefetch2；Route→finalCombine真实跨度逐replay取16rank最大，舍弃前三，同类两arm合并10样本P50/P95。正数为回退。

|case|BS|load|order|基线P50 µs|R22 adaptive P50 µs|变化|
|---|---:|---|---|---:|---:|---:|
|case4|1|balanced|abba|231.775|260.106|+12.22%|
|case4|1|p99|abba|351.138|355.336|+1.20%|
|case4|448|balanced|abba|1002.674|1061.445|+5.86%|
|case4|448|p99|abba|1450.056|1398.753|-3.54%|
|case4|1|balanced|baab|233.750|268.836|+15.01%|
|case4|1|p99|baab|362.413|365.303|+0.80%|
|case4|448|balanced|baab|1010.882|1066.145|+5.47%|
|case4|448|p99|baab|1456.848|1405.253|-3.54%|
|case3|1|balanced|abba|204.197|235.901|+15.53%|
|case3|1|p99|abba|316.343|321.000|+1.47%|
|case3|448|balanced|abba|825.927|876.861|+6.17%|
|case3|448|p99|abba|1227.229|1166.219|-4.97%|
|case3|1|balanced|baab|203.601|237.446|+16.62%|
|case3|1|p99|baab|322.830|329.038|+1.92%|
|case3|448|balanced|baab|835.138|884.537|+5.92%|
|case3|448|p99|baab|1241.597|1177.536|-5.16%|

实际={'points': 16, 'golden': 96, 'profiler': 1024, 'rank_replay': 8192, 'preparation': 8192, 'a5': 320}，证据齐全=True，失败=0。**未按范式验收。** 在线revision、客户StaticKernel API解释、P99整数离散及full78未完成。原始profiler/逐rank样本、代码patch和标准原件保存；不以CPU/Golden代替性能验收。
