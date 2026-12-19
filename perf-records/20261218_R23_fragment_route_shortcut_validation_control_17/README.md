# R23 route adaptive：control，AIC 17/11

本轮A为冻结R22完整扫描adaptive plain28/cached 17/11，B仅增加稳定单调ends下首slot的40%热点快速判定，未达阈值回到原R22完整扫描，数学与双分支调度字节不变。所有MIX worker独立读取当前稳定ends，64位total/max按5*max>=2*total判定；非空且最热slot占比至少40%执行原cached17/11，否则执行原plain28双Cursor。串行Matmul字节一致，split ready-cache保留，Projector仅一份UB、原数学不变；保留R17当前fragment成功就绪缓存。28总AIC、原K256权重、三L1槽、FIX发布、整行SwiGLU/quant、原flag分配与SHMEM不改。两个pair独立审计，配置core17仅说明split分支的配额，实际分支另看独立MIX诊断，不跨轮混算。dispatcher仍单独执行、最终Combine baseline/prefetch2；Route→finalCombine真实跨度逐replay取16rank最大，舍弃前三，同类两arm合并10样本P50/P95。正数为回退。

|case|BS|load|order|基线P50 µs|R23 adaptive P50 µs|变化|
|---|---:|---|---|---:|---:|---:|

实际={'points': 0, 'golden': 96, 'profiler': 0, 'rank_replay': 0, 'preparation': 0, 'a5': 0}，证据齐全=False，失败=6。**未按范式验收。** 在线revision、客户StaticKernel API解释、P99整数离散及full78未完成。原始profiler/逐rank样本、代码patch和标准原件保存；不以CPU/Golden代替性能验收。
