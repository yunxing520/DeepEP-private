# 三项重点的落实证据

|用户重点|实现与验证|证据及边界|
|---|---|---|
|跨阶段并行，优先级最高|R3将dispatch协同发送与AIV0权重展开交叠；R15/R16将GMM1与GMM2分配给独立AIC组，AIV1按完整fragment推进SwiGLU和整行量化；R17缓存当前fragment成功就绪；R18调整17/11；R22/R23按本次稳定ends选择plain28或cached17/11|dispatch_overlap、stage_trace_summary、adaptive_serial_pair；trace是每rank自身的观测区间，不代表engine利用率。R22 BS448 P99改善与均衡回退均保留，R23结果由最终stage-pairs单独列出|
|参考反量化论文、cannbot与CostModel|MARLIN的加载/展开/矩阵流水；QQQ/W4A8及QServe的布局与整数计算原则；cannbot细粒度事件、缓冲存活、异步调度；37条CostModel知识库用于提出FIXPIPE、MIX负载与同步气泡假设|paper_originals、paper_implementation_map、knowledge_rules；保持Liquid256格式和INT32全K精度，CUDA论文速度不当作Ascend预测；950PR_9579没有匹配校准profile|
|SHMEM及小Dispatch/Combine|现有SHMEM UDMA QP0 PUT/Quiet和对称地址映射；Ryan perf/ep16-pure-mte-101us固定到faca048f0c6dec0fb35f272541215cbdb790e546；R8小Dispatch协作，R11 SIMD4与prefetch4 Combine|upstream_contract、upstream_tree；保留QP Quiet前源窗口生命周期。pure-MTE并非当前传输合同。R8回退保留，R11局部Combine和完整跨度分别记录，全扫描缺点不插值|

所有引用以index.json记录的文件SHA与Git commit复核，原始源码与性能数据在完整bundle的experiments/megamoe/perf-records/中。上传验收快照一致，但在线revision、客户StaticKernel特定API解释、低BS P99整数离散仍待完成，结论为“未按范式验收”。用户补充允许每轮少量代表用例，全78点覆盖为可选扩展，历史范围和缺项保留。

R3 现有最后一次replay的同rank scalar交集（µs）：

|case|负载|样本数|最小|P50|最大|
|---|---|---:|---:|---:|---:|
|case3|balanced|16|3.403|3.981|4.370|
|case3|p99|16|3.325|3.625|4.425|
|case4|balanced|16|4.326|5.652|6.693|
|case4|p99|16|3.986|4.588|5.643|

这只描述WQE提交与SIMD展开到V完成的观测交集，排除随后L1空槽等待；它既不是网络传输时间，也不是AIC/AIV利用率，不能由交集推出收益。R3的同场完整跨度仍是回退。逐rank原始量与source SHA见dispatch-observation.json。

R16三阶段复核见three_stage_scalar_audit.json：原始同rank/replay events分别要求GMM1、SwiGLU、GMM2使用三个不同fragment，记录观测交集与原始SHA；全部两阶段交集从原始记录重算。此为已有trace的CPU复核，不是新NPU测量，也不代表三个engine同时忙。
