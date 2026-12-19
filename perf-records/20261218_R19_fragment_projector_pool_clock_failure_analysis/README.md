# R19 core19公共A5 deadline失败分析

原轮保留14/16点、944/1024 profiler和全部35审计失败，c6bb8f32已推送。16个rank的实际traceback包含同一组16rank时钟样本；每rank均已记录operator完成，但进入SleepClock时已晚于公共reference 717362.876～758693.278µs，故违反原entered+offset<reference<=released+offset条件。原release对齐偏差41330.402µs不使已过期deadline变为合格，不采用该组性能数据。

R21隔离CPU编译日志创建/最后写入窗口={'compile_log_created': '2026-12-18T08:18:36.527309+08:00', 'compile_log_last_write': '2026-12-18T08:20:58.998431+08:00', 'evidence': 'filesystem log timestamps; concurrency only, no causal CPU/resource measurement'}；与本轮最后case3 BAAB阶段时间重叠，仅说明并发，不证明CPU编译是原因。后续设备性能测量期间不另启动remote bisheng编译，保持原A5 guard，不放宽验收、不重跑已完成点。Golden不代替性能验收。

本记录只分析既有原始证据，没有新NPU执行或候选算法修改。所有clock原样本、原tracebacks、原候选patch、日志与分析脚本保存。**未按范式验收。** 原轮缺两点，在线revision/客户StaticKernel/P99整数/full78仍待完成。
