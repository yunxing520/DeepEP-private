# 跨阶段并行专项状态

记录时间：2026-12-18T10:50:58.576780+08:00。任务截止：北京时间2026-12-18 11:00。

验证范围：用户2026-12-18补充允许每轮少量代表用例；优先BS1/448与均衡/P99；全78点为可选扩展检查，历史记录的full78待完成不再作为后续每轮门槛。

**未按范式验收。** 所有收益只表示已记录的同场对照，不能代替完整验收。原始代码、profiler、逐rank/replay、失败与标准快照由experiment-inventory.json映射到Git记录。

|重点|实现与证据|结论|
|---|---|---|
|跨阶段并行（最高优先级）|R3～R10做dispatch/展开/AIC/AIV及credit探索；R15～R21做GMM1/GMM2分核和投影调度；R22按本次稳定路由切plain28/cached17-11|有成功Golden与真实阶段trace；多轮回退保留，R22见下方同场测量|
|反量化论文与知识库|ep16-urma；MARLIN/QQQ/QServe；cannbot事件/异步/缓冲所有权；CostModel MIX条目1528fd9f4520|已用于设计；实际950PR_9579无匹配校准profile，不给理论时间预测|
|小Dispatch/Combine及通信|Ryan分支固定faca048f0c6dec0fb35f272541215cbdb790e546；SHMEM UDMA QP0 PUT/Quiet/对称地址；R8小Dispatch、R11 SIMD4/prefetch4 Combine|R8回退，R11局部收益与完整跨度分别记录，扫描不填补缺点|

实际并行诊断：R3独立trace的64个最后replay rank/负载分组均有dispatch WQE提交与权重展开的正交集；R16 plain/split分别记录3999808/3196528个原始事件，各640组保留rank/replay、4张BS448流水图。它们使用各rank自身时钟，scalar观测包含等待，不能当作engine利用率或速度对照。R17依据split中的重复ActFlag检查增加当前fragment成功就绪缓存，R18再调整17/11配额；全部首次依赖和原SHMEM生命周期保留。

R22独立实际MIX诊断：384/384 rank/replay，32256 worker选择，split/plain={'1': 256, '2': 128}。首次归档失败只补采集；未持久化的NPU返回码为unknown，不伪造成功码。诊断不作为性能数字。

R23首slot快速判定：已跟踪9份记录；只在稳定单调ends下首slot达到40%直接选择split，否则原完整扫描。关闭保持R22身份，其他数学和调度不变，均衡多两次读可能回退。R23 control同场基线为冻结R22完整扫描，具体NPU状态见r23_records/r23_probe/r23_pairs，未完成阶段不算测量。

R23补测serial计划仅case4、BS1/448、均衡/P99、ABBA/BAAB，共8个point/order；运行超时SIGTERM中止，仅完成2/8点，20项审计缺项，整轮证据不完整。其串行对照与R22旧串行库的二进制SHA和生成header SHA完全一致。与control各自使用同场对照，不把两轮P50相除。全78点不再作为每轮门槛。候选的P99变化与均衡回退分别呈现，不声明全部负载受益。

|round/pair|BS|load|已记录点/本轮范围|改善点|回退点|同场跨度变化范围|
|---|---:|---|---:|---:|---:|---|
|R18/serial|1|balanced|4/4|1|3|-1.22%～+3.79%|
|R18/serial|1|p99|4/4|4|0|-9.11%～-6.26%|
|R18/serial|448|balanced|4/4|1|3|-0.25%～+1.62%|
|R18/serial|448|p99|4/4|4|0|-8.25%～-6.56%|
|R22/serial|1|balanced|4/4|0|4|+12.22%～+16.62%|
|R22/serial|1|p99|4/4|0|4|+0.80%～+1.92%|
|R22/serial|448|balanced|4/4|0|4|+5.47%～+6.17%|
|R22/serial|448|p99|4/4|4|0|-5.16%～-3.54%|
|R23/control|1|balanced|0/4|0|0|未测|
|R23/control|1|p99|0/4|0|0|未测|
|R23/control|448|balanced|0/4|0|0|未测|
|R23/control|448|p99|0/4|0|0|未测|
|R23/control|1|balanced|4/4|1|3|-0.38%～+2.85%|
|R23/control|1|p99|4/4|4|0|-7.66%～-5.25%|
|R23/control|448|balanced|4/4|1|3|-1.92%～+0.53%|
|R23/control|448|p99|4/4|4|0|-7.22%～-1.13%|
|R23/serial|1|balanced|1/2|0|1|+12.81%～+12.81%|
|R23/serial|1|p99|1/2|1|0|-5.06%～-5.06%|
|R23/serial|448|balanced|0/2|0|0|未测|
|R23/serial|448|p99|0/2|0|0|未测|

R11扫描已归档96/624 point/order；逐点数据和缺点见scan78-r11目录。ABBA/BAAB分开，负载和case不混算。

A5独立复核直接使用原ClockAlign.read_iteration及原始时间戳：进入必须早于共同reference，放行不得早于reference，完成必须晚于放行。已归档过期失败用于负例；准备余量不改变保护条件。

正式生产默认仍为原基线0dd000fb。候选在隔离运行目录和Git记录中保留。当前报告不读取运行中日志，未归档测量不会被当作完成。

待验收：在线revision与上传快照的一致性；客户StaticKernel特定API解释；低BS P99整数离散偏差。上传快照SHA-256：04c7ed9866729a315335dd726a0076fe619cf3fc5325dd88111e63817aa8ef67。

R16新增的是已有trace的独立CPU复核：1280个rank/replay组，要求GMM1、SwiGLU、GMM2使用三个不同fragment；详情见figures/three-stage-scalar-audit.md。观测区间包含等待，不等同于三个engine同时忙、硬件利用率或新性能收益。
