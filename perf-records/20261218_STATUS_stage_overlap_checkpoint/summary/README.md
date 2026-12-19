# 跨阶段并行专项状态

记录时间：2026-12-18T09:25:35.012640+08:00。任务截止：北京时间2026-12-18 11:00。

**未按范式验收。** 所有收益只表示已记录的同场对照，不能代替完整验收。原始代码、profiler、逐rank/replay、失败与标准快照由experiment-inventory.json映射到Git记录。

|重点|实现与证据|结论|
|---|---|---|
|跨阶段并行（最高优先级）|R3～R10做dispatch/展开/AIC/AIV及credit探索；R15～R21做GMM1/GMM2分核和投影调度；R22按本次稳定路由切plain28/cached17-11|有成功Golden与真实阶段trace；多轮回退保留，R22见下方同场测量|
|反量化论文与知识库|ep16-urma；MARLIN/QQQ/QServe；cannbot事件/异步/缓冲所有权；CostModel MIX条目1528fd9f4520|已用于设计；实际950PR_9579无匹配校准profile，不给理论时间预测|
|小Dispatch/Combine及通信|Ryan分支固定faca048f0c6dec0fb35f272541215cbdb790e546；SHMEM UDMA QP0 PUT/Quiet/对称地址；R8小Dispatch、R11 SIMD4/prefetch4 Combine|R8回退，R11局部收益与完整跨度分别记录，扫描不填补缺点|

R22独立实际MIX诊断：384/384 rank/replay，32256 worker选择，split/plain={'1': 256, '2': 128}。首次归档失败只补采集；未持久化的NPU返回码为unknown，不伪造成功码。诊断不作为性能数字。

|round|BS|load|完整点/4|改善点|回退点|同场跨度变化范围|
|---|---:|---|---:|---:|---:|---|
|R18|1|balanced|4/4|1|3|-1.22%～+3.79%|
|R18|1|p99|4/4|4|0|-9.11%～-6.26%|
|R18|448|balanced|4/4|1|3|-0.25%～+1.62%|
|R18|448|p99|4/4|4|0|-8.25%～-6.56%|

R11扫描已归档96/624 point/order；逐点数据和缺点见scan78-r11目录。ABBA/BAAB分开，负载和case不混算。

A5独立复核直接使用原ClockAlign.read_iteration及原始时间戳：进入必须早于共同reference，放行不得早于reference，完成必须晚于放行。已归档过期失败用于负例；准备余量不改变保护条件。

正式生产默认仍为原基线0dd000fb。候选在隔离运行目录和Git记录中保留。当前报告不读取运行中日志，未归档测量不会被当作完成。

待验收：在线revision与上传快照的一致性；客户StaticKernel特定API解释；低BS P99整数离散偏差；完整78点两case/两方向/两负载；950PR_9579 CostModel校准。上传快照SHA-256：04c7ed9866729a315335dd726a0076fe619cf3fc5325dd88111e63817aa8ef67。
