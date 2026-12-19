# R22 可选后续：按本rank稳定slot分布选择串行/17-11并行

状态（08:40）：R20 core17完整冷缓存16点证明单fragment交替在BS448相对自身pooled control仍回退6.52%～12.65%；R21 Golden独立运行。依据R18同场P99稳定改善及归档路由上的清晰分支预测，先开始R22本地实现/行为测试；远端bisheng必须等NPU结束再运行。当前还没有候选、编译或性能数据。实现不依赖R21未测收益。

依据：R18 cached17/11相对同场serial，BS1 P99四点-9.11%～-6.26%，BS448 P99四点-8.25%～-6.56%；balanced的八点中六点回退。R19 pooled取消独立AIV1 phase后显著回退。各轮使用自身baseline，不能把R20/R21对不佳pooled基线的收益当作优于串行。

1. 冻结R18实际生成source和完整binary身份，建立独立r22-source，生产默认保持0dd000fb。只新增显式启用selector，默认source/cache key/binary保持一致；启用只允许batch4、cached17/11、无dispatch overlap。
2. RED：实际C++执行生成的分布选择器，empty、40%阈值两侧、最大合法row、1→57344→1与换路由调用；不读bench load标签，不缓存历史路由。使用64位total/max，比较5*max>=2*total，非法非单调ends失败或维持既有输入合同。
3. RED：分别执行真实plain28/28及split17/11的AIC/AIV0任务、三L1 producer序列、projector全部行与scale唯一写、ActFlag发布与消费者。保留原plain Matmul行为和split ready-cache；每rank只在入口读取稳定ends，所有worker得出相同分支。flags分配/清零join/SHMEM/输出BF16合同不变。
4. 实现只合并调度入口，Projector只分配一份UB，plain/split模板复用原数学；严禁提前返回绕开drain/SyncAll。增加动态/固定shape/env/CLI/report传递和无效配置前置拒绝。
5. GREEN与必要回归；即时保留失败C++与静态generated源。隔离bisheng动态和四完整shape；冻结的serial/split控制逐项header/flags/binary SHA一致。NPU计时期间不编译。
6. 独立Golden两case BS1→448→1及同图换路由；需要实际选中分支的原始NPU可审计证据，CPU分布预测不足以声称NPU执行分支。诊断入口与正常性能入口分开，不能把插桩性能用于验收。
7. 先serial→adaptive同场16快速点，随后cached17/11→adaptive同场控制；每pair单独读标准、原同stream冷准备、discard3、rank-max、ABBA/BAAB、两load。即使selected分布符合预期，ICache/分布读取成本也可能回退，照实保存。
8. 代码、计划、失败、原始rank/replay/profiler、branch证据、汇总与结论同提交Git/push/bundle/clean同步；若时间不足或失败，明确未按范式验收，保留未完成项。

预算门槛：剩余不足75分钟时不开始新实现，优先完成已有R20/R21测量和R11已编译的full78扫描。11:00结束NPU工作，保留至少10分钟备份和最终记录。
