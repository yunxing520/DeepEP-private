# R11 Combine逐项验收

**未按范式验收。** 2026-12-18 04:34:50 北京时间在线返回3380004，revision未知。快照SHA-256 `04c7ed9866729a315335dd726a0076fe619cf3fc5325dd88111e63817aa8ef67` 已在本轮NPU前核对，不声称与在线版本一致。

|要求|实际结果|证据|结论|
|---|---|---|---|
|同stream L2三buffer、仅input回装、64KiB NOP、A5、算子ACLGraph|8192组完整准备顺序，独立buffer≥L2|preparation-task-audit.json、原始profiler|快速点通过|
|A5跨rank放行|320保留组相同reference，max skew 0.001µs|a5-release-audit.json、原始raw|快速点通过|
|SuperKernel关闭|真实Route→finalCombine边界保留，非scalar trace|kernel-boundary-audit.json|通过|
|StaticKernel开启|两case/BS完整固定shape，selected binary SHA/flags/source SHA核对；客户特定API包未执行|generated、binaries.json、原始manifest|特定API解释待验收|
|两负载、BS1/448|16/16 point/order；实际路由逐rank保留|inputs、comparison.json|快速点完成，BS1离散偏差保留|
|8replay丢前三|每replay取16rank最大真实span，同类两arm合并10样本P50|raw/op_summary/comparison|通过|
|Golden/变路由/跨BS|96 rank零误差，性能每arm独立reference/stats/graph检查|accuracy/原始Golden|通过|
|候选隔离|a2e7c2e0中SIMD4/四输入队列/两输出队列；fragment与dispatch均关闭，SHMEM UDMA/epoch不变|candidate.patch、report、binary flags|通过|
|总跨度收益|13改善、3退化；Combine task单列，不替代总算子结论|comparison.json|仅本轮快速点结果|
|78点看板|尚未执行|scan-78-plan.json|待验收|
|Git证据|候选代码、原始rank/replay/profiler、汇总、说明同次记录|本目录与检查点|保留证据|

CPU/编译/Golden及局部快速点不替代完整范式验收。
