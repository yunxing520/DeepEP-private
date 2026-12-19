# R5C quantum4 逐项验收

**未按范式验收。** 测试前run-r5c-q4-acceptance.log重新读取快照，SHA-256 `04c7ed9866729a315335dd726a0076fe619cf3fc5325dd88111e63817aa8ef67`。2026-12-18 03:01:56 北京时间在线仍返回3380004，revision未知，不声称与在线标准相同。

|要求|实际结果|证据|结论|
|---|---|---|---|
|同stream L2三独立buffer、仅回装激活、64KiB NOP、A5、算子ACLGraph|8192组准备任务完整顺序，独立buffer容量≥L2；NOP沿用R0已核验二进制|preparation-task-audit.json、原始profiler|通过|
|A5跨rank放行|320保留组相同reference，max skew 0.001µs|a5-release-audit.json、raw.json|通过|
|SuperKernel关闭|单次算子不融合重复MegaMoE；各task边界保留|kernel-boundary-audit.json|通过|
|StaticKernel|四shape自定义ASC结构符合CANN9.2定义；op_compiler API包未执行|generated/binaries.json、R5B static-kernel-assessment-20261218.md|静态结构确认，客户特定流程解释待核对|
|均衡/P99两case BS1/448|16/16 point/order，P99构造和BS1整数偏差逐输入保留|inputs.json、comparison.json|快速点完成，离散限制保留|
|8replay丢前三|16rank最大真span，0/1/2丢弃；同order两个同类arm合并10保留样本P50|raw.json、op_summary、comparison.json|通过|
|精度/图/跨BS|96 Golden rank样本零误差，测试每arm独立整数reference、stats与图检查|accuracy、rank-samples.json|通过|
|收益|0点改善，16点退化，正百分比为变慢|README、comparison.json|仅本轮快速点结果|
|看板78点|尚未执行|scan-78-plan.json|待验收|
|代码、原始样本、汇总与Git|源代码0dd000fb，完整rank/replay与1024 profiler archive，原始console gzip保留|检查点与本记录目录|记录完整|

总体保持**未按范式验收**。CPU/编译/Golden与快速点完整数据不替代完整客户验收。R6 metadata、half trace和R7 credit预取均未进入本轮测量。
