# R7B completed credit prefetch 逐项验收

**未按范式验收。** 2026-12-18 03:35:01 北京时间在线返回3380004，revision未知。快照SHA-256 `04c7ed9866729a315335dd726a0076fe619cf3fc5325dd88111e63817aa8ef67`，本轮NPU前重新读取，不声称与在线版本相同。

|要求|实际结果|证据|结论|
|---|---|---|---|
|同stream三L2 buffer、仅回装激活、64KiB NOP、A5、算子ACLGraph|8192组准备任务顺序完整，独立buffer≥L2，NOP沿用R0核验二进制|preparation-task-audit.json、原始profiler|快速点通过|
|A5跨rank放行|320保留组相同reference，max skew 0.001µs|a5-release-audit.json、raw.json|快速点通过|
|SuperKernel关闭|单次算子边界保留，无重复MegaMoE融合|kernel-boundary-audit.json|通过|
|StaticKernel开启|两case/BS完整shape ASC符合CANN9.2结构定义；客户op_compiler API包流程未执行|generated/binaries.json、R5B评估|特定API解释待验收|
|均衡/P99、BS1/448|16/16 point/order，两种负载输入逐rank保留|inputs.json、comparison.json|快速点完成，BS1整数离散保留|
|8replay丢前三|16rank最大真实Route→finalCombine跨度，同类两arm合并10个保留样本P50|raw.json、op_summary、comparison.json|通过|
|精度/图/跨BS|96 Golden rank样本零误差；每性能arm独立reference、stats和graph检查|accuracy|通过|
|候选隔离|5127cbfc记录中的R7B完整候选，MTE1_MTE2(3)→MTE2_S(3)完成依赖后发布credit，quantum16/prefetch=1；无trace、无R6 metadata|candidate.patch、binary manifest、report|通过|
|收益|0点改善、16点退化，正百分比为变慢|comparison.json|仅本轮快速点结果|
|78点看板|尚未执行|scan-78-plan.json|待验收|
|Git记录|候选源码已在检查点保存，本轮完整原始rank/replay/profiler与汇总一起提交|本目录与检查点|证据保留|

总体保持**未按范式验收**，CPU/编译/Golden和局部快速点不替代完整验收。
