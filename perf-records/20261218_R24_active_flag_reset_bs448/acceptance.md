# R24 bs448 逐项验收记录

**未按范式验收**。标准读取时间 2026-12-18T11:48:12.027601+08:00；快照 SHA-256 04c7ed9866729a315335dd726a0076fe619cf3fc5325dd88111e63817aa8ef67；在线 revision 未知。

|要求|实际|证据|结论|
|---|---|---|---|
|同stream L2→只回装inputs→64KiB NOP→A5→算子|128组|preparation-task-audit、原始task_time、候选准备源码|完整性见outcome，缺项待验收|
|SuperKernel关闭|逐rank environment=false|environment、真实Route→Combine表|完整性见outcome|
|StaticKernel开启|完整shape、selected binary和header SHA|generated、binaries、summary|客户特定API解释待验收|
|正确性|Golden 0样本；性能arm独立reference/graph|accuracy、summary|本阶段实际结果见outcome|
|均衡/P99、ABBA、丢前三replay|0点、A5保留5组|comparison、rank-replay、a5-release|本阶段实际结果见outcome|
|P99峰均1.7、rank热点51.4%、前20%87.5%|逐BS报告实际profile与误差|inputs、route-profile-audit|低BS整数离散待验收|
|少量代表用例|case4 BS1/448 均衡/P99|outcome scope|用户授权范围；全78点可选|
|代码、说明和原始证据同次提交|候选源码、原始输出、逐rank/replay与说明|本记录目录|checkpoint后备份|
