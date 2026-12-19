# R5B 冷缓存逐项验收

**未按范式验收。** 可读快照 SHA-256 `04c7ed9866729a315335dd726a0076fe619cf3fc5325dd88111e63817aa8ef67`，于2026-12-18 02:14测试前读取；02:15在线再次返回3380004，revision未知，不声称与在线版本一致。

|要求|实际结果|证据|结论|
|---|---|---|---|
|同stream L2三独立buffer、仅回装激活、64KiB NOP、A5、算子、ACLGraph|8192组同stream完整任务顺序通过；三块独立buffer容量≥实测L2；D2D/两CMO/ICache/SleepClock在Route前|preparation-task-audit.json、全部raw profiler；NOP沿用R0已核验二进制|通过|
|A5跨rank拉齐|320保留组相同reference，最大skew=0.001000µs|a5-release-audit.json、各rank raw.json|通过|
|SuperKernel关闭|每次单独被测算子，不融合重复MegaMoE后平均；profile逐task保留|kernel-boundary-audit.json|通过|
|StaticKernel|四shape自定义ASC编译，device不传shape，符合CANN9.2静态结构定义；op_compiler API包流程未执行|generated/binaries.json、static-kernel-assessment-20261218.md|静态结构通过；客户对特定包流程的要求仍待核对|
|均衡/P99、BS1/448|两case、两order同routes/权重/种子；BS448 P99构造接近三目标，BS1离散偏差逐输入保存|inputs.json、comparison.json|快速点完成，BS1偏差保留|
|舍弃前三replay|原始0..7齐全；取16rank最大真span，丢0/1/2；同类两arm合并10保留样本P50|raw.json、recomputed.json、comparison.json|通过|
|精度/图正确性/边界|16rank独立整数reference、stats、图replay与Golden1→448→1通过，8192边界|accuracy、kernel-boundary-audit.json、R5B检查点96Golden样本|通过|
|优化收益|16个quick-point/order对照全退化；本轮不作为改善版本|README.md、comparison.json|优化失败|
|看板78点|尚未执行|scan-78-plan.json、manifest.pending|待验收|
|Git记录|修正源代码197cf5ae；本目录保存1024原始profile archive、全部rank/replay、源码/哈希、失败及说明；原始console另保留gzip避免文本归一化|本目录|记录齐全|

整体结论：本轮准备流程、精度和快速点数据完整，**未按范式验收**；优化收益失败。静态结构与API包流程分别记录，在线标准/BS1离散/78点扫描仍有未完成项。R6 metadata和half trace预研均未参与本轮测量。
