# R4 逐项验收

**未按范式验收。** 使用上传快照SHA256 `04c7ed9866729a315335dd726a0076fe619cf3fc5325dd88111e63817aa8ef67`，于2026-12-18 01:31:32 +08:00重新读取。线上revision未取得，最近正文读取返回3380004无权限，不声称与在线版本一致。

|要求|实际结果|证据|结论|
|---|---|---|---|
|同stream L2三独立buffer填满，仅回装激活，64KiB NOP，A5后算子，ACLGraph|8192rank/replay任务检查通过，三块独立128MiB以上buffer；D2D、两CMO、ICache、SleepClock均在route前同stream|validation/preparation-task-audit.json，raw profiler archive；NOP沿用R0已核验二进制|准备流程通过|
|跨rank A5拉齐|320保留replay组，各rank相同reference，最大skew=0.001000µs|validation/a5-release-audit.json，逐rank raw.json|通过|
|SuperKernel关闭|未聚合多个MegaMoE求平均，profile保留逐task|validation/kernel-boundary-audit.json|通过|
|StaticKernel开启|case/BS四套完整固定shape自定义bisheng二进制，设备内核不传shape；官方op_compiler安装流程尚待验证|validation/generated、binaries.json；R2_static_checkpoint/references/static-kernel-official.json|固定形状通过；范式项待验收|
|均衡/P99，快速点1/448|同routes/权重/输入种子对照两arm、两case；BS448 P99接近三目标，BS1整数离散偏差明确保存|performance各rank inputs.json、comparison.json|快速点完成；BS1偏差保留|
|重放舍弃前三|保存0..7；统计舍弃0/1/2，每replay取16rank最大span，ABBA/BAAB各10保留样本|performance各rank raw.json、recomputed.json|通过|
|真实算子边界和正确性|起点route、终点final combine，8192边界；16rank独立整数reference、stats、图replay和Golden1/448/1全部通过|raw op_summary.csv、kernel-boundary-audit、accuracy、Golden|通过|
|收益对照|同会话基线对照及R3跨会话同口径对照均保存；跨会话结论有独立限制|performance/comparison.json、README|诊断结果，非完整验收结论|
|看板78点|尚未扫描|manifest.pending|待验收|
|代码、说明、原始数据一起保存Git|本轮源代码、source.patch、生成源码/hash、1024profile archive、全部rank/replay、说明/结论|本目录|完成记录|

R5 CPU预研文件仍在临时目录，未纳入R4候选，也未参与本轮测量。
