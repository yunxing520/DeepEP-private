# R23 逐项验收：serial

**未按范式验收。** 快照SHA 04c7ed9866729a315335dd726a0076fe619cf3fc5325dd88111e63817aa8ef67，在线revision未知。

|要求|实际|证据|结论|
|---|---|---|---|
|同stream L2/只回装inputs/64KiB NOP/A5/算子|1152/4096组|原始task_time/preparation-task-audit|本轮证据|
|SuperKernel关闭|逐rank false、真实Route→Combine跨度|environment/kernel-boundary-audit|本轮证据|
|StaticKernel开启|每arm完整shape、selected binary/全部header SHA|generated/summary/binaries|客户特定API解释待验收|
|正确性|Golden 96/96，性能各arm独立reference和graph|accuracy/summary|完整点已核对|
|均衡/P99、case4、ABBA/BAAB、丢前三|2/8点，A5 45/160|raw-rank-replay/a5-release|本轮齐全=False|
|P99峰均1.7/最热51.4%/前20%87.5%|每BS实际profile及离散偏差|inputs/route-profile-audit|低BS整数离散待验收|
|全78点可选扩展|本轮case4、BS1/448|manifest/validation-scope|按用户补充不作为本轮门槛|
|代码/原始数据/说明同次Git|候选源码patch、已产生原始profiler、逐rank/replay|本目录|本轮备份|
