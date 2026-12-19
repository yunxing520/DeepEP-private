# 本批逐项验收

**未按范式验收。** 快照SHA `04c7ed9866729a315335dd726a0076fe619cf3fc5325dd88111e63817aa8ef67`；在线revision未知，在线读取原始输出单独保留。

|要求|实际|证据|结论|
|---|---|---|---|
|同stream L2刷新/只回装input/64KiB NOP/A5/算子|8192/8192组，三独立L2 buffer|preparation-task-audit及原始task_time|仅本批证据|
|SuperKernel关闭|逐rank环境false，真实Route到finalCombine|environment/kernel-boundary-audit|仅本批证据|
|StaticKernel开启|完整case/BS shape，所选binary flags及全部header SHA|generated/binaries.json|客户特定API包解释待验收|
|ABBA/BAAB真实候选|本批abba=(False, True, True, False)，每rank核对实际选择|summary/selected source SHA|仅本方向|
|Golden及性能正确性|每arm独立reference零误差、stats、ACLGraph replay正确|accuracy/summary|完整点已核对|
|两负载/八replay舍弃前三|16/16点，A5 320/320组|raw-rank-replay/A5 raw|本批完成=True|
|P99峰均1.7/最热51.4%/前20%87.5%|每BS实际路由及三个离散偏差保留|route-profile-audit/inputs|低BS整数离散待验收|
|全78点两case两方向|本批只覆盖case4/abba/[24, 32, 40, 48, 56, 64, 72, 80]|manifest|全量仍待验收|
|原始记录与候选|候选源码/patch、完整profiler、逐rank/replay/汇总同目录|本目录|同次Git备份|
