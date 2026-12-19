# R16 split逐项验收

**未按范式验收。** 快照SHA 04c7ed9866729a315335dd726a0076fe619cf3fc5325dd88111e63817aa8ef67，在线revision未知。

|要求|实际与证据|结论|
|---|---|---|
|同stream L2/仅回装inputs/64KiB NOP/A5|capture源码与environment；本诊断无profiler task-time|源码/metadata证据，待验收|
|SuperKernel关闭|每rank environment false|本轮已核对|
|StaticKernel开启|动态trace入口，独立diagnostic|不作为性能验收|
|均衡/P99、两case、BS1/448、丢前三|8/8点，640保留rank/replay|完整=True|
|正确性|128/128 arm检查文件，每份16rank；graph_correct|完整点已核对|
|事件可靠性|1024/1024组header/count/overflow/interval；3196528事件|失败0|
|跨阶段重叠|同rank不同fragment union，原始cycle/Chrome/流水图|仅scalar观测，不代表利用率|
|A5同步|40/40组原始rank release|本轮证据|
|P99指标/full78|实际route profile保存；低BS离散/full78未完成|待验收|
|代码/原始输出/说明Git|candidate patch、raw intervals/headers/A5、SDK来源|本目录备份|
