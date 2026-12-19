# R16 逐项验收检查点

**未按范式验收。** 快照SHA 04c7ed9866729a315335dd726a0076fe619cf3fc5325dd88111e63817aa8ef67，在线revision未知。

|要求|实际|证据|结论|
|---|---|---|---|
|同stream L2/只回装inputs/64KiB NOP/A5/算子|设备诊断未执行；runner沿用既有协议|run-r16-trace/benchmark候选|待验收|
|SuperKernel关闭|设备未执行|计划/runner|待验收|
|StaticKernel开启|本trace明确动态，独立诊断|generated manifest|不作为性能验收|
|正确性|63 CPU、4 SDK入口；R15 Golden进行中|原始log/CPU源码/nm|数学与EP16待验收|
|两case/BS1和448/均衡P99/丢前三|设备未执行|计划|待验收|
|同rank不同fragment重叠|decoder/union/实际C++事件核对|test_fragment_phase_trace|设备证据待采集|
|正常候选不变|R15正常控制库SHA一致|binaries|已核对|
|全78扫描及P99指标|未完成|manifest|待验收|
|代码/数据/说明Git|候选patch、全部失败/通过/SDK原始输出|本目录|检查点备份|
