# R5检查点验收

|要求|实际结果|证据|结论|
|---|---|---|---|
|范式版本|上传快照重新读取，在线revision不可得|validation/standard-read.md、manifest|快照可读；在线待验收|
|同stream缓存/ICache/A5/ACLGraph|NPU本轮尚未完成测量|无本轮性能输出|待验收|
|SuperKernel关闭、StaticKernel开启|四shape隔离自定义二进制编译通过；官方StaticKernel未验证|compile-r5-isolated.log|编译通过；待验收|
|均衡/P99、BS1/448、丢前三replay|已准备runner，未完成|run-r5-acceptance.sh|待验收|
|精度与性能边界|CPU29、真实C++cursor50,787任务通过；Golden尚在进行|CPU/编译日志|CPU通过；待验收|
|78点扫描|尚未执行|manifest.pending|待验收|
|代码/说明/原始证据Git|源代码、红绿测试、编译原始日志、设计和未完成项同次提交|本目录|检查点记录完成|

总判断：**未按范式验收**。无本轮NPU数字，不给性能或验收结论。
