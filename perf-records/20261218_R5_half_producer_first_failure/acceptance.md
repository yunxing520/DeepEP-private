# 首次失败验收记录

|要求|实际结果|证据|结论|
|---|---|---|---|
|范式版本|上传可读快照；在线未知|上轮checkpoint/validation/standard-read.md|快照可读；在线待验收|
|精度Golden|首次case4/BS1直接launch全16rank超时507014|accuracy/case4-bs1.log、performance/failed-run.json|失败|
|同stream L2/激活/ICache/A5/ACLGraph|未进入性能阶段|首次Golden异常|未测量|
|SuperKernel关闭、StaticKernel开启|四shape主/隔离编译通过；NPU执行失败|validation编译/启动日志|未按范式验收|
|两case/两负载/两BS、丢前三replay|没有合法样本|performance/failed-run.json|未测量|
|78点扫描|尚未执行|manifest.pending|待验收|
|代码、说明、原始失败证据Git|源代码26e1fd32；本目录补充实际失败|本目录|记录完成|

总判断：**未按范式验收**。无性能收益或正式验收结论。
