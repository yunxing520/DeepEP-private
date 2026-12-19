# R5C 检查点逐项记录

|要求|实际结果和证据|结论|
|---|---|---|
|范式版本|standard-snapshot.md SHA与上传一致；在线revision未知|快照已读，在线待核对|
|候选正确性|33 CPU检查、54组合138510实际C++任务一致，pending不推进|CPU通过，硬件待验收|
|编译|quantum4/16各四shape隔离bisheng编译，完整原始输出|通过|
|Golden/ACLGraph/量化精度|两case主工作树Golden尚未执行|待验收|
|同stream冷L2/输入/64KiB NOP/A5|脚本已准备，硬件尚未运行|待验收|
|SK关闭/StaticKernel|脚本SK关闭、固定shape；特定API包流程未执行|待验收|
|两load两BS/8replay丢前三/真实span|原始样本尚未采集|待验收|
|78点看板/BS1 P99离散|未完成|待验收|
|优化收益|本轮未测量|无结论|

总体：**未按范式验收**。下一检查点保存Golden与完整冷缓存测量，失败/回退同样归档。
