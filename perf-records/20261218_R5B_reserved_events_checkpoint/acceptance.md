# 检查点验收

|要求|实际与证据|结论|
|---|---|---|
|范式版本|validation/standard-snapshot.md SHA-256 与上传一致；在线 JSON 3380004|快照已读取，在线待核对|
|Golden/量化精度|accuracy/rank-samples.json：两 case BS1→448→1，共 96 个 rank 样本，零误差|通过|
|启动和图回放|accuracy 原始输出：两 case ACLGraph PASS；首次超时未再现|通过|
|冷缓存/ICache/A5/同 stream|性能脚本已启动，尚未归档 replay 和 profiler|待验收|
|SuperKernel/StaticKernel|不开 SK；四固定 shape 自定义 ASC 编译通过；官方 StaticKernel 适用关系待核对|待验收|
|两负载/两 BS、舍前三、真实 span|ABBA/BAAB 8 replay 在执行|待验收|
|78 点看板/BS1 P99 离散|未完成|待验收|

总体：**未按范式验收**；目前无本轮性能收益结论。
