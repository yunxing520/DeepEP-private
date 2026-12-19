<!-- gpt-goal-overlap-1217 -->
### GPT 跨阶段并行专项（持续到 2026-12-18 11:00）

R3 已将 SHMEM payload dispatch/gather 接入 fragment MIX，AIV0 不等输入先展开 K256 权重，AIC 等当前 fragment 的单写 input-ready，AIV1 有界推进发送、gather、SwiGLU 和返回量化；return SHMEM 保留原出口。metadata 带本次 packet base，六个累计 counter 平面位于 capacity512 最大 payload 外且不与 A5 相交；连续 replay/BS/arm 共享窗口保持旧三次 handshake。

case3/case4 的 EP16 Golden BS1/448/1 全部通过，包含 mask、预量化、累计统计和变图路由。四场 ABBA/BAAB 冷缓存 profile 均通过精度及图重放；1024 个原始 profiler archive、8192 组 rank/replay 真 span 和完整准备 task 已复算，320 个保留 replay 的 A5 最大 skew 为0.001 µs。

R3 属于失败尝试：BS448 均衡 case3 回退31.93%/33.26%、case4 回退29.27%/29.34%；P99 case3 回退21.32%/22.30%、case4 回退18.01%/18.75%。小批量也回退。数字从首个 Route task 到最终 Combine task，按16 rank最大值、舍弃前三 replay 后合并同类两个arm的10个样本取P50；正数为回退。不能将本轮回退解释成收益。

独立 trace 已观察到 BS448 两 case/两负载16 rank均有 dispatch WQE 提交和实际 SIMD展开至 V完成的交集，排除了随后 L1 空槽等待；这是同rank观测区间，不代表网络利用率。首次4 replay采集成功但汇总要求至少5而失败，原始数据保留，随后补采8 replay；入口现已提前拒绝不足样本。MARLIN/QQQ/QServe、cannbot细粒度事件/流水模式和CostModel知识库用于设计，当前950DT档案不冒充950PR校准预测。

仍为“未按范式验收”：快照 SHA-256 04c7ed9866729a315335dd726a0076fe619cf3fc5325dd88111e63817aa8ef67，本轮01:05:49读取；线上3380004无正文权限，revision未取得；官方StaticKernel工具方式、BS1 P99离散偏差、78点扫描待核验。R3候选与Golden已推送9d5e4eb，完整性能和trace记录正在追加备份。

下一轮优先减少AIV1逐行gather/scalar开销，评估连续行批量拷贝和投影quantum，再调整AIV0/AIV1半K展开分工与metadata小消息。只在GPT候选上迭代，每轮包括失败均保存代码、原始逐rank/replay、说明和结论并提交推送。
<!-- /gpt-goal-overlap-1217 -->
