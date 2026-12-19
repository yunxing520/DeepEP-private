# R2 逐项验收记录

使用上传快照 `04c7ed9866729a315335dd726a0076fe619cf3fc5325dd88111e63817aa8ef67`，读取时间 2026-12-18 00:25:22 +08:00。在线 revision 尚未取得，不声称与线上一致。**总状态：未按范式验收；固定形状方式、BS1 P99 离散偏差和 78 点仍待核验。**

|标准要求|实际结果|证据|结论|
|---|---|---|---|
|L2 三独立 buffer：分核读、D2D、无关 CMO|每卡 L2 134217728 B；每 buffer 134227968 B；3 地址互异；28 AIC、512 B 对齐|各 rank environment.json；profile tar 内 task_time.csv；validation/preparation-task-audit.json|准备任务已核验|
|仅把激活 inputs 回装 L2|第二个 CMO 来自 device_x，大小 BS×H×2 B；不回装权重|bench_fragment_acceptance.py 的 reload_input；同一 stream 的第二个 CMO；L2 library 哈希 6ac4ef9c...|实现与任务顺序已核验|
|64 KiB NOP 清 ICache|使用不改动的 FlushICache；16384 NOP/核的反汇编审计沿用 R0，当前库身份保存在 calibration|R0 nop-audit.json；各 rank calibration/library_sha256；实际 MIX ICache task|证据齐备|
|A5 校准并跨 rank 拉齐|64 轮四时间戳校准；同一 reference deadline；320 个保留 replay 的 skew/lateness 最大均 0.001 µs|environment.json/calibration；validation/a5-release-audit.json|通过本轮协议检查|
|同一 stream：L2 → ICache → A5 → 算子，入 ACLGraph|8192 个 rank/replay：分核读→D2D→CMO→CMO→FlushICache→SleepClock→LiquidRoute|validation/preparation-task-audit.json；原始 task_time.csv；kernel-boundary-audit.json|实际 device tasks 已核验|
|SuperKernel 关闭|每 replay 执行一次 MoE；各 route/通信/计算/Combine task 独立，没有 n 次 MoE 的 SK 聚合或除 n|原始 profiler task 序列、捕获源码和编译 flags|本轮未使用 SK 聚合|
|StaticKernel 开启|每 case/BS 一个自定义完整固定 shape 二进制；设备入口不再传 shape；未安装 op_compiler 包|R2_static_checkpoint/validation/generated 与 binary manifest；同记录官方 CANN 文档|固定形状证据通过；官方工具方式仍单列待核验|
|均衡和线上 P99 目标负载|两 case、两 BS 都测两负载；case4 BS448 实际峰均比 1.7000558、最热 rank slot 占比 0.5140325、top20 占比 0.8745466；BS1 同三项为 1.625/0.5384615/1.0|各输入/summary 的完整 profile、routes 和输入摘要|BS448 已按整数配额构造；BS1 精确目标未满足|
|replay 舍弃前三次|每 arm 保留 8 次原始数据，统计只用 3..7；同类型两 arm 合并为十个保留样本|raw.json、operator-spans.json、recomputed.json|通过|
|精度和重复图正确|全部四场会话、16 rank、每 arm 独立整数参考与统计检查通过；重复 replay 最终输出正确|accuracy.json、summary.json；checkpoint 四组 Golden 含 mask/空专家/变图路由|本轮精度通过|
|真实算子 span|首个 LiquidRoute task start 到最终 LiquidCombine task end；排除准备和 FinishClock；Decimal 保留大时间戳精度|原始 op_summary.csv、operator-spans.json、kernel-boundary-audit.json|8192 组边界已复算|
|快速点 1/448 与看板 78 点|两个快速点、两个方向完成；1..512 的 78 点尚未运行|performance/comparison.json；validation/runs.json|快速点完成；完整扫描待验收|
|每次尝试提交代码、原始数据、说明|代码/生成头文件/失败日志在 1201816；双方向 1024 原始 profile archive 与逐 rank/replay 在 35a0dd7；补充实际准备 task 审计|同目录与 R2_static_checkpoint；Git/bundle|已持续备份；不替代性能验收|
