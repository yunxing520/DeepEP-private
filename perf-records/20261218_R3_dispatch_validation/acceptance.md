# R3 逐项验收与回退记录

**未按范式验收；首版在全部快速点的两个方向均回退。** 使用上传快照 SHA-256 `04c7ed9866729a315335dd726a0076fe619cf3fc5325dd88111e63817aa8ef67`，读取时间 2026-12-18 01:05:49 +08:00。在线读取返回 3380004，当前用户无正文访问权限，revision 未取得。

|要求|实际结果|证据|结论|
|---|---|---|---|
|L2 三块独立满容量 buffer、分核读/D2D/CMO|各 rank 三地址互异，每块 >= L2 容量|environment.json、preparation-task-audit.json、原始 task_time.csv|本轮准备已核验|
|仅回装激活 inputs|同 stream 第二次 CMO 为 BS×H×2 B 输入，不回装权重|bench_fragment_acceptance.py、原始 task_time.csv|代码和任务顺序核验|
|64 KiB NOP 清 ICache|沿用 R0 16384 NOP 的 FlushICache，位于两 CMO 后|calibration 库哈希、R0 ISA 审计、本轮真实 task 序列|证据齐备|
|A5 校准和 deadline 拉齐|320 个保留 replay 分组；最大 skew 0.001 µs|a5-release-audit.json|本轮协议检查通过|
|同 stream ACLGraph，L2→ICache→A5→算子|8192 rank/replay 全部核验：分核读→D2D→CMO→CMO→FlushICache→SleepClock→LiquidRoute|preparation-task-audit.json、kernel-boundary-audit.json|实际 device task 顺序通过|
|SuperKernel 关闭|每 replay 一次 MoE，独立 Route/metadata/Map/MIX/Send/Combine|原始 profiler、捕获源码|未使用 SK 聚合|
|StaticKernel 开启|四套完整固定 shape 自定义 bisheng 二进制，shape guards 已核验，未使用官方 op_compiler 包|R3_dispatch_checkpoint/validation/generated 与 binaries.json|自定义固定形状通过；官方工具方式待核验|
|均衡/P99，BS1/448，discard前三 replay|两 case、两 BS、两负载、ABBA/BAAB，8 replay 原始保留，汇总用3..7|raw.json、operator-spans.json、recomputed.json、comparison.json|快速点齐备；BS1 P99精确目标未满足|
|精度与窗口复用|全部四场冷缓存会话每 arm 16 rank 独立整数参考和图重放通过；前轮 Golden BS1/448/1 含 mask/预量化/变路由|accuracy.json、R3_dispatch_checkpoint/accuracy|正确性通过|
|真实算子 span|首个路由开始到最后 Combine 完成，Decimal 处理原始绝对时间；8192 组复算与原汇总完全一致|CSV、operator-spans.json、kernel-boundary-audit.json|任务边界通过|
|dispatch 与实际权重展开并行|独立 trace 在 V_MTE3 完成处计时，排除随后 L1 空槽等待；BS448 两 case/两负载的16 rank均有提交/展开交集|diagnostics/trace、r3-trace-overlap-preview.log、生成器红绿测试|同 rank观测交集成立，不代表网络利用率或性能收益|
|性能收益|大批量均衡回退约29～33%；P99回退约18～22%，两个方向一致；小批量也回退|performance/comparison.json、README.md|失败尝试，保留候选和原始证据|
|看板78点|尚未扫描|manifest.pending|待验收|
|每次尝试代码/数据/说明同次备份|R3候选及Golden在9d5e4eb；本记录保存完整双向profile、逐rank/replay、独立trace和首次汇总失败|本目录、Git/bundle|持续备份，不替代性能验收|

下一轮优先减少 AIV1 的逐行 gather 和 scalar 开销，评估连续行批量搬运与投影 quantum，再处理 metadata 的额外小消息和 AIV 资源分工。所有候选继续单独记录；当前默认基线未开启 R3。
