# R2：固定 shape 和真实任务 span（阶段备份）

八个 case/BS/基线或候选的专用二进制均编译成功；四组 EP16 Golden 均通过，覆盖两 case、BS 1/448、mask、空专家、预量化、累计计数和图内路由变化。**未按范式验收；完整 ABBA/BAAB 与 78 点扫描未完成。**

通信 Wire 只传 rank，slots/width/local 为编译常量；Route、Pack、Smooth 的设备入口及 SIMT 边界去掉形状参数。GMM1/GMM2 各生成固定 N/K/local 的内核；quant、projection、fragment 的 count/capacity 固定。主机 ABI 保留，调用保护拒绝不匹配的 shape；路由、mask、专家累计行数、peer epoch 仍由每次 replay 的设备数据决定。完整 shape 和生成源码摘要进入缓存身份；生成头文件、编译命令和八个二进制哈希见 validation。

首个 profiler 会话实际收齐 16 rank × 8 replay，随后汇总写出失败：导入的 profiler 类覆盖了路由 profile 字典，JSON 无法序列化 type。已改用独立名称，失败日志、原始 profiler 和逐 rank 样本保留。重新从 op_summary 计算的 case4 / BS1 / 均衡 / 固定shape基线 span P50 为 174.588 µs（每 replay 取 16 rank 最大值，舍弃前三次）；它只是恢复的数据，尚无成对收益结论。

真实 span 从首个 LiquidRoute task 开始，到最终 LiquidCombine task 完成，不含 L2、ICache、A5 等待和 FinishClock。CANN 绝对时间用 Decimal 处理，避免约 10^15 µs 时间戳丢失亚微秒精度。解析器拒绝缺失 replay、缺失 Combine、混合设备和错误边界；原始数据同时包含同一 stream 的 L2/FlushICache/SleepClock 顺序。

与 R1 的区别是补齐专用设备二进制的固定形状，并取得真实任务边界；R1 放行至完成的旧口径不与本轮 span 混比。CANN 9.2 官方定义及工具流程需要区分：本轮使用自定义 bisheng 专用二进制，没有安装 op_compiler 生成的系统包，不能只凭 NPUGraph 或配置字符串宣称官方 StaticKernel 已开启。完整结论继续待核验。标准快照 SHA-256 为 04c7ed9866729a315335dd726a0076fe619cf3fc5325dd88111e63817aa8ef67，在线 revision 仍未取得。

下一步完成两个方向的均衡/P99快速点对照，再调整 AIV1 的有界推进、dispatch/gather 与权重展开重叠，以及短消息握手和传输。任务持续到北京时间 2026-12-18 11:00。
