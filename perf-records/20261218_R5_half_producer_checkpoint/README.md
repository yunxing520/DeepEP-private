# R5：双 AIV 半 K128 producer 检查点

最高优先级继续参考 ep16-urma 的 AIC/AIV 分工。R4 中 AIV0 全 K256 展开较慢，R5 将 AIV0/AIV1 各分配四个 K32 plane，Cube 恢复 gmm::Consume 的双 PeerFlag 等待。AIV1 在通信合作循环每次只提交一个 K128 tile，先检查当前 fragment 的全部 InputFlag/ActFlag；已检查 fragment/phase 缓存，权重 cursor 独立于投影 cursor，但与 Cube 的四 fragment lookahead 和逐核 N-tile 分配完全一致。

第一个候选没有 GM credit。L1 空slot硬件等待仍存在，仅在本核更早的已生产且依赖已就绪任务上等待；未观测 trace 前不声称完全非阻塞或已经取得阶段并行收益。公开 CANN9.2.T101 intra-event 只找到 blocking wait/arrive，未发现 nonblocking query；也没有凭空使用 MTE1_S。GM credit 桥接版仅在设计文档中，未实现。

AIV1 half producer 双bank UB99328B、case4 Projector106560B、8-row gather32800B，共238688B。producer 与手工事件先于 TQue 在同一个 TPipe 申请，使用实际 TBuf 地址；AIV0无 TQue，复用原 gmm::Produce。两producer独立drain，Cube入口初始化两套empty PeerFlag。旧R3/R4默认开关保留，half开关在动态/固定shape编译缓存、with_static_shape、bench记录中传播；旧scalar trace拒绝half组合并剔除unused helper以保持独立。

29项CPU回归通过；实际 C++ Cursor/WeightCursor 提取后用clang++运行，与独立oracle核对两个shape18组路由共50,787个Kgroup任务，全部通过。四套隔离固定shape bisheng编译通过。主工作树已从R4干净提交同步本候选，Golden与性能尚在进行；不把CPU/编译结果作为性能验收。广泛通配unittest加载旧pytest模块失败，原始日志保留；29项相关回归独立通过。

论文依据复用R0已归档MARLIN/QQQ/QServe，cannbot/CostModel引用见R3 knowledge-map；事件细化、UB所有权和等待/工作分离用于本轮设计。950DT模型没有当成950PR的校准预测。小metadata的ryan SHMEM/MTE方案是下一轮预研，未混入R5。

**未按范式验收。** 原始NPU性能输出、逐rank/replay和汇总当前尚无；不能给收益数字。在线文档最近读取3380004无权限，revision未知；使用本目录可读取快照SHA256 04c7ed9866729a315335dd726a0076fe619cf3fc5325dd88111e63817aa8ef67。待完成：两case Golden1/448/1、冷cache ABBA/BAAB8 replay、准备流程/真实span核验、官方StaticKernel、BS1 P99离散、78点扫描。失败/回退也会在后续验证记录保留。
