# R3：dispatch 与 fragment MIX 首版备份

候选将小份 metadata 交换和 Map 留在 MIX 前，在 MIX 内让 AIV0 提前展开 K256 权重、AIC 等当前 fragment 输入、AIV1 分轮提交一个 128-row payload quantum 并推进 gather、SwiGLU 和返回量化。return SHMEM 发送仍沿用原出口。每个 peer/QP 一个 owner，元数据携带本次 packet base，新 counter 存在 capacity512 最大 payload 与 A5 尾区之间；scratch input-ready 和 worker-done 均单写者。每 worker gather/投影全部完成后，QP owner Quiet 并推进旧协议第二个 handshake，返回发送推进第三个。

相较 R2，候选缩短 dispatch 的前置完成依赖，增加 packet readiness 和有界 AIV1 调度。四套固定形状二进制、20 项 CPU 回归通过；case3/case4 的 EP16 Golden BS1/448/1 全部通过，包含 mask、空专家、调用方预量化、累计统计和图内路由改变。原始输出、完整生成源码及二进制哈希保存在 validation/accuracy。双方向冷缓存测量正在运行，本记录尚未取得性能结果；**未按范式验收，不给出收益结论。**

范式快照读取于 2026-12-18 01:05:49 +08:00，SHA-256 04c7ed9866729a315335dd726a0076fe619cf3fc5325dd88111e63817aa8ef67。线上获取返回 3380004，当前账户无文档访问权限，revision 未取得。后续补齐真实任务 span、逐 rank/replay 数据、实际 decode 与 dispatch 的独立 trace，以及完整扫描。官方 StaticKernel 工具方式与 BS1 P99 的整数离散问题继续单列，不用 Golden 或局部结果替代验收。
