# 20261218_R8_small_dispatch_mte_checkpoint

R8从R6-current隔离候选构建，metadata默认关闭；保留quantum16双producer与stage overlap，未混入R7/R7B credit。新dispatch_small_mte默认false，仅slots<=128启用。内部8-row复用gather UB，经MTE2_MTE3和MTE3_S保证Q/scale完成，整128-row逻辑packet后PublishDone发布累计PacketTx+1。大batch保留URMA与原QP Quiet/握手。真实Sender.Step提取C++检查短scale边界、UB复用、完整ready和逻辑packet，启用14个MTE与20个URMA包；关闭0个MTE与34个URMA包。首轮模型生成脚本占位符错误及trace锚点回归错误均原样保存，修正后36相关回归与4选择器/CLI测试通过。

40项相关CPU检查、4个隔离bisheng二进制通过。候选完整差异、文件SHA、红绿/编译原始输出、生成源码/二进制hash和运行脚本已保存。正常主工作树未应用这些候选，未测硬件性能。

**未按范式验收。** 尚待：隔离两case BS1→448→1/变路由Golden；严格冷缓存ABBA/BAAB两load BS1/448逐rank/replay；相对同场baseline实测收益；在线revision/StaticKernel特定流程/BS1 P99/78点。快照SHA-256 04c7ed9866729a315335dd726a0076fe619cf3fc5325dd88111e63817aa8ef67；在线revision未知，原始在线读取输出随本轮保留。
