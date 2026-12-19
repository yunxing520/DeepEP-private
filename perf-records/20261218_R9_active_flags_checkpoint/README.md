# 20261218_R9_active_flags_checkpoint

R9从R6-current隔离源构建，仅按本次device Cursor枚举的实际fragment清零将被消费的Tile/Input/Act flags，所有28个WorkerFlag仍逐次清零；保留capacity地址布局、消费者阈值和原单次SyncAll。采用单AIV全K256/gather8，metadata关闭；不含R7/R8代码。真实C++提取初始化分支与Cursor，两个shape各102次调用覆盖空负载、1→448→1、集中128行和96种变路由；每个使用line恰好单写、邻接和unused line保持原值，旧分支全清。测试写次数比旧分支减少约84%～87%，这不是NPU收益。初次启动脚本仍残留dual/q16，未执行NPU前检查发现并修正；原脚本保留。

27项相关CPU检查、4个隔离bisheng二进制通过。候选完整差异、文件SHA、红绿/编译原始输出、生成源码/二进制hash和运行脚本已保存。正常主工作树未应用这些候选，未测硬件性能。

**未按范式验收。** 尚待：隔离两case BS1→448→1/变路由Golden；严格冷缓存ABBA/BAAB两load BS1/448逐rank/replay；相对同场baseline实测结果与R4跨会话参考；在线revision/StaticKernel特定流程/BS1 P99/78点。快照SHA-256 04c7ed9866729a315335dd726a0076fe619cf3fc5325dd88111e63817aa8ef67；在线revision未知，原始在线读取输出随本轮保留。
