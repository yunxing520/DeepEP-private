# R14 双fragment阶段交错候选

从冻结r11-source独立生成plain fragment batch4→2，尝试缩短SwiGLU/GMM2推进等待。唯一kernel变化为batchSize；28 AIC、AIV0全K256权重、AIV1整行投影、三slot L1、Tile/Act flag、反量化数学和SHMEM URMA不变。不混R13输入预取或R12 batch7。

增加同场batch4 A控制，serial→batch2和batch4→batch2两pair各自跑完整两case×两load×BS1/448×ABBA/BAAB。baseline环境、candidate复制、完整shape传播和report actual selected_library/fragment_batch都在真实native接口测试；两pair独立审计。

14项先缺实现失败，实际C++ Cursor/Matmul任务、28核producer sequence、flag reset与1→448→1通过。相关回归首轮1项失败来自测试环境未恢复，修正测试隔离后34通过；失败日志保留。15库bisheng编译通过，12完整shape manifest及全部header SHA核对，391 runtime文件字节核验。原SHMEM编译警告保留。

依据为已核对DeepEP fragment/URMA掩盖、cannbot/CostModel细粒度任务与启动气泡知识；缩小batch可能降低AIC占用，收益必须设备验证，不能由轮数推导。

**未按范式验收。** Golden与冷缓存性能未执行，没有性能收益结论。在线标准3380004无view权限，revision未知；客户StaticKernel、低BS P99整数离散与full78仍待完成。代码、失败/通过原始日志、patch和标准字节保留；生产0dd000fb未替换。
