# R12 七 fragment 批次候选

以 r11-source plain fragment 的4→7批次为唯一kernel调度变化，28 AIC、AIV0 K256反量化、AIV1整行SwiGLU/return，跨批GMM1/GMM2先后顺序、三slot L1和flag协议保持不变。case4列任务84/112对应28×3/4；这是尾部利用率假设，尚无设备收益结论。

候选生成器、native/固定shape/benchmark传递、独立实际C++ Cursor/Matmul/flag测试及patch已记录。11项候选测试通过，30项相关CPU回归通过，动态及两case×BS1/448共5个bisheng库通过；4个静态generated manifest及全部header SHA核对。macOS上额外Torch依赖测试未收集，原始失败日志保留；不算通过。

**未按范式验收。** Golden和冷缓存快测未执行，无可报告的性能数据。在线文档revision、客户StaticKernel接口解释、低BS P99整数偏差和完整78点均待验收。所有候选隔离，生产0dd000fb保持原状态。原始标准和patch行尾保留，diff --check排除此两类原件。
