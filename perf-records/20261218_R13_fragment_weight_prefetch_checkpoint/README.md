# R13 plain fragment 权重预取候选

保持28 AIC、AIV0全K256权重、AIV1整行SwiGLU/return、四fragment、三slot L1和原SHMEM。每column先预取首K组，在当前Produce前提交下一K组的packed与metadata；仅分离GM输入搬运，当前Expand的V_MTE2释放、MTE3输出bank及L1 empty/ready顺序保留。计算反量化仍在被测算子内。

实际生成的PrefetchWeight/Produce/MatmulBatch在C++ shim运行，DMA仅在真实MTE2_V wait完成，核对输入/metadata/输出bank、L1 slot、28核完整task与sequence、K组1/5/6/15/16、空expert/单expert及1-448-1重放。首轮12项缺实现失败，11通过/1锚点失败的中间日志与最终12通过都保存；相关38项CPU回归通过。独立cache的动态及四full-shape共5库bisheng通过，四manifest全部header SHA核对。原有SHMEM编译警告保留在完整输出中。

依据来自已核对cannbot与CostModel的提前预取、数据生命周期和MTE/Vector并行经验；知识库SoC不能预测本设备收益。没有采用batch7、SIMD4 Combine、R7 cooperative GM credit，生产0dd000fb未替换。

**未按范式验收。** Golden及冷缓存快测尚未执行，没有性能收益结论；在线revision、客户StaticKernel API、P99整数离散和full78仍待验收。原始标准、日志、patch字节保留，diff --check排除原件。
