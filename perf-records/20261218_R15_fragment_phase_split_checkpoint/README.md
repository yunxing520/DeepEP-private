# R15 GMM1/GMM2 19/9分组并发候选

从冻结r11 kernel构建独立候选，复用R14已验证的库选择和同场control助手。batch4、28 AIC、AIV0完整K256权重反量化、AIV1整行SwiGLU/return、三slot L1、SHMEM URMA与数学保持。AIC 0～18及对应AIV只推进GMM1和activation；AIC 19～27及对应AIV只推进GMM2和return。各组单Cursor独立循环，GMM2仅等待有行的19个activation worker。启动仍由全部28 projector重置原stride28 flags并SyncAll，热循环无全局join；原FIX_M/empty-slot排空保留。

13项先缺实现失败后通过，执行生成的实际C++调度与Projector::Run，并用独立列/行归属oracle核对两个shape、空/混合/单expert、1→448→1、三slot producer sequence、19/9整行、返回目的行、消费者和reset。数学在这些CPU shim里被stub，不作为数学正确性证据。首轮两项失败来自测试shim把Activation/Return枚举写成类型，修正后通过；误引用回归文件的失败日志保留，实际30项相关回归通过。15库bisheng编译、12完整shape manifest及全部header SHA核对。

沿用已经核对的DeepEP ep16-urma阶段掩盖和cannbot/CostModel生命周期知识映射。两GMM理论总乘加及完整weight decode比例约2:1，19/9是单个可检验分组。固定分组可能造成小BS列数不足或单阶段吞吐下降，不能据理论分组判断收益。serial→split和同场batch4→split为两个独立pair，均需两case×两load×BS1/448×ABBA/BAAB；每arm8 replay丢前三。

**未按范式验收。** Golden和冷缓存尚未执行，内部阶段时间线待采集，没有设备收益结论。在线标准3380004无view权限，revision未知；快照不声称与在线版本一致。客户StaticKernel特定包API、P99整数离散与full78待完成。原始失败/通过日志、代码、patch、manifest和标准字节同次备份，生产0dd000fb未替换。
