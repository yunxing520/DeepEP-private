# R5B 独立双 producer trace

优先于把 R6 metadata 合入主工作树，补齐最高优先级的实际阶段并行证据。正常性能仍测197cf5ae，不在当前 benchmark 中插桩。

现有 DispatchTrace 显式关闭 half producer，generator 删除 AIV1 HalfWeightProducer；decoder 把 decode 事件限制在 AIV0。它只能说明 R3 的 K256 行为，不能用于 R5B 双 AIV 的实际展开区间。

新诊断保持正常内核默认不变，采用隔离复制的 csrc/Python：

1. instrument(headers,half_producer=False) 默认保留旧生成器行为。half=True 不删除 AIV1 helper/cursor/Drain，并在其 Produce 的 V_MTE3 完成之后、L1 empty 等待之前记录 K128 展开。
2. AIV0 的 gmm::Produce 复制成诊断 helper，保持所有 copy、WaitFlag、SetFlag 和跨 AIC/AIV flag 顺序。只添加 timer 参数及同位置记录，不修改生产 gmm::Produce。
3. independent WeightStep 使用当前 f/phase/column tag，不改变 readiness-before-quantum；gather、SwiGLU、返回、Cube GMM1/GMM2 沿用现有 tag。
4. 仅 dispatch_trace 时允许 half selector；half trace 不支持固定 shape，属于独立动态诊断。旧半 producer 非 dispatch trace 的限制不变。
5. decoder 默认仍拒绝 AIV1 decode，half=True 才允许第二 producer；DispatchTrace.create 保存被测 plan 的 half 选择，并 read 同一模式。使用同 rank 的 cycle 计算跨 fragment GMM1/SwiGLU/GMM2 和 dispatch/decode 区间交集，不混用跨 rank 时钟。

先红测试：half 生成器保留事件/Drain；两 producer 展开区间终点位于 V_MTE3 completion 后且 L1 empty 前；decoder 对模式和 lane 检查；selector 在 compiler 前拒绝不支持组合。然后绿测试和两个 shape 隔离 bisheng 编译，正常30项回归保持通过。

NPU 正常冷缓存测试完成并记录后，才对两 case、BS1/448 运行隔离 trace。原始 lane、溢出检查、Chrome trace、同 rank 区间统计和限制全部归档；诊断耗时不替代验收性能。若 trace/GMM helper编译或NPU失败，同样记录代码与失败证据。
