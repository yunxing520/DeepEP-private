# R16 阶段trace前的证据与文献映射

本目录只保存已完成R15 serial对照的后续分析和可读取原始参考；没有新增优化代码或设备执行，没有新收益结论。R15原始1024 profiler、8192 rank/replay及完整准备、320 A5在884d960a归档。本分析逐arm/replay选择真实16rank最大跨度对应的rank，重读该rank同一replay的task_time，按两次LiquidSend的先后分dispatch与return，并保留全部任务。320条保留样本齐全。首次漏列小BS LiquidQuantRow、第二次漏列LiquidPackDispatch的失败原文均保存，随后检查全部1024 op_summary的实际名称集合并完成分析。

分量中位数不能相加当作总跨度，不同arm/replay的critical rank可能不同。大BS计算段回退，dispatch变化相对小；这定位了测量对象，仍未定位内部资源原因。

|case|BS|load|order|串行计算段 µs|19/9计算段 µs|串行dispatch µs|19/9 dispatch µs|
|---|---:|---|---|---:|---:|---:|---:|
|case4|1|balanced|abba|108.175|99.874|59.621|58.975|
|case4|1|p99|abba|100.172|72.499|100.524|100.938|
|case4|448|balanced|abba|453.257|501.926|208.778|209.269|
|case4|448|p99|abba|801.387|872.323|241.353|241.793|
|case4|1|balanced|baab|107.722|99.924|60.591|60.701|
|case4|1|p99|baab|99.436|71.655|103.835|102.898|
|case4|448|balanced|baab|454.698|506.312|211.054|210.244|
|case4|448|p99|baab|802.055|876.387|242.387|244.475|
|case3|1|balanced|abba|79.834|85.980|57.983|56.663|
|case3|1|p99|abba|71.346|59.567|100.070|99.969|
|case3|448|balanced|abba|287.563|381.666|206.164|201.007|
|case3|448|p99|abba|593.017|654.933|234.226|235.721|
|case3|1|balanced|baab|82.148|86.298|57.203|60.107|
|case3|1|p99|baab|73.005|58.783|102.464|103.312|
|case3|448|balanced|baab|294.547|381.457|208.194|208.238|
|case3|448|p99|baab|595.399|667.436|237.494|237.918|

## 原论文与本实现的对应

- [MARLIN 2408.11743v1 §3.4](https://arxiv.org/html/2408.11743v1#S3.SS4)：原文将global/shared读取、下一子tile和当前TensorCore分层流水；列顺序允许下一B反量化掩盖当前列。GPT已有三L1槽和两UB bank、AIV0反量化与AIC消费；R13额外预取在同口径实测回退，不能直接照搬P=4或宣称带宽收益。需要从实际trace检查等待与生命周期。
- [QQQ 2406.09904v2 §3.3](https://arxiv.org/html/2406.09904v2#S3.SS3)：INT4→INT8融合及INT32累加，per-group与per-channel分别处理。当前使用实际step/offset整数展开和完整K INT32累加；QQQ的上移4bit并离线缩放方案改变既有权重合同，未经新的数学验证不替换。
- [QServe 2405.04532v3 §5.2](https://arxiv.org/html/2405.04532v3#S5.SS2)：compute-aware重排减少地址算术，register并行展开，多stage异步拷贝掩盖计算。当前GPT已预排packed/meta、SIMD展开，trace的weight_submit包含提交/等待，不能等同Vector忙时。QServe protective range与本输入step/offset边界不同，不改量化范围或算术顺序。
- cannbot pipeline_overlap：优先分开数据等待、scalar和结构气泡，过多overlap可产生共享总线争用。对应R16的GMM2 activation等待和projector tile等待；资料的A3百分比阈值不用于A5性能验收。
- cannbot VF/GLU完整行：冻结dtype/舍入/源数据生命周期；整行amax只有完整生产者数据到齐后可计算。GPT保留TileFlag→整行SwiGLU/quant→ActFlag→GMM2，各fragment独立，不引入全rank热循环join。
- CostModel 37条知识：1528fd9f4520提醒MIX的FIXPIPE和AIV0流水可能成为下一瓶颈；34e8bbc643cb/ee0c68a93ccd展示减少访存后Vector/LDG可成为新瓶颈。实际设备950PR_9579与库950DT_9582/910B4不同，仅用于假设排序，无校准时间预测。

三个原论文HTML、抽取段落的原anchor、版本与SHA，以及本地知识库字节全部保存。论文中的GPU加速数字不迁移到本设备。

## 下一步判据

独立完成R15同场batch4→19/9控制对照和R16 split/plain trace后，核对同rank不同fragment的重叠、phase1 activation等待、projector等待和每组结束位置。若9个return worker延长尾部而Cube不等待activation，可评估AIV1独立分组；若GMM1有限核/权重展开延长关键路径，需评估AIC/AIV0分组或生产者吞吐。当前只是两个待证假设，尚不修改候选。

**未按范式验收。** 本分析不新增NPU测量；沿用原轮快照版本，在线revision、客户StaticKernel特定API、低BS P99整数离散与full78待完成，phase trace仍待执行。
