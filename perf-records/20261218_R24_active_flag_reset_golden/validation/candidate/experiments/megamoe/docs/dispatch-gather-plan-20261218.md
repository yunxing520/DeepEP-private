# R4：连续 gather 与 AIV1 有界调度

**目标：** 处理 R3 MIX 内回退，保持已验证的 dispatch/weight 并行和原精度，按相同冷缓存/ICache/A5 快速点再对照。R3 metadata 单rank已短于原完整dispatch，首轮不同时改metadata，以便归因。

**设备证据：** R3 BS448均衡case3回退31.93%/33.26%，case4回退29.27%/29.34%；P99回退21.32%/22.30%和18.01%/18.75%。R3独立trace64个rank/负载分组都有dispatch提交和实际展开交集，约3.325～6.693µs；这不代表引擎利用率。原始记录在 `perf-records/20261218_R3_dispatch_validation`。

## 文件与合同

- 修改 `liquid_dispatch_fragment.hpp` 的 Cooperative gather arena 和 GatherStep；保留 Sender、Tail、PeerHandshake、Projector精度及MatmulBatch。通过独立编译开关选择R4，保留R3候选和基线。
- 修改 `int4_dispatch.py` 的CPU覆盖模型，支持8-row stripe参数；新增测试覆盖每个fragment行唯一写者、跨源/跨128-row packet/尾fragment边界，以及所有被AIC等待的worker旗标均会发布。
- 修改 `int4_native.py` 编译选择和缓存身份、`bench_fragment_acceptance.py` 候选开关；fixed shape和trace的生成锚点保持可核验，若只支持正常测量就先拒绝trace组合。

## 执行顺序

- [x] 先红测：把256-row fragment分为8-row stripe，worker按stripe编号模28分配；小fragment的空worker仍发布AIC等待的input-ready。每次run只在mapped位置连续且同源且全部达到packet阈值时合并。测试随机源切换、row127/128、masked空fragment和连续replay。
- [x] 初版单8-row UB bank，容量`8*(H+4)`向32B对齐，放在Projector所有TQue之前；与case4 Projector的106560B合计小于248KiB。通过同一TPipe保留手动MTE2_MTE3事件，MTE3_S保护bank重用和ready发布。先不增加双bank或AIV1权重展开，以便归因。
- [x] 每轮最多gather一个fragment的本worker stripes，先提交128-row payload quantum，再非阻塞检查输入，不能等下一fragment或未完成GMM2。projector仍以当前fragment全部tile就绪为条件。空worker的ready不省略，AIC仍等待min(rows,28)个flag。
- [x] 编译四套case/BS固定shape；EP16 Golden BS1/448/1，覆盖mask、预量化、变图专家和窗口复用。
- [x] 同一stream完整冷缓存范式准备，两个case、BS1/448、balanced/P99、ABBA/BAAB、8 replay。保存各rank/replay、真实span和原始profile。比较R3时同口径同固定shape，不用热缓存或放行端点代替。
- [ ] 无论收益、回退或失败，代码/原始输出/说明/结论同次提交推送；未完成范式项继续标为未按范式验收。随后再独立尝试AIV1半K128展开与投影quantum、metadata小消息优化以及78点扫描。

## 后续资源尝试

完整K256 producer只在AIV0，R1/R2均衡已有回退。半K128 producer99328B与case4 projector106560B合计205888B，加8-row gather32800B共238688B，低于248KiB的253952B上限；事件、UB地址、L1空slot和激活ready的依赖仍需统一设计，不能把阻塞Produce直接放入AIV1热循环。该尝试单列为下一轮，用真实trace验证并保存回退。

## R4 结果

12项相关CPU回归、四套固定shape、两case Golden和四场冷缓存profile会话均通过正确性检查。R4在全部快速点对基线仍回退：BS448均衡case3为+25.39%/+25.99%，case4为+30.52%/+30.57%；P99 case3为+24.52%/+24.23%，case4为+24.84%/+24.40%。case3均衡比R3跨会话同口径改善，其他大点没有稳定改善；正式记录附原始值及基线归一比，不把跨会话比较当作直接AB。保留为失败尝试，下一轮先处理AIV0独占完整K展开。官方StaticKernel流程、BS1 P99离散偏差、78点仍待完成，当前未按范式验收。
