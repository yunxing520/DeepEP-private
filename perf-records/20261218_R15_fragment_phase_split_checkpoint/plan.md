# R15 GMM1/GMM2 分组并发实施计划

> 当前会话直接执行，不创建子代理。用户授权持续性能优化至北京时间2026-12-18 11:00；按实际源码RED/GREEN、编译、Golden、严格冷缓存与每轮Git备份推进。

**目标：** 将28个AIC分成GMM1 19核和GMM2 9核，使两阶段按fragment标记独立推进。对比同场plain batch4及串行基线，验证并发收益能否抵消分组带来的单阶段吞吐下降。

**架构：** 从冻结r11 kernel及R14已验证的选择/control助手生成独立r15-source。batch4、SHMEM URMA、K256全权重、三slot L1、完整反量化数学不变。AIC 0～18及对应AIV0只负责GMM1，AIC 19～27及对应AIV0只负责GMM2。对应AIV1也分为19个activation projector和9个return projector，分别按本组worker分配整行。GMM2只等待19个activation worker中实际有行者。所有flags沿用原allocation与stride28，启动时仍由全部28个AIV1清理并SyncAll一次，热循环无全局join。

**技术栈：** Python narrow source generator、native JIT/cache、真实C++ Cursor/Matmul/Projector ownership及flag shim、AscendC dav-3510、EP16 SHMEM、same-stream ACLGraph/profile。

## 任务1：实际源码测试（RED）

- [x] 新建`tests/w4a8/test_fragment_phase_split.py`，先验证缺少`int4_fragment_phase_source.py`、`fragment_phase_split` native参数及benchmark selector的预期失败。
- [x] 执行真实生成的Cursor/MatmulBatch：两shape、全28 physical block、两phase disjoint owners、19/9 local block映射、完整column/K-group、sequence和三slot；empty/mixed/single expert及1→448→1全覆盖。oracle独立按19/9划分，不能仅复制生成器公式。
- [x] 执行真实Projector::Run的row/flag路径，DataCopy/数学用stub，核对activation 19worker、return 9worker，row与destination唯一归属、消费者只等待有writer的ActFlag、每次重放reset，无out-of-capacity及别名。不用此stub证明数学正确性。
- [x] native动态与四完整shape的selected manifest保留split；无split默认identity不变，with_static_shape保留选择；拒绝trace、streaming dispatch、Combine变体与batch混用。
- [x] 同场A控制保持plain batch4，B为split；每arm actual selected_library、fragment_phase_split、phase cores字段跟实际库一致，完整shape编译继承选择。

## 任务2：独立分组实现（GREEN）

- [x] 新建`python/deep_ep_experimental/megamoe/int4_fragment_phase_source.py`，严格bool selector，false返回原文。true只对精确唯一锚点替换；漂移/重复拒绝。生成`phase0Cores=19, phase1Cores=9`及static_assert总数28。
- [x] MatmulBatch的first/task step按`phase==0?19:9`，local block按phase offset映射；phase1 ActFlag wait上限19。Cube与对应AIV0进入相同phase、相同local block、相同sequence，避免L1 ring生产/消费失配。
- [x] Projector::Run的worker与row step按phase组cores，phase1 worker减19；ActFlag仍用原stride28，但只写0～18。activation/return queue、smooth和ProjectRow数学保留。
- [x] 将旧双Cursor交错循环替换为每组单Cursor完整phase循环；phase1等待已经存在的activation ready，不允许提前读取未发布激活。startup reset/SyncAll与最后FIX_M/MTE/ring排空保持。
- [x] `_compile(...fragment_phase_split=False)`加入生成器源码、生成内容SHA和`-DDEEPEP_LIQUID_FRAGMENT_PHASE_SPLIT=1`的cache identity；LiquidKernels环境和完整shape传播；默认路径不变。
- [x] benchmark从R14的实际baseline/candidate/control helpers复用，增加`--fragment-phase-split`；同场batch4 control与serial pair独立运行、独立归档。拒绝混R14 batch2/R13预取/R12 batch7/R7 cooperative credit。
- [x] 保存RED/GREEN与相关CPU回归；候选只在独立目录，不替换生产0dd000fb。

## 任务3：设备编译与检查点

- [x] 独立runtime/source hash核对，动态候选及两case×BS1/448五库bisheng；同场batch4/serial独立control生成并校验全部header SHA。
- [ ] 候选patch、代码、原始失败/通过日志、compiler输出、manifest、标准版本与说明同次Git记录，推送/bundle/容器clean同步完成再推进下一次提交。

## 任务4：设备正确性和冷缓存

- [ ] 等已在队列中的R11扫描、R14 Golden/两pair快测完成，按剩余11:00时间安排本轮。每轮先读取在线标准，保留3380004权限失败与未知revision，不将快照声称为在线版本。
- [ ] Golden两case BS1→448→1及ACLGraph，96rank独立参考与stats零误差；并发分组潜在deadlock由已有超时/device lock限定，失败原始输出也入Git。
- [ ] 每pair两case×两load×BS1/448×ABBA/BAAB各16point；每arm8replay丢前三。各pair单独1024profiler、8192rank/replay真span与准备、320A5组，核对任务真实库SHA/phase split与same-stream顺序。
- [ ] 对比同场batch4和serial分别报告P50/P95，不能跨轮混算。小BS/均衡/不均衡回退都保留；截止或失败明确未按范式验收。客户StaticKernel包/API、低BS P99整数离散、在线revision和full78未解决仍待验收。

## 依据与假设

已核对DeepEP ep16-urma的阶段掩盖、cannbot/CostModel生命周期和细粒度流水经验。两case的GMM1/GMM2理论乘加和完整weight decode工作比例均约2:1，因此19/9作为单个可检验候选；这不是本设备收益预测。固定分组可能使单fragment列数不能填满AIC，尤其小BS可能回退；同场对照是必要证据。此轮不提前展开权重，所有权重反量化保留在被测调用内。
