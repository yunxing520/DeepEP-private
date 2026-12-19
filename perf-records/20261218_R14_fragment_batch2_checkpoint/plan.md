# R14 双fragment阶段交错实施计划

> 当前会话直接执行，不创建子代理。用户已授权持续优化至2026-12-18 11:00；按测试、编译、设备验证、逐轮Git备份推进。

**目标：** 将plain fragment的batch4→2，检验更早推进SwiGLU与GMM2的效果；增加同场四fragment控制，区分批次变化和串行基线的差异。

**架构：** 从冻结r11-source复制新的r14-source，不混R13预取、R12 batch7、R7 credit或streaming dispatch。保留28 AIC、AIV0 K256权重、AIV1整行投影、原Cursor/Matmul调度、三slot L1及Tile/Act flag。唯一kernel变更为batchSize=2；SHMEM和数学不改。较小batch的启动与尾部副作用是待实测假设，不能由ceil轮次推导。

**技术栈：** Python生成器/native/benchmark、真实C++ Cursor/MatmulBatch/flag测试、AscendC dav-3510、ACLGraph EP16、原SHMEM URMA队列和device lock。

## 任务1：实际源码测试和生成器（已完成）

- [ ] 在r14-source中新建`experiments/megamoe/tests/w4a8/test_fragment_batch2.py`，复用R12实际Cursor/Matmul与flag shim，按独立batch2 oracle核对两shape、28核、空expert/单expert、偶奇K groups、跨phase sequence及1→448→1；不得只修改模型顺序。
- [ ] RED验证失败来自缺少batch2生成器/native参数/控制arm。
- [ ] 新建`python/deep_ep_experimental/megamoe/int4_fragment_batch2_source.py`，`fragment_batch_variant(text,batch)`只接受严格int 2/4，4返回原文；2只把唯一完整行`constexpr uint32_t batchSize = 4;`替换为2，锚点漂移或重复报错。
- [ ] `_compile`增加`fragment_batch=4`，2仅plain fused URMA fragment、无trace/dispatch、Combine baseline；生成器源码/生成内容/`-DDEEPEP_LIQUID_FRAGMENT_BATCH=2`进入cache identity。默认4保留原compiled identity。
- [ ] `LiquidKernels`在fragment开启时读取`DEEPEP_MEGAMOE_FRAGMENT_BATCH`，其他路径为4；`with_static_shape`保留实际batch。
- [ ] 两case×BS1/448四完整shape生成manifest保持batch2及独立cache；保存GREEN和相关CPU回归。

## 任务2：同场四fragment控制（已完成）

- [ ] `scripts/bench_fragment_acceptance.py`增加`--fragment-batch {2,4}`及`--baseline-fragment`，后者只允许plain无trace/dispatch/Combine变体。
- [ ] 默认仍创建串行A；control运行在创建SymmBuffer前令fragment开启且batch=4，candidate拷贝后实际compile batch2。固定shape时分别保留4与2。
- [ ] environment记录baseline_fragment与candidate batch；每arm report的fragment字段反映实际所选library，控制运行A/B均为true，batch字段A=4/B=2；candidate字段仍按ABBA/BAAB区分。
- [ ] CPU验证baseline factory、candidate参数、full-shape传递及报告实际身份；不要只匹配一个字符串就声称控制正确。
- [ ] 独立R14 finalizer按pair区分serial→batch2与batch4→batch2，核对每arm selected binary/header SHA及原始任务名，不把两个pair混算。

## 任务3：设备编译与检查点（编译与证据完成，Git同步待执行）

- [ ] 上传独立`analysis/goal-20261217/r14-source`，`fragment-batch2` cache；编译dynamic及两case×BS1/448五候选库，必要的control库在测试前独立编译，保存完整日志和generated SHA。
- [ ] 候选代码/patch、RED/GREEN、编译证据和优化说明放在本目录，同次Git记录，推送/bundle/容器clean同步完成后再推进下一次Git提交。

## 任务4：严格冷缓存设备验证

- [ ] 等当前R13快测结束，先启动下一R11扫描批次；在已结束的扫描批次之间安排R14 Golden与快测，沿用队列/device lock及11:00截止。
- [ ] 每轮前读取在线标准并记录revision/权限失败；快照SHA为`04c7ed9866729a315335dd726a0076fe619cf3fc5325dd88111e63817aa8ef67`，不声明与在线一致。
- [ ] Golden两case BS1→448→1及ACLGraph，96 rank独立参考零误差。
- [ ] 两pair各两case×两load×BS1/448×ABBA/BAAB；每arm8 replay丢前三。每pair16点、1024 profiler、8192 rank/replay真span及准备、320保留A5组；两pair分别审计，不以跨轮结果证明batch2独立收益。
- [ ] 相对同场batch4和serial分别给出P50/P95，失败、回退、无收益和截止未完成均记录代码及原始证据，明确“未按范式验收”。客户StaticKernel包API、低BS P99整数偏差、在线revision和full78继续列待验收。

## 知识依据与边界

复用已核对的DeepEP fragment/URMA阶段掩盖、cannbot/CostModel细粒度事件和启动气泡原则。R12 batch7在本轮均衡总跨度相对串行回退6%～14%，不证明batch2能改善，也不能跨轮断言batch7相对batch4的变化；因此本轮加入同场batch4控制。权重反量化仍在被测调用内，不使用预先展开的热权重替代范式。

## 05:52实施记录

14项RED因缺少生成器/native selector/control helpers失败，GREEN 14通过。相关回归首轮测试环境未恢复导致1失败33通过，修复隔离后34通过。实际C++任务/sequence/flag、两shape与1→448→1、完整shape selected_library/fragment_batch全部核对。15库bisheng通过，12manifest、44header SHA、391runtime文件核对。Golden和两pair冷缓存性能未执行，未按范式验收。任务1/2各项完成，任务3编译与证据完成，任务4等待设备窗口。
