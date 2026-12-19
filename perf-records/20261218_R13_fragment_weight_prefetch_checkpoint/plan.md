# R13 plain fragment 权重预取实施计划

> 当前会话执行，不创建子代理；用户已授权持续性能优化。先测试、再实现、编译和实测，各阶段独立备份。

**目标：** 在原28 AIC、AIV0权重/AIV1投影的plain fragment中，提前一个K分组发起MTE2搬运，验证能否与当前ExpandK256和MTE3重叠。

**架构：** 从r11-source复制新的r13-source，batch=4、dispatch_overlap=false、Combine baseline/prefetch2。只对生成的 liquid_fragment.hpp 修改Produce和MatmulBatch；不改SHMEM、不新增GM credit、不减少AIC，不使用R7/R7B的流式cooperative路径。权重展开仍在被测算子内，不能把离线解码结果装回L2代替测量。

**技术栈：** C++17/AscendC dav-3510、MTE2_V/V_MTE2双bank、原MTE3_V输出依赖和L1三slot ready/empty、Python源码生成、ACLGraph EP16。

## 任务1：实际producer事件测试

- [ ] 新建r13-source/experiments/megamoe/tests/w4a8/test_fragment_prefetch.py；提取真实generated PrefetchWeight/Produce/MatmulBatch，在C++ shim中运行。保持实际函数事件调用和task顺序；用独立oracle核对tile、metadata、sequence、输入bank、输出bank和L1 slot。
- [ ] shim的copy只在MTE2_V wait时完成；V_MTE2 wait必须取得已退役bank，Expand必须读取当前tile，output bank在MTE3_V前不得覆盖。验证下一tile已提交且无当前bank别名，最多两个待传输输入bank。
- [ ] 验证K组1/5/6/15/16、偶奇sequence跨phase/column、空/单expert、各shape、28核、1→448→1重放，无遗漏和重复。默认false返回原源码，锚点变动报错。
- [ ] 运行pytest保存RED，确保失败来自缺少prefetch实现而非导入/语法错误。

## 任务2：生成器和传递

- [ ] 新建int4_fragment_prefetch_source.py的`fragment_prefetch_variant(text,enabled)`，enabled严格bool。
- [ ] 把Produce中V_MTE2 wait、两次copy_gm_to_ubuf_align_v2、MTE2_V set提取成PrefetchWeight(packed,params,tile,sequence)。Produce保留MTE2_V wait、MTE3_V wait、Expand、V_MTE2释放、V_MTE3、L1empty及copy_ubuf_to_cbuf/ready原顺序。
- [ ] 在MatmulBatch每个column的K循环前发起首组PrefetchWeight；循环内先发下一组，再Produce当前组。全部仅AIV0调用；AIC消费顺序、ActFlag、FIX_S/TileFlag和SwiGLU服务不改变。
- [ ] int4_native._compile增加fragment_prefetch=False；只允许plain fused URMA fragment、batch4、无trace/fragment_trace/dispatch，Combine baseline。生成内容、生成器源码和 `-DDEEPEP_LIQUID_FRAGMENT_PREFETCH=1` 纳入cache identity；full shape manifest保留header SHA。
- [ ] LiquidKernels读取DEEPEP_MEGAMOE_FRAGMENT_PREFETCH，仅fragment生效；with_static_shape保留。benchmark增加--fragment-prefetch，与实际candidate.lib、candidate属性、environment和每arm report一致；baseline=False。
- [ ] 执行实际C++事件/coverage、四full shape、环境参数传递及相关CPU回归，保存GREEN。不得以模型顺序或单纯字符串匹配替代真实producer执行。

## 任务3：设备编译与检查点

- [ ] 上传analysis/goal-20261217/r13-source，独立cache fragment-weight-prefetch；编译动态+两case×BS1/448五库，保存原始输出、generated header及SHA，核对未混入batch7/Combine SIMD4/R7 credit。
- [ ] 同次Git保存候选源码patch、RED/GREEN、完整编译、知识依据、优化说明和待完成项。推送、bundle验证、remote clean同步完成后再推进下一次Git提交。

## 任务4：严格冷缓存实测

- [ ] 在已结束的扫描批次之间复用队列/device lock，Golden两case BS1→448→1及ACLGraph，96 rank独立参考零误差。
- [ ] 每轮前读取在线标准；3380004/view权限失败保留原文，revision未知；快照SHA04c7ed9866729a315335dd726a0076fe619cf3fc5325dd88111e63817aa8ef67。
- [ ] 两case×两load×BS1/448×ABBA/BAAB，8replay丢前三；保留16点、1024原始profiler、8192真实span/prepare、320 A5原始组、全部selected library/header SHA。
- [ ] 与同场serial、四fragment及R12数据对照。失败/回退/无收益同样记录提交；整体仍标“未按范式验收”，未取得客户StaticKernel/低BS P99/full78结果不声称符合范式。

## 依据与判断边界

已有int4_gmm_prefetch_source.py只处理liquid_gmm.hpp和liquid_gmm_pipeline.hpp的普通双AIV K128路径，native禁止该选项和fragment混用；R7/R7B是cooperative dispatch用GM credit路径。因此本候选为plain K256 producer的独立验证。

复用r3-knowledge-map.json中cannbot/CostModel的提前预取、输入生命周期及MTE/Vector并行原则。知识库SoC与本设备不完全相同，不能预测本设备收益百分比。原代码两个bank的存在不等于已重叠下一K DMA；是否缩短真实总span须上机判定。
