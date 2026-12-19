# R11 Combine 四行预取 Implementation Plan

> 本任务由当前 GPT 顺序执行；用户已指定只修改 DeepEP-gpt，不创建子代理。沿用 writing-plans 与 test-driven-development，代码和证据保存在本轮正式 perf-records。

**Goal:** 在固定形状串行 URMA 基线上，验证四行 MTE2 预取与四组 SIMD 寄存器归并能否降低最终 Combine 跨度。

**Architecture:** 保留 SHMEM UDMA QP0 PUT/Quiet、peer epoch 与原 Return inbox。复用已存在的 simd4 生成器，增加四个 VECIN 队列项，先预装最多四行，消费一行后补下一行；两个 VECOUT 项继续以自身 MTE3 生命周期复用。每行保持原 TopK 顺序、逐贡献 BF16 舍入、FP32 乘权与累计。

**Tech Stack:** Ascend 950PR、CANN9.2 bisheng、AscendC TQue/Reg、Python JIT、CPU C++ harness、EP16 ACLGraph profiler。

依据：Ryan `perf/ep16-pure-mte-101us` 固定提交 faca048f0c6dec0fb35f272541215cbdb790e546 的 `combine_kernel.h` 输入 Vector/输出 MTE3 分别归还及跨 server 无逐轮 fence；`r3-knowledge-map.json` 固定的 cann bot/CostModel 关于 MTE2 与 Vector 重叠、减少 UB 往返与指令开销条目。该知识库不作为950PR校准预测。R8 small-dispatch与阶段融合都出现回退，本轮只隔离改变最终 Combine。

- [ ] 创建 `r11-source`，只复制主仓库 experiments/megamoe 的 csrc/python/scripts/tests/docs，默认内核保持原样。
- [ ] 新建 `tests/w4a8/test_combine_prefetch.py`：真实生成后的 LoadContributions/LiquidCombine C++ 队列与路由测试；动态/四完整shape编译接入测试；非法选择拒绝测试。先运行并保留红测。
- [ ] 新增 `int4_combine_prefetch_source.py`，只接受四行预取，严格检查锚点。将 LoadContributions 的 VECIN 深度改为4，InitBuffer4，TokenScales4；初始化4行，消费后补第4行后继，bank模4。SIMD4 math不改。完整UB footprint为 `4*8*width+2*2*width=36*width`，H4096为144KiB，低于248KiB。
- [ ] `int4_native._compile`/`LiquidKernels` 添加默认2的 `combine_prefetch`，4只与fused URMA simd4兼容；固定shape允许simd4且不混入fragment/trace；generator进入JIT hash、flag进入manifest，with_static_shape传播。
- [ ] 修改隔离 `bench_fragment_acceptance.py` 的候选选择：显式 combine simd4/prefetch4 时使用串行计算，报告单列 candidate/fragment/combine_mode/combine_prefetch，baseline始终baseline/2。两arm均完整固定shape；Golden入口传播环境选择。
- [ ] CPU C++验证实际FIFO、所有行/列唯一写、局部/远端/无效TopK和1→448→1路由；复用已有simd4独立BF16 oracle。全回归通过后编译dynamic与四个固定case3/case4×BS1/448 binary。
- [ ] 保存候选源、patch、红绿/完整编译日志、优化说明、快照SHA与待验收项，Git commit/push/bundle/sync检查点。编译通过不作性能结论。
- [ ] GPU窗口空闲后运行两个case Golden，BS1→448→1及变路由ACLGraph，96个rank样本必须零差异。失败则记录完整失败证据，不启动性能验收。
- [ ] Golden通过后运行两case、balanced/P99、BS1/448、ABBA/BAAB、8replay，同stream L2三buffer/仅input回装→64KiB NOP→A5→算子，丢前三。保留原始rank/replay、完整profiler、正确性与准备审计。
- [ ] 输出同场真实首Route至finalCombine span及Combine task时间；16点比较、逐项验收、候选回退也Git/push/bundle/sync。在线revision、客户StaticKernel API、BS1离散P99、78点扫描未完成时明确“未按范式验收”。

最高优先级阶段并行由正在验证的R10独立服务AIV承担。本轮CPU/编译与R9测量可并行；NPU Golden及性能操作严格使用现有EP16 device lock，不重叠。
