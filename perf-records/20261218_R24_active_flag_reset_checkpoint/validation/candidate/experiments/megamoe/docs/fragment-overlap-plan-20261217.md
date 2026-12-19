# Fragment overlap implementation plan

**Goal:** 持续优化到北京时间 2026-12-18 11:00；先形成可复验的 W4A8 跨 fragment 流水，再扩展 dispatch 与权重展开的重叠。

**Architecture:** AIC 与 AIV0 按同一设备端任务表推进 GMM1/GMM2；AIV1 消费完整 fragment 的 GMM1 结果，执行原精度规则的 SwiGLU、整行量化和 GMM2 返回量化。通信使用既有 SHMEM/URMA 对称窗口。每轮固定输入、权重、路由和验收准备，在同一 stream 中捕获。

**Tech stack:** Ascend950PR_9579、CANN 9.2.T101、bisheng dav-3510、torch/torch_npu 2.12、ACLGraph、SHMEM/URMA。

## R0：恢复、负载和范式基线

- [x] 归档活动源码、未提交 diff、标准与约定；用 Git stash 保留原分支的全部改动。
- [x] 在 `perf/megamoe-fragment-overlap-20261217` 恢复 `11e40cd820562b91c76df56aa0f1e485cac39e6c`，保留 AGENTS 和标准。
- [x] 读取标准快照；核实设备是 28 AIC / 56 AIV / 128 MiB L2，记录实际运行库身份。
- [x] 创建 `tests/w4a8/test_acceptance_workload.py`：验证扫描点、均衡/P99三项指标、TopK唯一性和样本舍弃。执行测试确认缺少实现导致断言失败后实现。
- [x] 创建 `python/deep_ep_experimental/megamoe/int4_acceptance.py`。使用整数配额生成 rank/expert 行数；每个 expert 分配到不同 token 的最少占用槽，保持每 token 8 个不同 expert；保留实际达到的指标。
- [x] 复跑上述测试，确认原始样本保留、只在汇总时舍弃前三次，16 rank 最大值与独立期望一致。开放 BS 1..512，新增点 11/16/24 已通过 case4 EP16 Golden。
- [x] 接通 `moe_comm_bench.cache.L2CacheFlusher`；128 MiB / 28 核调用完整三 buffer 方案，只 CMO 回装输入。自有 64 KiB NOP MIX kernel 的 AIC/AIV 反汇编分别核验 16384 条连续 NOP；16 rank 完成 8 次图内协议检查。
- [x] 以标准指向的 `DeepGEMM-Ascend-public` 时钟实现为参考，核验 64 轮 ping-pong、offset、同一 reference、device deadline 和放行记录；编译完成后校准。当前仍是协议检查，尚未测 MegaMoE 性能。
- [ ] 运行基线 case3/case4 × 均衡/P99 × TokenPerRank 1/448；保存原始日志和每 rank/replay。若任一范式项未满足，结论写“未按范式验收”，性能主表留空。
- [x] 将恢复清单、测试日志、负载脚本、准备代码、原始运行数据和逐项结论一次提交并推送。

## R1：跨 fragment 的计算与激活

**修改范围:** `int4_native.py`、`int4_urma.py`；新增 `int4_fragment_source.py`、`liquid_fragment.hpp`、`tests/w4a8/test_fragment_overlap.py`。默认路径保持基线，候选通过独立开关选择。

- [x] 先测试设备 fragment 划分与两深度任务序列：空专家不分配任务，尾 fragment 不越界；GMM2 只消费已完成整行量化的 fragment；连续 replay 不读取旧 flag。
- [x] 初版每批包含 4 个 fragment，深度为 2；计算任务按全局 N tile 编号分配到全部 28 个 AIC/AIV0 核对，跨批保留分配偏移。执行 `GMM1(B0), GMM1(B1), GMM2(B0), GMM1(B2), GMM2(B1), ...`，AIV1 按对应批消费。避免单个核独占整个 fragment 导致小 batch 只有少数 AIC 工作。
- [x] 每个 N tile 的 FIX 完成后发布单写者标志；AIV1 等待该 fragment 全部 GMM1 N tiles，再按行分给 28 个 AIV1。每个实际参与的 worker 完成整行激活后独立发布 ready；GMM2 等待这些 worker。完整 scratch 首版不环形复用，连续 replay 在 MIX 入口局部 join 前清标志。
- [x] AIV0 展开完整 K256/N256 B tile，复用现有 nibble、step、offset SIMD 计算；AIC 消费两 K128 平面，保留整个 K 的 INT32 累加。L1 只在读完两个平面后归还。
- [x] AIV1 复用 `row_quant::ProjectRow` 的 BF16 舍入与整行 amax/补偿除法；使用独立 UB 和 flag，GMM2 destinations 保持原始索引语义。
- [x] 以 `liquid_ep16.py` 的独立 CPU 整数参考验证 case3/case4、mask、空专家、尾块、eager 和重复 ACLGraph；保存编译失败和回退证据。
- [x] 同 stream 冷缓存、ICache、A5 准备下完成两 case 的 OFF/ON/ON/OFF 与逆序复验，保存 case4 的 16 rank 独立 AIC/AIV trace，确认不同 fragment 观测区间有交集。
- [x] 记录完整候选代码、原始数据、对照和未完成项；提交并推送。均衡回退和 P99 收益一起保留。
- [ ] 补齐完整 StaticKernel、真实算子 span 和 78 点扫描后，才能完成范式验收；当前端点数字标为旧口径。

## R1.5：固定 shape 与真实算子 span

**Files:** 新增 `python/deep_ep_experimental/megamoe/int4_static_source.py`、`tests/w4a8/test_static_shape.py`；修改 `int4_native.py`、`bench_fragment_acceptance.py`。生成头文件留在编译缓存，源头和编译身份写入本轮记录。

- [x] 先写 CPU 测试，验证 case3/case4、BS 1/448 的生成内核不再接收形状参数，Wire 只保留动态 rank，GMM1/GMM2 各有固定 N/K，fragment capacity 固定；缺少模块时断言失败。
- [x] 实现 `static_sources(headers, (H,I,local,BS))`：保留主机 ABI，移除被测设备内核及 SIMT 边界的形状参数，用 constexpr 或模板常量替代。设备上的路由、mask、专家累计行数、peer epoch 保持逐 replay 更新。
- [x] 编译缓存身份加入完整 shape、生成源码和生成器版本；同一 shape 的基线和 fragment 使用同样的固定通信与量化版本。不同 BS 不复用二进制。
- [x] 运行 CPU 绿测和 NPU 两 case/两个快速点的编译；运行独立整数参考 Golden，包含 mask、空专家及 graph 路由变化。
- [x] 在独立 profiler 会话中捕获含 L2/ICache/A5 的图，读取实际导出字段，按首个路由任务到最后 combine 任务计算每 rank/replay 算子 span。保存准备任务和被测任务边界，不把 A5 放行到完成当作算子 span。首个会话汇总写出失败，16 rank × 8 replay 的原始数据已恢复并归档。
- [x] 按标准准备并重新测两个方向的快速点；两 case、两 BS、两负载的 8192 个 rank/replay 任务边界已复算，320 个保留 replay 的 A5 skew/lateness 最大 0.001 µs。保留源码/二进制、profiler、精度及逐项结论；StaticKernel 工具链差异、BS1 P99 离散偏差和 78 点仍待核验，结论仍是“未按范式验收”。
- [x] 固定 shape 代码、四组 Golden 和首个失败 profiler 已在 `1201816` 提交并推送；双方向完整数据随 R2_static_validation 记录提交。下一步设计见 `docs/dispatch-fragment-design-20261218.md`。

## R2：dispatch 与权重展开

### R1 trace：与性能路径分开采集

1. 新增 `tests/w4a8/test_fragment_trace.py`，先执行 `python3 -m unittest discover -s experiments/megamoe/tests/w4a8 -p test_fragment_trace.py -v`。缺少 trace 模块时应失败；测试覆盖 lane 角色、溢出、不同 rank 时钟隔离、不同 fragment 区间的交集和 Chrome trace。
2. 新增 `int4_fragment_trace.py`，定义 84 lane、2048 record、每条 start/end/event/tag；单 rank 1 GHz system cycle，不跨 rank 比较时钟。报告标注 scalar observation envelope，禁止把提交区间说成引擎忙时。
3. 新增 `liquid_fragment_timer.hpp` 与 `int4_fragment_source.py`。生成独立 namespace/入口的诊断副本；沿用原同步，在已有 M_FIX、FIX_S、MTE3_S 完成处记录，原候选头文件和正常入口保持原样。源锚点缺失或重复时拒绝生成。
4. `int4_native.py::_compile` 增加 `fragment_trace=True`，只在 fragment overlap 下有效。主机代理把原 `liquid_fragment` 调用转到新增诊断入口并追加 trace 地址；不会给正式测量增加 timer。
5. `bench_fragment_acceptance.py --trace` 仅允许单 fragment arm，保存各 rank 原始 trace、区间交集和 Chrome 文件，所有测量明确 diagnostic_only。正常 ABBA 不创建 trace。
6. CPU 红绿测试与 NPU 编译完成后，待 Golden 通过再运行独立诊断。逐项记录 StaticKernel、真实算子 span 和重叠证据未完成项，随本轮日志提交 Git。

- [ ] 在 R1 可复验后，把 AIV1 的 peer owner 调度融入 MIX kernel；数据与完成标志分别发布，输入未到齐时 AIV0 可以准备独立 B tile。
- [ ] 先验证空边、epoch 重用、源段重排、同一窗口连续不同 BS 的 graph replay；禁止在 fragment 热循环中加入全 rank barrier。
- [ ] 对照原版 `RunCooperativeAiv1` 的通信、激活与归约推进；以 trace 验证 dispatch 和 dequant 的区间交集。
- [ ] 重复 R0 的范式验证、Git 记录和推送。

## R3：论文、知识库与小通信优化

- [ ] 将 MARLIN、QQQ、QServe 的展开流水/整数计算/权重访存结论对应到 R1/R2 的测量瓶颈。
- [ ] 使用 cannbot 的事件、UB/L1、MTE/Vector 规则和 CostModel 37 条知识库解释 trace；950DT_9582 模型不冒充对 950PR_9579 的校准预测。
- [ ] 对照用户指定 `perf/ep16-pure-mte-101us` 分支的小 Dispatch/Combine，优先减少短消息握手与冗余拷贝；每个主题独立测量和记录。
- [ ] 对有收益且精度正确的候选完成 78 点 × 两类负载的扫描；截止前归档最后一轮未完成项并推送。

## 单轮落盘与验收

正式记录为 `experiments/megamoe/perf-records/<YYYYMMDD>_<round>/`；包含 README、manifest、source.patch、accuracy、performance 和 acceptance。大体积 build/profile/cache 仍在 `/data03/rrh/code/improve/DeepEP-gpt/`，记录路径和哈希。在线文档 revision 未取得，使用上传快照 SHA-256 `04c7ed9866729a315335dd726a0076fe619cf3fc5325dd88111e63817aa8ef67`，不声称与线上一致。本会话直接依次执行以上任务，授权已由持续优化目标提供。
