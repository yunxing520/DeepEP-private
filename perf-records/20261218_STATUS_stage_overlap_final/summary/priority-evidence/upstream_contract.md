# R1：两批 fragment 流水候选（初次记录）

候选已通过编译与调度合同测试；NPU 尚未执行候选。**未按范式验收，没有性能提升结论。** 本次设备窗口检查失败：16 卡健康，16 卡均被 DeepEP-glm 的 BS448 Golden 占用；未中断该进程。排队的基线测量也未取得执行窗口。

代码以 `DEEPEP_MEGAMOE_FRAGMENT_OVERLAP=1` 选择，默认路径保持基线。每批 4 个不超过 256 行的专家 fragment，执行 `GMM1 B0, GMM1 B1, GMM2 B0, GMM1 B2, GMM2 B1, …`。AIC/AIV0 按 N tiles 分配到全部 28 核，保留各 phase 的全局 tile 偏移；AIV1 等待完整 fragment 的 N tiles 后做整行激活或返回量化。

AIV0 单独展开完整 K256/N256 B tile，复用原 SIMD nibble/step/offset 计算；两套 UB 缓冲占用 197632 B。AIC 等待 B 一次，消费两半 K128 后才归还 L1，整个 K 保持 INT32 累加。每个结果 tile 的单写者 flag 独占 128 B，FIX_S 完成后发布；各激活 worker 在 MTE3_S 完成后发布独立 ready。所有 flag 在 MIX 入口清零，入口只有一个本地 SyncAll；热循环没有全 rank barrier。完整 scratch 首版不复用。

新增完整 MoE 测量脚本 `bench_fragment_acceptance.py`，按上传快照构造均衡/P99 路由，同一 stream 捕获 L2 分核读、独立 D2D、无关 CMO、仅激活 CMO、64 KiB NOP、A5 deadline、MoE 和完成端点。保存全部 rank/replay，汇总舍弃前三次；OFF/ON ABBA 和逆序都可选。当前端点包含 stream launch gap，真实算子 span 尚待 profiler。候选 H/I 已模板固定，全链路 StaticKernel 和基线静态形态仍待补齐。

## 验证与失败证据

- 新增 4 项调度测试先失败于缺少实现，随后通过：空专家/尾 fragment 精确覆盖、两批依赖顺序、28 核全局分配与 flag/worker 合同；现有 8 项验收 CPU 测试通过。
- 初次 NPU 编译失败于 `ReadGmBypassDCache<float>` 不受 dav-3510 支持；改为 UINT32 bypass 读取并保持 FP32 位模式后编译成功。原始失败与成功日志均保存。
- 成功候选库：`liquid-d974d1a9d2a38f52714b6b638a283a34a06738b4a866a4bcadec5f99dcddffe7.so`。候选尚未通过 EP16 Golden；编译通过不证明同步、精度或性能正确。
- Golden 退出 75，设备检查显示 0 idle / 16 healthy；基线排队退出 75（队列占用）。本轮没有逐 rank/replay 性能样本，不生成替代数字。

## 参考与未完成项

原版 ep16-urma 的 AIC/AIV0/AIV1 分工用于设计；MARLIN、QQQ、QServe 的压缩权重流水见上轮已归档论文。cannbot 的异步计算、缓冲所有权和核数分配知识用于方案；CostModel MIX 条目 `1528fd9f4520` 提示 FIX/同步气泡需要检查。实际设备 950PR_9579 没有匹配的 CostModel profile，不使用 950DT_9582 预测时间。

用户指定小算子分支已读取并固定为 `faca048f0c6dec0fb35f272541215cbdb790e546`。参考实现通过 epoch packet 避免大面积清理，并在 Combine 中分别管理输入 Vector 和输出 MTE3 生命周期，跨 server 不做逐轮 fence。当前 GPT 使用 SHMEM UDMA QP0 PUT/Quiet 和对称地址映射；不能直接替换成参考的 pure MTE 指针传输而忽略现有通信契约。

剩余：候选 case3/case4 的 eager/ACLGraph/mask/count Golden、均衡/P99 的 1/448 范式对照、实际 AIC/AIV overlap trace、完整 StaticKernel、真实算子 span、78 点扫描、dispatch 与权重展开重叠、小 Dispatch/Combine 优化。截止仍为北京时间 2026-12-18 11:00；本记录是持续优化中的备份。
