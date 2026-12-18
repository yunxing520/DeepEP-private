# MegaMoE 验收执行清单

来源：[用户上传的 DC/Mega 性能验收范式](acceptance-standard-snapshot.md)。登记日期：2026-12-17。

快照 SHA-256：`04c7ed9866729a315335dd726a0076fe619cf3fc5325dd88111e63817aa8ef67`。附件和保存副本逐字节一致。原飞书链接仍保留为标准来源；未获得其在线版本号，不能声称已比对线上与附件内容一致。

**本轮完成的是标准提取与执行约定。性能候选尚未按此范式验收。** 之前的 warm-cache ACLGraph、CPU 回归和合成权重测试保留为诊断证据；当前不据此宣称符合本范式。上传文件已提供完整可读正文，具体测试准备可以继续。

## 1. 每个被测 replay 的固定顺序

```text
L2 容量刷新 → 回装激活 inputs 到 L2 → 64 KiB NOP 刷新 ICache
            → A5 时钟同步放行 → 被测算子
```

全部是同一 stream 上的普通 device task，随 ACLGraph capture/replay。SuperKernel 关闭，StaticKernel 开启。同步放行后立即运行被测算子，避免插入其他 device task。缓存刷新和同步准备不混作算子性能收益；分别记录准备流程与被测算子耗时。

对 OFF/ON 每次测量都执行相同准备流程，不能只在一个 ABBA block 开始时刷新，随后用热缓存测量多个 arm。循环外预分配 buffer，避免测试循环中显存分配。

## 2. 逐项验收表

每轮填入实际值、证据路径和通过/未通过/未测结论；空项不得视为通过。

| 编号 | 原文要求或推荐配置 | 必须保存的执行证据 | 当前状态 |
|---|---|---|---|
| S01 | 标准来源与版本可复核 | 附件快照、SHA-256、读取日期；在线 revision 可读后另记 | 快照已核验 |
| S02 | 精度和量化方式完全对齐 | 每版输入/权重 dtype、量化 spec、舍入规则、权重与输入哈希、独立数值结果 | 待本轮核验 |
| S03 | ACLGraph、同一 stream | capture/replay 记录、stream 标识、device task 顺序 | 待按完整流程核验 |
| S04 | 用无关数据占满 L2 | 实际芯片 L2 容量与核数来源、buffer 大小、刷新任务 | 未执行 |
| S05 | 三块独立 source/destination/cmo buffer | 三块独立地址；分核读、D2D Copy、CMO Prefetch 的任务记录 | 未执行 |
| S06 | 回装激活 inputs，避免预热权重 | 逐 tensor 回装清单、地址、大小、CMO 或等价加载任务；仅激活驻留 | 未执行 |
| S07 | 64 KiB NOP 刷新 ICache | NOP kernel 编译产物、16384 条 NOP 的反汇编证据和执行记录 | 未执行 |
| S08 | A5 时钟校准、约定、放行 | 64 轮 ping-pong 校准、各 rank offset、all_gather 校验、reference/deadline | 未执行 |
| S09 | A5 自旋到点后立刻 launch | device task 顺序；不能用 host barrier 或 A3 小 AllReduce 替代 | 未执行 |
| S10 | SuperKernel 关、StaticKernel 开 | 实际运行与编译设置；ACLGraph 本身不证明 StaticKernel 已开 | 待确认 |
| S11 | 均衡负载构造统一、可复现 | 构造脚本、seed、路由/mask 哈希、每 rank/专家行数 | 待本轮构造 |
| S12 | 不均衡负载优先线上真实路由 | 路由切片来源、重放记录；合成时保存脚本、参数和实际三项负载指标 | 待本轮构造 |
| S13 | 不均衡参考 P99 场景 | 实际峰均比、rank 内最热 slot 占比、全局 top20% slot 承接占比 | 待本轮报告 |
| S14 | TokenPerRank 1–512 扫描 | 全量 case 清单、稠密小 batch 与后续步长；每点均衡/不均衡结果 | 未执行 |
| S15 | 快速点低时延 1、高吞吐 448 | 两类负载、两个 quick case 的完整原始记录 | 未执行 |
| S16 | replay 舍弃前三次 | 原始全部样本、明确舍弃索引；主表保留其余有效样本 | 未执行 |
| S17 | 一次捕获、逐 case 更新同一 route/mask buffer | buffer 地址稳定、copy_、replay、每 case 路由哈希 | 未执行 |

## 3. L2 与 ICache 实施约束

- 推荐完整 L2 方案：分核只读覆盖整份 L2 → 独立源/目标 D2D Copy → CMO Prefetch 再预取一整份无关数据。
- `per_core = ceil(L2_bytes / AIC核数)`，按 512 B 对齐；`buffer_bytes = per_core × AIC核数`，最后一个 block 不越界。
- 三块独立 buffer 各占一份实际 L2 容量。文中“910C 约192 MiB”不能直接充当当前950PR的已核实容量。
- 原文允许化简为 `torch.max(l2_flush_buf)`。若采用化简方案，报告其配置及与容量刷新方案的关系；主基线采用完整推荐配置。sum/zero 不能直接当作同等缓存刷新方案。
- inputs 回装清单须明确，不得把 weight 预热混入“只有激活驻留”的主基线。
- ICache 采用 `.rept 16384; nop; .endr`，目标64 KiB。不能以随便插入另一个算子替代该刷新。

## 4. 负载与扫描矩阵

**2026-12-18 用户最新范围修正：** 当前只测 `BS=[1,2,4,8,10,448,512]` 的 `case3/case4`，每个模型/BS均覆盖均衡和P99，共28个性能用例。核内打点只测两个模型的BS1/448，共8个诊断场景；打点版开销不混入未打点性能数据。此前13个BS范围及全78点扫描均保留为历史约定，不再作为当前执行范围。相同stream的缓存刷新、64 KiB NOP、A5同步、SuperKernel关闭、StaticKernel开启、丢前三replay和逐rank原始证据要求不变。已完成且属于当前范围的记录继续使用，保留原始极端样本及实际统计样本数。

文档中的不均衡参考值：

| 指标 | P99 参考 |
|---|---:|
| EP 域内 rank 最大接收路由行数 / 平均每 rank 接收行数 | 1.7 |
| rank 内最热 slot 接收行数 / 该 rank 总接收行数 | 51.4% |
| 全局 top20% slots 承接占比 | 87.5% |

这些是构造参考，不是性能达标阈值。真实路由优先；若合成，报告实际达到的指标及差异。不能用 hot2/hot4 的名称代替指标，也不能把合成热点当成线上真实路由。

原文扫描措辞为“TokenPerRank 1–512（1～16需要密集测试，按8间隔测试）”。执行清单暂按 **1–16逐点、24–512步长8** 展开，共78点；这是对步长措辞的执行解释，不是原文逐点枚举。低时延 quick 点为1，高吞吐 quick 点为448。

当前项目对照目标沿用 EP16、TopK8、capacity512、case3/case4；这属于项目配置。每个版本使用相同输入、权重、路由、mask、缓存准备和同步流程。主性能对照继续保存逐 replay 的16 rank最大值、P50/P95、A/B方向及独立复验，统计方法单独记录。

## 5. 文档未指定的事项

- 数值精度的 atol、rtol 或容错比例未给出；不能把其他知识库阈值冒充本标准。
- 绝对性能上限、最小加速百分比和尾延迟达标数值未给出；原文3–5µs、2–3µs是特性影响说明。
- 当前线上路由切片尚未取得；可以先按文档允许的合成构造测试，并准确标记数据来源。
- 950PR 的 StaticKernel 启用方式、实际 L2 容量、NOP覆盖和时钟校准仍需真实环境证据。

## 6. 单轮报告模板

保存：标准快照/版本、源码提交、编译器/CANN/torch_npu/设备与拓扑、shape/dtype、SK/StaticKernel开关、L2/ICache流程、stream/graph记录、时钟校准、输入/权重/路由哈希、负载指标、逐 replay 原始样本与舍弃索引、精度结果、逐项验收表和结论。

结论分为“按已明确范式完成验证”“有未测/未通过项”“仅诊断结果”；绝对业务达标若缺目标值则不下结论。形成可复核进展后及时提交 Git，推送受阻保留本地提交与 bundle。

参考实现：`kernels/cache_flush/cache_control.asc`；[A5 时钟同步说明](https://github.com/baimangmang3/DeepGEMM-Ascend-public/blob/release/v0.1.0/docs/megamoe-clock-align.md)；原文所列 `moe-comm-bench` 仓库及真实路由重放指南。参考代码还需针对实际环境核对。
