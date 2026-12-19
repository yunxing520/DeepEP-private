# R1：Golden、冷缓存对照和阶段重叠验证

case3/case4 的候选 Golden 已通过，包含 mask、调用方预量化、累计统计及图内更换路由。独立阶段 trace 在 case4 BS448 的 16 rank 上均观察到不同 fragment 的 GMM1/SwiGLU、GMM2/SwiGLU、GMM1/GMM2 区间交集。

**未按范式验收。下表是旧口径的放行至完成端点，包含 launch gap，完整 StaticKernel 和真实算子 span 未补齐，不能用于验收。** 比值小于 1 表示当前端点下候选较快；均衡回退与 P99 收益均保留，不将候选默认打开。

| case | BS | 负载 | ABBA 基线/候选 P50 µs | ABBA 候选/基线 | BAAB 候选/基线 |
|---|---:|---|---:|---:|---:|
| case3 | 1 | balanced | 150.927 / 165.361 | 1.09564 | 1.10197 |
| case3 | 1 | p99 | 154.589 / 153.644 | 0.99389 | 1.00071 |
| case3 | 448 | balanced | 565.088 / 598.348 | 1.05886 | 1.06178 |
| case3 | 448 | p99 | 920.007 / 893.533 | 0.97122 | 0.97239 |
| case4 | 1 | balanced | 182.255 / 194.322 | 1.06621 | 1.07594 |
| case4 | 1 | p99 | 187.243 / 181.602 | 0.96987 | 0.98000 |
| case4 | 448 | balanced | 735.543 / 764.103 | 1.03883 | 1.03592 |
| case4 | 448 | p99 | 1136.445 / 1085.278 | 0.95498 | 0.95255 |

每个方向、负载与 BS 都保留 16 rank 的 8 个 replay；只在汇总时舍弃前三次。独立重算逐项核对所有 rank 的 gather 原始数据、精度、统计和 rank 最大值。`performance/comparison.json` 保留两方向全部明细。

`diagnostics/case4/` 保存独立插桩原始数据、每 rank Chrome trace、完整测量输出及最后第 7 次 replay 的重叠区间。计时副本使用独立 namespace/入口，不给正式 ABBA 插桩；沿用全部原同步点，没有新增引擎 barrier。区间是 scalar observation envelope；weight submit 不能当作引擎忙时。尚未测定真实 AIC/AIV 利用率。

BS448 的构造 P99 接近峰均比 1.7、最热 slot 51.4%、top20% 87.5%；BS1 的实际指标必须另看输入记录，不能声称精确复现三目标，case4 的 128 条路由行使 top128 slots 必然承接全部行。

候选保持 4-fragment、两批 lookahead、完整 K256 展开与整行量化。当前基线激活可用 56 AIV，候选仅 AIV1 的 28 worker；这一资源分配差异是后续诊断假设，需要结合 trace 和正式形态复验。下一步优先补齐 shape 静态化与真实算子 span，再调度 dispatch/dequant 和短 SHMEM 通信。论文/cannbot/CostModel 与参考分支身份沿用 R1 初次记录，未采用 9582 模型替代 9579。

上传标准快照 SHA-256 为 `04c7ed9866729a315335dd726a0076fe619cf3fc5325dd88111e63817aa8ef67`，在线版本未取得，不声称一致。
