# R0 逐项验收

标准读取时间：2026-12-17，北京时间。本轮采用上传快照 SHA-256 `04c7ed9866729a315335dd726a0076fe619cf3fc5325dd88111e63817aa8ef67`。在线 revision 未取得。**未按范式验收 MegaMoE 性能。**

| 编号 | 标准要求 | 本轮实际结果 / 证据 | 性能验收结论 |
|---|---|---|---|
| S01 | 标准与版本可复核 | 上传快照 SHA 核对一致；manifest 记录读取日期 | 快照通过；线上未比对 |
| S02 | 精度/量化完全对齐 | 两 case EP16 synthetic Golden 逐位一致，accuracy/baseline-case*.log | 精度局部通过；性能权重/input 哈希矩阵未完成 |
| S03 | 同一 stream ACLGraph | clock-protocol 16 rank × 8 replay，stream 标识与任务顺序完整 | 协议通过；完整 MegaMoE 未测 |
| S04 | 无关数据占满实际 L2 | 128 MiB L2、28 核，full read/D2D/CMO | 协议通过 |
| S05 | 三块独立 buffer | 三块 134227968 B，逐 rank 地址独立 | 协议通过 |
| S06 | 仅回装激活 | 仅 7680 B toy x 的 CMO | 协议通过；MegaMoE 输入清单未测 |
| S07 | 64 KiB NOP | AIC/AIV ELF 各 16384 条连续 NOP；validation/nop-audit.json | 通过 |
| S08 | A5 64 轮校准/约定/放行 | 每 rank 完整 64 行；最小 RTT offset、共同 reference | 协议通过 |
| S09 | 放行后立即 launch | graph 中 sleep 紧接 toy add；无中间 device task | 协议通过；完整 MegaMoE 未测 |
| S10 | SK 关、StaticKernel 开 | 无 SK 融合；固定 shape 静态生成尚未完成 | 待验收 |
| S11 | 均衡统一可复现 | CPU fixture 和 actual rank/expert 配额，validation/workloads.json | 构造通过；NPU 全矩阵未测 |
| S12 | 真实路由优先、合成可记录 | 采用明确标记的合成配额；未取得线上切片 | 合成构造通过；NPU 未测 |
| S13 | P99 三项参考指标 | BS448 三指标误差 <0.001；BS1 保留整数离散误差 | 构造通过；NPU 未测 |
| S14 | 78 点扫描 | 清单与 admission 通过；新增 11/16/24 点 case4 Golden 通过 | 全性能扫描未测 |
| S15 | quick 1/448 × 两负载 | 两 case 均衡数值通过 | P99 性能矩阵未测 |
| S16 | 舍弃前三个 replay | 独立汇总测试通过，原始值不删除；协议保留全部 8 次 | 正式性能样本未测 |
| S17 | 一次捕获更新 route/mask | Golden 图内复用路由并变更通过 | P99 扫描 buffer 更新未测 |

结论：源码恢复、负载构造、缓存/时钟协议准备有证据；不构成 MegaMoE 性能验收或业务达标。所有未测项保留，后续使用相同标准继续执行。
