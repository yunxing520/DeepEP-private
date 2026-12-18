# 分发先发全部 head，再发中段和尾段；FC1 的 head 专家由 AIV1 帮忙展开权重（2026-12-19 04:00）

状态：代码已在 ubx1 和 ubx2 完成编译（带打点和不带打点两种构建），**未按范式验收**。ubx1 从 03:00 起被同机诊断作业 `ubx16_diag` 循环占用，该作业每 60～90 秒向其他 NPU 进程发送 SIGTERM，本记录期间没有一次运行能跑完；ubx2 的容器里 HCCL 初始化失败（`hcclCommInitRootInfoConfig` 返回 4）。本目录只有代码补丁和打点分析，没有性能数字，下面的收益都是根据打点图做的估算。

## 打点图给出的两个事实

取当前提交 `e889a6e` 的带打点运行，case3、BS448、均衡负载，rank 0，时间相对 Route 起点。

1. 15 条边上的 head 到达时间相差 30 µs 以上。每条边在本 rank 开始分发后 4 µs 左右就提交完了 head、tail 和两个信号，但对端 head 最早的在 11 µs 到达，最晚的在 43 µs 到达，分发内核要到 65.5 µs 才能结束，建表和 gather 从 65.5 µs 开始。逐 rank 看，到达早的边是“接收方编号 = 发送方编号 + 1、+ 2、+ 3”的边，其余边的 head 都在 30～43 µs。也就是说队列对边有固定的服务顺序，排在后面的边要等前面的边把 tail 也发出去，head 才能上路。
2. 整包到齐的时间没有变化余地。14.7 MB 在分发开始后 78 µs 到齐，约 196 GB/s，回程也是同样的带宽。但 AIV1 等的是整包的尾段信号，等到 100 µs 才开始 gather 中段（4.7 µs）和尾段（8.7 µs），而 Cube 做完 head 专家要 42 µs，中段 gather 并不是这段的约束。

## 改动

1. `PostDispatch`：head 和 head 信号发出后，先 `Quiet` 等这条边的 head 离开本端队列，再用 `JoinSenders` 等本 rank 的 15 个发送核都走到这里，然后才发 tail。`JoinSenders` 的计数器在 `base + (16 + rank) * 128 + 96`，只增不减；每次大包调用加 15，目标值取“加 1 之前读到的值”向上的下一个 15 的倍数，所以不需要复位，对读的先后也不敏感。
2. tail 拆成两段。中段是目的端专家里第二个四分之一的行，单独 PUT 并用新信号 `middleSignal`（偏移 88）通知；剩下的行仍用 `tailSignal`（偏移 72）。接收端 AIV1 在 MIX 内核里等中段信号，到齐后 gather 中段，等尾段信号到齐后再 gather 尾段。中段到齐计数放在 `completion[21]`，`int4_urma.py` 里 `completion` 的形状从 `(21, 32)` 改为 `(22, 32)`。
3. FC1 的 head 专家由两个生产者展开。MIX 的 FC1 阶段里专家编号小于 `HeadExperts` 的权重块改成双生产者：AIV0 展开低 4 个 K32 平面，AIV1 展开高 4 个平面，Cube 的 `Consume` 在第 1 个半区等 AIV1 的标志，读完整个块后把槽位同时还给两个生产者。AIV1 用 `HeadTiles::Next` 按和 `RunGmm` 相同的任务顺序逐块展开，每 4 块看一次中段信号；中段到达后先 `CloseProducer`（等 MTE3 读完、收回 AIV1 的槽位计数），做完 gather 再 `OpenProducer` 继续。尾段 gather 放在最后一个 head 权重块之后，Cube 不用等它。
4. 两种块在 UB 里的位置统一按单生产者的布局摆放（`BankLayout<true>`），避免一种布局的拷贝还在读时另一种布局写同一个位置；独立 GMM 内核仍是紧凑布局。Cube 在 FC1 开始时给 AIV1 发初始槽位计数，AIV1 结束展开时收回，计数回到零。
5. 打点导出脚本：分发段新增“Quiet head”“Join senders”两段，记录 6/8 改为中段等待。

## 预期

- head 全部在 19 µs 内发出，MIX 提前约 13 µs 开始；中段在 head 之后到达，约在分发开始后 50 µs，早于 Cube 做完 head 专家的时间。
- head 阶段每个权重块从约 0.8 µs 降到约 0.5 µs，受 Cube 和带宽限制。两项合计，case3 BS448 均衡负载估计减少 25～40 µs，占 7%～11%。BS1 走短包路径，不经过这些改动。

## 没有验证的风险

- `Quiet` 之后的发送顺序是否如预期，要看 head 到达时间是否收敛到 20 µs 以内。
- AIV1 在 gather 和展开之间切换时，标志和槽位计数的收发是否平衡；出错的表现是挂死或结果不一致。
- 双生产者把带宽需求提高一倍，超过 1.6 TB/s 时 head 阶段的收益会小于估算。

## 文件

- `code.patch`：基于 `e889a6e` 的完整改动，涉及 `exchange.hpp`、`liquid_gmm.hpp`、`int4_urma.py`、`export_liquid_trace.py`。
- 运行日志在 ubx1 的 `improve/DeepEP-glm/logs/h2_auto_*.log`，每次都在初始化阶段被 SIGTERM 终止，没有进入重放。
