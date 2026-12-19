# 性能优化记录

后续 DC/Mega 性能验收按[仓库验收规则](../AGENTS.md#dcmega-性能验收)执行。下方 2026-12-17 的 26 点数据采用热缓存、均衡路由和后半段采样，仅供历史诊断。正式对比需按新范式重测基线与候选版本。

## 2026-12-19 · EP16 按各对端的首段行数提前启动 GMM1

相对私仓 `b3353a4`，BS448 合成 P90 路由下，case3 的端到端 P50 减少 13.40 µs，case4 减少 18.65 µs。均衡路由下，BS448 两组 P50 分别增加 0.76 和 2.56 µs，BS1 的 case4 均衡回退 2.32%。本轮在 Wave 实验分支保留自适应分段。BS1 走独立短路径，单次对照无法把其波动归因于首段策略。

原来首段包含本卡前 1/8 的专家。热点集中在前几个专家时，首段可能占到整条链路发送量的一半。现在发送方先用路由前缀得到发往每张卡的首段行数。若超过均衡期望的两倍（BS448 时为 56 行），该链路先发第一个专家，余下的行并入中段。接收方在 `exchange.hpp` 的 `BuildMap` 中利用各来源的前缀确认哪些行已到齐，写入 `int4_urma.py` 多分配的一个 int64。`liquid_gmm.hpp` 和 Gather 读取同一个行数，先处理最多 512 行，再按中段与尾段信号继续。空专家也参与同步。

### 8 场景同场对照

耗时单位 µs。变化按候选相对同轮基线计算，负值表示耗时下降。P90 为路由分布，P50 和 P95 为延迟分位数。

| 用例 | BS | 路由 | 基线 P50 / P95 | 候选 P50 / P95 | P50 变化 | P95 变化 |
|---|---:|---|---:|---:|---:|---:|
| case3 | 1 | 均衡 | 100.91 / 102.63 | 101.17 / 102.10 | +0.26% | -0.51% |
| case3 | 1 | P90 | 105.15 / 108.19 | 104.58 / 107.44 | -0.54% | -0.70% |
| case3 | 448 | 均衡 | 360.13 / 363.42 | 360.89 / 364.09 | +0.21% | +0.19% |
| case3 | 448 | P90 | 491.84 / 502.74 | 478.44 / 484.60 | -2.72% | -3.61% |
| case4 | 1 | 均衡 | 111.89 / 113.37 | 114.49 / 115.20 | +2.32% | +1.61% |
| case4 | 1 | P90 | 115.56 / 118.09 | 113.26 / 115.52 | -1.99% | -2.18% |
| case4 | 448 | 均衡 | 520.76 / 523.34 | 523.32 / 526.88 | +0.49% | +0.68% |
| case4 | 448 | P90 | 662.03 / 673.02 | 643.39 / 653.77 | -2.82% | -2.86% |

按每次调用逐内核取 16 卡最大耗时，再对 20 次取中位数。BS448 P90 的 Dispatch 在 case3 从 77.64 降至 61.30 µs，case4 从 81.72 降至 62.33 µs。case4 融合计算从 484.01 增至 503.56 µs，末段 Return 从 85.54 降至 66.68 µs。各内核最慢卡可能不同，收益按同一张卡上完整前向的跨度计算。

### 方案取舍

每个版本均与 `b3353a4` 在同一组 16 进程里先后运行。下表按各自同轮基线计算 P50 变化。固定单专家虽能缩短热点路由的首段，却让均衡时可立即计算的行数过少。第二版在接收端保存专家边界，使用时再查行数。最终版在建图内的 Map 内核直接算出可读行数，省掉 Gather 和 GMM1 各自的一次间接读取。三版各测一轮，版本之间的小幅差值仍受轮间波动影响。

| 用例 | BS | 路由 | 固定单专家 | 自适应，存专家边界 | 自适应，存行数（提交版） |
|---|---:|---|---:|---:|---:|
| case3 | 1 | 均衡 | +1.05% | +0.71% | +0.26% |
| case3 | 1 | P90 | +1.09% | -2.12% | -0.54% |
| case3 | 448 | 均衡 | +1.38% | +0.22% | +0.21% |
| case3 | 448 | P90 | -2.06% | -2.69% | -2.72% |
| case4 | 1 | 均衡 | +0.61% | -0.54% | +2.32% |
| case4 | 1 | P90 | +0.94% | -2.07% | -1.99% |
| case4 | 448 | 均衡 | +2.38% | +0.58% | +0.49% |
| case4 | 448 | P90 | -1.82% | -1.45% | -2.82% |

### 验证条件和复现

Ascend 950PR × 16，CANN 9.2.T101，PyTorch 2.7.1+cpu，torch_npu 2.7.1.post11.dev20261111。case3、case4 的 H/I/E 分别为 3840/1280/384、4096/1536/640，TopK 8。两层 Liquid W4A8 GroupSize 64，BF16 输入输出，FP32 Smooth。激活种子 20261207 + rank + BS，权重种子 100、200。均衡采用 ref-balanced，种子 20261014，峰均比 1。合成 P90 种子 20261207 + BS，BS448 实际峰均比 1.4749，热点占比 31.80%，前 20% 专家占比 79.40%。BS1 对应 1.5、33.33%、79.69%（case3）或 100%（case4）。三轮各场景的路由哈希一致。

范式 SHA-256 `442626b603fd56bd83a0ed8a0adc5993b689dbb61062044895be11c6f22906ad`，参考 moe-comm-bench `ea4d4f9288c92332fd3bfa6bd5a1e9799b432755` 的建图、校时和 profiler。校时常量由 CPU 初始化后拷至设备，以避开 `OnesLike` 加载故障。预热 5 次，ACLGraph 开 StaticKernel、关 SuperKernel，固定输入地址。每次调用依次刷新 128 MiB L2、回载输入激活、执行 64 KiB NOP、按 A5 校时放行。统计每张图第 4～23 次调用的 16 卡最大 Route 至 Combine 跨度，关闭逐核打点。

三轮各 8 场景全部通过，分别复核 64 份 profiler 和 5,888 条逐卡跨度，每轮基线与候选共 256 份末次输出逐元素匹配 CPU。提交版另通过 224 组边界路由重放和 179 项 CPU 测试。数据保存在本地 `improve/DeepEP-gpt6.3/performance/`，按表中顺序依次为 `dec19-wave-one`、`dec19-wave-adaptive`、`dec19-wave-ready`。基线和提交版二进制 SHA-256 前缀分别为 `51bddf15a126`、`7137cdc259ca`。

```bash
bash ../improve/DeepEP-gpt6.3/tmp/wave-replay.sh --baseline /data03/rrh/code/improve/DeepEP-gpt6.3/tmp/wave-b3353a4 --no-trace
bash ../improve/DeepEP-gpt6.3/tmp/wave-edge.sh --bs 1 10 11 16 32 63 64 65 255 256 257 448 512 1
TORCH_DEVICE_BACKEND_AUTOLOAD=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 -m pytest -q experiments/megamoe/tests/w4a8 experiments/megamoe/tests/test_megamoe_runtime.py experiments/megamoe/tests/test_public_api.py
```

## 2026-12-19 · EP16 优先发送首段，按到达进度启动 GMM1

基线为 Wave 分支 `10cf036`。对同一候选做了两轮独立的 8 场景对照。两轮都有 7 组 P50 和 P95 同时下降。BS448 的收益以 case3 均衡最稳定，P50 分别下降 2.16% 和 1.82%。case4 BS448 P90 的 P50 收益从 1.98% 缩至 0.11%，P95 两次均下降约 2.3%。case3 BS1 P90 两次 P50 都回退，保留这一项继续跟踪。BS1 走短包 MTE，无法从大包调度推断其波动原因。

`exchange.hpp` 先批量读取路由 ID，再更新片上直方图。大包 Dispatch 通过同一条 SHMEM UDMA QP0 依次发送首段、中段和尾段。每对卡发送至少 128 行且首段占比至多 1/4 时，先互相确认首段到达，减少后续大包对首段的挤占。AIV1 根据 `liquid_gmm.hpp` 中的专家边界检查首批所需行，中段已覆盖时提前收拢首批，否则等尾段到齐。`int4_urma.py` 为两次到达分别分配计数器。逐核图增加中段和首段等待的实际位置。

每格为同轮基线 → 候选，单位 µs，括号为相对基线的耗时变化。P90 表示路由负载。

| 用例 | BS | 路由 | 第一轮 P50 | 第一轮 P95 | 复测 P50 | 复测 P95 |
|---|---:|---|---:|---:|---:|---:|
| case3 | 1 | 均衡 | 101.69 → 99.42 (-2.23%) | 103.31 → 100.91 (-2.32%) | 101.73 → 100.95 (-0.76%) | 103.30 → 102.46 (-0.82%) |
| case3 | 1 | P90 | 103.32 → 104.03 (+0.68%) | 105.50 → 106.90 (+1.32%) | 104.50 → 106.02 (+1.45%) | 107.69 → 108.99 (+1.20%) |
| case3 | 448 | 均衡 | 368.25 → 360.32 (-2.16%) | 370.07 → 362.11 (-2.15%) | 367.77 → 361.09 (-1.82%) | 368.82 → 364.01 (-1.30%) |
| case3 | 448 | P90 | 491.69 → 488.92 (-0.56%) | 504.68 → 499.01 (-1.12%) | 497.50 → 495.18 (-0.47%) | 510.65 → 509.00 (-0.32%) |
| case4 | 1 | 均衡 | 114.31 → 112.97 (-1.18%) | 115.18 → 114.51 (-0.58%) | 115.26 → 113.81 (-1.26%) | 116.83 → 115.53 (-1.11%) |
| case4 | 1 | P90 | 114.57 → 114.11 (-0.40%) | 117.40 → 115.76 (-1.40%) | 118.00 → 113.70 (-3.65%) | 120.49 → 115.46 (-4.18%) |
| case4 | 448 | 均衡 | 526.39 → 520.19 (-1.18%) | 528.88 → 523.95 (-0.93%) | 526.28 → 523.81 (-0.47%) | 530.16 → 527.50 (-0.50%) |
| case4 | 448 | P90 | 665.77 → 652.58 (-1.98%) | 680.79 → 665.07 (-2.31%) | 662.72 → 662.00 (-0.11%) | 681.61 → 665.78 (-2.32%) |

复测 case3 BS448 均衡时，逐次取 16 卡中该内核最大耗时再取中位数，Route 从 14.93 降至 12.69 µs，Dispatch 从 47.55 降至 42.81 µs，融合计算从 238.84 增至 241.04 µs。各内核的最慢卡可能不同。第一轮独立打点显示，case3 BS448 P90 的 rank 0 最长首段等待约 59 µs，尾段等待均低于 1 µs，仍可缩减首段负载。

Ascend 950PR × 16，CANN 9.2.T101，PyTorch 2.7.1+cpu，torch_npu 2.7.1.post11.dev20261111。case3、case4 的 H/I/E 分别为 3840/1280/384、4096/1536/640，TopK 8，BF16 输入输出，FP32 Smooth，两层 Liquid W4A8 GroupSize 64。激活种子 20261207 + rank + BS，权重种子 100、200。均衡用 ref-balanced，种子 20261014。合成 P90 用种子 20261207 + BS。实际峰均比、最热专家占比、前 20% 专家占比在 BS448 为 1.4749、31.80%、79.40%，BS1 为 1.5、33.33%、79.69%（case3）或 100%（case4）。

范式 SHA-256 `442626b603fd56bd83a0ed8a0adc5993b689dbb61062044895be11c6f22906ad`，moe-comm-bench `ea4d4f9288c92332fd3bfa6bd5a1e9799b432755`。复用参考工程建图、校时和 profiler。为绕开设备 `OnesLike` 初始化失败，校时用的两个 int64 常量在 CPU 初始化后拷到 NPU。每轮在同一组 16 进程内先基线后候选，预热 5 次，ACLGraph 开 StaticKernel、关 SuperKernel。每次调用刷新 128 MiB L2、回载激活、执行 64 KiB NOP、A5 时钟对齐，取 16 卡中最大的 Route 到 Combine 跨度。每次 replay 取第 4～23 次调用。打点使用独立二进制。

两轮复核 128 份 profiler、11,776 条跨度，512 份末次输出与 CPU 逐元素一致。另有 160 组边界路由和 179 项 CPU 测试通过。离线准备复核基线和候选普通二进制 SHA-256 前缀分别为 `9b4c2aa26cdc` 和 `51bddf15a126`。本地原始记录位于 `improve/DeepEP-gpt6.3/performance/` 下的 `dec19-wave-headfirst-r3`、`dec19-wave-confirm`。在 Wave 工作区执行以下命令，复测追加 `--no-trace`。

```bash
bash ../improve/DeepEP-gpt6.3/tmp/wave-replay.sh --baseline /data03/rrh/code/improve/DeepEP-gpt6.3/tmp/wave-10cf036
bash ../improve/DeepEP-gpt6.3/tmp/wave-edge.sh --bs 1 10 11 32 255 256 257 448 512 1
TORCH_DEVICE_BACKEND_AUTOLOAD=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 -m pytest -q experiments/megamoe/tests/w4a8 experiments/megamoe/tests/test_megamoe_runtime.py experiments/megamoe/tests/test_public_api.py
```

## 2026-12-19 · EP16 四批流水，GMM1 领先两批

**同场对照 `32fec3e`，8 组 P50 和 P95 均下降。** case4 BS448 P90 的 P50 减少 42.72 µs（6.04%）。case3 BS448 两组只减少 4.38 和 4.68 µs，P90 的变化接近轮间波动。原版与候选各占一个独立工作区，候选位于 `feat/megamoe-ep16-wave`。[分位数和路由](ep16-dec19-wave-lead2.csv) · [逐卡数据](ep16-dec19-wave-lead2-ranks.csv)

| 用例 | BS | 路由 | 基线 P50 / P95（µs） | 候选 P50 / P95（µs） | P50 变化 | P95 变化 |
|---|---:|---|---:|---:|---:|---:|
| case3 | 1 | 均衡 | 104.57 / 105.78 | 101.53 / 103.10 | -2.90% | -2.54% |
| case3 | 1 | P90 | 108.76 / 111.04 | 103.85 / 104.84 | -4.51% | -5.58% |
| case3 | 448 | 均衡 | 374.66 / 376.74 | 370.28 / 372.17 | -1.17% | -1.21% |
| case3 | 448 | P90 | 505.94 / 515.33 | 501.26 / 511.77 | -0.92% | -0.69% |
| case4 | 1 | 均衡 | 117.67 / 119.32 | 114.19 / 115.27 | -2.95% | -3.39% |
| case4 | 1 | P90 | 116.55 / 119.13 | 114.06 / 116.82 | -2.14% | -1.94% |
| case4 | 448 | 均衡 | 549.99 / 553.63 | 528.53 / 532.01 | -3.90% | -3.90% |
| case4 | 448 | P90 | 707.75 / 716.08 | 665.03 / 681.71 | -6.04% | -4.80% |

沿用 `595b41b` 的 UDMA 分段传输，在 `exchange.hpp` 调整大批量计算顺序。先做前三批 GMM1，接着执行第一批 GMM2、末批 GMM1，再连续完成余下三批 GMM2。AIV0 依次展开对应权重，AIV1 在前三批激活完成后开始逐批量化并提交回传。前两轮分别验证了读式分发与直写回传、UDMA 传输与单批领先。最终实现采用 PDF 方案一的专家流水，保留两层 INT32 片外中转和全量归并。BS1 使用短包 MTE 并省去起始握手。BS448 额外回传暂存区为 case3 每卡 210.22 MiB、case4 每卡 224.22 MiB。

按每次调用的最慢卡取各内核中位数。case4 BS448 P90 末段回传从 123.34 降至 80.13 µs，融合内核从 453.45 增至 456.46 µs。case3 BS448 均衡回传从 72.52 降至 40.05 µs，融合内核从 208.33 增至 236.46 µs，抵消大部分收益。独立 case3 打点中，rank 0 均衡负载第一批 GMM2 等待激活的核间中位数从上一轮 14.05 降至 0.10 µs，末批从 26.51 降至 8.59 µs。P90 末批仍等 33.98 µs。打点开启会影响调度，报告中的性能取自普通二进制。

Ascend 950PR × 16，CANN 9.2.T101，PyTorch 2.7.1+cpu，torch_npu 2.7.1.post11.dev20261111。H/I/E 分别为 3840/1280/384 和 4096/1536/640，TopK 8，阶段一两层 Liquid W4A8 K64，FP32 Smooth 与比例，BF16 输入输出。权重种子 100、200。均衡种子 20261014，合成 P90 种子 20261207+BS，目标峰均比 1.475、热点占比 31.8%、前 20% 占 79.4%。范式 SHA-256 `442626b603fd56bd83a0ed8a0adc5993b689dbb61062044895be11c6f22906ad`，moe-comm-bench `ea4d4f9288c92332fd3bfa6bd5a1e9799b432755`。复用其建图、校时和 profiler，按范式在 NOP 前回载激活，计完整 Route 至 Combine。16 进程先基线后候选，预热 5 次，ACLGraph 开 StaticKernel、关 SuperKernel，每次调用清 128 MiB L2、回载激活、64 KiB NOP、A5 校时。每图取第 4～23 次调用的 16 卡最大跨度。

复核 64 份 profiler 中的 5888 条跨度，256 份末次输出与 CPU 逐元素一致。CPU 179 项通过，另测两种形状共 208 组边界路由重放，含空路由、热点、掩码、远端与批量切换。原始目录为 `improve/DeepEP-gpt6.3/performance/dec19-wave-lead2`。以下命令在候选工作区执行。

```bash
bash experiments/megamoe/scripts/run_mega_ep16.sh --baseline /data03/rrh/code/DeepEP-gpt6.3
bash ../improve/DeepEP-gpt6.3/tmp/wave-edge.sh --bs 1 2 10 11 16 32 128 255 256 257 448 512 1
TORCH_DEVICE_BACKEND_AUTOLOAD=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 -m pytest -q experiments/megamoe/tests/w4a8 experiments/megamoe/tests/test_megamoe_runtime.py experiments/megamoe/tests/test_public_api.py
```

## 2026-12-19 · 四批流水配合 SHMEM UDMA 分段传输

同场基线 `32fec3e`，承接 `21869b9` 的按行分批和两层交错。BS=1 四组 P50 下降 1.58%～3.91%。BS=448 case4 两组下降 1.55% 和 4.00%，case3 增加 2.62% 和 2.29%。[分位数与实际路由](ep16-dec19-wave-udma.csv) · [逐卡样本](ep16-dec19-wave-udma-ranks.csv)

| 用例 | BS | 路由 | 基线 P50 / P95（µs） | 候选 P50 / P95（µs） | P50 变化 | P95 变化 |
|---|---:|---|---:|---:|---:|---:|
| case3 | 1 | 均衡 | 103.77 / 105.23 | 102.12 / 103.88 | -1.58% | -1.28% |
| case3 | 1 | P90 | 105.45 / 108.77 | 101.33 / 104.63 | -3.91% | -3.81% |
| case3 | 448 | 均衡 | 375.62 / 377.31 | 385.47 / 386.89 | +2.62% | +2.54% |
| case3 | 448 | P90 | 507.74 / 515.60 | 519.34 / 535.57 | +2.29% | +3.87% |
| case4 | 1 | 均衡 | 116.89 / 118.74 | 114.66 / 116.28 | -1.91% | -2.07% |
| case4 | 1 | P90 | 119.16 / 123.15 | 117.06 / 118.84 | -1.76% | -3.50% |
| case4 | 448 | 均衡 | 549.93 / 555.15 | 541.40 / 545.35 | -1.55% | -1.76% |
| case4 | 448 | P90 | 707.51 / 720.74 | 679.19 / 693.11 | -4.00% | -3.83% |

大批量在 `exchange.hpp` 恢复 SHMEM UDMA 首尾两段发送，收端首批最多整理 512 行，再按前三个收拢区间陆续放行。AIV1 完成前三批 SwiGLU 后开始回传，逐对端分批发送数据和比例，最后一批按 QP0 顺序发布完成信号。每个对端只有一个发送者，空批参与同步。`int4_urma.py` 为回传单独分配 16 × BS × 8 × (H+4) B 的暂存区，避免覆盖 GMM1 活跃行。BS448 case3 和 case4 每次分别增加 210.22 和 224.22 MiB。实测包括这些缓冲的读写。独立逐核图保留原来两种格式的解析能力。

按调用选最慢卡后分别统计。case4 BS448 P90 的末段 Return 从 123.58 降至 59.29 µs，融合内核从 447.87 增至 493.02 µs。case3 均衡的末段从 72.17 降至 40.27 µs，融合内核从 208.49 增至 250.71 µs。case3 均衡打点 rank 0 的末批 GMM2 等待 SwiGLU 约 26 µs，考虑延后首批 GMM2 并优先完成最后一批激活。

两版使用下节相同的设备、版本、形状、种子、K64 精度与采样流程，范式 SHA-256 `442626b603fd56bd83a0ed8a0adc5993b689dbb61062044895be11c6f22906ad`，moe-comm-bench `ea4d4f9288c92332fd3bfa6bd5a1e9799b432755`。复核 64 份 profiler 共 5888 条跨度，256 份末次前向与 CPU 逐元素相同。CPU 179 项和 96 组边界路由检查通过。原始目录为 `improve/DeepEP-gpt6.3/performance/dec19-wave-udma`。沿用下节命令，验收去掉 `--no-trace`，单独采集 case3 四组逐核图。

## 2026-12-19 · EP16 四批专家流水与 SHMEM 读式分发

基线 `32fec3e`。BS=1 取消重复的起始握手，P50 降低 1.63%～5.07%。BS=448 采用 PDF 方案一的读式分发和逐行直写回传，P50 增加 24.49%～79.39%。大批量继续选基线。实验代码在 `feat/megamoe-ep16-wave` 保留。[分位数与实际路由](ep16-dec19-wave.csv) · [逐卡样本](ep16-dec19-wave-ranks.csv)

| 用例 | BS | 路由 | 基线 P50 / P95（µs） | 候选 P50 / P95（µs） | P50 变化 | P95 变化 |
|---|---:|---|---:|---:|---:|---:|
| case3 | 1 | 均衡 | 105.05 / 106.17 | 101.25 / 102.71 | -3.62% | -3.25% |
| case3 | 1 | P90 | 109.76 / 112.66 | 104.19 / 106.73 | -5.07% | -5.27% |
| case3 | 448 | 均衡 | 375.29 / 377.74 | 673.21 / 688.53 | +79.39% | +82.28% |
| case3 | 448 | P90 | 500.18 / 517.11 | 790.36 / 806.33 | +58.01% | +55.93% |
| case4 | 1 | 均衡 | 117.88 / 120.18 | 114.88 / 115.69 | -2.55% | -3.74% |
| case4 | 1 | P90 | 117.53 / 120.11 | 115.61 / 117.62 | -1.63% | -2.07% |
| case4 | 448 | 均衡 | 549.60 / 553.72 | 723.40 / 732.63 | +31.62% | +32.31% |
| case4 | 448 | P90 | 708.33 / 717.16 | 881.76 / 910.46 | +24.49% | +26.95% |

`liquid_gmm.hpp` 按每卡实际行数切四批，向上对齐专家内已有 M256 分片。AIC 和 AIV0 共用跨层连续的四槽 L1 流水，按 G1₀、G1₁、G2₀、G1₂、G2₁、G1₃、G2₂、G2₃ 推进。每批 FIX 写完后由 AIV1 处理激活和前一批回传，最后一批用 56 个向量核。两层保留 INT32 落 GM 和 BF16 舍入，全量 TopK 就绪后按槽位顺序归并。片上 Gate/Up 交接、元数据与输入量化并发及提前归并仍是理论假设。

`exchange.hpp`、`liquid.hpp` 和 `int4_urma.py` 在大批量时把打包结果放进 SHMEM，发送前缀，按源卡绝对位置拉取数据。首批 Gather 至多 512 行，后续按收拢进度放行。向量核把 INT8 和 FP32 比例直接写回来源卡。每次发布回传前所有读取都已结束，下一轮 Dispatch 复用输入区。回传区单独按容量定位，下一轮回传要先收到所有对端的新 Dispatch 序号。小包沿用 MTE，超过 8 行的短路径对端沿用 UDMA。

case3 均衡 BS=448 每次选最慢卡再分内核取中位数，Dispatch 从 44.69 降到 11.65 µs，首批 Gather 从 4.21 增至 22.25 µs，融合内核从 207.06 增至 487.00 µs，末段回传从 72.60 增至 102.23 µs。独立打点中 rank 0 前三批量化及直写各占约 77、73、74 µs，挤占后两批激活时间。该组打点只用于诊断。

Ascend 950PR × 16，CANN 9.2.T101，PyTorch 2.7.1+cpu，torch_npu 2.7.1.post11.dev20261111。case3 和 case4 的 H/I/E 为 3840/1280/384 和 4096/1536/640，TopK 8，阶段一两层 Liquid W4A8 K64，FP32 Smooth 与比例，BF16 输入输出。权重种子 100、200。合成均衡种子 20261014，合成 P90 种子 20261207+BS，目标峰均比 1.475、热点 31.8%、前 20% 占 79.4%。范式 SHA-256 `442626b603fd56bd83a0ed8a0adc5993b689dbb61062044895be11c6f22906ad`，moe-comm-bench `ea4d4f9288c92332fd3bfa6bd5a1e9799b432755`。复用其建图、校时和 profiler，按范式在 NOP 前回载激活，以 Route 至 Combine 为边界。两版同一组进程先后执行，预热 5 次，ACLGraph 开 StaticKernel、关 SuperKernel。每调用清 128 MiB L2、回载输入、64 KiB NOP、A5 校时。每图取第 4～23 次调用的 16 卡最大跨度。复核 64 份 profiler 共 5888 条跨度，256 份末次前向与 CPU 逐元素相同。CPU 179 项通过。另测两种形状，BS 1、10、11、448、512、1 共 96 组边界重放通过，覆盖空卡、热点、掩码和跨批量复用。

原始目录为 `improve/DeepEP-gpt6.3/performance/dec19-wave`，另采 case3 四组打点。复测时去掉 `--no-trace` 可同场采图。

```bash
bash experiments/megamoe/scripts/run_mega_ep16.sh --baseline /data03/rrh/code/DeepEP-gpt6.3 --no-trace
bash ../improve/DeepEP-gpt6.3/tmp/wave-edge.sh --bs 1 10 11 448 512 1
TORCH_DEVICE_BACKEND_AUTOLOAD=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 -m pytest -q experiments/megamoe/tests/w4a8 experiments/megamoe/tests/test_megamoe_runtime.py experiments/megamoe/tests/test_public_api.py
```

## 2026-12-19 · EP16 小包 MTE 与首批专家提前启动

对照 `a3b912c`。两轮均固定阶段一 K64，先测基线，再用同一组 16 个进程测候选。第二轮 8 组 P50 降低 0.13%～5.73%，P95 降低 0.56%～6.23%。case3 BS448 均衡只快 0.48 µs，接近波动范围。第一轮观察到其他任务共卡，第二轮抽查时只有本任务，未连续监控独占。两轮均保留原始样本。[分位数、路由与二进制哈希](ep16-overlap-20261219.csv) · [第二轮逐卡数据](ep16-overlap-20261219-ranks.csv)

| 用例 | BS | 路由 | 基线 P50 / P95（µs） | 第二轮 P50 / P95（µs） | P50 变化 | P95 变化 |
|---|---:|---|---:|---:|---:|---:|
| case3 | 1 | 均衡 | 109.97 / 111.73 | 104.21 / 104.84 | -5.23% | -6.17% |
| case3 | 1 | P90 | 114.57 / 115.60 | 108.01 / 110.21 | -5.73% | -4.67% |
| case3 | 448 | 均衡 | 375.25 / 378.24 | 374.77 / 376.13 | -0.13% | -0.56% |
| case3 | 448 | P90 | 517.73 / 522.91 | 500.80 / 512.74 | -3.27% | -1.94% |
| case4 | 1 | 均衡 | 123.71 / 125.27 | 116.76 / 117.47 | -5.61% | -6.23% |
| case4 | 1 | P90 | 122.85 / 124.82 | 117.50 / 119.09 | -4.35% | -4.60% |
| case4 | 448 | 均衡 | 563.85 / 566.65 | 550.35 / 552.45 | -2.39% | -2.51% |
| case4 | 448 | P90 | 719.28 / 726.91 | 705.41 / 717.46 | -1.93% | -1.30% |

第一轮 `dec19-mte` 在 `exchange.hpp` 将短路径每对端至多 8 行的 Dispatch 和 Return 改为 SHMEM 对称地址上的 MTE 搬运。前缀、INT8 和 FP32 比例占独立 UB 区间，按实际字节回写，等待 MTE3 完成后发序号。空边照常握手，超过 8 行走原有 UDMA。BS1 四组 P50 降低 4.05%～5.86%。BS448 未走小包分支，case3 P90 增加 0.0035 µs，case4 均衡增加 0.28%。

第二轮 `dec19-head` 加入 `liquid_gmm.hpp` 与 `exchange.hpp` 的分段调整。大批量首段从 1/4 缩到 1/8 专家，AIV0 提前展开第一层权重，AIC 处理首段时 AIV1 收拢其余输入。中间分界维持 1/2，回传按独立的首 1/4 专家写回信号和行数上限推进。打点区分 MTE 和 UDMA。case3 BS448 均衡最慢卡进入融合内核前的中位时间从 89.00 降到 72.24 µs，融合内核从 193.80 增到 207.37 µs。候选的均衡打点里 rank 0 的 AIC 等中段收拢中位数 22.91 µs。P90 热点卡首段仍有 1,995 行，后续可在专家内按行分段。

Ascend 950PR × 16，CANN 9.2.T101，PyTorch 2.7.1+cpu，torch_npu 2.7.1.post11.dev20261111。case3、case4 的 H/I/E 分别为 3840/1280/384、4096/1536/640，TopK 8。两层权重种子 100、200，合成均衡种子 20261014，P90 种子 20261207+BS，目标峰均比 1.475、热点占比 31.8%、前 20% 专家占比 79.4%。实际分布见 CSV。范式 SHA-256 `442626b603fd56bd83a0ed8a0adc5993b689dbb61062044895be11c6f22906ad`，moe-comm-bench `ea4d4f9288c92332fd3bfa6bd5a1e9799b432755`。沿用其建图、校时与 profiler，按本地范式在 NOP 前回载输入，按完整 Route 至 Combine 计时。StaticKernel 开、SuperKernel 关，预热 5 次，ACLGraph 每次调用刷新 128 MiB L2、回载激活、64 KiB NOP、A5 校时。每次取 16 卡最大跨度，统计第 4～23 次。两轮共复核 64 份 profiler 表、11,776 条逐卡跨度，末次输出逐卡与 CPU 一致。第二轮另采 case3 四组打点。CPU 179 项通过，K64 边界重放按 1、2、10、11、448、1 覆盖两种形状，96 次路由检查通过。

原始目录 `improve/DeepEP-gpt6.3/performance/dec19-{mte,head}`。首轮在下列验收命令后加 `--no-trace`，第二轮使用下列命令。边界脚本复用 12 月 18 日的路由测试并切换为 K64，增加 8 行临界点。

```bash
LAB=/data03/rrh/code/improve/DeepEP-gpt6.3
git worktree add --detach "$LAB/tmp/ep16-dec19-a3b912c" a3b912c
bash experiments/megamoe/scripts/run_mega_ep16.sh --baseline "$LAB/tmp/ep16-dec19-a3b912c"
bash "$LAB/tmp/dec19edge.sh" --bs 1 2 10 11 448 1
TORCH_DEVICE_BACKEND_AUTOLOAD=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 -m pytest -q \
    experiments/megamoe/tests/w4a8 experiments/megamoe/tests/test_megamoe_runtime.py \
    experiments/megamoe/tests/test_public_api.py
```

## 2026-12-18 · 阶段一按任务书切换到 LiquidQuant GroupSize=64

**8/8 场景通过精度检查。** 每个场景逐卡核对最后一次前向的 BF16 输出，128 份结果与 CPU 参考逐元素一致。采样期间 16 张卡上还各有一个其他 Python 进程。以下耗时用于记录本次 K64 验证，独占性能待复测。历史 K256 与本轮的量化分组、合成权重参数和设备负载有差异，耗时变化仅供参考。

基于 `07dfc29`，FC1、FC2 均通过 `IntWeightSpec.liquid64` 指定每 64 个 K 值一组。每个 N256 × K256 计算块使用四组独立的 UINT8 步长与偏移，共 2 KiB。小批量两个 AIV 各解两组，大批量由 AIV0 顺次解四组。按组校验字节进位，按组长区分编译缓存，原有 `liquid256` 接口仍可加载旧权重。两层使用各自的专家共享 FP32 Smooth、INT8 逐行激活与 FP32 比例，按整 K 做 INT32 累加，保留 BF16 舍入、INT8 回传和 BF16 输出。

| 用例 | BS | 负载 | 历史 K256 P50 / P95（µs） | 本轮 K64 P50 / P95（µs） | P50 变化 | P95 变化 |
|---|---:|---|---:|---:|---:|---:|
| case3 | 1 | 均衡 | 107.57 / 109.85 | 109.75 / 111.05 | +2.02% | +1.09% |
| case3 | 1 | P90 | 113.95 / 115.77 | 114.81 / 115.70 | +0.75% | -0.06% |
| case3 | 448 | 均衡 | 378.17 / 381.87 | 374.78 / 378.25 | -0.90% | -0.95% |
| case3 | 448 | P90 | 525.90 / 530.41 | 516.68 / 523.97 | -1.75% | -1.21% |
| case4 | 1 | 均衡 | 157.62 / 158.99 | 122.08 / 125.11 | -22.55% | -21.31% |
| case4 | 1 | P90 | 163.27 / 164.88 | 123.39 / 124.64 | -24.43% | -24.41% |
| case4 | 448 | 均衡 | 587.33 / 590.78 | 565.10 / 567.92 | -3.79% | -3.87% |
| case4 | 448 | P90 | 731.16 / 735.64 | 718.78 / 722.16 | -1.69% | -1.83% |

case3 BS=1 均衡、P90 的 P50 较历史值分别增加 2.02% 和 0.75%。其余六组的 P50 均低于历史值。后续优化以同分组、同权重、同路由的 K64 复测作对照。[历史 K256](ep16-p90-20261218.csv) · [K64 分位数、路由与内核哈希](ep16-k64-p90-20261218.csv) · [K64 逐卡耗时](ep16-k64-p90-20261218-ranks.csv)

Ascend 950PR × 16，CANN 9.2.T101，驱动 25.9.0，Python 3.11，PyTorch 2.7.1+cpu，torch_npu 2.7.1.post11.dev20261111。case3、case4 的 H/I/E 分别为 3840/1280/384、4096/1536/640，容量 512，TopK 8，BF16 输入。合成权重种子 100、200，输入种子 `20261207 + rank + BS`。均衡路由种子 20261014，合成 P90 种子 `20261207 + BS`。范式 SHA-256 `442626b603fd56bd83a0ed8a0adc5993b689dbb61062044895be11c6f22906ad`，`moe-comm-bench` 提交 `ea4d4f9288c92332fd3bfa6bd5a1e9799b432755`。

一次占卡，StaticKernel 开、SuperKernel 关。形状预热 5 次，图内逐次刷新 128 MiB L2、回载输入、清 64 KiB ICache，按 A5 校时放行。每场景保留第 4～23 次调用的 16 卡最大 Route 至 Combine 耗时。profiler 退出时提示可能缺数据，已重新解析 32 份表，2,944 条逐卡计时与原始记录逐项匹配。最大校正放行差 0.008 µs，校时误差上界最大 112.027 µs。原始目录为 `improve/DeepEP-gpt6.3/performance/GPT63-EP16-20261218-K64-P90`，设备采样见 `improve/DeepEP-gpt6.3/logs/ep16/k64-p90-devices.log`。

CPU 测试 179 项通过。两种分组的单、双 AIV 权重布局均按两种模型形状做了 CPU 逐字节复核。全量均衡与 P99 的 128 个场景通过离线准备。

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 -m pytest -q \
    experiments/megamoe/tests/w4a8 experiments/megamoe/tests/test_megamoe_runtime.py \
    experiments/megamoe/tests/test_public_api.py
bash experiments/megamoe/scripts/run_mega_ep16.sh --no-trace
bash experiments/megamoe/scripts/run_mega_ep16.sh --prepare-only --full --no-trace
```

## 2026-12-18 · EP16 验收脚本与逐卡数据复核

下表和[逐次统计](ep16-p90-20261218.csv)对应基线 `500c85f` 与首段回传版 `92ee634`。本次补充[逐卡原始耗时](ep16-p90-20261218-ranks.csv)，每行保留一次 replay 的 23 次完整前向耗时及末次输出错误数。按 `run`、`case`、`bs`、`load` 分组，对每次调用取 16 卡最大值，舍弃第 1～3 次，计算 P50、P90、P95、P99。重新解析 256 份 profiler 表，共 5,888 次逐卡计时，逐次结果、分位数、路由及两版内核哈希均与归档一致。8 个场景的 P50、P95 均下降，基线共卡限制了收益判断。

[启动脚本](../experiments/megamoe/scripts/run_mega_ep16.sh)在一次 EP16 占卡期间运行[测试入口](../experiments/megamoe/tests/w4a8/bench_mega_ep16.py)，按批次分组采集并生成 Markdown、CSV 和 ZIP。`--no-trace` 运行 8 个均衡和 P90 场景。`--full` 运行 case3、case4 的均衡和合成 P99，BS 为 1～16 及 32～512（步长 32），共 128 个场景。静态 URMA 的准备、前向和计时器共用 BS 1～512 的容量检查。

本地 W4A8、运行时及公开 API 测试共 176 项通过。全量模式已离线验证内核库及 128 组路由。分组解析和报告导出使用上面的历史采集数据复核。新增 BS 的设备精度和全量 P99 耗时待上板验证。

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 -m pytest -q \
    experiments/megamoe/tests/w4a8 experiments/megamoe/tests/test_megamoe_runtime.py \
    experiments/megamoe/tests/test_public_api.py
bash experiments/megamoe/scripts/run_mega_ep16.sh --prepare-only --full --no-trace
```

## 2026-12-18 · EP16 首段回传与 GMM2 并行

基线 `500c85f`。在 `liquid_gmm.hpp` 由 FIX 发布首批专家结果，`exchange.hpp` 的 28 个 AIV1 量化最多四分之一的行，15 个 AIV1 通过 SHMEM PUT 回传首段。按来源和专家前缀衔接其余三段，`int4_urma.py` 为写回与发送增加两个计数器。小 BS 走原短路径。逐核图脚本识别独立的首段量化、等待与提交事件。

| 用例 | BS | 负载 | 基线 P50 / P95（µs） | 当前 P50 / P95（µs） | P50 变化 |
|---|---:|---|---:|---:|---:|
| case3 | 1 | 均衡 | 109.13 / 110.78 | 107.57 / 109.85 | -1.42% |
| case3 | 1 | P90 | 117.25 / 119.87 | 113.95 / 115.77 | -2.81% |
| case3 | 448 | 均衡 | 395.80 / 398.03 | 378.17 / 381.87 | -4.45% |
| case3 | 448 | P90 | 546.26 / 549.56 | 525.90 / 530.41 | -3.73% |
| case4 | 1 | 均衡 | 162.48 / 163.66 | 157.62 / 158.99 | -2.99% |
| case4 | 1 | P90 | 166.98 / 168.55 | 163.27 / 164.88 | -2.23% |
| case4 | 448 | 均衡 | 601.82 / 604.88 | 587.33 / 590.78 | -2.41% |
| case4 | 448 | P90 | 755.64 / 761.08 | 731.16 / 735.64 | -3.24% |

两版 8 个场景末轮各 16 卡 BF16 输出逐元素匹配 CPU 参考。基线有共卡，测得的 BS448 差值仅供参考。BS1 波动不能归因于首段改动。[实测样本、路由和二进制哈希](ep16-p90-20261218.csv)

16 张 950PR，CANN 9.2.T101，驱动 25.9.0，Python 3.11，PyTorch 2.7.1+cpu，torch_npu 2.7.1.post11.dev20261111。H/I/E 为 3840/1280/384 和 4096/1536/640，容量 512，TopK 8，合成 Liquid W4A8。`moe-comm-bench` 版本 `ea4d4f9288c92332fd3bfa6bd5a1e9799b432755`，范式 SHA-256 `442626b603fd56bd83a0ed8a0adc5993b689dbb61062044895be11c6f22906ad`。预热 5 次前向，StaticKernel 开，SuperKernel 关，ACLGraph 内逐次刷新 L2、预取输入、清 ICache、A5 校时对齐。每次取 16 卡最大 Route 至 Combine 跨度，保留第 4～23 次调用。两版分别采集，原始记录位于 `improve/DeepEP-gpt6.3/performance/ep16-overlap-GzFPQRba/{megaP90base,megaP90current}`。单次占卡复现入口如下。

```bash
bash experiments/megamoe/scripts/run_mega_ep16.sh --no-trace --baseline /data03/rrh/code/improve/DeepEP-gpt6.3/performance/ep16-overlap-GzFPQRba/control500
```

## 2026-12-18 · EP16 提前派发、双 GMM 融合与回传通知候选

基线 `37b1520`。在 14:00 前暂停上板期间完成本地修改。下表为暂停前的**基线打点诊断**。候选的编译、精度、普通库 A/B、回退项和全看板均待验证。

| case3 BS448 | 基线事件 p50 / p95 µs | 逐轮最慢入站首段等待的最大值 µs | 末轮 16 卡输出错误数 |
| --- | ---: | ---: | ---: |
| 均衡 | 424.18 / 735.48 | 52.8 | 0 |
| 合成 P99 | 712.34 / 724.76 | 95.1 | 0 |

使用下方 R5 同一套 16 卡 950PR、CANN 9.2.T101、驱动 25.9.0、Python 3.11、torch 2.7.1+cpu、torch_npu 2.7.1.post11.dev20261111。范式 SHA-256 `04c7ed9866729a315335dd726a0076fe619cf3fc5325dd88111e63817aa8ef67`。BF16 输入，Liquid W4A8，H/I/E 为 3840/1280/384，TopK 8，容量 512。StaticKernel 开，SuperKernel 关，固定地址 ACLGraph，单流 128 MiB L2 刷新、输入回载、64 KiB NOP、A5 校时放行，提前量 200000 µs，记录全前向事件。每负载 11 轮丢弃前 3 轮，每轮取 16 卡最大值，最大校正放行差 0.007 µs。均衡每卡 3584 行，合成 P99 峰均比 1.7001，热点占比 51.40%，前 20% 专家占比 87.72%。输入种子 `20261207 + rank + BS`，P99 种子 `20261207 + BS`。保留样本见[数据表](ep16-20261218.csv)的 `cold37-trace`。原始数据在 `$LAB/cold37.jsonl` 和 `$LAB/cold37/`，`$LAB` 为下文的 `ep16-overlap-GzFPQRba` 目录。采集命令在 `$LAB/control37/experiments/megamoe` 下运行，复测需更换输出名。

```bash
bash "$LAB/shared.sh" run cold37 "$LAB/cold_trace.py" cold37 --cases case3 --bs 448 --iters 8 --lead 200000
```

热图 `dec18detail` W01、W02 的 15 个对端都在等 rank 2 复用握手，rank 2 的事件耗时减去 Route 至 Combine 跨度分别为 344.16、348.26 µs。冷缓存均衡 W07、W09 最慢变为 rank 4，事件分别 734.64、735.94 µs，打点外约 326、329 µs。两轮各卡 Dispatch 窗口最长约 78、81 µs。打点外差值包含首尾两端，现有计时器无法进一步定位。P99 首段拥塞更突出，路由把热点集中在首批专家。

- `exchange.hpp` 按容量固定回传窗口，上一轮 Return 发布后允许快卡先写下一轮 Dispatch。短路径沿用 MTE 握手。参考 GLM 第 27 轮传输记录，大批量沿用 SHMEM QP0 的 RO 数据 PUT，以 SO PUT 将本轮序号写入每对端 128 B 槽的 64、72、80 B 偏移，依次发布首段、尾段、回传。空边也推进。收齐入站尾段立即 Gather，出站 Quiet 推迟到 AIV1 做完 SwiGLU，保留源张量直至 MIX 结束。首 1/4 专家后再分 1/4、1/2 两次放行 Cube。首段仍依赖全部对端的路由前缀。
- `liquid_gmm.hpp`、`liquid.hpp`、`int4_urma.py` 在同一 MIX 核内连续执行两层 GMM。每组 AIV0 做完本组 GMM1 权重就接续解包 GMM2，复用四槽 L1 和双缓冲 UB。AIV1 分八段完成 SwiGLU 并在 MTE3 写回后通知。Cube 按对应段等待，GMM2 复用已消费的 H 宽 INT32 行。相较独立 GMM2，权重生产由双 AIV 改为单 AIV，需要实测吞吐影响。
- Return 将 GMM2 输出按通道和行尺度还原、舍入、逐行量化，再按来源回传 INT8 和 FP32 scale。每对端最后一段有效行就绪时发整段 scale，利用同 QP 有序通知与本地 Quiet 重叠。Combine 仍在所有结果就绪后按原 TopK 顺序加权。参考原生 `TryDispatch`、`TryCombine` 和 GLM 的发送与收拢分工。
- 逐核图补充本卡事件与打点外时长、对端编号、前缀、scale、首尾段行数和信号、两次收拢等待、分段 SwiGLU 等待及延后 Quiet。融合窗口按首个 Cube 进入 GMM2 划分，SwiGLU 的实际时段在 AIV1 轨迹。静态核对 10 个 C 接口与 ctypes 参数数量、14,440 组形状和容量组合的窗口边界。

## 2026-12-18 · EP16 分段 Dispatch 与逐核流水

### 同场短测

比较 `78f59a7`（A，上一轮工作区快照）和本轮（B）。两组都已融合 GMM1 和 SwiGLU。本轮 [exchange.hpp](../experiments/megamoe/csrc/kernels/mega_moe_urma/int8_int4/exchange.hpp) 在 SHMEM URMA 的 QP0 上先发专家前缀、整段 scale 和前 1/4 专家的 INT8 数据，后发剩余数据。两次有序原子通知分别发布首段和尾段，空边也推进计数。首段就绪后 AIC 启动 GMM1，AIV0 反量化，15 个 AIV1 完成 Quiet 和尾段等待，28 个 AIV1 收拢剩余行后按 FIX 就绪顺序做 SwiGLU。Cube 只在首次访问尾段前等待收拢完成。GMM2 仍在激活完成后启动。BS1 走短路径。

配置与下节 R5 一致，范式 SHA-256 `04c7ed9866729a315335dd726a0076fe619cf3fc5325dd88111e63817aa8ef67`。每卡 448 token，每个 case 顺序 ABBA，每段每负载各 replay 15 次，舍弃最初 3 次，每版本汇总 24 个逐轮 16 卡最大值。每段检查末轮所有 rank 输出。均衡与合成 P99 固定图地址切换。A、B 非打点库 SHA-256 前缀分别为 `7fed0c1bcb48`、`b6951ae40bff`。B 打点改动前后普通库逐字节相同。原始数据位于 `$LAB/dec18pair{0A,1B,2B,3A}.jsonl`，下表和本日其他抽测的全部保留样本与实际分布见[数据表](ep16-20261218.csv)。

| BS448 | A p50 / p95 µs | B p50 / p95 µs | p50 变化 | p95 变化 |
| --- | ---: | ---: | ---: | ---: |
| case3 balanced | 463.01 / 487.47 | 443.02 / 507.33 | -4.32% | +4.07% |
| case3 p99 | 729.17 / 739.19 | 708.13 / 713.66 | -2.88% | -3.45% |
| case4 balanced | 727.76 / 733.66 | 682.47 / 698.69 | -6.22% | -4.77% |
| case4 p99 | 954.95 / 980.87 | 940.05 / 952.49 | -1.56% | -2.89% |

四点 p50 下降。case3 均衡 p95 回退 4.07%，且 A 两段的中位数从 441.80 漂移到 485.63 µs。保留候选供复测，尚未验收全看板。另一次独立快测对照 `94079b6`，各点 23 次丢弃前 3 次，原始数据为 `$LAB/dec18{base,mix}.jsonl`。该对照同时包含 R5 的变化。

| case | BS | 负载 | 94079b6 p50 / p95 µs | B p50 / p95 µs | p50 变化 |
| --- | ---: | --- | ---: | ---: | ---: |
| case3 | 1 | balanced | 266.68 / 324.01 | 172.94 / 704.44 | -35.15% |
| case3 | 1 | p99 | 264.43 / 671.70 | 268.68 / 2288.85 | +1.61% |
| case3 | 448 | balanced | 468.11 / 486.30 | 421.26 / 737.69 | -10.01% |
| case3 | 448 | p99 | 717.01 / 719.81 | 720.77 / 729.18 | +0.52% |
| case3 | 512 | balanced | 530.95 / 535.93 | 471.00 / 744.38 | -11.29% |
| case3 | 512 | p99 | 827.17 / 834.07 | 814.19 / 819.70 | -1.57% |
| case4 | 1 | balanced | 283.46 / 689.71 | 283.23 / 287.68 | -0.08% |
| case4 | 1 | p99 | 281.87 / 688.15 | 282.27 / 289.83 | +0.14% |
| case4 | 448 | balanced | 662.45 / 835.88 | 646.38 / 655.60 | -2.43% |
| case4 | 448 | p99 | 951.53 / 956.49 | 923.07 / 929.31 | -2.99% |
| case4 | 512 | balanced | 722.73 / 846.66 | 703.47 / 801.80 | -2.66% |
| case4 | 512 | p99 | 1076.51 / 1081.97 | 1039.15 / 1046.93 | -3.47% |

case3 BS1 P99 一次 32445.81 µs，BS448、512 均衡 p95 上升。所有样本按范式保留。短路径波动大，不能将 BS1 差异归因于大批量改动。所有组最大放行偏差 0.007 µs。旧 `R10b.log` 的 case3 BS512 是 rank 3 进入设备等待时已晚 5676.978 µs，触发校时断言。本轮保留该断言，放行提前量取 200000 µs。两 case 的 BS1 → 448 → 512 → 1 CPU Golden 和变路由 ACLGraph 通过，共 128 条逐 rank 前向记录零误差。额外 BS448 空、仅首段、仅尾段、远端、极热、混合掩码及原路由共 14 组输出和专家统计通过。边界测试首次在创建 SymmBuffer 时 HcclAllgather 失败，重跑见 `dec18edge2.log`。W4A8 CPU 回归 135 项通过。以下命令在各版本 `experiments/megamoe` 下执行，`$LAB` 为下节定义的工作区实验目录，`dec18control` 从 `78f59a7` 导出。重跑使用新日志名。

```bash
bash "$LAB/shared.sh" run dec18gold tests/w4a8/liquid_ep16.py --bs 1 448 512 1
bash "$LAB/shared.sh" run dec18edge2 "$LAB/dec18edge.py" --bs 448
bash "$LAB/shared.sh" run dec18edgetrace "$LAB/edge_trace.py" --bs 448
bash "$LAB/shared.sh" run dec18mix "$LAB/bench.py" dec18mix --cases case3 case4 --bs 1 448 512 --iters 20 --lead 200000
bash "$LAB/shared.sh" run dec18pair "$LAB/dec18pair.py" dec18pair --cases case3 case4 --bs 448 --iters 12 --lead 200000
bash "$LAB/shared.sh" run dec18detail tests/w4a8/trace_liquid_ep16.py --output "$LAB/dec18detail" --case case3 --bs 448 --warmup 10 --rounds 32 --repeats 2
python3.11 scripts/export_liquid_trace.py "$LAB/dec18detail"
```

### 打点与下一步

参考 DeepEP `urma_trace.py` 的 block 排列。`pipeline.html` 可选窗口、rank 和倍率，`pipeline.json` 供 Perfetto 查看，`cycles.csv` 保存阶段的原始起止周期，`core_windows.csv` 按互斥时间窗统计每个逻辑核的计算提交、反量化、搬运、同步等待、排空、空任务和未覆盖时间。每个窗口会计入期间实际发生的重叠工作。灰色区间仅表示缺少记录，异步流水可能仍在执行。独立向量 kernel 按逻辑 lane 配对，跨 kernel 物理核绑定未知。热缓存诊断与上表冷缓存计时分开。

原始 GPT6.3 的 32 个快照、新版 BS448 的 64 个快照和 BS1 的 32 个快照均已检查，118272 个逐核窗口的各类时长之和与窗口长度一致。`dec18detail` 使用打点库 `b959ee3b111e`。随后修正变路由空边沿用上一轮 scale 时间戳的问题，打点库 `6d124cec9831` 通过 14 组 BS448 边界重放及 rank 0 原始数据解析，普通库仍为 `b6951ae40bff`。工作区 `improve/DeepEP-glm/build/rt312/trace_20261218_1009/EP16-case3-448.html` 汇集三套实现。GLM 和 GPT 采用各自原始计时器可见的逻辑通道，GLM 的回传与量化分轨显示。页面切换和缩放用 Node 模拟 DOM 验证。

- 工作区 `improve/DeepEP-glm/build/rt312/trace_20261218_1009` 原图的 GPT6.3 普通库与 A 相同，16 rank 的路由与输出哈希和新图一致。32 张 rank 快照的 Dispatch 中位数 81.16 µs，最后结束对端的 Quiet 中位数 69.92 µs，Gather 17.18 µs。GMM1 窗口 127.50 µs，SwiGLU 最后一个分段在 GMM1 结束后约 9.40 µs 结束。回传量化与通信已重叠，量化结束后仍有 28.57 µs 通信收尾。
- 同目录 GLM 的 GMM1 和独立 epilogue 中位数为 118.06、36.81 µs，回传与量化重叠后仍有 60.91 µs 收尾。GPT 的 GMM1 和独立 epilogue 为 137.33、46.50 µs，回传在量化后串行执行 82.17 µs。三套采样与路由各异，GLM 用 `--no-check`，仅对照调度方式。参考 GLM `Sender` 和 `Worker` 的分工、DeepEP `TryDispatch` 的有序发布，以及 LiquidQuant 论文的分片反量化思路。查阅 cannbot 950 `SyncAll` 对 MIX 硬同步的约束。AscendNPUCostModel `dec18mix.txt` 无缺失指令，标记 AIC 标量等待，缺少真实跨 rank 流量，预测 1149.19 µs 仅供定位。
- 新图 `$LAB/dec18detail` 两轮 ABBA 打点相对普通库的配对 p50 开销为 0.30% 和 1.21%。首次短采 `$LAB/dec18trace` 有明显快慢窗口混合，配对开销 30.70%。新图 W05 的最慢 rank 13 在 90.3 µs 开始 GMM1，114.9～137.8 µs 收拢尾段，28 个 Cube 等待尾段中位数 23.75 µs。下一步按专家小段发布收拢完成，先放行已就绪的 Cube，随后评估提前发送回传 scale 和减少 8 次全核同步。此前 `$LAB/R10retry.jsonl` 的双 GMM 交替方案在 case4 BS448 均衡 704.15 µs，未采用。
- W01 和 W02 中其余 15 个 rank 最晚完成 Dispatch 的对端均为 rank 2，最慢复用握手的跨 rank 中位数分别为 343.61、349.68 µs，W05 和 W06 为 5.14、4.10 µs。下一次需要在 A5 同步冷缓存下打点确认 rank 2 入场时间和前一轮 Combine 结束时间。当前热图无法判定长尾根因。

## 2026-12-18 · EP16 现有 GMM1 与 SwiGLU 融合快照（R5）

从 `94079b6` 保存工作区原有三份源文件，`git diff` 的 SHA-256 为 `7a8f09555eb545be1f63b7e80d462e011c32733ccd3a8ed20278242a43ca0ac2`。`liquid_gmm.hpp` 的每个 MIX 组由 AIV0 解包完整 K256，AIC 做矩阵乘，AIV1 等 8 段 FIX 就绪后分段计算 SwiGLU 和量化。`liquid.hpp` 支持指定投影的 worker 范围，`int4_urma.py` 连接静态大批量入口。保留此提交作为独立回退点。

临时抽测使用 [DC/Mega 范式](../AGENTS.md)，文件 SHA-256 `04c7ed9866729a315335dd726a0076fe619cf3fc5325dd88111e63817aa8ef67`。Ascend 950PR × 16，CANN 9.2.T101，驱动 25.9.0，Python 3.11，torch 2.7.1+cpu，torch_npu 2.7.1.post11.dev20261111。BF16 输入，Liquid W4A8，TopK 8，容量 512，case3 H/I/E 为 3840/1280/384，case4 为 4096/1536/640。`urma_static` 全前向 ACLGraph，StaticKernel 开，SuperKernel 关。循环外分配，单流 128 MiB L2 分核读、D2D 和 CMO，回载输入，64 KiB NOP，A5 校时后设备等待，事件计时。每点 23 次，丢弃前 3 次，每轮取 16 卡最大值。表中为 p50 / p95（µs），延迟变化为候选 p50 / 基线 p50 − 1。

工作区 `../improve/DeepEP-gpt6.3/performance/ep16-overlap-GzFPQRba`（下称 `$LAB`）的 `bench.py` 固定地址切换均衡与合成 P99 路由，输入种子 `20261207 + rank + BS`，P99 种子 `20261207 + BS`。BS448 均衡每卡 3584 行，P99 峰均比 1.7001，热点占比 51.40%，前 20% 专家占比分别为 87.72% / 88.43%。从各自 `experiments/megamoe` 运行，基线目录为 `$LAB/baseline`。原始文件为 `$LAB/dec18{base,r5}.jsonl`。

```bash
bash "$LAB/shared.sh" run dec18base "$LAB/bench.py" dec18base --cases case3 case4 --bs 1 448 512 --iters 20 --lead 200000
bash "$LAB/shared.sh" run dec18r5 "$LAB/bench.py" dec18r5 --bs 448 --iters 20 --lead 200000
```

| BS448 | 基线 | R5 | 延迟变化 |
| --- | ---: | ---: | ---: |
| case3 balanced | 468.11 / 486.30 | 433.25 / 741.33 | -7.45% |
| case3 p99 | 717.01 / 719.81 | 731.73 / 2065.10 | +2.05% |
| case4 balanced | 662.45 / 835.88 | 620.17 / 633.30 | -6.38% |
| case4 p99 | 951.53 / 956.49 | 909.07 / 912.78 | -4.46% |

四点末轮全部 rank 与 CPU Golden 逐元素相等，放行偏差最大 0.007 µs。case3 P99 回退，其中一次耗时 27342.24 µs，保留全部有效样本。`$LAB/testR5case3.log` 另有 case3 BS1、10、448、449、480、511、512 的变路由图验证。未做全看板。CostModel `R0.txt` 和 `R5.txt` 的 `missing_profile_ops` 为空，R5 的跨核轮询模型预测 1131.31 µs，超过整个均衡前向的实测中位数，不能据此估算融合收益。

## 2026-12-17 · MegaMoE Liquid W4A8 EP16

保留 15:07 快照中的分组路由、GMM 预取、四级流水和合并回传。代码基线为 `73c043f`，本次提交的 `experiments/megamoe` 目录对应 Git 树 `022c1164e45da6af7bbbe33b67fce3ff8acf5add`。

### 优化点

- [大批量路由](../experiments/megamoe/csrc/kernels/mega_moe_urma/int8_int4/exchange.hpp#L169) 按 32 个专家分组，先算组内前缀和，再叠加组间偏移和条带内稳定序号，减少重复扫描。
- [两层 GMM](../experiments/megamoe/csrc/kernels/mega_moe_urma/int8_int4/liquid_gmm.hpp) 在计算当前 K 块时预取下一块激活和 INT4 权重，使用乘加与 XOR 解包。case3 使用双缓冲，case4 使用四缓冲，且对超过 256 行的 case4 专家优先保留权重。L1 环形缓冲由三级增至四级。
- [回传](../experiments/megamoe/csrc/kernels/mega_moe_urma/int8_int4/exchange.hpp#L615) 将大批量 INT8 数据分八段发送，每个对端的 FP32 scale 合并发送一次。均衡路由下每卡数据 PUT 次数从 240 降至 135。

### 历史性能数据

数据来自 2026-12-16 和 2026-12-17 的进展日报中 gpt6.3 列。跨日对比使用 12 月 16 日 14:14 的日报基线和 12 月 17 日 13:30 的长测。26 个形状中 24 个 p50 下降，16 个 p95 上升。大批量六点吞吐提高 20.8%～27.4%，其中四点 p95 上升。case3 BS1、BS2 吞吐回退，case4 BS1～3 的跨日变化受长尾样本占比影响。

同日对照中，上午版相对 `73c043f` 的大批量六点 p50 降低 6.45%～9.92%。午间四级流水与合并回传组合相对 11:50 版降低 0.11%～0.53%，交换图捕获顺序后部分点的收益变号。

单机 16 张 Ascend 950PR，EP16，TopK 8，每卡容量 512，均衡路由，合成权重。case3 有 384 个专家，case4 有 640 个专家。计时从 BF16 输入和给定路由开始，覆盖 `urma_static` 热缓存 ACLGraph 完整前向。每次预热 3 轮、计时 120 轮，逐轮取 16 卡最大耗时，合并两次运行各自的后 60 轮。延迟单位为 µs，吞吐变化按 `基线 p50 / 本次 p50 − 1` 计算。

| 用例 | 每卡 BS | 12 月 16 日 p50 / p95 | 12 月 17 日 p50 / p95 | 吞吐变化 |
| --- | ---: | ---: | ---: | ---: |
| case3 | 1 | 156.52 / 666.88 | 162.61 / 671.64 | -3.7% |
| case3 | 2 | 159.06 / 667.13 | 167.87 / 675.91 | -5.2% |
| case3 | 3 | 205.43 / 678.71 | 178.26 / 677.28 | +15.2% |
| case3 | 4 | 206.71 / 677.15 | 181.95 / 675.20 | +13.6% |
| case3 | 5 | 208.02 / 681.08 | 180.80 / 679.08 | +15.1% |
| case3 | 6 | 209.16 / 678.98 | 180.17 / 679.14 | +16.1% |
| case3 | 7 | 212.19 / 679.10 | 178.97 / 453.52 | +18.6% |
| case3 | 8 | 220.94 / 679.11 | 179.83 / 678.40 | +22.9% |
| case3 | 9 | 222.09 / 679.76 | 180.91 / 475.53 | +22.8% |
| case3 | 10 | 223.67 / 683.76 | 180.60 / 679.96 | +23.8% |
| case3 | 448 | 565.27 / 580.12 | 460.03 / 760.92 | +22.9% |
| case3 | 480 | 593.36 / 763.36 | 479.29 / 768.57 | +23.8% |
| case3 | 512 | 631.10 / 752.61 | 510.11 / 766.31 | +23.7% |
| case4 | 1 | 667.20 / 735.11 | 175.10 / 681.85 | +281.0% |
| case4 | 2 | 673.01 / 678.47 | 194.42 / 700.88 | +246.2% |
| case4 | 3 | 684.84 / 689.88 | 213.70 / 700.09 | +220.5% |
| case4 | 4 | 312.25 / 699.25 | 243.24 / 734.60 | +28.4% |
| case4 | 5 | 364.44 / 711.25 | 286.14 / 754.99 | +27.4% |
| case4 | 6 | 367.52 / 708.06 | 286.73 / 751.56 | +28.2% |
| case4 | 7 | 369.38 / 710.57 | 287.75 / 756.18 | +28.4% |
| case4 | 8 | 380.96 / 711.75 | 289.29 / 753.51 | +31.7% |
| case4 | 9 | 382.77 / 710.67 | 291.37 / 734.56 | +31.4% |
| case4 | 10 | 385.27 / 709.85 | 292.84 / 757.37 | +31.6% |
| case4 | 448 | 744.05 / 812.76 | 615.39 / 862.01 | +20.9% |
| case4 | 480 | 771.32 / 775.32 | 638.48 / 653.31 | +20.8% |
| case4 | 512 | 843.77 / 858.96 | 662.21 / 849.41 | +27.4% |

### 历史验证与热缓存复现

13:30 两轮长测每轮各有 416 份 rank 输出与 CPU Golden 逐元素一致，78 次变更路由的 ACLGraph 重放通过。真实模型权重待验证。原始日志名为 `dec17-1330-133000-run1-1.log` 和 `dec17-1330-133000-run2-1.log`，本次恢复缺少这两份日志及对应源码清单。

15:07 快照中的六个源文件已逐字节核对。使用 CANN 9.2.T101 复编通过，动态库 SHA-256 前缀为 `805c642a2829`，13:30 记录为 `32289b9fa216`。本地 Python 3.11 环境配有 PyTorch 2.7.1，原生扩展面向 Python 3.12 和 PyTorch 2.12，恢复后仅完成 W4A8 CPU 回归，135 项通过。当前快照的 EP16 精度和性能待复测。

在仓库根目录运行 CPU 回归。设备复测需先配置匹配的 DeepEP 原生扩展、CANN、SHMEM 和 16 卡通信环境，按上表口径运行两次[测试入口](../experiments/megamoe/tests/w4a8/liquid_ep16.py)。

```bash
python -m pytest experiments/megamoe/tests/w4a8 -q

export PYTHONPATH="$PWD/experiments/megamoe/python:${PYTHONPATH:-}"
export LIQUID_SCHEDULE=static
for run in 1 2; do
    torchrun --standalone --nproc-per-node=16 experiments/megamoe/tests/w4a8/liquid_ep16.py \
        --capacity 512 --bs 1 2 3 4 5 6 7 8 9 10 448 480 512 --iters 120 > "ep16-run${run}.log" || break
done
```
