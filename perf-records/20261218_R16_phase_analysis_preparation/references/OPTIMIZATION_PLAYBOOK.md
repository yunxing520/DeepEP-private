# Ascend CostModel Automated Optimization Knowledge Playbook

> **Auto-generated** from `optimization_kb.jsonl` by `python3 -m ascend_costmodel.cli diff ... --archive`.
> Use `python3 -m ascend_costmodel.cli kb match <r0.diag.json>` before Stage S4 to retrieve matching patterns & pitfalls.

## 1. Archive Summary

- **Archived Rounds**: `37` (`KEEP=27`, `REVERT/Pitfall=9`, `NEUTRAL=3`)
- **Covered SoCs**: `Ascend910B4, Ascend950DT_9582`
- **Peak Verified Speedup**: **`4.94×`**

---

## 2. Proven High-ROI Optimization Patterns (`KEEP`)

### `Ascend910B4` · `MIX`

| Op | Round | Latency (Pred / Actual) | Speedup | Trigger Bottlenecks | Realized Optimization & Note | Exposed Next / Watch-Out |
|---|---|---|---:|---|---|---|
| `flash_attention_score` | `flash_attention_score__s2` → `fa_opt_v5__s2` | P:99.8→57.8μs | **1.73×** | `FIXPIPE, MIX_BALANCE, SYNC` | Contiguous FIXPIPE F32->F16 + pure hardware FFTS + 20-core (BH*Q) split + L1 K/V cache + 32-row UB ping-pong strips *(兑现: PIPE_FIX（L0C 写出）成为 AIC 核心瓶颈, AIV0 核内多流水线重叠不足（存在调度气泡）)* | AIC 核内多流水线重叠不足（存在调度气泡） |

### `Ascend950DT_9582` · `AIV`

| Op | Round | Latency (Pred / Actual) | Speedup | Trigger Bottlenecks | Realized Optimization & Note | Exposed Next / Watch-Out |
|---|---|---|---:|---|---|---|
| `grid_sampler_2d_grad` | `grid_sample_bwd_cann__fp32_s4` → `grid_sample_bwd_v5__fp32_s4` | P:736.1→165.1μs<br>A:798.5→161.6μs | **4.94×** | `ATOMIC, MEMORY, SCALAR, SYNC` | LAUNCH_BOUND(512) zero-spill + 2D grid + prime-stride Channel Stagger + WarpShfl 2-lane dedup on large fp32_s4 *(兑现: SIMT 寄存器溢出触发高频本地栈访问（LDK/STK）, SIMT LDG 往返延迟墙（ILP=1.00, active_warps=32）)* | [HIGH] (ATOMIC) SIMT 全局原子写（RED.G.ADD）主导关键路径（16384 warps） (~107.3μs) |
| `grid_sampler_2d_grad` | `grid_sample_bwd_cann__fp16_s4` → `grid_sample_bwd_v5__fp16_s4` | P:1153.9→203.3μs<br>A:1120.0→254.2μs | **4.41×** | `ATOMIC, MEMORY, SCALAR, SYNC` | Alignment-driven half2 atomic packing + Channel Stagger + zero inner-loop LDK/STK spills on large fp16_s4 *(兑现: SIMT 非合并访存导致 128B 缓存行流量放大（6.4×）, SIMT LDG 往返延迟墙（ILP=1.00, active_warps=32）)* | SIMT 全局原子写（RED.G.ADD）主导关键路径（16384 warps） |
| `grid_sampler_2d_fwd` | `fp16_s4` → `r7_fp16_s4` | P:113.8→35.1μs<br>A:99.6→36.7μs | **2.71×** | `MEMORY` | End-to-end R0 (CANN 9.2.0) -> R7 (V7 Adaptive 192KB UB MTE2+LDS + UB-Grid + 0-Spill 32W FP32 / half2 STG.NC FP16) *(兑现: 消除 PARA→UB RTS 锁步总线争用)* | 流水线 AIV.MTE2 耗时反增 (+2.99μs), 理想核内双缓冲 (零 WAIT_FLAG / BUF 等待) |
| `grid_sampler_2d_grad` | `grid_sample_bwd_cann__fp16_s2` → `grid_sample_bwd_v5__fp16_s2` | P:599.3→203.6μs<br>A:583.1→228.5μs | **2.55×** | `ATOMIC, MEMORY, SCALAR, SYNC` | Alignment-driven WarpShflDown(1) half2 atomic packing (RED.G.ADD.f16x2) + unified branchless emit + Channel Stagger *(兑现: SIMT LDG 往返延迟墙（ILP=1.00, active_warps=32）, SIMT 非合并访存导致 128B 缓存行流量放大（6.2×）)* | SIMT 全局原子写（RED.G.ADD）主导关键路径（16384 warps） |
| `grid_sampler_2d_grad` | `grid_sample_bwd_cann__fp32_s2` → `grid_sample_bwd_v5__fp32_s2` | P:387.7→160.5μs<br>A:413.5→180.3μs | **2.29×** | `ATOMIC, MEMORY, SCALAR, SYNC` | LAUNCH_BOUND(512) zero-spill + 2D grid 64/64 cores + prime-stride Channel Stagger + WarpShfl 2-lane dedup & corner merge *(兑现: SIMT LDG 往返延迟墙（ILP=1.00, active_warps=32）, SIMT 寄存器溢出触发高频本地栈访问（LDK/STK）)* | [HIGH] (ATOMIC) SIMT 全局原子写（RED.G.ADD）主导关键路径（16384 warps） (~104.3μs) |
| `grid_sampler_2d_fwd` | `fp16_s2` → `r7_fp16_s2` | P:113.8→46.4μs<br>A:99.7→43.7μs | **2.28×** | `MEMORY` | End-to-end R0 (CANN 9.2.0) -> R7 (V7 Adaptive 192KB UB MTE2+LDS + UB-Grid + 0-Spill 32W FP32 / half2 STG.NC FP16) *(兑现: 消除 PARA→UB RTS 锁步总线争用)* | 流水线 AIV.MTE2 耗时反增 (+4.41μs), 理想核内双缓冲 (零 WAIT_FLAG / BUF 等待) |
| `grid_sampler_2d_fwd` | `fp32_s4` → `r7_fp32_s4` | P:100.2→31.8μs<br>A:95.1→42.8μs | **2.22×** | `MEMORY` | End-to-end R0 (CANN 9.2.0) -> R7 (V7 Adaptive 192KB UB MTE2+LDS + UB-Grid + 0-Spill 32W FP32 / half2 STG.NC FP16) *(兑现: SIMT 100% 合并访存 (消除 128B 缓存行放大), 消除 PARA→UB RTS 锁步总线争用)* | 流水线 AIV.MTE2 耗时反增 (+6.39μs), 理想核内双缓冲 (零 WAIT_FLAG / BUF 等待) |
| `grid_sampler_2d_fwd` | `fp32_s2` → `r7_fp32_s2` | P:97.9→53.2μs<br>A:95.3→60.5μs | **1.57×** | `MEMORY` | End-to-end R0 (CANN 9.2.0) -> R7 (V7 Adaptive 192KB UB MTE2+LDS + UB-Grid + 0-Spill 32W FP32 / half2 STG.NC FP16) *(兑现: 消除 PARA→UB RTS 锁步总线争用)* | 流水线 AIV.MTE2 耗时反增 (+12.55μs), 理想核内双缓冲 (零 WAIT_FLAG / BUF 等待) |
| `grid_sampler_2d_fwd` | `fp16_s4` → `r1_fp16_s4` | P:113.8→70.6μs<br>A:99.6→64.9μs | **1.53×** | `MEMORY` | R1 V1: Spatial-first 1D channel-loop amortization (LAUNCH_BOUND(512) 0-spill) + float2/half2 grid LDG, eliminating 64x-256x redundant coord/weight/bounds recomputation *(兑现: 消除全部核内同步 (BAR + WAIT_FLAG), 消除 PARA→UB RTS 锁步总线争用)* | SIMT 100% 合并访存 (消除 128B 缓存行放大), SIMT 非合并访存导致 128B 缓存行流量放大（6.5×） |
| `grid_sampler_2d_fwd` | `fp16_s2` → `r1_fp16_s2` | P:113.8→68.3μs<br>A:99.7→65.9μs | **1.51×** | `MEMORY` | R1 V1: Spatial-first 1D channel-loop amortization (LAUNCH_BOUND(512) 0-spill) + float2/half2 grid LDG, eliminating 64x-256x redundant coord/weight/bounds recomputation *(兑现: 消除全部核内同步 (BAR + WAIT_FLAG), 消除 PARA→UB RTS 锁步总线争用)* | SIMT 100% 合并访存 (消除 128B 缓存行放大), SIMT 非合并访存导致 128B 缓存行流量放大（7.0×） |
| `grid_sampler_2d_fwd` | `fp32_s4` → `r1_fp32_s4` | P:100.2→78.3μs<br>A:95.1→66.9μs | **1.42×** | `MEMORY` | R1 V1: Spatial-first 1D channel-loop amortization (LAUNCH_BOUND(512) 0-spill) + float2/half2 grid LDG, eliminating 64x-256x redundant coord/weight/bounds recomputation *(兑现: 消除全部核内同步 (BAR + WAIT_FLAG), 消除 PARA→UB RTS 锁步总线争用)* | SIMT 100% 合并访存 (消除 128B 缓存行放大), SIMT 非合并访存导致 128B 缓存行流量放大（4.1×） |
| `grid_sampler_2d_fwd` | `r3_fp16_s4` → `r4_fp16_s4` | P:60.4→35.3μs<br>A:53.0→38.0μs | **1.39×** | `MEMORY` | R4 V4: Branchless clamped UB offsets (zero divergence) + MTE2 ub_grid (zero GM LDG! full cached on 64x64, ping-pong 2x16KB strips on 128x128) + 32-warp LAUNCH_BOUND(1024) FP32 + 2-pixel half2 STG.b32 FP16 *(兑现: SIMT 提升 Warp 占用率(≥32W) 与 LDG ILP=4)* | CONVERGED — 当前无 HIGH/MEDIUM 级剩余瓶颈，可进入全量验收归档 (Stage S5) |
| `grid_sampler_2d_fwd` | `fp32_s2` → `r1_fp32_s2` | P:97.9→60.0μs<br>A:95.3→71.7μs | **1.33×** | `MEMORY` | R1 V1: Spatial-first 1D channel-loop amortization (LAUNCH_BOUND(512) 0-spill) + float2/half2 grid LDG, eliminating 64x-256x redundant coord/weight/bounds recomputation *(兑现: 消除全部核内同步 (BAR + WAIT_FLAG), 消除 PARA→UB RTS 锁步总线争用)* | SIMT 100% 合并访存 (消除 128B 缓存行放大), SIMT 非合并访存导致 128B 缓存行流量放大（3.1×） |
| `grid_sampler_2d_fwd` | `r5_fp32_s2` → `r6_fp32_s2` | P:91.7→53.2μs<br>A:82.6→61.9μs | **1.33×** | `SCALAR` | R6 V6: Eliminate R5 36.9us FP32 LDK/STK stack spills (0-spill 32-warp 1-ch loop + 128KB doubled-K UB + uint32 zero-signext + float2 LDS.b64) + 0-spill 2x C-unrolled half2 FP16 *(兑现: 消除 SIMT 寄存器溢出 (LDK/STK=0))* | CONVERGED — 当前无 HIGH/MEDIUM 级剩余瓶颈，可进入全量验收归档 (Stage S5) |
| `grid_sampler_2d_fwd` | `r3_fp16_s2` → `r4_fp16_s2` | P:81.2→61.7μs<br>A:70.9→53.9μs | **1.31×** | `MEMORY` | R4 V4: Branchless clamped UB offsets (zero divergence) + MTE2 ub_grid (zero GM LDG! full cached on 64x64, ping-pong 2x16KB strips on 128x128) + 32-warp LAUNCH_BOUND(1024) FP32 + 2-pixel half2 STG.b32 FP16 *(兑现: SIMT 提升 Warp 占用率(≥32W) 与 LDG ILP=4)* | 流水线 AIV.MTE2 耗时反增 (+3.35μs) |
| `grid_sampler_2d_fwd` | `r3_fp32_s4` → `r4_fp32_s4` | P:59.2→32.5μs<br>A:59.3→45.8μs | **1.30×** | `MEMORY` | R4 V4: Branchless clamped UB offsets (zero divergence) + MTE2 ub_grid (zero GM LDG! full cached on 64x64, ping-pong 2x16KB strips on 128x128) + 32-warp LAUNCH_BOUND(1024) FP32 + 2-pixel half2 STG.b32 FP16 *(兑现: SIMT 提升 Warp 占用率(≥32W) 与 LDG ILP=4, SIMT 100% 合并访存 (消除 128B 缓存行放大))* | CONVERGED — 当前无 HIGH/MEDIUM 级剩余瓶颈，可进入全量验收归档 (Stage S5) |
| `grid_sampler_2d_fwd` | `r3_fp32_s2` → `r4_fp32_s2` | P:116.7→83.5μs<br>A:109.1→86.1μs | **1.27×** | `MEMORY` | R4 V4: Branchless clamped UB offsets (zero divergence) + MTE2 ub_grid (zero GM LDG! full cached on 64x64, ping-pong 2x16KB strips on 128x128) + 32-warp LAUNCH_BOUND(1024) FP32 + 2-pixel half2 STG.b32 FP16 *(兑现: SIMT 提升 Warp 占用率(≥32W) 与 LDG ILP=4, SIMT 100% 合并访存 (消除 128B 缓存行放大))* | 流水线 AIV.MTE2 耗时反增 (+13.42μs) |
| `grid_sampler_2d_fwd` | `r5_fp32_s4` → `r6_fp32_s4` | P:41.5→31.1μs<br>A:58.8→47.4μs | **1.24×** | `SCALAR, SYNC` | R6 V6: Eliminate R5 36.9us FP32 LDK/STK stack spills (0-spill 32-warp 1-ch loop + 128KB doubled-K UB + uint32 zero-signext + float2 LDS.b64) + 0-spill 2x C-unrolled half2 FP16 *(兑现: 消除 SIMT 寄存器溢出 (LDK/STK=0))* | AIV 核内多流水线重叠不足（存在调度气泡） |
| `grid_sampler_2d_fwd` | `r1_fp16_s4` → `r3_fp16_s4` | P:70.6→60.4μs<br>A:64.9→53.0μs | **1.23×** | `MEMORY` | R3 V3: A5 Hybrid Ping-Pong MTE2 (2x64KB UB Plane Cache with dynUBufSize=192KB) + SIMT LDS Bilinear (1.0x compulsory read traffic, zero L1 DCache conflict, PIPE_MTE2 // PIPE_V overlap) *(兑现: SIMT 100% 合并访存 (消除 128B 缓存行放大))* | SIMT LDG 往返延迟墙（ILP=1.00, active_warps=16, nregs=64）, SIMT 提升 Warp 占用率(≥32W) 与 LDG ILP=4 |
| `grid_sampler_2d_fwd` | `r4_fp16_s2` → `r5_fp16_s2` | P:61.7→46.4μs<br>A:53.9→45.0μs | **1.20×** | `VECTOR(V)` | R5 V5: Doubled-K 128KB UB plane cache (K=2/4/8/16) + 2x24KB ping-pong ub_grid + uint32 zero-signext indexing + LDS.b64 grid load + 2x C-unroll FP32 | 消除全部核内同步 (BAR + WAIT_FLAG), 理想核内双缓冲 (零 WAIT_FLAG / BUF 等待) |
| `grid_sampler_2d_fwd` | `r1_fp32_s4` → `r3_fp32_s4` | P:78.3→59.2μs<br>A:66.9→59.3μs | **1.13×** | `MEMORY, SKEW` | R3 V3: A5 Hybrid Ping-Pong MTE2 (2x64KB UB Plane Cache with dynUBufSize=192KB) + SIMT LDS Bilinear (1.0x compulsory read traffic, zero L1 DCache conflict, PIPE_MTE2 // PIPE_V overlap) *(兑现: SIMT 100% 合并访存 (消除 128B 缓存行放大), 跨核 Block 负载倾斜（最慢核为均值的 1.26×）)* | SIMT 提升 Warp 占用率(≥32W) 与 LDG ILP=4, SIMT LDG 往返延迟墙（ILP=1.00, active_warps=16, nregs=64） |
| `grid_sampler_2d_fwd` | `r6_fp32_s4` → `r7_fp32_s4` | P:31.1→31.8μs<br>A:47.4→42.8μs | **1.11×** | `SYNC` | R7 V7: Adaptive UB buffering (2x64KB ping-pong for <=16KB planes eliminating fp32_s4/fp16_s4 DMA bubble; 1x128KB doubled-K for >=32KB planes) + asc_stcg (STG.NC) L1-bypass streaming stores + 0-spill 32W FP32 & 16W half2 FP16 *(兑现: 消除全部核内同步 (BAR + WAIT_FLAG), 理想核内双缓冲 (零 WAIT_FLAG / BUF 等待))* | 流水线 AIV.V 耗时反增 (+6.55μs) |
| `grid_sampler_2d_fwd` | `r4_fp32_s2` → `r5_fp32_s2` | P:83.5→91.7μs<br>A:86.1→82.6μs | **1.04×** | `VECTOR(V)` | R5 V5: Doubled-K 128KB UB plane cache (K=2/4/8/16) + 2x24KB ping-pong ub_grid + uint32 zero-signext indexing + LDS.b64 grid load + 2x C-unroll FP32 | 消除 SIMT 寄存器溢出 (LDK/STK=0), SIMT 寄存器溢出触发高频本地栈访问（LDK/STK） |
| `grid_sampler_2d_fwd` | `r6_fp16_s4` → `r7_fp16_s4` | P:32.6→35.1μs<br>A:38.2→36.7μs | **1.04×** | `VECTOR(V)` | R7 V7: Adaptive UB buffering (2x64KB ping-pong for <=16KB planes eliminating fp32_s4/fp16_s4 DMA bubble; 1x128KB doubled-K for >=32KB planes) + asc_stcg (STG.NC) L1-bypass streaming stores + 0-spill 32W FP32 & 16W half2 FP16 *(兑现: 消除全部核内同步 (BAR + WAIT_FLAG), 理想核内双缓冲 (零 WAIT_FLAG / BUF 等待))* | 流水线 AIV.V 耗时反增 (+5.01μs) |
| `grid_sampler_2d_fwd` | `r6_fp16_s2` → `r7_fp16_s2` | P:45.9→46.4μs<br>A:45.5→43.7μs | **1.04×** | `VECTOR(V)` | R7 V7: Adaptive UB buffering (2x64KB ping-pong for <=16KB planes eliminating fp32_s4/fp16_s4 DMA bubble; 1x128KB doubled-K for >=32KB planes) + asc_stcg (STG.NC) L1-bypass streaming stores + 0-spill 32W FP32 & 16W half2 FP16 | CONVERGED — 当前无 HIGH/MEDIUM 级剩余瓶颈，可进入全量验收归档 (Stage S5) |
| `grid_sampler_2d_fwd` | `r6_fp32_s2` → `r7_fp32_s2` | P:53.2→53.2μs<br>A:61.9→60.5μs | **1.02×** | `VECTOR(V)` | R7 V7: Adaptive UB buffering (2x64KB ping-pong for <=16KB planes eliminating fp32_s4/fp16_s4 DMA bubble; 1x128KB doubled-K for >=32KB planes) + asc_stcg (STG.NC) L1-bypass streaming stores + 0-spill 32W FP32 & 16W half2 FP16 | CONVERGED — 当前无 HIGH/MEDIUM 级剩余瓶颈，可进入全量验收归档 (Stage S5) |

---

## 3. Pitfalls, Regressions & Offset Side-Effects (`REVERT` / `MASKED_OR_OFFSET`)

| Op | SoC | Round | Speedup | Attempted Change | Root Cause / Side-Effect Introduced |
|---|---|---|---:|---|---|
| `grid_sampler_2d_fwd` | `Ascend950DT_9582` | `r1_fp32_s2` → `r2_fp32_s2` | `0.63×` | R2 V2: Pure-SIMT 2D (sp_blocks x c_splits) 64-core grid + branchless all_in fast-path + 4x C-unroll (FP32) / 2-pixel half2 STG.b32 2x C-unroll (FP16) | SIMT 100% 合并访存 (消除 128B 缓存行放大) (What-If 瓶颈空间从 20.01μs 恶化至 37.02μs（+17.01μs / 占新耗时 61.7%）); SIMT 非合并访存导致 128B 缓存行流量放大（3.1×） (原告警恶化：MEDIUM(20.0μs) → MEDIUM(37.0μs)) |
| `grid_sampler_2d_fwd` | `Ascend950DT_9582` | `r1_fp32_s4` → `r2_fp32_s4` | `0.65×` | R2 V2: Pure-SIMT 2D (sp_blocks x c_splits) 64-core grid + branchless all_in fast-path + 4x C-unroll (FP32) / 2-pixel half2 STG.b32 2x C-unroll (FP16) | SIMT 100% 合并访存 (消除 128B 缓存行放大) (What-If 瓶颈空间从 39.11μs 恶化至 55.23μs（+16.12μs / 占新耗时 70.5%）); SIMT 非合并访存导致 128B 缓存行流量放大（4.1×） (原告警恶化：HIGH(39.1μs) → HIGH(55.2μs)) |
| `grid_sampler_2d_fwd` | `Ascend950DT_9582` | `r1_fp16_s2` → `r2_fp16_s2` | `0.56×` | R2 V2: Pure-SIMT 2D (sp_blocks x c_splits) 64-core grid + branchless all_in fast-path + 4x C-unroll (FP32) / 2-pixel half2 STG.b32 2x C-unroll (FP16) | SIMT 100% 合并访存 (消除 128B 缓存行放大) (What-If 瓶颈空间从 30.96μs 恶化至 137.60μs（+106.64μs / 占新耗时 84.2%）); SIMT 非合并访存导致 128B 缓存行流量放大（13.9×） (原告警恶化：HIGH(31.0μs) → HIGH(137.6μs)) |
| `grid_sampler_2d_fwd` | `Ascend950DT_9582` | `r1_fp16_s4` → `r2_fp16_s4` | `0.52×` | R2 V2: Pure-SIMT 2D (sp_blocks x c_splits) 64-core grid + branchless all_in fast-path + 4x C-unroll (FP32) / 2-pixel half2 STG.b32 2x C-unroll (FP16) | SIMT 100% 合并访存 (消除 128B 缓存行放大) (What-If 瓶颈空间从 34.43μs 恶化至 65.07μs（+30.64μs / 占新耗时 72.1%）); SIMT 非合并访存导致 128B 缓存行流量放大（7.5×） (原告警恶化：HIGH(34.4μs) → HIGH(65.1μs)) |
| `grid_sampler_2d_fwd` | `Ascend950DT_9582` | `r1_fp32_s2` → `r3_fp32_s2` | `0.66×` | R3 V3: A5 Hybrid Ping-Pong MTE2 (2x64KB UB Plane Cache with dynUBufSize=192KB) + SIMT LDS Bilinear (1.0x compulsory read traffic, zero L1 DCache conflict, PIPE_MTE2 // PIPE_V overlap) | 流水线 AIV.V 耗时反增 (+55.70μs) (AIV.V 由 58.14μs 增至 113.84μs（+95.8%）); SIMT 提升 Warp 占用率(≥32W) 与 LDG ILP=4 (What-If 瓶颈空间从 0.00μs 恶化至 35.99μs（+35.99μs / 占新耗时 30.8%）) |
| `grid_sampler_2d_fwd` | `Ascend950DT_9582` | `r1_fp16_s2` → `r3_fp16_s2` | `0.93×` | R3 V3: A5 Hybrid Ping-Pong MTE2 (2x64KB UB Plane Cache with dynUBufSize=192KB) + SIMT LDS Bilinear (1.0x compulsory read traffic, zero L1 DCache conflict, PIPE_MTE2 // PIPE_V overlap) | SIMT LDG 往返延迟墙（ILP=1.00, active_warps=16, nregs=64） (本轮新出现 [HIGH] 瓶颈（影响 ~9.1μs / 11.1%）); 流水线 AIV.V 耗时反增 (+11.82μs) (AIV.V 由 66.50μs 增至 78.33μs（+17.8%）) |
| `grid_sampler_2d_fwd` | `Ascend950DT_9582` | `r4_fp32_s4` → `r5_fp32_s4` | `0.78×` | R5 V5: Doubled-K 128KB UB plane cache (K=2/4/8/16) + 2x24KB ping-pong ub_grid + uint32 zero-signext indexing + LDS.b64 grid load + 2x C-unroll FP32 | 消除 SIMT 寄存器溢出 (LDK/STK=0) (What-If 瓶颈空间从 0.00μs 恶化至 10.87μs（+10.87μs / 占新耗时 26.2%）); SIMT 寄存器溢出触发高频本地栈访问（LDK/STK） (本轮新出现 [HIGH] 瓶颈（影响 ~10.9μs / 26.2%）) |
| `grid_sampler_2d_fwd` | `Ascend950DT_9582` | `r6_fp32_s4` → `r7_fp32_s4` | `1.11×` | R7 V7: Adaptive UB buffering (2x64KB ping-pong for <=16KB planes eliminating fp32_s4/fp16_s4 DMA bubble; 1x128KB doubled-K for >=32KB planes) + asc_stcg (STG.NC) L1-bypass streaming stores + 0-spill 32W FP32 & 16W half2 FP16 | 流水线 AIV.V 耗时反增 (+6.55μs) (AIV.V 由 21.98μs 增至 28.53μs（+29.8%）) |
| `grid_sampler_2d_fwd` | `Ascend950DT_9582` | `r6_fp16_s4` → `r7_fp16_s4` | `1.04×` | R7 V7: Adaptive UB buffering (2x64KB ping-pong for <=16KB planes eliminating fp32_s4/fp16_s4 DMA bubble; 1x128KB doubled-K for >=32KB planes) + asc_stcg (STG.NC) L1-bypass streaming stores + 0-spill 32W FP32 & 16W half2 FP16 | 流水线 AIV.V 耗时反增 (+5.01μs) (AIV.V 由 26.98μs 增至 31.99μs（+18.6%）) |

---

## 4. Complete Archived Round Ledger

| ID | UTC | SoC | Op | Transition | Decision | Pred Speedup | Actual Speedup | Bottleneck Shift |
|---|---|---|---|---|---|---:|---:|---|
| `63bd27b24827` | `2026-12-09` | `Ascend950DT_9582` | `grid_sampler_2d_fwd` | `fp32_s4` → `r7_fp32_s4` | **KEEP** | `3.15×` | **2.22×** | `VECTOR(V)` → `VECTOR(V)` |
| `89cf334159b5` | `2026-12-09` | `Ascend950DT_9582` | `grid_sampler_2d_fwd` | `fp16_s4` → `r7_fp16_s4` | **KEEP** | `3.24×` | **2.71×** | `VECTOR(V)` → `VECTOR(V)` |
| `b324b180320d` | `2026-12-09` | `Ascend950DT_9582` | `grid_sampler_2d_fwd` | `fp32_s2` → `r7_fp32_s2` | **KEEP** | `1.84×` | **1.57×** | `VECTOR(V)` → `VECTOR(V)` |
| `e3b56fb1c40f` | `2026-12-09` | `Ascend950DT_9582` | `grid_sampler_2d_fwd` | `fp16_s2` → `r7_fp16_s2` | **KEEP** | `2.45×` | **2.28×** | `VECTOR(V)` → `VECTOR(V)` |
| `c4c0fb1289c1` | `2026-12-09` | `Ascend950DT_9582` | `grid_sampler_2d_fwd` | `r6_fp16_s4` → `r7_fp16_s4` | **KEEP** | `0.93×` | **1.04×** | `VECTOR(V)` → `VECTOR(V)` |
| `e7d340672c88` | `2026-12-09` | `Ascend950DT_9582` | `grid_sampler_2d_fwd` | `r6_fp16_s2` → `r7_fp16_s2` | **KEEP** | `0.99×` | **1.04×** | `VECTOR(V)` → `VECTOR(V)` |
| `a0df7273fde7` | `2026-12-09` | `Ascend950DT_9582` | `grid_sampler_2d_fwd` | `r6_fp32_s4` → `r7_fp32_s4` | **KEEP** | `0.98×` | **1.11×** | `VECTOR(V)` → `VECTOR(V)` |
| `9818153704e2` | `2026-12-09` | `Ascend950DT_9582` | `grid_sampler_2d_fwd` | `r6_fp32_s2` → `r7_fp32_s2` | **KEEP** | `1.00×` | **1.02×** | `VECTOR(V)` → `VECTOR(V)` |
| `0bd30d0a7cbe` | `2026-12-09` | `Ascend950DT_9582` | `grid_sampler_2d_fwd` | `r5_fp16_s2` → `r6_fp16_s2` | **NEUTRAL** | `1.01×` | **0.99×** | `VECTOR(V)` → `VECTOR(V)` |
| `6c149f17b0f8` | `2026-12-09` | `Ascend950DT_9582` | `grid_sampler_2d_fwd` | `r5_fp16_s4` → `r6_fp16_s4` | **NEUTRAL** | `1.02×` | **0.99×** | `VECTOR(V)` → `VECTOR(V)` |
| `7bf4dcaafc2a` | `2026-12-09` | `Ascend950DT_9582` | `grid_sampler_2d_fwd` | `r5_fp32_s4` → `r6_fp32_s4` | **KEEP** | `1.33×` | **1.24×** | `VECTOR(V)` → `VECTOR(V)` |
| `3aad32712d44` | `2026-12-09` | `Ascend950DT_9582` | `grid_sampler_2d_fwd` | `r5_fp32_s2` → `r6_fp32_s2` | **KEEP** | `1.72×` | **1.33×** | `VECTOR(V)` → `VECTOR(V)` |
| `8270d9bf16ab` | `2026-12-09` | `Ascend950DT_9582` | `grid_sampler_2d_fwd` | `r4_fp16_s4` → `r5_fp16_s4` | **NEUTRAL** | `1.06×` | **1.01×** | `VECTOR(V)` → `VECTOR(V)` |
| `dc9305ca59f3` | `2026-12-09` | `Ascend950DT_9582` | `grid_sampler_2d_fwd` | `r4_fp16_s2` → `r5_fp16_s2` | **KEEP** | `1.33×` | **1.20×** | `VECTOR(V)` → `VECTOR(V)` |
| `c82d513158ae` | `2026-12-09` | `Ascend950DT_9582` | `grid_sampler_2d_fwd` | `r4_fp32_s4` → `r5_fp32_s4` | **REVERT** | `0.78×` | **0.78×** | `VECTOR(V)` → `VECTOR(V)` |
| `e4b9546af5bd` | `2026-12-09` | `Ascend950DT_9582` | `grid_sampler_2d_fwd` | `r4_fp32_s2` → `r5_fp32_s2` | **KEEP** | `0.91×` | **1.04×** | `VECTOR(V)` → `VECTOR(V)` |
| `769b71cea392` | `2026-12-09` | `Ascend950DT_9582` | `grid_sampler_2d_fwd` | `r3_fp16_s4` → `r4_fp16_s4` | **KEEP** | `1.71×` | **1.39×** | `VECTOR(V)` → `VECTOR(V)` |
| `9e5dce13add4` | `2026-12-09` | `Ascend950DT_9582` | `grid_sampler_2d_fwd` | `r3_fp16_s2` → `r4_fp16_s2` | **KEEP** | `1.32×` | **1.31×** | `VECTOR(V)` → `VECTOR(V)` |
| `1f3b96518800` | `2026-12-09` | `Ascend950DT_9582` | `grid_sampler_2d_fwd` | `r3_fp32_s4` → `r4_fp32_s4` | **KEEP** | `1.82×` | **1.30×** | `VECTOR(V)` → `VECTOR(V)` |
| `4993f9238525` | `2026-12-09` | `Ascend950DT_9582` | `grid_sampler_2d_fwd` | `r3_fp32_s2` → `r4_fp32_s2` | **KEEP** | `1.40×` | **1.27×** | `VECTOR(V)` → `VECTOR(V)` |
| `a3568e88b92e` | `2026-12-09` | `Ascend950DT_9582` | `grid_sampler_2d_fwd` | `r1_fp16_s4` → `r3_fp16_s4` | **KEEP** | `1.17×` | **1.23×** | `VECTOR(V)` → `VECTOR(V)` |
| `074ebda589b8` | `2026-12-09` | `Ascend950DT_9582` | `grid_sampler_2d_fwd` | `r1_fp16_s2` → `r3_fp16_s2` | **REVERT** | `0.84×` | **0.93×** | `VECTOR(V)` → `VECTOR(V)` |
| `ee0c68a93ccd` | `2026-12-09` | `Ascend950DT_9582` | `grid_sampler_2d_fwd` | `r1_fp32_s4` → `r3_fp32_s4` | **KEEP** | `1.32×` | **1.13×** | `VECTOR(V)` → `VECTOR(V)` |
| `34e8bbc643cb` | `2026-12-09` | `Ascend950DT_9582` | `grid_sampler_2d_fwd` | `r1_fp32_s2` → `r3_fp32_s2` | **REVERT** | `0.51×` | **0.66×** | `VECTOR(V)` → `VECTOR(V)` |
| `06092b10026d` | `2026-12-09` | `Ascend950DT_9582` | `grid_sampler_2d_fwd` | `r1_fp16_s4` → `r2_fp16_s4` | **REVERT** | `0.78×` | **0.52×** | `VECTOR(V)` → `VECTOR(V)` |
| `4d65dec72aae` | `2026-12-09` | `Ascend950DT_9582` | `grid_sampler_2d_fwd` | `r1_fp16_s2` → `r2_fp16_s2` | **REVERT** | `0.42×` | **0.56×** | `VECTOR(V)` → `VECTOR(V)` |
| `65d2509372f6` | `2026-12-09` | `Ascend950DT_9582` | `grid_sampler_2d_fwd` | `r1_fp32_s4` → `r2_fp32_s4` | **REVERT** | `1.00×` | **0.65×** | `VECTOR(V)` → `VECTOR(V)` |
| `2fb15f8a2570` | `2026-12-09` | `Ascend950DT_9582` | `grid_sampler_2d_fwd` | `r1_fp32_s2` → `r2_fp32_s2` | **REVERT** | `1.00×` | **0.63×** | `VECTOR(V)` → `VECTOR(V)` |
| `3465d14b47f0` | `2026-12-09` | `Ascend950DT_9582` | `grid_sampler_2d_fwd` | `fp16_s4` → `r1_fp16_s4` | **KEEP** | `1.61×` | **1.53×** | `VECTOR(V)` → `VECTOR(V)` |
| `59acdef54357` | `2026-12-09` | `Ascend950DT_9582` | `grid_sampler_2d_fwd` | `fp16_s2` → `r1_fp16_s2` | **KEEP** | `1.67×` | **1.51×** | `VECTOR(V)` → `VECTOR(V)` |
| `6268fc32eb2e` | `2026-12-09` | `Ascend950DT_9582` | `grid_sampler_2d_fwd` | `fp32_s4` → `r1_fp32_s4` | **KEEP** | `1.28×` | **1.42×** | `VECTOR(V)` → `VECTOR(V)` |
| `f7c2ff5a468a` | `2026-12-09` | `Ascend950DT_9582` | `grid_sampler_2d_fwd` | `fp32_s2` → `r1_fp32_s2` | **KEEP** | `1.63×` | **1.33×** | `VECTOR(V)` → `VECTOR(V)` |
| `3f385abdd27d` | `2026-12-09` | `Ascend950DT_9582` | `grid_sampler_2d_grad` | `grid_sample_bwd_cann__fp16_s4` → `grid_sample_bwd_v5__fp16_s4` | **KEEP** | `5.68×` | **4.41×** | `VECTOR(V)` → `VECTOR(V)` |
| `5fed6b3c47d3` | `2026-12-09` | `Ascend950DT_9582` | `grid_sampler_2d_grad` | `grid_sample_bwd_cann__fp32_s4` → `grid_sample_bwd_v5__fp32_s4` | **KEEP** | `4.46×` | **4.94×** | `VECTOR(V)` → `VECTOR(V)` |
| `a3a350911886` | `2026-12-09` | `Ascend950DT_9582` | `grid_sampler_2d_grad` | `grid_sample_bwd_cann__fp16_s2` → `grid_sample_bwd_v5__fp16_s2` | **KEEP** | `2.94×` | **2.55×** | `VECTOR(V)` → `VECTOR(V)` |
| `ea31795205a3` | `2026-12-09` | `Ascend950DT_9582` | `grid_sampler_2d_grad` | `grid_sample_bwd_cann__fp32_s2` → `grid_sample_bwd_v5__fp32_s2` | **KEEP** | `2.42×` | **2.29×** | `VECTOR(V)` → `VECTOR(V)` |
| `1528fd9f4520` | `2026-12-09` | `Ascend910B4` | `flash_attention_score` | `flash_attention_score__s2` → `fa_opt_v5__s2` | **KEEP** | `1.73×` | — | `MIX(AIV:VECTOR(V))` → `MIX(AIC:CUBE(M))` |
