# R18 Fragment 17/11 Core Balance Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Execute inline under the user's existing instruction; no subagents or permission handoff.

**Goal:** Test whether moving two GMM1 cores to GMM2 shortens the remaining phase-1 tail while preserving the verified local readiness cache.

**Architecture:** The frozen R17 phase generator still produces 19/9 by default. A separate strict transform changes only `phase0Cores = 19`→17 and `phase1Cores = 9`→11 before applying the R17 ready-cache transform. Existing symbolic scheduling, projector strides, activation worker count and physical group ownership then follow 17/11. Keep 28 total cores, the same 60-line-per-capacity flag allocation, three L1 slots, K256 arithmetic and invocation join.

**Tech Stack:** Python source generation, actual C++ task/projector models, CANN 9.2 bisheng, isolated EP16 SHMEM Golden and cold-cache ACLGraph profiler pairs.

## Task 1: Test the new group before implementation

- [ ] Create `tests/w4a8/test_fragment_core_balance.py`. Verify the intended API `_compile(True, fused=True, fragment_overlap=True, fragment_phase_split=True, fragment_ready_cache=True, fragment_phase0_cores=17, static_shape=shape)` is missing with an assertion RED; cover both shapes and four complete BS shapes.
- [ ] Compile actual generated C++ task scheduling and projector row loops. The independent oracle assigns phase 0 global columns modulo 17 to physical blocks 0..16 and phase 1 modulo 11 to blocks 17..27. Check empty experts, 1/18/19/20/255/256/257 rows and 1→57344→1 totals, paired producer sequence and three-slot indexing. Every row/code/scale must have one writer; ActFlag readers must match the min(rows,17) actual writers. Reuse the existing executable phase-test harness only after giving it an explicit source and independently supplied expected group size; keep its original 19/9 defaults tested.
- [ ] Test that core selector 19 preserves the R17 default library identity, 17 separates the candidate library, and bool/None/string/out-of-range selectors or a non-split 17 request fail before the SDK. Test dynamic runtime→fixed-shape preservation and a cached-19/9 A versus cached-17/11 B benchmark report.
- [ ] Save RED output before touching implementation; run `test-venv/bin/python -m pytest r18-source/experiments/megamoe/tests/w4a8/test_fragment_core_balance.py -q`.

## Task 2: Implement only core allocation and actual metadata

- [ ] Create `python/deep_ep_experimental/megamoe/int4_fragment_core_source.py` with `core_variant(source, phase0_cores)`. Require `type(phase0_cores) is int` and membership in `(17,19)`. Return source byte-for-byte for 19; for 17 require exactly one original `constexpr uint32_t phase0Cores = 19;` and one `constexpr uint32_t phase1Cores = 9;`, then replace only those constants with 17 and 11.
- [ ] Add `_compile(..., fragment_phase0_cores=19)` validation. Apply `core_variant` after `phase_variant` and before `ready_variant`; only the non-default path adds the new generator to inputs and `-DDEEPEP_LIQUID_FRAGMENT_PHASE0_CORES=17` to flags. Preserve the default R17 identity. Carry `fragment_phase0_cores` through `LiquidKernels`, `with_static_shape` and environment `DEEPEP_MEGAMOE_FRAGMENT_PHASE0_CORES=17/19`.
- [ ] Add benchmark `--fragment-phase0-cores` choices 17/19, default 19, and `--baseline-ready-cache`. Require a cached control to also select baseline fragment and baseline phase split. `configure_baseline` sets the original 19 cores and the explicit baseline cache state. `select_candidate` carries the requested core count. `arm_identity` records each selected kernel's actual `[phase0_cores,28-phase0_cores]` when split, plus the baseline core/cache state. Replace the environment's hard-coded candidate 19/9 metadata with the selected candidate's actual group.
- [ ] Run the new tests plus existing ready-cache/phase-split/selection/static-source checks. Save all GREEN and fixture/implementation failures separately. No modifications to weight decoding, whole-row quantization, FIX publication, hardware empty flags, SHMEM or workload generation.

## Task 3: Verify and archive

- [ ] Compile dynamic plus four complete shapes for cached-17/11, cached-19/9 and serial in isolated `r18-source`. Preserve original generated headers/manifests, actual binary hashes and compiler stdout. Compare cached-19/9 controls against the archived R17 binaries, normalizing only the exact isolated include-directory path.
- [ ] Run both cases' BS1→448→1 and changed-route ACLGraph Golden before timing. Preserve all 96 rank outputs and any failures.
- [ ] Read the online standard and snapshot version before each pair. First measure A=R17 cached-19/9 and B=cached-17/11 at BS1/448, balanced/P99, ABBA/BAAB, 8 replays with the first three discarded. Same stream: L2 flush and activation-only reload→64KiB NOP→A5 clock alignment→operator. Compare independently against serial if time permits; never mix different pairs' samples.
- [ ] Audit every selected binary, actual core/cache metadata, task-time preparation, rank/replay span, A5 and accuracy report. Preserve code, plan, patch, raw samples, summary and acceptance under `experiments/megamoe/perf-records/20261218_R18_*` in the same commit, including regressions and unfinished runs. Mark **未按范式验收** while online revision, customer StaticKernel API interpretation, integer P99 deviation or full78 is unresolved. Bundle, push and guarded-sync sequentially; continue the timed goal until 11:00.

## Evidence and limits

R16 19/9 diagnostic observed GMM2 finishing well after GMM1/SwiGLU, with only a short final return tail. R17 cache reduced BS448 total span by 2.47%～4.42% against original 19/9 and cut the measured compute task by roughly 29～45µs; small-BS BAAB has four regressions. This supports testing another allocation, but does not prove 17/11 is faster. No engine utilization or theoretical speedup is inferred from scalar trace windows. R17 versus serial is still running when this plan is written; production defaults remain unchanged.
