# R17 Fragment Activation Ready Cache Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. This session executes inline under the user's existing instruction; no subagents or approval handoff.

**Goal:** Remove repeated successful ActFlag reads for a fragment on an AIC, retaining the first complete activation dependency.

**Architecture:** Generate an isolated variant after the frozen R15 19/9 phase transform. Each MatmulBatch call keeps a local last-ready fragment ID initialized to UINT32_MAX. The AIC waits on all applicable activation workers before recording the ID; later columns of that fragment reuse readiness. Flags remain valid throughout the invocation, are reset before the initial SyncAll, and are never cached across calls or graph replays.

**Tech Stack:** Python source generation, actual C++ scheduling tests, CANN 9.2 bisheng ASC, EP16 SHMEM, same-stream cold ACLGraph benchmark.

## Task 1: Test dependency preservation before implementation

- [ ] Create `tests/w4a8/test_fragment_ready_cache.py`. Compile the actual generated MatmulBatch scheduling prefix and Wait loop with a controlled GM reader. Execute both H/I shapes, empty experts, short/full fragments, repeated columns, and repeated invocations. The GM reader returns zero once before publishing readiness; assert the first dependency is retried and each owned fragment's applicable worker flags are checked exactly once afterward.
- [ ] Add static-library tests for four complete shapes and default cache identity. The intended API is `_compile(True, fused=True, fragment_overlap=True, fragment_phase_split=True, fragment_ready_cache=True, static_shape=shape)`; reject non-boolean selectors and cache requests without phase split before invoking the SDK.
- [ ] Run `test-venv/bin/python -m pytest r17-source/experiments/megamoe/tests/w4a8/test_fragment_ready_cache.py -q`, save RED output, and confirm failure is the missing selector/generator.

## Task 2: Implement only this variant

- [ ] Create `python/deep_ep_experimental/megamoe/int4_fragment_ready_source.py` with strict one-occurrence anchors. Insert `uint32_t readyFragment = UINT32_MAX;` in the CUBE MatmulBatch scope. Replace the phase-1 flag loop with `if (readyFragment != f.id) { for (uint32_t worker = 0; worker < phase0Cores && worker < f.rows; ++worker) Wait(ActFlag(flags, capacity, f.id, worker)); readyFragment = f.id; }`. Preserve disabled source byte-for-byte.
- [ ] Add `fragment_ready_cache=False` to `_compile`, require the isolated phase-split path, apply the transform after phase generation, and include its source and `-DDEEPEP_LIQUID_FRAGMENT_READY_CACHE=1` in the library identity. Carry the selector through `LiquidKernels` and `with_static_shape` using environment `DEEPEP_MEGAMOE_FRAGMENT_READY_CACHE=0/1`.
- [ ] Add benchmark flags `--fragment-ready-cache` and `--baseline-phase-split`. The control uses original R15 19/9 with cache false; the candidate uses the same grouping with cache true. Save actual selector and chosen library in every report. Keep the existing serial control available independently.
- [ ] Run the new tests and existing phase-split/selection/static-shape tests. Save GREEN and any failures. No changes to weight arithmetic, FIX publication, L1 hardware flags, row quantization, SHMEM, or warmup/discard rules.

## Task 3: Verify on device and preserve every result

- [ ] Compile dynamic plus four complete shapes for candidate, original 19/9, and serial controls in isolated `r17-source`. Preserve actual generated headers, binary hashes, compiler stdout, and every failure.
- [ ] Run Golden on both cases with BS1→448→1 and changed-route graph replay. Preserve all rank results before timing.
- [ ] Read the online standard and snapshot SHA before each comparison. Run BS1/448, balanced/P99, 8 replays, ABBA/BAAB using same-stream L2 activation-only reload→64KiB NOP→A5 synchronization→operator, discarding the first three replays. First compare against original 19/9; compare against serial independently if the control pair completes.
- [ ] Audit raw profiler tasks, chosen libraries, every rank/replay, preparation, A5, accuracy and actual P99 routes. Archive code, plan, patch, raw samples, summary and acceptance together under `experiments/megamoe/perf-records/20261218_R17_*`, including regressions and unfinished results. Mark **未按范式验收** while online revision, customer StaticKernel API interpretation, integer P99 deviation or full78 remains unresolved. Commit, bundle, push and guarded-sync sequentially; finish ongoing work at the 11:00 deadline.
