# R20 Projector Fragment Interleave Implementation Plan

> **For agentic workers:** Execute inline under the user's existing instruction; no subagents or permission handoff.

**Goal:** Test single-fragment activation/previous-return scheduling on pooled AIV1 while keeping the frozen R19 AIC/AIV0 batch4 tasks and ready-cache protocol.

**Architecture:** AIC/AIV0 retain the independent 17/11 or 19/9 loops, original global-column ownership, full K256 producer, three L1 slots and FIX publishing. Pooled AIV1 keeps 28 whole-row projectors and the original Projector.Run; only its batch4 activation/previous-batch-return loop is replaced by activation fragment n / return fragment n−1 / final return. Each call uses a Batch with count=1 and an original Fragment copied from the unchanged Cursor. This hypothesis may add scalar calls and waits; no performance conclusion follows from CPU tests.

**Tech Stack:** Existing Python source transforms/native JIT, actual generated C++ CPU schedule harness, bisheng dav-3510, EP16 ACLGraph cold-cache profiler.

## Files and responsibilities

- Create `python/deep_ep_experimental/megamoe/int4_fragment_projector_quantum_source.py`: strict `quantum_variant(source, quantum)` selector; 4 returns identical bytes, 1 replaces exactly the frozen pooled AIV1 branch and rejects source drift.
- Modify `python/deep_ep_experimental/megamoe/int4_native.py`: `fragment_projector_quantum=4` argument, strict int choices 1/4 with 1 requiring pool, conditional source generation/identity flag, environment `DEEPEP_MEGAMOE_FRAGMENT_PROJECTOR_QUANTUM` and static propagation.
- Modify `scripts/bench_fragment_acceptance.py`: candidate quantum and explicit baseline pool selector; baseline quantum remains 4. Record selected/baseline quantum in arm and environment metadata. Existing commands keep their old defaults.
- Create `tests/w4a8/test_fragment_projector_quantum.py`: actual schedule, task/row/flag ownership, native/static/API and baseline/candidate metadata tests.

## Execution

- [ ] RED: run `test-venv/bin/python -m pytest -q r20-source/experiments/megamoe/tests/w4a8/test_fragment_projector_quantum.py > r20-red.log 2>&1`; each test must fail because the new selector/module is absent, with original complete stdout retained.
- [ ] Implement strict source transform after pooled generation. The new AIV1 branch uses `Cursor cursor; Batch active, current, previous; bool pending=false; current.count=previous.count=1;`. For each original active fragment, copy it into current, run phase0(current), run phase1(previous) when pending, copy current into previous, and set pending. After the cursor finishes, run phase1(previous) exactly once when pending. Do not edit Projector.Run or MatmulBatch.
- [ ] Add native selector/conditional flag `-DDEEPEP_LIQUID_FRAGMENT_PROJECTOR_QUANTUM=1`; add input generator only for quantum1. Default 4 must preserve R19 generated headers, normalized compiler flags and binary SHA. Runtime/static and benchmark must propagate actual quantum; only `--baseline-projector-pool` selects R19 as A.
- [ ] GREEN: run the same exact test command and the R19/core/ready/phase regression set. C++ harness must exercise both core groups, empty experts, 1/18/19/20/255/256/257 rows, and repeated 1→57344→1 routes, checking exactly one activation/return call per Fragment id on every AIV1 worker. Preserve first failed actual C++ files immediately.
- [ ] Freeze chosen same-core R19 control from completed measurements; do not mix medians from different rounds. Compile dynamic plus four full shapes for quantum1, pooled quantum4 and serial. Audit actual generated headers and disabled control binary identities.
- [ ] Golden both cases BS1→448→1 with independent CPU output/reference/hash and changed-route graph replay before performance. Run same-core pooled quantum4 and serial pairs independently: BS1/448, balanced/P99, ABBA/BAAB, replays8/discard first3, same-stream L2/input→64KiB NOP→A5→operator.
- [ ] Commit candidate code, RED/GREEN/compiler failures, code patch, original rank/replay/profiler data, comparison and acceptance together under `experiments/megamoe/perf-records/20261218_R20_*`; push/bundle/guarded sync sequentially.

**Evidence and limits:** R18 same-field and serial measurements show mixed balanced/P99 effects; R19 is still being measured when this plan is written. R14 changed global AIC batching; this attempt changes only pooled AIV1 granularity. Preserve the original integer weight expansion, full INT32 dots, whole-row SwiGLU/amax/quant, flags and SHMEM. Do not claim dispatch/dequant overlap from this attempt. Mark 未按范式验收 while online revision, customer StaticKernel API, integer P99 and full78 remain unresolved. Stop launching long pairs near the 11:00 deadline.
