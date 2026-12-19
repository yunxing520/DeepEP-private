# R19 Shared Projector Workers Implementation Plan

> **For agentic workers:** Execute inline under the user's existing instruction; no subagents or permission handoff.

**Goal:** Test whether retaining independent AIC/AIV0 GMM1/GMM2 groups while letting all 28 AIV1 projectors alternate activation and return batches reduces activation delay and the GMM2 tail.

**Architecture:** Freeze R18 (17/11) and R17 (19/9) sources. Pool only the projector role: actual Projector.Run uses local block 0..27 and stride 28 for both phases, and GMM2 waits all min(rows,28) activation publishers with the existing local ready cache. Keep AIC/AIV0 physical ownership and producer sequences unchanged. AIV1 uses the original plain kernel's two-cursor batch4 schedule: activation batch n then return batch n−1, with the final return after activation finishes. The inserted branch is VEC-only, `if (projector) {...} else` directly before the existing phase-group scheduler, so CUBE/AIV0 preserve the original branch verbatim.

**Evidence:** R16 trace shows a late GMM2 endpoint and short final return, while R17 serial large-BS remains slower. R18 host work counters show current projector max rows as high as 349/702 in 19/9 or 393/578 in 17/11 on case3 P99 BS448. These are ownership counts, not time predictions. R18 device results are still pending. Sharing projectors may also delay later activations while return rows run; this is a hypothesis that must be tested against a frozen same-field cached group.

**References:** Archived `20261218_R16_phase_analysis_preparation` contains MARLIN §3.4, QQQ §3.3, QServe §5.2, cannbot whole-row GLU/quant contracts and CostModel pipeline contention notes. Preserve integer weight expansion, full INT32 dots, full-row amax/SwiGLU/quant, FIX publication, three L1 slots, 60-line-per-capacity flags and SHMEM.

- [ ] Choose same-field control from R18 measured results; do not mix pair medians. Copy its isolated sources to r19-source; production remains frozen.
- [ ] RED tests for strict `fragment_projector_pool=False/True` API, library identity/source preservation, runtime/static and actual `[28,28]` projector metadata. Cover both 19/9 and 17/11 generated variants, wrong bool/unsupported modes and source-anchor drift.
- [ ] Execute actual C++ AIC/AIV0 scheduler with the original independent 19/9 or 17/11 oracle, including empty experts, 1/18/19/20/255/256/257 rows and 1→57344→1. Verify no task/sequence/math changes.
- [ ] Execute actual generated Projector.Run with independently expected 28 workers for both phases. Verify one code/scale writer per row, physical worker `(row−fragment_start)%28`, ActFlag single publishers and all min(rows,28) consumers. Compile actual AIV1 two-cursor branch and verify batch activation/return order and final return exactly once, including no-work cases.
- [ ] Implement a separate strict pool source transform after ready-cache generation. Replace only projector role worker/stride, activation reader count and insert the exact plain AIV1 schedule. Do not change MatmulBatch worker groups or activation math. Keep default source and inputs/flags byte-identical when disabled.
- [ ] Propagate selector through native runtime→static and benchmark, retaining cached group A. Record actual selected projector worker groups and baseline/candidate flags in summaries and environment, in addition to existing actual AIC phase cores.
- [ ] Save all RED, GREEN and regressions, compile dynamic and four full shapes for candidate plus same-field and serial controls, audit all actual headers and binary SHA against frozen control.
- [ ] Golden both cases BS1→448→1/changed-route ACLGraph before timing. Then cold same-field and serial pairs independently: BS1/448, balanced/P99, ABBA/BAAB, discard replays0..2, same-stream L2+inputs→64KiB NOP→A5→operator.
- [ ] Archive code, plan, original raw rank/replay/profiler, comparison and acceptance in Git, including failures. Mark 未按范式验收 while online revision, customer StaticKernel API, integer P99 and full78 remain unresolved; bundle/push/guarded sync sequentially.

The candidate is not approved by this plan or by CPU ownership counts. R18 complete measurements determine whether to proceed with 17/11 or 19/9 as the exact control.
