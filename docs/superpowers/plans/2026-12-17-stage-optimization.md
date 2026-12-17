# MegaMoE stage optimization implementation plan

> Execute inline in the existing isolated GPT source copy. No subagents, commits or changes to other implementations.

**Goal:** Prepare one independently selectable SHMEM scale-coalescing candidate and identify the exact fragment dependencies needed for stage overlap.

**Architecture:** Keep the frozen `exchange.hpp` unchanged. Generate an opt-in header that retains 128-row code PUTs but sends each peer's contiguous scale range once before the existing Quiet. Validate the actual generated LiquidSend body on a CPU transport harness, then use the existing EP16 Golden and alternating ABBA benchmark for device acceptance.

**Tech Stack:** Python unittest, C++17 transport harness, Ascend C/Bisheng, torch_npu ACLGraph, SHMEM UDMA, CostModel knowledge base.

## Task 1: Establish evidence and acceptance gates

- [x] Read original ep16 URMA `ProcessRouted`, `RunCubeAndPrologue`, `RunCooperativeAiv1`, and `DirectUrmaLane`.
- [x] Confirm GPT outer execution is a single stream and GMM internally uses an AIC/AIV producer-consumer pipeline.
- [x] Confirm actual chip is 950PR and existing CostModel profiles cover 950DT_9582; prohibit reporting those predictions as calibrated 950PR latency.
- [ ] Record a real R0 diagnosis or explicit profile/tool/remote blocker before accepting any kernel round.

## Task 2: Test the opt-in exchange generator first

Create `experiments/megamoe/tests/w4a8/test_exchange_coalescing.py` and `exchange_transport_cpu.cpp`.

- [ ] Assert disabled generation returns byte-identical source; reject non-boolean selectors and changed anchors.
- [ ] Compile the actual generated Wire/PeerHandshake/LiquidSend code into the CPU harness. Execute dispatch and return for counts 0, 1, 127, 128, 129, 257, 4096, widths 3840/4096, representative ranks/peers and multiple replays.
- [ ] Check every destination byte, untouched sentinels, payload submission count, Quiet ordering, metadata range, and epoch progression.
- [ ] Assert `_compile(..., coalesced_scales=False)` and CLI `--coalesced-scales` exist, with recorded manifests and isolated candidate selection.
- [ ] Run `python3 -m unittest discover -s experiments/megamoe/tests/w4a8 -p test_exchange_coalescing.py -v`; observe missing generator/selector failures.

## Task 3: Minimal implementation

Create `experiments/megamoe/python/deep_ep_experimental/megamoe/int4_exchange_source.py`.

Replace only the existing scale PUT line inside the 128-row loop with a guarded post-loop call:

```cpp
    if (count) {
        MegaMoeUrma::Put(base, offset + capacity * w.width + dst * 4,
                         scales + src * 4, count * 4, peer);
    }
```

Modify `_compile` to validate `coalesced_scales` requires static URMA, append the generator file to the cache identity only when enabled, and compose with an already generated `exchange.hpp`. Add only the explicit benchmark and Golden selectors; leave runtime defaults unchanged.

- [ ] Run the focused test and existing prefetch/combine/trace/placement regressions.
- [ ] Verify original headers and default compile inputs remain unchanged.

## Task 4: Device acceptance, if remote admission is available

- [ ] Sync only listed GPT files after verifying their previous hashes. Use the existing EP16 device lock and idle check.
- [ ] Bisheng compile OFF and ON. Extract actual device ELF and record R0/R1 diagnostics; address 950PR/profile gaps before accepting model conclusions or further rounds.
- [ ] Run CPU-FP32 Golden: `LIQUID_COALESCED_SCALES=1 bash run-ep16.sh golden static --bs 1 3 5 10 448 449 480 481 511 512`.
- [ ] Run `bash run-ep16.sh coalesced case3 64` and case4, BS448 and 512. The runner uses the existing alternating ABBA graph protocol and checks every measured output on all 16 ranks.
- [ ] Accept only if precision passes, P50/P95 and both capture directions improve in independent repetitions. Submission reduction alone is not latency improvement.

## Task 5: Fragment overlap specification and shared progress

- [ ] Document `recv_ready -> map/gather -> gmm1_ready -> swiglu+row_quant_ready -> gmm2_ready -> return_ready -> combine` with per-fragment credits and generation numbers.
- [ ] Keep full-K accumulation, Gate/Up BF16 rounding, row amax, FC2 BF16 rounding and ordered TopK reduction semantics.
- [ ] Reuse one owner per peer/QP/CQ; direct WQE path requires channel initialization, queue capacity, completion, fence/ordering and empty-edge validation.
- [ ] Update only GPT accuracy/performance cells and `## gpt优化项` in `/data03/rrh/code/progress/1217进展.md`, verifying other sections byte-identical. If SSH remains unavailable, save an explicitly unsynced local draft and exact updater, and report the blocker.
