# UMDK-inspired experiments and static EPLB

All kernel and placement options are opt-in. The four baseline kernel headers
remain byte-identical to `b3a8901`; baseline library SHA256 is
`45408612ee9c42bf3cf2518ffc184ee3939203bec376e67a2eb13d79eb7baceb`.

The UMDK reference is commit `a8746332cd99e2ca1efb06a23ec9a495b663c9e0`,
`fused_deep_moe_zb/.../block_mmad_preload_async_with_callback_w4a8.hpp`.
Its shared policy is named `MmadAtlasA2PreloadAsyncWithCallbackW4a8`;
this is not an A3-exclusive implementation. The experiments apply portable
preload, per-slot event and postprocessing ideas to Ascend950PR / CANN9.2.T101.

GMM producer prefetch, SIMT Combine and SIMD Combine passed direct numerical
and EP16 Golden checks but failed the complete-forward performance gate.
SIMD4 reduced P50 in completed cases, with P95 regressions in two cases;
it is not promoted. Activation lookahead passed 32 direct INT32 graph checks,
but the full Golden was interrupted and has no complete EP16 PASS.

Static zero-redundancy placement references vLLM Ascend STAIR commit
`e70326f9a024fa516c54816ff35e5436537e4145`. It uses fixed rank capacity,
LPT with window mean plus deviation risk, and mean/P95 load nonregression.
It does not implement replica search, asynchronous updates or full covariance
optimization. The standard route generator at `hot_multiplier_x2=2` is
perfectly rank-balanced; placement stays unchanged.

## Measured hotspot results

The following use `hot_multiplier_x2=4`, identical logical inputs and weights,
the same baseline kernel binary, 16 ranks, 64 alternating ABBA/BAAB blocks,
32 fixed OFF warmups per block and rank-max event times. Mapping, weight
movement and graph capture happen outside measured events. Both arms include
cumulative expert statistics. Every rank passes eager, warm and every-block
bitwise output and physical expert count checks.

| Case | BS | P50 time change | P95 time change |
|---|---:|---:|---:|
| case3 | 448 | -35.4908% | -30.9675% |
| case3 | 512 | -31.3904% | -33.9592% |
| case4 | 448 | -24.2027% | -25.4077% |
| case4 | 512 | -26.2041% | -27.2097% |

An independent case3 BS448 run gives -35.5572% / -31.4314%.
Balanced hot2 case3 BS448 remains an identity placement and gives
-0.0575% / +1.0788%; this is not an established standard-workload gain.
No latency is extrapolated from token load alone or to dynamic production traffic.

## Usage and lifetime

Use `scripts/bench_pipeline_trace.py --eplb-static-placement
--hot-multiplier-x2 4 --case case3 --bs 448 --blocks 64 --output <new-directory>`
with the existing EP16 environment. `--trace-static-placement` is a separate
mode: both arms use the placed workload, comparing untraced versus public
PipelineTrace overhead. It must not be combined with an EPLB speedup run.

`int4_expert_placement.relocate_weights` moves tiles, scales, zeros and params
of both projections together, preserving shared Smooth identity and the
original weights. Raw INT8 transport preserves quantization storage bits.
All-gather is the default; targeted `--expert-movement alltoall` is an
additional experimental setup path, with real two-rank Gloo inverse/zero-split
checks. NPU transport and setup results are separately recorded in manifests.

The installed runtime permits one live SHMEM owner per process. Separate
stable route tensors are bound before capture, retained by each graph, and
restored on exit. OFF/ON graphs execute sequentially on one runtime and stream.
No mapping or weight movement occurs during replay.

Launchers in the experiment output acquire both admission locks and the shared
`/tmp/megaopt-ep16-device.lock`, verify 16 healthy idle NPUs, and enforce the
absolute deadline. CANN9.2 supports `HCCL_NPU_SOCKET_PORT_RANGE=auto` and
`HCCL_HOST_SOCKET_PORT_RANGE=auto`; these avoid the observed default16666
binding failure without changing drivers or stopping other workers.

Artifacts are under `/data03/rrh/code/improve/DeepEP-gpt/` and the local
`MegaMoE-UMDK与EPLB优化-20261217` report directory. Preserve all raw samples,
completed flags, library/input/weight hashes and failed launch logs.
