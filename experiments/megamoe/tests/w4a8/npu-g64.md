# case3 short-batch NPU G64 acceptance

In a single-node EP16 test environment with 16 Ascend NPUs, CANN, SHMEM
topology and the case3 Python runtime, from the MegaMoE experiment directory:

    export MEGA_G64_GOLDEN=/root/workspace/DeepEP/golden/w4a8_g64_op_golden.py
    torchrun --standalone --nproc-per-node=16 tests/w4a8/check_case3_npu.py --output /tmp/g64-int8.json
    torchrun --standalone --nproc-per-node=16 tests/w4a8/check_case3_npu.py --input-mode bf16 --output /tmp/g64-bf16.json

The checker uses the independent script on NPU tensors for both W4A8 GEMMs,
activation quantization, peer-local INT8 encoding, and ascending peer fold.
Each rank reports BF16 bit differences, expert-count differences, and maximum
absolute error; any difference fails the job. The INT8 run feeds both paths the
same caller-owned codes and FP32 scales. The BF16 run includes dispatch
quantization in the comparison. Results include the native library, route
and golden script fingerprints.

The built-in cases cover BS1 through BS16 balanced and the pinned BS2 through
BS10 P99 routes from the 2026-12-24 ten-metric spec. The --bs argument selects
a subset. The --routes option overrides only the BS10 fixture. BS1 P99 cannot
satisfy all ten synthetic windows. BS11 through BS16 include a synthetic skew
case for correctness. The performance runs use separately validated P99 routes.
Add --random-weights --edge-replay to check independent raw expert weights,
masked and empty tokens, and changing routes on the same graph.

## Live routing at BS10 through BS16

Each rank chooses its local projection schedule from the 24 cumulative expert
counts produced by the current replay's map. When at least 22 experts are
occupied, the maximum is at most eight rows, and the maximum is at most twice
the mean across all 24 experts, the rank can run experts independently and
send single-expert peer contributions as soon as FC2 completes. Otherwise the
rank distributes nonempty experts' column tiles and weighted return work over
the whole device. Both paths send one packet per source token and destination
rank, and participate in the same peer handshakes, including empty edges.

The edge-replay checks include two routes with *identical per-rank totals*:
one rank-local hotspot per rank, and a mixed case in which eight ranks have
light experts and eight have one hotspot each. Another route sends every token to the same
eight experts on eight different ranks. At BS16 each active expert receives
256 rows, filling a complete tile. The graph subsequently replays
the original balanced IDs to catch stale choices or directory entries.

For case3 static G64, BS1–16 dispatch directly to symmetric peer memory via MTE and return each destination-weighted INT8 packet by MTE. The public backend label remains urma_static.
