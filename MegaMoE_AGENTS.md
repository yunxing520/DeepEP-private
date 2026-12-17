# MegaMoE MXFP4 + LiquidGEMM Recipe Agent Guide

This file is the single source of truth for building and running the new MegaMoE recipe
`mxfp4xfp4_int8xint4` on the Ascend950 verification machine, and for publishing results back
to this branch.

## Implementation state (current commit)

- Public API in `experiments/megamoe/python/deep_ep_experimental/megamoe/`:
  - `prepare_mxfp4_liquid_weights(w1, w2, smooth2, rotate_block=128|32, rotate_matrix_id="hadamard{block}", w2_folded=False)`
  - `Mxfp4LiquidWeights` with `w1_q`, `w1_sf`, `w1_rotate_block/hash`, `w2_q4/step/offset/s1`, `smooth2/hash`,
    physical NZ fields (`w1_q_nz`, `w1_sf_nz`, `w2_q4_nz`, `w2_meta_nz`, `w2_s1_nz`) and `unpack*()`.
  - `SymmBuffer(..., mma_type="mxfp4xfp4_int8xint4", rotate_block=...)`
  - `mxfp4_liquid_mega_moe(y, weights, sym_buffer, cumulative_local_expert_recv_stats=None, *, x=None)`
- Numerical contract (CPU golden): `mxfp4_liquid_reference.py` implements rotatequant (Hadamard then
  MXFP4 E2M1 + E8M0/32), MXFP4 GMM1, BF16 SwiGLU + `smooth2` + per-expanded-row INT8/FP32 scale,
  LiquidGEMM LQQ group64 INT8×INT4 with exact INT32 accumulation, and INT8+FP32 combine.
- Current forward backend is a correctness-first eager bring-up path: weight prep and CPU golden are
  pure NumPy (no Torch needed); NPU forward uses cached dequantized weights + `torch.matmul` for
  GMM1 and `torch_npu.npu_quant_matmul` for GMM2, with `torch.distributed.all_to_all_single`
  (HCCL/Gloo) or `StoreGroup.all_to_all_bytes` transport. It is intentionally not the final fused
  kernel; correctness reports drive the next optimization/native-kernel iteration.
- Target scenario for optimization and validation: `topk=8`, `hidden=4096`, `intermediate=1536`,
  `EP=16`, `local_experts=40` (`E=640`), `BS` in `1..10` and `448..512`. Baseline plan constraints:
  `H % 128 == 0`, `I % 128 == 0`, `1 <= topk <= 8`.

## Build and install (Ascend950 environment)

Run from the DeepEP repository root. Use the container/system Python already configured with Torch
and `torch_npu`; do NOT create a new venv/conda environment just for this guide.

```bash
source /path/to/cann/set_env.sh
python -c "import sys, torch, torch_npu; print(sys.executable, torch.__version__, torch_npu.__version__)"
bash experiments/megamoe/scripts/build.sh
python -m pip show ascend-deepep
```

Notes:

- `build.sh` prepares pinned SHMEM/CATLASS submodules as needed and installs one `ascend-deepep`
  wheel containing the new Python modules. Our recipe does not change the native ABI/tiling
  protocol, so the normal MegaMoE wheel build applies (no extra CMake/device compile flag needed).
- If device Timer compilation is unavailable/undesired, use:
  `DEEPEP_MEGAMOE_TIMER=OFF bash experiments/megamoe/scripts/build.sh`.
- Existing SHMEM/CATLASS SDK paths can be reused via `SHMEM_ROOT=... CATLASS_ROOT=...`.
- Verify the installed package can load outside the source tree:
  `python -I -c "import deep_ep_experimental.megamoe as m; print(m.__file__)"`
  (do not use `-I` if the wheel is only importable via your environment's PYTHONPATH).

## Run verification

### 1) CPU golden/unit tests (no NPU required, always run first)

```bash
python -m pytest experiments/megamoe/tests/mxfp4_liquid -q
```

- Pure-NumPy tests always execute; Torch-backed prep/runtime tests auto-skip if `torch` is absent
  (in the build environment `torch` is present and the CPU single-rank / two-rank Gloo runtime
  tests should also run and pass).
- Keep the full pytest output in the report directory as `pytest.log`.

### 2) NPU small-shape correctness (2 cards, default)

```bash
mkdir -p reports/mxfp4_liquid/small-$(date +%Y%m%d-%H%M%S)
OUT=$(ls -dt reports/mxfp4_liquid/small-* | head -1)
python -u experiments/megamoe/tests/mxfp4_liquid/verify_npu.py \
  --mode small --ep-size 2 --devices 0,1 \
  --output "$OUT" 2>&1 | tee "$OUT/run.log"
```

- If only one card is available, use `--ep-size 1 --devices 0` (allows `N=1` for smoke); otherwise
  prefer 2 cards to exercise EP dispatch/combine.
- `--devices` lists physical NPU ids assigned to this run (do not use busy cards). The script sets
  `torch.npu.set_device`, initializes HCCL, runs BS=`1,3` (H256/I128/topk2/rotate128) and BS=`2`
  (H128/I256/topk4/rotate32) with CPU golden comparison, masked `-1` rows, cumulative stats and a
  repeated-call determinism check. `report.json` is written to `--output`.

### 3) NPU target-shape verification (16 cards, target scenario)

```bash
mkdir -p reports/mxfp4_liquid/target-$(date +%Y%m%d-%H%M%S)
OUT=$(ls -dt reports/mxfp4_liquid/target-* | head -1)
python -u experiments/megamoe/tests/mxfp4_liquid/verify_npu.py \
  --mode target --ep-size 16 --devices 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15 \
  --output "$OUT" 2>&1 | tee "$OUT/run.log"
```

(or under torchrun: `torchrun --nproc-per-node=16 experiments/megamoe/tests/mxfp4_liquid/verify_npu.py --mode target --ep-size 16 --output "$OUT"`).

- Target case defaults: H=4096, I=1536, topk=8, EP=16, local_experts=40, BS=`1,448`, rotate_block=128.
  Override with `--bs-values ...` / `--capacity ...` / `--hidden ...` etc. if needed.
- Large target smoke intentionally disables full CPU golden (`golden=auto` threshold); it checks
  finite output, exact per-rank expert receive stats, masked rows, deterministic repeat, and record
  timings. This can be memory/CPU heavy during weight preparation; if it fails due to resources,
  include the error JSON/logs and run `--bs-values 1` alone first.
- If NPU target runs are very slow, do not change implementation during a run; publish logs/report
  and leave a note in the report.

## Result publication (required after every pull/build/run)

1. Create a unique directory under `reports/mxfp4_liquid/` (for example
   `reports/mxfp4_liquid/<timestamp>-<mode>/`). Never overwrite a previous run directory.
2. Put these files there:
   - `report.json` (and any `rank_*_error.json`) from `verify_npu.py`
   - `pytest.txt` (CPU tests), `run.txt` (NPU run stdout/stderr), `build.txt` if built this cycle
     (use `.txt` rather than `.log` because the repository ignores `*.log`)
   - `env.txt`: `git rev-parse HEAD`, `git status --short`, Python/Torch/`torch_npu`/CANN versions,
     `ascend-deepep` wheel/package version, physical NPU ids used
   - a short `SUMMARY.md` with PASS/FAIL per mode and the key numbers (relative RMSE/max_abs if
     golden checked, timings, failure traceback summary).
3. Commit the report directory on the current branch and push to its remote (`origin liuzonggu`):

```bash
git add reports/mxfp4_liquid/<run-dir>
git commit -m "test(megamoe): publish mxfp4 liquid verification report <timestamp>"
git push origin HEAD
```

Do not commit raw weights, NPU dumps, core files, or other large binaries; keep report files small.
If build fails before tests, still publish `build.txt` + `SUMMARY.md` describing the failing command
and compiler errors so the next iteration can fix it.
