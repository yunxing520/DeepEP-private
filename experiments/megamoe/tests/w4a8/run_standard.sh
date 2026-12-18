#!/bin/bash
# The standard scope in one occupation of the device: tests/w4a8/standard_bench.py under torchrun.
# Every run gives the regression and the performance data of the eight points; add --trace to also
# take the fine pipeline trace of the trace cases.
# Usage: [DEEPEP_...=...] tests/w4a8/run_standard.sh [--trace] [standard_bench.py arguments]
# Output: a new directory under $DEEPEP_GLM_OUTPUTS (default /data03/rrh/code/improve/DeepEP-glm/performance)
# with summary.json, stdout.log and trace/.
#
# The run needs the EP16 launch environment (the sanitized SHMEM topology in a private mount
# namespace and the CANN environment). DEEPEP_GLM_LAUNCHER names the script that provides it and
# takes the output directory and the benchmark arguments; it must start "standard_" scripts with
# --output. The launcher waits for a free device.
set -eo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
LAUNCHER=${DEEPEP_GLM_LAUNCHER:-/data03/rrh/code/improve/DeepEP-glm/performance/run_bench_fast.sh}
OUTPUTS=${DEEPEP_GLM_OUTPUTS:-$(dirname "$LAUNCHER")/../}
export DEEPEP_MEGAMOE_TRACE=${DEEPEP_MEGAMOE_TRACE:-1}
OUT=$(cd "$OUTPUTS/.." && pwd)/standard/$(date +%Y%m%d_%H%M%S)
mkdir -p "$OUT"
RUN_SCRIPT=tests/w4a8/standard_bench.py "$LAUNCHER" "$OUT" "$@" 2>&1 | tee "$OUT/stdout.log"
grep -q "EP16 PASS" "$OUT/stdout.log" || { echo "regression failed, see $OUT"; exit 1; }
echo "STANDARD_SUMMARY $OUT/summary.json"
