#!/usr/bin/env bash
# One EP16 job, 78 batch sizes, balanced and DC/Mega P99. No per-core tracing.
set -eo pipefail
scripts=$(cd "$(dirname "$0")" && pwd)
workspace=$(cd "$scripts/../../../.." && pwd)
lab=${MEGA_LAB:-$workspace/improve/DeepEP-gpt6.3}
export MEGA_CASE3_ROUTES="$lab/cache/ep16-case3-b53dcc1e5c52.bin"
export MEGA_OUTPUT=${MEGA_OUTPUT:-$lab/performance/case3-board-$(date -u +%Y%m%dT%H%M%SZ)-$$}
if [[ ${1:-} == --help ]]; then
    echo "Usage: bash run_case3_board.sh [--prepare-only]"
    echo "BS 1..16 and 24..512 step 8, balanced and P99. Set MEGA_OUTPUT for a new output directory."
    exit 0
fi
if [[ ! -f "$MEGA_CASE3_ROUTES" ]]; then
    bench=${MOE_COMM_BENCH:-$lab/cache/moe-comm-bench}
    TORCH_DEVICE_BACKEND_AUTOLOAD=0 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
        PYTHONPATH="$bench/src:${PYTHONPATH:-}" python3.11 "$scripts/../tests/w4a8/case3_board.py"
fi
exec bash "$scripts/run_mega_ep16.sh" "$@" --case3-board --input-mode int8 --golden both
