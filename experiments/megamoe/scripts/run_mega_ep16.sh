#!/usr/bin/env bash
# One local EP16 allocation and a single distributed job for the whole board.
set -eo pipefail
mega=$(cd "$(dirname "$0")/.." && pwd)
workspace=$(cd "$mega/../../.." && pwd)
lab=${MEGA_LAB:-$workspace/improve/DeepEP-gpt6.3}
bench=${MOE_COMM_BENCH:-$lab/cache/moe-comm-bench}
# MEGA_PYTHON selects the interpreter; the runtime directory holds the deep_ep wheel built for it
# (runtime/, net/, phase1-shmem.xml), see improve/DeepEP-glm/build/ep16-py312/build.sh.
py=${MEGA_PYTHON:-python3.12}
rt=${MEGA_RUNTIME:-$lab/build/ep16-py312}
site=$("$py" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
source /usr/local/Ascend/cann/set_env.sh
export PYTHONPATH="$mega/python:$rt/runtime:$bench/src:${PYTHONPATH:-}"
export LD_LIBRARY_PATH="$workspace/rrh-alt-ep32-20261210/runtime-libs:$rt/net/usr/lib/x86_64-linux-gnu:$rt/runtime/deep_ep/.libs:$site/torch/lib:$site/torch_npu/lib:/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common:$LD_LIBRARY_PATH"
export PATH="$workspace/../setup:$PATH"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export HCCL_HOST_SOCKET_PORT_RANGE=auto HCCL_NPU_SOCKET_PORT_RANGE=auto
export ASCEND_WORK_PATH="$lab/cache/ascend-work" ASCEND_CACHE_PATH="$lab/cache/ascend"
export ASCEND_PROCESS_LOG_PATH="$lab/logs/ep16" SHMEM_LOG_PATH="$lab/logs/ep16/shmem"
export DEEPEP_MEGAMOE_INT4_CACHE="$lab/cache/ep16-static"
cd "$mega"
if [[ ${1:-} == --help ]]; then
    exec "$py" tests/w4a8/bench_mega_ep16.py --help
fi
for file in "$bench/src/moe_comm_bench/clock_align.py" "$rt/phase1-shmem.xml" "$rt/runtime/deep_ep/_build_info.json"; do
    if [[ ! -f $file ]]; then
        echo "Missing EP16 dependency $file" >&2
        exit 1
    fi
done
mkdir -p "$lab/performance" "$ASCEND_WORK_PATH" "$ASCEND_CACHE_PATH" "$SHMEM_LOG_PATH" "$DEEPEP_MEGAMOE_INT4_CACHE"
export ASC_ARCH=dav-3510
source "$bench/scripts/_common.sh"
ensure_cache_flush_lib
MEGA_BENCH_REV=$(git -C "$bench" rev-parse HEAD)
MEGA_PROTOCOL_SHA=$(sha256sum "$workspace/improve/DC_Mega性能验收范式.md" | cut -d' ' -f1)
MEGA_HEAD=$(git rev-parse HEAD)
MEGA_WORKTREE=$(git diff HEAD -- csrc python | sha256sum | cut -d' ' -f1)
export MEGA_BENCH_REV MEGA_PROTOCOL_SHA MEGA_HEAD MEGA_WORKTREE
output=${MEGA_OUTPUT:-$lab/performance/ep16-$(date -u +%Y%m%dT%H%M%SZ)-$$}
if [[ -e $output ]]; then
    echo "Output already exists $output" >&2
    exit 1
fi
echo "EP16 output $output"
if [[ ${1:-} == --prepare-only ]]; then
    shift
    exec "$py" tests/w4a8/bench_mega_ep16.py "$output" --prepare-only "$@"
fi
command -v npu-smi >/dev/null
exec 8>"$workspace/improve/DeepEP-gpt/tmp/phase1-v10-ep16.lock"
flock 8
exec 9>/tmp/megaopt-ep16-device.lock
flock 9
while true; do
    devices=$(npu-smi info)
    if [[ $(grep -c 'No running processes found in NPU' <<< "$devices") == 16 ]]; then
        break
    fi
    sleep 3
done
exec timeout -k 30 1200 unshare --mount --propagation private bash -ec '
    mount --bind "$1" /var/run/ascend-topologyd/virtualTopology.xml
    shift
    exec "$1" -m torch.distributed.run --standalone --nproc-per-node=16 --max-restarts=0 tests/w4a8/bench_mega_ep16.py "${@:2}"
' ep16 "$rt/phase1-shmem.xml" "$py" "$output" "$@"
