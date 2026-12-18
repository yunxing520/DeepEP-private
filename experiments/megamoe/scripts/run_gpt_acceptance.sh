#!/usr/bin/env bash
# One device lease and one torchrun for the complete GPT acceptance suite.
set -euo pipefail
[[ $# -ge 1 ]] || { echo 'Usage: run_gpt_acceptance.sh ABSOLUTE_OUTPUT [benchmark options]' >&2; exit 2; }
output=$1
shift
[[ "$output" == /* && ! -e "$output" ]] || { echo 'Output must be a new absolute path' >&2; exit 2; }
repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
source "${CANN_ENV:-/usr/local/Ascend/cann-9.2.T101/set_env.sh}"
sdk=${MEGAMOE_SDK:-/data03/rrh/code/megamoe-opt/20261215-ep16/cv-grid/python}
reference=${MEGAMOE_REFERENCE:-/data03/rrh/code/rrh-alt-ep32-20261210}
work=${MEGAMOE_WORK:-$(dirname "$output")}
mkdir -p "$work/tmp" "$work/logs" "$work/build" "$work/cache"
export PATH="/data03/rrh/code/improve/DeepEP-gpt/analysis/goal-20261217/tools:$PATH"
export LD_LIBRARY_PATH="/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common:$reference/runtime-libs:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$repo/experiments/megamoe/python:$sdk:$reference/moe-comm-bench/src${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export DEEPEP_MEGAMOE_INT4_CACHE="${DEEPEP_MEGAMOE_INT4_CACHE:-$work/build/int4}"
export DEEPEP_MEGAMOE_TIMING_CACHE="${DEEPEP_MEGAMOE_TIMING_CACHE:-$work/build/timing}"
export DEEPEP_MEGAMOE_ACCEPTANCE_CACHE="${DEEPEP_MEGAMOE_ACCEPTANCE_CACHE:-$work/build/acceptance}"
export ASCEND_CACHE_PATH="$work/cache/ascend" ASCEND_WORK_PATH="$work/cache/work" XDG_CACHE_HOME="$work/cache"
export TMPDIR="$work/tmp" DEEPEP_MEGAMOE_TIMER=OFF
# Remove inherited experiment switches. The Python CLI supplies frozen options.
export DEEPEP_MEGAMOE_STATIC_SHAPE=0 DEEPEP_MEGAMOE_FRAGMENT_OVERLAP=0 DEEPEP_MEGAMOE_FRAGMENT_BATCH=4
export DEEPEP_MEGAMOE_DISPATCH_OVERLAP=0 DEEPEP_MEGAMOE_DISPATCH_HALF_PRODUCER=0 DEEPEP_MEGAMOE_DISPATCH_HALF_QUANTUM=1
export DEEPEP_MEGAMOE_COMBINE_MODE=baseline DEEPEP_MEGAMOE_COMBINE_PREFETCH=2 LIQUID_COMBINE_MODE=baseline LIQUID_COMBINE_PREFETCH=2
export DEEPEP_MEGAMOE_FRAGMENT_PHASE_SPLIT=0 DEEPEP_MEGAMOE_FRAGMENT_READY_CACHE=0 DEEPEP_MEGAMOE_FRAGMENT_PHASE0_CORES=19
export DEEPEP_MEGAMOE_FRAGMENT_PROJECTOR_POOL=0 DEEPEP_MEGAMOE_FRAGMENT_PROJECTOR_PHASE0_CORES=0
export DEEPEP_MEGAMOE_FRAGMENT_ROUTE_ADAPTIVE=0 DEEPEP_MEGAMOE_FRAGMENT_ROUTE_SHORTCUT=0 DEEPEP_MEGAMOE_FRAGMENT_ACTIVE_RESET=0
export DEEPEP_MEGAMOE_FRAGMENT_BOUNDED_RESET=0 DEEPEP_MEGAMOE_FRAGMENT_ACTIVATION_PREFETCH=0
seconds=${MEGAMOE_TIMEOUT:-5400}
if [[ -n "${PHASE1_DEADLINE_EPOCH:-}" ]]; then
    remaining=$((PHASE1_DEADLINE_EPOCH - $(date +%s) - 90))
    (( remaining > 0 )) || exit 76
    (( seconds <= remaining )) || seconds=$remaining
fi
exec 8>/tmp/megaopt-ep16-device.lock
flock -w "${PHASE1_IDLE_WAIT:-900}" 8 || { echo 'Shared EP16 device window occupied' >&2; exit 75; }
tag=$(date -u +%Y%m%dT%H%M%SZ)-$$
export MEGAMOE_SUITE_SESSION="$tag"
logdir="$work/logs/suite-$tag"
mkdir -p "$logdir"
exec > >(tee -a "$logdir/lease.log") 2>&1
printf 'SUITE_DEVICE_LOCK_ACQUIRED session=%s pid=%s\n' "$tag" "$$"
start=$SECONDS
idle_start=-1
stable_seconds=${MEGAMOE_IDLE_STABLE_SECONDS:-60}
[[ "$stable_seconds" =~ ^[0-9]+$ ]] || { echo 'Invalid idle stability duration' >&2; exit 2; }
while :; do
    npu-smi info > "$logdir/npu-before.log"
    idle=$(grep -cE 'No running processes found in NPU [0-9]+' "$logdir/npu-before.log" || true)
    healthy=$(grep -cE 'Ascend950PR +\| OK' "$logdir/npu-before.log" || true)
    if [[ "$idle" == 16 && "$healthy" == 16 ]]; then
        (( idle_start >= 0 )) || idle_start=$SECONDS
        (( SECONDS-idle_start >= stable_seconds )) && break
    else
        idle_start=-1
    fi
    (( SECONDS-start < ${PHASE1_IDLE_WAIT:-900} )) || { echo 'EP16 not idle or healthy' >&2; exit 75; }
    sleep 5
done
printf 'SUITE_IDLE_CONFIRMED stable_seconds=%s\n' "$stable_seconds"
# The SHMEM parser requires a short CPU affinity attribute. Only this launch's
# private mount namespace sees the adapted topology; the host file stays intact.
topology=/var/run/ascend-topologyd/virtualTopology.xml
python3 - "$topology" "$logdir" <<'PY_TOPOLOGY'
from pathlib import Path
import hashlib, json, sys
import xml.etree.ElementTree as ET
source=Path(sys.argv[1]).read_bytes()
tree=ET.fromstring(source)
changed=[]
for node in tree.iter():
    for key,value in list(node.attrib.items()):
        if len(value.encode())>64:
            if node.tag!='cpu' or key!='affinity':
                raise ValueError('Unexpected oversized topology attribute')
            changed.append(dict(cpu=node.get('numaid'),removed_bytes=len(value.encode())))
            del node.attrib[key]
data=ET.tostring(tree,encoding='utf-8',xml_declaration=True) if changed else source
folder=Path(sys.argv[2])
(folder/'shmem.xml').write_bytes(data)
(folder/'topology.json').write_text(json.dumps(dict(source_sha256=hashlib.sha256(source).hexdigest(),
    effective_sha256=hashlib.sha256(data).hexdigest(),removed_cpu_affinity=changed),indent=2)+'\n')
PY_TOPOLOGY
port=$(python3 -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1])')
export DEEPEP_SHMEM_ENDPOINT="tcp://127.0.0.1:$port"
export HCCL_NPU_SOCKET_PORT_RANGE="${HCCL_NPU_SOCKET_PORT_RANGE:-auto}"
export HCCL_HOST_SOCKET_PORT_RANGE="${HCCL_HOST_SOCKET_PORT_RANGE:-auto}"
export SHMEM_LOG_PATH="$logdir/shmem"
mkdir -p "$SHMEM_LOG_PATH"
if [[ -n "${PHASE1_DEADLINE_EPOCH:-}" ]]; then
    remaining=$((PHASE1_DEADLINE_EPOCH - $(date +%s) - 90))
    (( remaining > 0 )) || exit 76
    (( seconds <= remaining )) || seconds=$remaining
fi
printf 'SUITE_TIMEOUT seconds=%s deadline=%s\n' "$seconds" "${PHASE1_DEADLINE_EPOCH:-unset}"
set +e
unshare --mount --propagation private bash -c '
    set -e
    mount --bind "$1" "$2"
    shift 2
    exec "$@"
' suite-topology "$logdir/shmem.xml" "$topology" \
    timeout --verbose --signal=TERM --kill-after=30s "${seconds}s" \
    torchrun --standalone --nproc-per-node=16 \
    "$repo/experiments/megamoe/scripts/bench_gpt_acceptance.py" --output "$output" "$@" \
    > "$logdir/run.log" 2>&1
rc=$?
set -e
printf '{"session":"%s","returncode":%s,"timeout_seconds":%s}\n' "$tag" "$rc" "$seconds" > "$logdir/exit-status.json"
printf 'SUITE_DEVICE_LOCK_RELEASE session=%s returncode=%s output=%s log=%s\n' "$tag" "$rc" "$output" "$logdir/run.log"
exit "$rc"
