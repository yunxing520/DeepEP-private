#!/bin/bash
# Rebuild the deep_ep runtime (host extension and the kernels compiled into the wheel) of the
# branch perf/megamoe-gpt63 for Python 3.12 + torch 2.12, from a copy of the source tree. The SHMEM
# SDK and CATLASS are the local copies; no network. The Liquid kernels of MegaMoE are compiled at
# run time from the checkout (DEEPEP_MEGAMOE_INT4_CACHE), not by this build.
set -euo pipefail
W=/data03/rrh/code/improve/DeepEP-glm/build/ep16-py312
set +u; source /usr/local/Ascend/cann-9.2.T101/set_env.sh >/dev/null 2>&1; set -u
export DEEPEP_NPU_ARCH=Ascend950 DEEPEP_BUILD_MEGAMOE=ON DEEPEP_MEGAMOE_TIMER=OFF DEEPEP_BUILD_TYPE=Release
export SHMEM_ROOT=/data03/rrh/code/rrh-alt-ep32-20261210/DeepEP/third-party/shmem/install/shmem
export CATLASS_ROOT=/data03/rrh/code/deepep-liuzonggu-monitor/source/third-party/catlass   # pinned revision 2b4bd7cb
export LD_LIBRARY_PATH="$SHMEM_ROOT/lib:${LD_LIBRARY_PATH:-}"
export CMAKE_BUILD_PARALLEL_LEVEL=64 MAX_JOBS=64
echo "=== [$(date '+%F %T')] start: $(python3.12 --version), torch $(python3.12 -c 'import torch, torch_npu; print(torch.__version__, torch_npu.__version__)')"
cd $W/src
python3.12 -m pip wheel . --no-build-isolation --no-deps -w $W/dist
echo "=== [$(date '+%F %T')] done: $(ls $W/dist)"
