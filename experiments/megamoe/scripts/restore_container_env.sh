#!/bin/bash
# Restores the runtime environment of the EP16 INT8xINT4 benchmarks inside a rebuilt container.
# Run it on the host after the CANN toolkit is installed in the container:
#     bash restore_container_env.sh [container]        (default container: my_megamoe_node0)
#
# A container made from the plain ubuntu:24.04 image lacks three things the benchmarks need.
#   1. torch 2.12.0+cpu and torch_npu 2.12.0.post3.dev20261111 for Python 3.12, the pair the EP16
#      runtime (deep_ep._clos_C) was built with. The torch_npu release on PyPI registers its device
#      configuration twice and aborts on import with torch 2.12.0. The dev build is not on PyPI; a
#      copy is kept on the data disk and the original is in the toolchain directory of the host.
#   2. The RDMA user-space libraries of the host (libibverbs, its provider and their libnl
#      dependencies). HCCL loads them when a communicator is created, on a single node as well.
#   3. A default pip for Python 3.12. The Python 3.11 installer puts its own pip first on PATH.
set -euo pipefail

CONTAINER=${1:-my_megamoe_node0}
SETUP=/data03/rrh/setup
L=/usr/lib/x86_64-linux-gnu
D=/usr/local/lib/python3.12/dist-packages
PY=/usr/bin/python3
TORCH="torch-2.12.0+cpu-cp312-cp312-manylinux_2_28_x86_64.whl"
TORCH_SHA256=5e3dc83725581fa38b7b2e45c58692e30b2a3cde19191af54b675ffcac3840a6
TORCH_URL="https://mirrors.aliyun.com/pytorch-wheels/cpu/torch-2.12.0%2Bcpu-cp312-cp312-manylinux_2_28_x86_64.whl"
# SHA-256 from https://download.pytorch.org/whl/cpu/torch/
TNPU="torch_npu-2.12.0.post3.dev20261111.dist-info"
TOOLCHAIN=/data00/tiger/deepep-pr74/toolchain/site-packages

inside() { docker exec "$CONTAINER" "$@"; }
copy_in() { docker cp "$1" "$CONTAINER:$2"; }

echo "== torch 2.12.0+cpu =="
mkdir -p "$SETUP/toolchain"
[ -f "$SETUP/$TORCH" ] || curl -fsSL -o "$SETUP/$TORCH" "$TORCH_URL"
echo "$TORCH_SHA256  $SETUP/$TORCH" | sha256sum -c - >/dev/null
copy_in "$SETUP/$TORCH" "/tmp/$TORCH"
inside "$PY" -m pip install --break-system-packages --no-cache-dir --no-deps --force-reinstall "/tmp/$TORCH"
inside rm -f "/tmp/$TORCH"

echo "== torch_npu dev build =="
if [ ! -d "$SETUP/toolchain/torch_npu" ]; then
    cp -a "$TOOLCHAIN/torch_npu" "$TOOLCHAIN/$TNPU" "$SETUP/toolchain/"
fi
inside "$PY" -m pip uninstall -y --break-system-packages torch_npu >/dev/null 2>&1 || true
inside rm -rf "$D/torch_npu" "$D"/torch_npu-*.dist-info
copy_in "$SETUP/toolchain/torch_npu" "$D/torch_npu"
copy_in "$SETUP/toolchain/$TNPU" "$D/$TNPU"

echo "== packages that torch and torch_npu import =="
inside "$PY" -m pip install --break-system-packages --no-cache-dir \
    numpy pyyaml sympy networkx jinja2 fsspec filelock typing-extensions setuptools

echo "== RDMA user-space libraries of the host =="
for pattern in "libibverbs.so.1.*" "libmlx5.so.1.*" "libnl-3.so.200.*" "libnl-route-3.so.200.*"; do
    for file in "$L"/$pattern; do
        copy_in "$file" "$L/"
    done
done
inside bash -c "cd $L && ln -sf libibverbs.so.1.*.* libibverbs.so.1 && ln -sf libibverbs.so.1 libibverbs.so \
    && ln -sf libmlx5.so.1.*.* libmlx5.so.1 && ln -sf libnl-3.so.200.* libnl-3.so.200 \
    && ln -sf libnl-route-3.so.200.* libnl-route-3.so.200 && ldconfig"
inside rm -rf "$L/libibverbs"
copy_in "$L/libibverbs" "$L/libibverbs"
inside rm -rf /etc/libibverbs.d
copy_in /etc/libibverbs.d /etc/libibverbs.d
[ -f /etc/hccn.conf ] && copy_in /etc/hccn.conf /etc/hccn.conf

echo "== default pip =="
inside bash -c "for f in /usr/local/bin/pip /usr/local/bin/pip3; do \
    [ -f \$f ] && sed -i '1s|^#!/usr/bin/python3\.11\$|#!/usr/bin/python3|' \$f; done; true"

echo "== check =="
inside bash -c "source /usr/local/Ascend/cann-*/set_env.sh && cd /tmp && TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
    '$PY' -c 'import torch, torch_npu; print(\"torch\", torch.__version__, \"torch_npu\", torch_npu.__version__, \
\"npu\", torch.npu.device_count())'"
inside python3 -c "import ctypes; ctypes.CDLL(\"libibverbs.so.1\"); print(\"libibverbs ok\")"
inside pip --version
echo "done"
