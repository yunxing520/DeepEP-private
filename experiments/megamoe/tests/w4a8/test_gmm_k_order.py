"""Run the same K rotation helper that the Cube and two AIVs use."""

from pathlib import Path
import shutil
import subprocess

import pytest


def test_k_order_partitions_full_k_and_preserves_integer_sum(tmp_path):
    cxx = shutil.which("c++")
    if not cxx:
        pytest.skip("C++ compiler unavailable")
    source = Path(__file__).with_name("gmm_k_order.cpp")
    headers = source.parents[2] / "csrc/kernels/mega_moe_urma/int8_int4"
    binary = tmp_path / "k-order"
    subprocess.run([cxx, "-std=c++17", "-I", str(headers), str(source), "-o", str(binary)], check=True)
    subprocess.run([str(binary)], check=True)
