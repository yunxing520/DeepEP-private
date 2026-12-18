"""Verify the device's span helper against row-wise wire mapping."""

from pathlib import Path
import shutil
import subprocess

import pytest


def test_span_mapping_keeps_local_and_remote_rows_and_short_stripes(tmp_path):
    cxx = shutil.which("c++")
    if not cxx:
        pytest.skip("C++ compiler unavailable")
    source = Path(__file__).with_name("gather_spans.cpp")
    headers = source.parents[2] / "csrc/kernels/mega_moe_urma/int8_int4"
    binary = tmp_path / "gather-spans"
    subprocess.run([cxx, "-std=c++17", "-I", str(headers), str(source), "-o", str(binary)], check=True)
    subprocess.run([str(binary)], check=True)
