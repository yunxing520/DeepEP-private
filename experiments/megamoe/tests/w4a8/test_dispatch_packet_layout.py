"""Layout shared with the Bisheng kernels must never cross a peer or return span."""

from pathlib import Path
import shutil
import subprocess

import pytest


def test_dispatch_packet_layout_native(tmp_path):
    compiler = shutil.which("c++")
    if not compiler:
        pytest.skip("C++ compiler not available")
    root = Path(__file__).resolve().parents[2]
    headers = root / "csrc/kernels/mega_moe_urma/int8_int4"
    executable = tmp_path / "wire-layout"
    result = subprocess.run(
        [compiler, "-std=c++17", "-I", str(headers),
         str(Path(__file__).with_name("dispatch_packet_layout.cpp")), "-o", str(executable)],
        capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
    subprocess.run([str(executable)], check=True)
