from pathlib import Path
from unittest.mock import Mock

import pytest

from deep_ep_experimental.megamoe import int4_native
from deep_ep_experimental.megamoe.int4_phase_trace import phase_names


def test_prefetch_jit_isolated_from_unchanged_tile_control(tmp_path, monkeypatch):
    import deep_ep

    sdk = tmp_path / "deep_ep"
    sdk.mkdir()
    (sdk / "_build_info.json").write_text("{}")
    monkeypatch.setattr(deep_ep, "__file__", str(sdk / "__init__.py"))
    monkeypatch.setenv("DEEPEP_MEGAMOE_INT4_CACHE", str(tmp_path / "cache"))
    monkeypatch.setattr(int4_native.shutil, "which", lambda _: "/opt/ascend/bin/bisheng")
    monkeypatch.setattr(int4_native.subprocess, "check_output", lambda _: b"test-bisheng")
    calls = []

    def compile_fake(args, *, cwd, check):
        calls.append(args)
        Path(args[-1]).write_bytes(b"test")

    monkeypatch.setattr(int4_native.subprocess, "run", compile_fake)
    monkeypatch.setattr(int4_native.ctypes, "CDLL", lambda path: Mock(_name=path))

    control = int4_native._compile(urma=True, tile_gmm=True)
    candidate = int4_native._compile(urma=True, tile_gmm=True, gmm_prefetch=True)
    activation = int4_native._compile(urma=True, tile_gmm=True, gmm_prefetch_a=True)
    rotation = int4_native._compile(urma=True, tile_gmm=True, gmm_rotate_k=True)
    assert len({control._name, candidate._name, activation._name, rotation._name}) == 4
    flags = {"-DDEEPEP_LIQUID_GMM_PREFETCH=1", "-DDEEPEP_LIQUID_GMM_PREFETCH_A=1", "-DDEEPEP_LIQUID_GMM_ROTATE_K=1"}
    assert [flags.intersection(command) for command in calls] == [
        set(), {"-DDEEPEP_LIQUID_GMM_PREFETCH=1"}, {"-DDEEPEP_LIQUID_GMM_PREFETCH_A=1"},
        {"-DDEEPEP_LIQUID_GMM_ROTATE_K=1"},
    ]
    # A subsequent control request reuses the original cache identity.
    assert int4_native._compile(urma=True, tile_gmm=True)._name == control._name
    assert len(calls) == 4
    with pytest.raises(ValueError, match="tile"):
        int4_native._compile(urma=True, gmm_prefetch=True)
    with pytest.raises(ValueError, match="tile"):
        int4_native._compile(urma=True, gmm_prefetch_a=True)
    with pytest.raises(ValueError, match="without prefetch"):
        int4_native._compile(urma=True, tile_gmm=True, gmm_prefetch_a=True, gmm_rotate_k=True)
    assert phase_names("urma_gate_tile_prefetch", gate=True) == phase_names("urma_gate_tile", gate=True)
    assert phase_names("urma_gate_tile_prefetch_a", gate=True) == phase_names("urma_gate_tile", gate=True)
    assert phase_names("urma_gate_tile_rotate_k", gate=True) == phase_names("urma_gate_tile", gate=True)
