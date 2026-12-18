from pathlib import Path
from unittest.mock import Mock

import pytest

from deep_ep_experimental.megamoe import int4_native
from deep_ep_experimental.megamoe.api import URMA_DIRECT_RETURN_SCHEDULES
from deep_ep_experimental.megamoe.int4_phase_trace import phase_names


def test_native_cast_has_isolated_jit_and_uses_vector_return_abi(tmp_path, monkeypatch):
    import deep_ep

    sdk = tmp_path / "deep_ep"
    sdk.mkdir()
    (sdk / "_build_info.json").write_text("{}")
    monkeypatch.setattr(deep_ep, "__file__", str(sdk / "__init__.py"))
    monkeypatch.setenv("DEEPEP_MEGAMOE_INT4_CACHE", str(tmp_path / "cache"))
    monkeypatch.setattr(int4_native.shutil, "which", lambda _: "/opt/ascend/bin/bisheng")
    monkeypatch.setattr(int4_native.subprocess, "check_output", lambda _: b"test-bisheng")
    commands = []

    def compile_fake(args, *, cwd, check):
        commands.append(args)
        Path(args[-1]).write_bytes(b"test")

    monkeypatch.setattr(int4_native.subprocess, "run", compile_fake)
    monkeypatch.setattr(int4_native.ctypes, "CDLL", lambda path: Mock(_name=path))
    base = dict(urma=True, tile_gmm=True, vector_return=True)
    control = int4_native._compile(**base)
    candidate = int4_native._compile(**base, vector_return_cast=True)
    define = "-DDEEPEP_LIQUID_VECTOR_RETURN_CAST=1"
    assert control._name != candidate._name
    assert define not in commands[0] and define in commands[1]
    assert candidate.liquid_epilogue_vector_return.argtypes == control.liquid_epilogue_vector_return.argtypes
    assert int4_native._compile(**base)._name == control._name
    assert len(commands) == 2
    with pytest.raises(ValueError, match="vector return"):
        int4_native._compile(urma=True, tile_gmm=True, vector_return_cast=True)


@pytest.mark.parametrize("bs", [1, 480])
def test_native_cast_does_not_change_scheduling_or_phase_boundaries(bs):
    name = "urma_gate_vector_return_cast"
    assert name in URMA_DIRECT_RETURN_SCHEDULES
    assert phase_names(name, gate=True, bs=bs) == phase_names("urma_gate_vector_return", gate=True, bs=bs)
