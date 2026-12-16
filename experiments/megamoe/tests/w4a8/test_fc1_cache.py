from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from deep_ep_experimental.megamoe import int4_native
from deep_ep_experimental.megamoe.api import URMA_TILED_SCHEDULES
from deep_ep_experimental.megamoe.int4_phase_trace import phase_names


def test_cached_fc1_has_an_independent_jit_abi(tmp_path, monkeypatch):
    import deep_ep

    sdk = tmp_path / "deep_ep"
    sdk.mkdir()
    (sdk / "_build_info.json").write_text("{}")
    monkeypatch.setattr(deep_ep, "__file__", str(sdk / "__init__.py"))
    monkeypatch.setenv("DEEPEP_MEGAMOE_INT4_CACHE", str(tmp_path / "cache"))
    monkeypatch.setattr(int4_native.shutil, "which", lambda _: "/opt/ascend/bin/bisheng")
    monkeypatch.setattr(int4_native.subprocess, "check_output", lambda _: b"test-bisheng")
    builds = []

    def compile_fake(args, *, cwd, check):
        builds.append((Path(cwd) / "liquid.asc").read_text())
        Path(args[-1]).write_text(builds[-1])

    def load_fake(path):
        symbols = ("decode", "quant", "reduce", "epilogue", "epilogue_direct_return", "gmm")
        if '#include "liquid_fc1_cache.hpp"' in Path(path).read_text():
            symbols += ("epilogue_cached_fc1",)
        return SimpleNamespace(_name=path, **{f"liquid_{name}": Mock() for name in symbols})

    monkeypatch.setattr(int4_native.subprocess, "run", compile_fake)
    monkeypatch.setattr(int4_native.ctypes, "CDLL", load_fake)

    control = int4_native._compile(urma=True, tile_gmm=True)
    candidate = int4_native._compile(urma=True, tile_gmm=True, cache_fc1=True)
    assert not hasattr(control, "liquid_epilogue_cached_fc1")
    assert len(candidate.liquid_epilogue_cached_fc1.argtypes) == 11
    assert candidate.liquid_epilogue_cached_fc1.restype is None
    assert control._name != candidate._name
    assert Path(candidate._name).read_text().splitlines()[:-1] == Path(control._name).read_text().splitlines()
    assert int4_native._compile(urma=True, tile_gmm=True)._name == control._name
    assert len(builds) == 2


def test_cached_fc1_keeps_tile_phase_boundaries():
    schedule = "urma_gate_tile_cache_fc1"
    assert schedule in URMA_TILED_SCHEDULES
    assert phase_names(schedule, gate=True) == phase_names("urma_gate_tile", gate=True)
