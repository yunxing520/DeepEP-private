from types import SimpleNamespace
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch

from deep_ep_experimental.megamoe import int4_native
from deep_ep_experimental.megamoe.api import URMA_VECTOR_RETURN_SCHEDULES
from deep_ep_experimental.megamoe.int4_phase_trace import phase_names
from deep_ep_experimental.megamoe.int4_urma import UrmaKernels, UrmaPlan


@pytest.mark.parametrize("bs, width, local, vector", [
    (3, 3840, 24, False),
    (448, 3840, 24, True),
    (512, 4096, 40, True),
])
@pytest.mark.parametrize("schedule", ["urma_gate_vector_combine", "urma_gate_vector_roundtrip"])
def test_vector_combine_keeps_direct_fc2_and_uses_active_return_inbox(monkeypatch, bs, width, local, vector, schedule):
    from deep_ep import _native

    rank, base, stream = 7, 991, 619
    monkeypatch.setattr(_native, "require_native",
                        lambda _: SimpleNamespace(megamoe_workspace_address=lambda _: base))
    monkeypatch.setattr(torch, "npu", SimpleNamespace(
        current_stream=lambda _: SimpleNamespace(npu_stream=stream)), raising=False)
    calls, trace_marks = [], []

    def launch(name):
        return lambda *args: calls.append((name, args))

    def grouped(*args, output_rows, **kwargs):
        # Return may read local experts from the same source-major output slots that Send uses.
        calls.append(("grouped", output_rows.data_ptr()))
        return tx

    tx = torch.empty(1, dtype=torch.int8), torch.empty(1, dtype=torch.float32)
    lib = SimpleNamespace(**{
        "liquid_" + name: launch(name) for name in ("barrier", "pack_dispatch", "map",
                                                     "map_inverse", "move", "vector_combine")
    })
    kernels = SimpleNamespace(lib=lib, grouped=grouped, reduce=launch("reduce"))
    buf = SimpleNamespace(
        schedule=schedule, group=SimpleNamespace(rank=lambda: rank),
        hidden=width, num_experts=16 * local, _device="cpu",
        _runtime=SimpleNamespace(native=None, kernels=kernels),
        topk_idx=torch.arange(bs * 8).reshape(bs, 8) % (16 * local),
        topk_weights=torch.ones(bs, 8),
        x=torch.empty(bs, width, dtype=torch.int8), x_sf=torch.empty(bs, dtype=torch.float32),
    )
    # Include masked slots in the permutation whose inverse is sent to Combine.
    buf.topk_idx[0, ::2] = -1
    buf.topk_weights[0, ::2] = 0
    y = torch.empty(bs, width, dtype=torch.bfloat16)
    trace = SimpleNamespace(send=launch("send"), mark=trace_marks.append)

    UrmaPlan(buf, bs).run(buf, None, None, y, None, trace=trace)

    launches = dict(calls)
    map_args = launches["map_inverse" if vector else "map"]
    send_args = launches["send"]
    wire = (rank, bs * 8, width, local)
    assert launches["grouped"] == map_args[4]
    assert send_args[:5] == (stream, base, map_args[2], tx[0].data_ptr(), tx[1].data_ptr())
    assert send_args[-3:] == (wire, True, False)
    assert [args[-2] for name, args in calls if name == "move"] == ([0] if vector else [0, 2])
    assert ("reduce" in launches) is not vector
    if vector:
        assert launches["vector_combine"] == (
            *send_args[:2], *send_args[3:5], map_args[2], map_args[7],
            buf.topk_weights.data_ptr(), y.data_ptr(), *wire,
        )
        assert [name for name, _ in calls][-3:] == ["send", "barrier", "vector_combine"]
    else:
        assert "vector_combine" not in launches
    phases = phase_names(buf.schedule, gate=True, bs=bs)
    assert trace_marks[-2:] == list(phases[-2:])
    assert ("unpack" in phases) is not vector
    assert "scatter" not in phases


def test_roundtrip_compiles_both_kernels_with_existing_wire_abis(tmp_path, monkeypatch):
    import deep_ep
    from deep_ep_experimental.megamoe.api import URMA_VECTOR_COMBINE_SCHEDULES

    sdk = tmp_path / "deep_ep"
    sdk.mkdir()
    (sdk / "_build_info.json").write_text("{}")
    monkeypatch.setattr(deep_ep, "__file__", str(sdk / "__init__.py"))
    monkeypatch.setenv("DEEPEP_MEGAMOE_INT4_CACHE", str(tmp_path / "cache"))
    monkeypatch.setattr(int4_native.shutil, "which", lambda _: "/opt/ascend/bin/bisheng")
    monkeypatch.setattr(int4_native.subprocess, "check_output", lambda _: b"test-bisheng")
    variants = []

    def compile_fake(args, *, cwd, check):
        variants.append(Path(args[-3]).read_text())
        Path(args[-1]).write_bytes(b"test")

    monkeypatch.setattr(int4_native.subprocess, "run", compile_fake)
    monkeypatch.setattr(int4_native.ctypes, "CDLL", lambda path: Mock(_name=path))

    name = "urma_gate_vector_roundtrip"
    control = UrmaKernels(tile_gmm=True, vector_return=True)
    candidate = UrmaKernels(tile_gmm=True, vector_return=name in URMA_VECTOR_RETURN_SCHEDULES,
                            vector_combine=name in URMA_VECTOR_COMBINE_SCHEDULES)
    assert control.lib._name != candidate.lib._name
    assert "liquid_vector_return.hpp" in variants[0] and "liquid_vector_combine.hpp" not in variants[0]
    assert "liquid_vector_return.hpp" in variants[1] and "liquid_vector_combine.hpp" in variants[1]
    assert candidate.lib.liquid_epilogue_vector_return.argtypes == control.lib.liquid_epilogue_direct_return.argtypes
    assert candidate.lib.liquid_vector_combine.argtypes == control.lib.liquid_reduce_return.argtypes
