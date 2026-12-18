"""Hold launch and teardown order fixed in the single-process ABBA harness."""

import importlib.util
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

_PATH = Path(__file__).resolve().parents[2] / "scripts/bench_int8_int4.py"
_SPEC = importlib.util.spec_from_file_location("liquid_bench", _PATH)
bench = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(bench)

BASE = ["--case", "case3", "--bs", "448,480,512", "--cache-mode", "warm", "--output", "/tmp/unused"]
A, B = "urma_gate_direct_return", "urma_gate_vector_return"


@pytest.mark.parametrize("a,b,options", [
    (A, A, ["--gate"]),
    ("fp", "urma", []),
    (B, A, ["--gate"]),
    (A, B, []),
    (A, B, ["--gate", "--phase-trace"]),
])
def test_session_rejects_invalid_pairing(a, b, options):
    with pytest.raises(SystemExit):
        bench.parse_args([*BASE, "--schedule", a, "--session-candidate", b, *options])


def test_session_runs_all_four_arms_with_fresh_endpoints(monkeypatch, tmp_path):
    args = bench.parse_args([*BASE, "--schedule", A, "--session-candidate", B, "--gate"])
    args.output = tmp_path
    events = []
    endpoints = iter(f"tcp://127.0.0.1:{18000 + i}" for i in range(4))
    monkeypatch.setenv("DEEPEP_SHMEM_ENDPOINT", "original")

    def run(arm):
        events.append((arm.schedule, arm.session_arm, arm.output.name, os.environ["DEEPEP_SHMEM_ENDPOINT"]))
        assert arm.session_id == "run-id"
        return arm.output / "rank_00"

    records = bench.run_session(args, run, lambda _: events.append("barrier"), lambda: next(endpoints), "run-id")
    assert events[::2] == [(schedule, i, f"arm-{i}", f"tcp://127.0.0.1:{17999 + i}")
                           for i, schedule in enumerate((A, B, B, A), 1)]
    assert events[1::2] == ["barrier"] * 4
    assert records == [tmp_path / f"arm-{i}" / "rank_00" for i in range(1, 5)]
    assert args.schedule == A and not hasattr(args, "session_arm")
    assert os.environ["DEEPEP_SHMEM_ENDPOINT"] == "original"


def test_a_failed_arm_cannot_start_another_or_restore_a_stale_endpoint(monkeypatch, tmp_path):
    args = SimpleNamespace(schedule=A, session_candidate=B, output=tmp_path)
    monkeypatch.delenv("DEEPEP_SHMEM_ENDPOINT", raising=False)
    counts = []

    def run(arm):
        counts.append(arm.session_arm)
        raise RuntimeError("SHMEM teardown failed")

    with pytest.raises(RuntimeError, match="teardown"):
        bench.run_session(args, run, lambda _: pytest.fail("failed arm reached barrier"),
                          lambda: "tcp://127.0.0.1:18001", "run-id")
    assert counts == [1] and "DEEPEP_SHMEM_ENDPOINT" not in os.environ
