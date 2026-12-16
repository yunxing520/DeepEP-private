"""Phase-one v10 event accounting and experimental schedule acceptance."""

import pytest

from deep_ep_experimental.megamoe.int4_performance import summarize_arm, summarize_abba
from deep_ep_experimental.megamoe.int4_runtime import check_config
from deep_ep_experimental.megamoe.int4_weights import IntWeightSpec


def test_max_rank_per_round_precedes_tail_percentiles():
    times = {rank: [1000.0] * 15 + [1.0] * 15 for rank in range(16)}
    for i in range(15):
        times[i][15 + i] = 100.0 + i
    report = summarize_arm(times)
    assert report["per_round_rank_max_us"] == [1000.0] * 15 + list(range(100, 115))
    assert report["p50_us"] == 107.0
    assert report["p95_us"] == pytest.approx(113.3)


@pytest.mark.parametrize("bad", ["rank", "iteration", "nan", "zero"])
def test_incomplete_or_invalid_samples_do_not_score(bad):
    times = {rank: [20.0] * 30 for rank in range(16)}
    if bad == "rank":
        times[16] = times.pop(15)
    elif bad == "iteration":
        times[1].pop()
    else:
        times[1][0] = float("nan") if bad == "nan" else 0.0
    with pytest.raises(ValueError):
        summarize_arm(times)


def test_abba_requires_both_pairs_and_checks_drift_and_tail():
    a1, a2 = dict(p50_us=100, p95_us=120), dict(p50_us=101, p95_us=125)
    b1, b2 = dict(p50_us=49, p95_us=110), dict(p50_us=50, p95_us=130)
    arms = [a1, b1, b2, a2]
    assert summarize_abba(arms, target=0.50)["r50"] == pytest.approx(50 / 101)
    assert not summarize_abba(arms, target=0.50)["passes_timing"]
    b2["p95_us"] = 120
    assert summarize_abba(arms, target=0.50)["passes_timing"]
    b2["p50_us"] = 51
    assert not summarize_abba(arms, target=0.50)["passes_timing"]
    assert not summarize_abba([a1, b1, b1, dict(p50_us=152, p95_us=190)], target=0.50)["passes_timing"]


def test_fused_reduce_requires_liquid_weights(monkeypatch):
    import torch.distributed as dist

    class Group:
        def size(self):
            return 16

    monkeypatch.setattr(dist, "ProcessGroup", Group)
    monkeypatch.setattr(dist, "get_backend", lambda _: "hccl")
    shape = (Group(), 384, 512, 8, 3840, 1280)
    specs = (IntWeightSpec.liquid256(0, "w1"), IntWeightSpec.liquid256(0, "w2"))
    check_config(*shape, specs, "urma_fused_reduce")
    with pytest.raises(ValueError, match="liquid256"):
        check_config(*shape, (IntWeightSpec(), IntWeightSpec()), "urma_fused_reduce")


@pytest.mark.parametrize("a,b,gate", [
    ("urma", "urma_fused_reduce", False),
    ("urma_gate_tile", "urma_gate_packet", True),
    ("urma_gate_tile", "urma_gate_packet", False),
    ("urma_gate_direct_return", "urma_gate_vector_return", True),
    ("urma_gate_direct_return", "urma_gate_vector_return", False),
    ("urma_gate_direct_return", "urma_gate_vector_combine", True),
    ("urma_gate_direct_return", "urma_gate_vector_combine", False),
    ("urma_gate_vector_return", "urma_gate_vector_roundtrip", True),
    ("urma_gate_vector_return", "urma_gate_vector_roundtrip", False),
    ("urma_gate_tile", "urma_gate_tile_prefetch", True),
    ("urma_gate_tile", "urma_gate_tile_prefetch", False),
])
@pytest.mark.parametrize("session", [False, True])
def test_abba_comparison_rejects_changed_routes_and_incomplete_ranks(tmp_path, a, b, gate, session):
    import json
    from deep_ep_experimental.megamoe.int4_performance import ABBA_SESSION, compare_runs

    def write(path, value):
        path.write_text(json.dumps(value))

    arms = [tmp_path / name for name in ("a1", "b1", "b2", "a2")]
    config = {"case": "case3", "batches": [448], "metric": "same_stream_complete_forward_event_us"}
    if gate:
        config["input_quantization"] = "gate_in_graph"
    if session:
        config["launch_mode"] = ABBA_SESSION
    for index, (arm, schedule) in enumerate(zip(arms, (a, b, b, a), strict=True), 1):
        for rank in range(16):
            directory = arm / f"rank_{rank:02d}"
            directory.mkdir(parents=True)
            write(directory / "manifest.json", dict(
                compare=config,
                rank=rank, schedule=schedule, weight_sha256=["w"], kernel_sha256="k",
                **(dict(session_id="job-A", session_arm=index,
                        shmem_endpoint=f"tcp://127.0.0.1:{18000 + index}") if session else {}),
            ))
            write(directory / "completed.json", {"rank": rank, "success": True})
            write(directory / "bs_448.json", dict(
                bs=448, rank=rank, input_sha256="i", route_sha256="r", route_weights_sha256="p",
                output_sha256="o", samples_us=[100.0 if schedule == a else 90.0] * 30,
            ))
    if b != "urma_fused_reduce" and not gate:
        with pytest.raises(ValueError, match="Invalid ABBA"):
            compare_runs(arms)
        return
    report = compare_runs(arms)
    assert report["points"][0]["passes_timing"]
    if session:
        path = arms[2] / "rank_03" / "manifest.json"
        value = json.loads(path.read_text())
        write(path, dict(value, session_id="job-B"))
        with pytest.raises(ValueError, match="session identity"):
            compare_runs(arms)
        write(path, value)
    path = arms[2] / "rank_03" / "bs_448.json"
    value = json.loads(path.read_text())
    write(path, dict(value, route_sha256="other"))
    with pytest.raises(ValueError, match="incomparable"):
        compare_runs(arms)
    write(path, value)
    (arms[2] / "rank_03" / "completed.json").unlink()
    with pytest.raises(ValueError, match="Missing"):
        compare_runs(arms)


def test_slowest_rank_diagnostics_keep_ties_and_use_only_tail_for_counts():
    # Insert ranks in reverse order so rank IDs cannot accidentally be row positions.
    times = {rank: [10.0] * 30 for rank in reversed(range(16))}
    times[13][:15] = [30.0] * 15
    times[8][15:] = [20.0] * 15
    times[1][15] = 20.0
    report = summarize_arm(times)
    assert report["p50_us"] == report["p95_us"] == 20.0
    assert report["per_round_slowest_ranks"][:15] == [[13]] * 15
    assert report["per_round_slowest_ranks"][15:] == [[1, 8]] + [[8]] * 14
    counts = report["tail_slowest_rank_counts"]
    assert len(counts) == 16 and counts[8] == 15 and counts[1] == 1 and sum(counts) == 16
