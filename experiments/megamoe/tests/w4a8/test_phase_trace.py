from copy import deepcopy

import pytest

from deep_ep_experimental.megamoe.int4_phase_trace import (
    QP_OWNERS, WORLD, decode_round, phase_names, summarize,
)


def records():
    phases = phase_names("urma_gate_tile", gate=True)
    data = {}
    for rank in range(WORLD):
        # In round 0 the slowest rank is 3 despite rank 7 having the largest
        # FC1 GMM interval. Round 1 has two equally slow ranks.
        us = (100 if rank == 3 else 80, 110 if rank in (2, 4) else 90)
        qps = [[1, 10, 20] for _ in range(QP_OWNERS)]
        qps[4] = [3, 12, 64]
        qps[0] = [2, 50, 3]
        data[rank] = dict(rank=rank, bs=448, rounds=[
            dict(plain_us=70, traced_us=t, phase_cycles={
                phase: (9000 if rank == 7 else 100 + rank) if phase == "fc1_gmm" else 90
                for phase in phases
            }, qp=dict(dispatch=qps, returning=[[0, 0, 0] for _ in qps]))
            for t in us
        ])
    return phases, data


def test_profiles_stay_on_the_slowest_rank_from_each_round():
    phases, data = records()
    result = summarize(data, phases)
    first, second = result["rounds"]
    assert [r["rank"] for r in first["slowest"]] == [3]
    assert [r["rank"] for r in second["slowest"]] == [2, 4]
    assert first["slowest"][0]["phase_cycles"]["fc1_gmm"] == 103
    # QP owner 4 skips local rank 3 and maps to peer 5. Its combined
    # interval is the largest even though peer 0 took longer to submit.
    assert first["slowest"][0]["longest_qp"]["dispatch"] == [
        {"peer": 5, "rows": 3, "submit_cycles": 12, "quiet_cycles": 64},
    ]
    assert first["slowest"][0]["longest_qp"]["returning"] == []
    assert result["marker_overhead_ratio_p50"] == pytest.approx(105 / 70)


@pytest.mark.parametrize("change", ["missing", "batch", "stage", "sentinel", "zero_return", "bad_time"])
def test_incomplete_or_invalid_traces_are_rejected(change):
    phases, data = records()
    data = deepcopy(data)
    if change == "missing":
        del data[1]
    elif change == "batch":
        data[1]["bs"] = 480
    elif change == "stage":
        del data[1]["rounds"][0]["phase_cycles"]["return_send"]
    elif change == "sentinel":
        data[1]["rounds"][0]["qp"]["dispatch"][2][2] = -1
    elif change == "zero_return":
        data[1]["rounds"][0]["qp"]["returning"][2][2] = 8
    else:
        data[1]["rounds"][0]["traced_us"] = float("nan")
    with pytest.raises(ValueError):
        summarize(data, phases)


def test_decode_uses_each_devices_own_counter_origin():
    phases = phase_names("urma_gate_direct_return", gate=True)
    assert "scatter" not in phases
    assert phase_names("urma_gate_vector_return", gate=True) == phases
    assert "unpack" in phases
    assert "gate_quant" in phases and "input_quant" not in phases
    assert "unpack" not in phase_names("urma_fused_reduce", gate=False)
    qps = [[10, 11, 13, 1] for _ in range(QP_OWNERS)]
    ordered = [2**48 + i * (i + 1) for i in range(len(phases) + 1)]
    args = (phases, dict(dispatch=qps, returning=qps))
    a = decode_round(args[0], ordered, args[1])
    b = decode_round(args[0], [t + 478392 for t in ordered], args[1])
    assert a == b
    assert list(a["phase_cycles"].values()) == list(range(2, 2 * len(phases) + 1, 2))
    assert a["qp"]["dispatch"][0] == [1, 1, 2]
    with pytest.raises(ValueError):
        decode_round(phases, list(reversed(ordered)), args[1])
