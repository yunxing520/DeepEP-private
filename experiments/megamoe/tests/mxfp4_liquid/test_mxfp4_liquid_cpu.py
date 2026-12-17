# Copyright (c) 2026, Lu Lu
# Modified by liuzonggu 2026

"""CPU golden tests for the MXFP4 + LiquidGEMM group64 recipe."""

import numpy as np
import pytest

from deep_ep_experimental.megamoe import mxfp4_liquid_reference as ref
from deep_ep_experimental.megamoe.mxfp4_liquid import (
    Mxfp4LiquidWeights,
    prepare_mxfp4_liquid_weights,
    workspace_layout,
)


def _make_case(local_experts=2, hidden=128, intermediate=128, seed=13, rotate_block=128):
    rng = np.random.default_rng(seed)
    w1 = (rng.standard_normal((local_experts, 2 * intermediate, hidden)) * 0.05).astype(np.float32)
    w2 = (rng.standard_normal((local_experts, hidden, intermediate)) * 0.05).astype(np.float32)
    smooth2 = (0.5 + rng.random(intermediate)).astype(np.float32)
    weights = prepare_mxfp4_liquid_weights(
        w1, w2, smooth2, rotate_block=rotate_block, rotate_matrix_id=f"hadamard{rotate_block}"
    )
    return weights, (w1, w2, smooth2)


def test_rotate_before_quant_is_orthogonal_and_order_matters():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((3, 256)).astype(np.float32)
    w = rng.standard_normal((5, 256)).astype(np.float32)
    for block in (32, 128):
        matrix = ref.hadamard_matrix(block)
        x_rot = ref.rotate_last_dim(x, block, matrix)
        w_rot = ref.rotate_last_dim(w, block, matrix)
        np.testing.assert_allclose(x_rot @ w_rot.T, x @ w.T, rtol=2e-6, atol=2e-5)
        # Quantize after rotation.
        qx, sfx = ref.mxfp4_quantize(x_rot)
        qw, sfw = ref.mxfp4_quantize(w_rot)
        dequant = ref.mxfp4_dequantize(qx, sfx) @ ref.mxfp4_dequantize(qw, sfw).T
        # Quantize before rotation is not equivalent.
        qx0, sfx0 = ref.mxfp4_quantize(x)
        qw0, sfw0 = ref.mxfp4_quantize(w)
        deq_x0 = ref.rotate_last_dim(ref.mxfp4_dequantize(qx0, sfx0), block, matrix)
        deq_w0 = ref.rotate_last_dim(ref.mxfp4_dequantize(qw0, sfw0), block, matrix)
        wrong = deq_x0 @ deq_w0.T
        assert not np.allclose(dequant, wrong, atol=1e-3)


def test_mxfp4_quant_scale_codes_and_zero():
    # Exact E2M1 grid values with known scale 1.0 (amax=6 -> exponent byte 127).
    values = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0] * 2)
    q, sf = ref.mxfp4_quantize(values.reshape(1, 32))
    assert sf.tolist() == [[127]]
    codes = ref.unpack_nibbles(q)
    assert codes[0, :2].tolist() == [0, 1]
    assert codes[0, 8:10].tolist() == [8, 9]
    np.testing.assert_array_equal(ref.mxfp4_dequantize(q, sf)[0], values)

    # RNE ties: 0.25 -> 0, 0.75 -> 1.0, 1.25 -> 1.0, 1.75 -> 2.0, 2.5 -> 2.0, 3.5 -> 4.0, 5.0 -> 4.0
    ties = np.array([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0] + [6.0] * 25, dtype=np.float32).reshape(1, 32)
    q, sf = ref.mxfp4_quantize(ties)
    deq = ref.mxfp4_dequantize(q, sf)[0]
    np.testing.assert_array_equal(deq[:7], [0.0, 1.0, 1.0, 2.0, 2.0, 4.0, 4.0])

    # Zero block: E8M0 byte 0 (2^-127 convention), codes zero.
    q0, sf0 = ref.mxfp4_quantize(np.zeros((2, 64), np.float32))
    assert not q0.any() and not sf0.any()
    assert not ref.mxfp4_dequantize(q0, sf0).any()

    # Nibble packing order: low nibble = even K, high nibble = odd K.
    packed = np.full((1, 2), 0x21, dtype=np.uint8)
    assert ref.unpack_nibbles(packed)[0].tolist() == [1, 2, 1, 2]
    assert ref.pack_nibbles(np.array([[1, 2, 1, 2]], np.uint8)).tolist() == [[0x21, 0x21]]


def test_weight_prepare_layout_roundtrip_and_metadata():
    weights, raw = _make_case(local_experts=2, hidden=128, intermediate=128, seed=7, rotate_block=128)
    assert isinstance(weights, Mxfp4LiquidWeights)
    assert weights.w1_q.shape == (2, 256, 64)
    assert weights.w1_sf.shape == (2, 256, 4)
    assert weights.w2_q4.shape == (2, 128, 64)
    assert weights.w2_step.shape == (2, 128, 2)
    assert weights.w2_offset.shape == (2, 128, 2)
    assert weights.w2_s1.shape == (2, 128)
    assert weights.w1_q_nz.shape == (2, 16, 4, 16, 16)
    assert weights.w1_sf_nz.shape == (2, 1, 2, 256, 2)
    assert weights.w2_q4_nz.shape == (2, 1, 2, 256, 32)
    assert weights.w2_meta_nz.shape == (2, 1, 2, 256, 2)
    assert weights.w2_s1_nz.shape == (2, 1, 256)
    assert weights.w1_rotate_block == 128
    assert weights.w1_rotate_matrix_id == "hadamard128"
    assert len(weights.w1_rotate_hash) == 64 and len(weights.smooth2_hash) == 64
    assert weights.packing_version == 1 and weights.version == 1
    assert weights.w2_folded is False
    assert weights.verify_layout_roundtrip()
    q, sf = weights.unpack_w1()
    q4, step, offset, s1 = weights.unpack_w2()
    np.testing.assert_array_equal(q, weights.w1_q)
    np.testing.assert_array_equal(sf, weights.w1_sf)
    np.testing.assert_array_equal(q4, weights.w2_q4)
    np.testing.assert_array_equal(step, weights.w2_step)
    np.testing.assert_array_equal(offset, weights.w2_offset)
    np.testing.assert_array_equal(s1, weights.w2_s1)
    assert weights.w1.unpack()[0] is weights.w1_q
    assert weights.w2.unpack()[0] is weights.w2_q4

    # LQQ group64 invariants.
    assert step.min() >= 1 and step.max() <= 16
    assert offset.min() >= 9 and offset.max() <= 247
    q4u = ref.unpack_nibbles(q4).reshape(2, 128, 2, 64).astype(np.int32)
    restored = q4u * step[..., None].astype(np.int32) + offset[..., None].astype(np.int32)
    assert restored.min() >= 0 and restored.max() <= 255
    decoded = ref.decode_lqq_w2(q4, step, offset)
    assert decoded.dtype == np.int8 and decoded.shape == (2, 128, 128)
    # XOR formula equals u - 128.
    np.testing.assert_array_equal(decoded.astype(np.int32), restored.reshape(2, 128, 128) - 128)


def test_weight_prepare_w2_tail_nz_and_smooth_folding():
    hidden, intermediate = 384, 256  # H is not a multiple of 256, exercising the NZ tail tile.
    rng = np.random.default_rng(11)
    w1 = (rng.standard_normal((1, 2 * intermediate, hidden)) * 0.05).astype(np.float32)
    w2 = (rng.standard_normal((1, hidden, intermediate)) * 0.05).astype(np.float32)
    smooth2 = (0.4 + rng.random(intermediate)).astype(np.float32)
    weights = prepare_mxfp4_liquid_weights(w1, w2, smooth2, rotate_block=128)
    assert weights.w2_q4_nz.shape == (1, 2, 4, 256, 32)
    assert weights.w2_s1_nz.shape == (1, 2, 256)
    assert weights.verify_layout_roundtrip()
    # Folded check: passing W2/smooth2 with w2_folded=True gives identical LQQ fields.
    folded = (w2 / smooth2[None, None, :]).astype(np.float32)
    w1_folded = prepare_mxfp4_liquid_weights(w1, folded, smooth2, rotate_block=128, w2_folded=True)
    assert w1_folded.w2_folded is True
    for name in ("w2_q4", "w2_step", "w2_offset", "w2_s1"):
        np.testing.assert_array_equal(getattr(weights, name), getattr(w1_folded, name))
    # Rotate block 32 is accepted and changes W1 quantization.
    w32 = prepare_mxfp4_liquid_weights(w1, w2, smooth2, rotate_block=32)
    assert w32.w1_rotate_block == 32 and w32.w1_rotate_matrix_id == "hadamard32"
    assert w32.w1_q.shape == weights.w1_q.shape
    assert w32.w1_rotate_hash != weights.w1_rotate_hash
    assert w32.verify_layout_roundtrip()


def test_prepare_validation_errors():
    w1 = np.zeros((1, 128, 128), np.float32)
    w2 = np.zeros((1, 128, 128), np.float32)
    smooth = np.ones(64, np.float32)
    with pytest.raises(ValueError):
        prepare_mxfp4_liquid_weights(w1, w2, smooth, rotate_block=64)
    with pytest.raises(ValueError):
        prepare_mxfp4_liquid_weights(w1, w2, smooth, rotate_block=128, rotate_matrix_id="other")
    w1_ok = np.zeros((1, 256, 128), np.float32)
    w2_ok = np.zeros((1, 128, 128), np.float32)
    smooth_ok = np.ones(128, np.float32)
    bad = smooth_ok.copy()
    bad[0] = 0
    with pytest.raises(ValueError, match="smooth2"):
        prepare_mxfp4_liquid_weights(w1_ok, w2_ok, bad)
    with pytest.raises(ValueError, match="H%128"):
        prepare_mxfp4_liquid_weights(
            np.zeros((1, 256, 160), np.float32), np.zeros((1, 160, 128), np.float32), smooth, rotate_block=32
        )


def test_swiglu_quant_combine_zero_and_clamp():
    smooth = np.ones(4, np.float32) * 1.5
    y1 = np.zeros((1, 8), np.float32)  # gate=up=0 -> act=0 -> s2=1e-12/127, q2=0
    q2, s2 = ref.swiglu_quant(y1, smooth, hidden=4, intermediate=4)
    assert s2.tolist() == [pytest.approx(1e-12 / 127.0)]
    assert not q2.any()
    gate_up = np.array([[0.5, -0.25, 1.0, 2.0, 0.5, 1.0, -1.0, 0.25]], np.float32)
    q2, s2 = ref.swiglu_quant(gate_up, smooth, hidden=4, intermediate=4)
    assert q2.shape == (1, 4) and q2.dtype == np.int8
    assert q2.min() >= -127 and q2.max() <= 127
    assert s2[0] > 0
    qc, sc = ref.combine_quant(np.zeros((2, 4), np.float32))
    assert not qc.any() and np.allclose(sc, 1e-12 / 127.0)
    qc, sc = ref.combine_quant(np.array([[1.0, -2.0, 0.5, 0.0]], np.float32))
    assert qc.min() >= -127 and qc.max() <= 127 and sc[0] > 0


@pytest.mark.parametrize("block", [128, 32])
@pytest.mark.parametrize(
    "shape",
    [
        (1, 128, 128, 1, 1, 1),
        (2, 128, 256, 2, 2, 2),
        (4, 256, 128, 4, 4, 4),
        (8, 256, 256, 4, 2, 4),
    ],
)
def test_full_reference_small_shapes_and_masking(block, shape):
    bs, hidden, intermediate, global_experts, topk, world = shape
    local = global_experts // world
    weights = []
    for rank in range(world):
        w_rank, _ = _make_case(local_experts=local, hidden=hidden, intermediate=intermediate, seed=100 + rank, rotate_block=block)
        weights.append(w_rank)
    rng = np.random.default_rng(200 + bs + hidden)
    xs, idss, pss = [], [], []
    for rank in range(world):
        x = (rng.standard_normal((bs, hidden)) * 0.25).astype(np.float32)
        x = ref.bf16_round(x)
        ids = np.stack([rng.choice(global_experts, topk, replace=False) for _ in range(bs)]).astype(np.int64)
        probs = rng.random((bs, topk)).astype(np.float32)
        probs /= probs.sum(axis=1, keepdims=True)
        if bs >= 2:
            ids[0, 0] = -1
            probs[0, 0] = 0.0
        xs.append(x)
        idss.append(ids)
        pss.append(probs)
    outputs, stats, stages = ref.full_reference(
        xs, idss, pss, weights, rotate_block=block, return_stages=True
    )
    assert len(outputs) == world and len(stats) == world
    total_valid = sum(int((ids >= 0).sum()) for ids in idss)
    assert sum(int(s.sum()) for s in stats) == total_valid
    for rank in range(world):
        assert outputs[rank].shape == (bs, hidden)
        assert np.isfinite(outputs[rank]).all()
        # Every local expert stage follows the frozen shapes and dtypes.
        for le in range(local):
            record = stages[(rank, le)]
            rows = len(record["rows"])
            assert record["q2"].shape == (rows, intermediate)
            assert record["s2"].shape == (rows,)
            assert record["y2"].shape == (rows, hidden)
            assert record["qc"].dtype == np.int8 and record["sc"].dtype == np.float32
        # Counts match exact expert histogram over all source ranks.
        for le in range(local):
            expert = rank * local + le
            expected = sum(int((idss[src] == expert).sum()) for src in range(world))
            assert int(stats[rank][le]) == expected


def test_reference_edges_masked_zero_skew_and_empty_expert():
    local, hidden, intermediate = 2, 128, 128
    weights = _make_case(local_experts=local, hidden=hidden, intermediate=intermediate, seed=31)[0]
    # All masked tokens: output must be exactly zero and counts zero.
    xs = [np.ones((2, hidden), np.float32)]
    ids = [np.full((2, 2), -1, np.int64)]
    probs = [np.zeros((2, 2), np.float32)]
    out, stats = ref.full_reference(xs, ids, probs, [weights])
    assert not out[0].any() and stats[0].tolist() == [0, 0]
    # Extreme skew to a single expert, second expert stays empty; zero input rows too.
    x = np.zeros((3, hidden), np.float32)
    x[0] = ref.bf16_round(np.ones(hidden, np.float32) * 0.25)
    ids = [np.array([[0, 0], [0, 0], [0, 0]], np.int64)]
    probs = [np.array([[0.5, 0.5], [0.3, 0.7], [0.0, 0.0]], np.float32)]
    out, stats = ref.full_reference([x], ids, probs, [weights])
    assert stats[0].tolist() == [6, 0]
    assert np.isfinite(out[0]).all()
    assert not out[0][2].any()  # zero input -> zero output
    assert np.abs(out[0][0]).max() > 0


def test_workspace_layout_alignment_and_separation():
    layout = workspace_layout(max_rows=64, hidden=4096, intermediate=1536)
    assert list(layout) == [
        "expandedA1",
        "expandedSfA",
        "gmm1Out",
        "actQ",
        "actScale",
        "gmm2Out",
        "combineQ",
        "combineScale",
    ]
    offset = 0
    for name, (region_offset, size) in layout.items():
        assert region_offset == offset and region_offset % 256 == 0 and size % 256 == 0
        offset += size
    # A1 and sfA are separate regions (no per-row interleaving).
    assert layout["expandedA1"][1] == 64 * ((4096 // 2 + 255) // 256 * 256)
    assert layout["expandedSfA"][1] == 64 * 256


def test_torch_backed_weight_preparation_when_torch_available():
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(99)
    w1 = torch.from_numpy((rng.standard_normal((1, 256, 128)) * 0.05).astype(np.float32))
    w2 = torch.from_numpy((rng.standard_normal((1, 128, 128)) * 0.05).astype(np.float32))
    smooth2 = torch.from_numpy((0.5 + rng.random(128)).astype(np.float32))
    weights = prepare_mxfp4_liquid_weights(w1, w2, smooth2, rotate_block=128)
    assert isinstance(weights.w1_q, torch.Tensor)
    assert isinstance(weights.smooth2, torch.Tensor)
    assert weights.w1_q.dtype == torch.uint8
    assert weights.w2_s1.dtype == torch.float32
    assert weights.verify_layout_roundtrip()
    # Reference forward can consume torch-backed weights through the numpy cache.
    xs = [torch.from_numpy(np.ones((1, 128), np.float32) * 0.1)]
    ids = [np.array([[0, 1]], np.int64)]
    probs = [np.array([[0.5, 0.5]], np.float32)]
    out, stats = ref.full_reference(xs, ids, probs, [weights], rotate_block=128)
    assert np.isfinite(out[0]).all() and int(stats[0].sum()) == 2
