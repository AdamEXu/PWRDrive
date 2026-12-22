"""Synthetic calibration suite for the depth scale/shift anchoring core.

Numpy-only — no model, no sim. This is the 'calibrate the method before any sim' stage:
it pins down the numerics of :mod:`pwrdrive.perception.depth.align`,
:mod:`~pwrdrive.perception.depth.metrics`, and :mod:`~pwrdrive.perception.depth.gating`
on controlled inputs (exact recovery, noise, outliers, degeneracy, polarity, occlusion)
so downstream sim experiments can trust them.
"""

from __future__ import annotations

import numpy as np
import pytest

from pwrdrive.perception.depth.align import (
    fit_scale_shift,
    metric_from_relative,
)
from pwrdrive.perception.depth.gating import gate_frame
from pwrdrive.perception.depth.metrics import depth_metrics, oracle_scale_shift

H, W = 60, 80
S_TRUE, T_TRUE = 0.5, 0.05  # metric_inverse_depth = S_TRUE*pred_inv + T_TRUE


def _gt_gradient() -> np.ndarray:
    """Smooth 1..15 m depth field varying over both axes (never same-depth)."""
    rows = np.linspace(0.0, 1.0, H)[:, None]
    cols = np.linspace(0.0, 1.0, W)[None, :]
    return (1.0 + 14.0 * (0.5 * rows + 0.5 * cols)).astype(np.float32)


def _pred_from_gt(gt: np.ndarray, s: float = S_TRUE, t: float = T_TRUE) -> np.ndarray:
    """Invert the affine model: pred_inv such that s*pred_inv + t == 1/gt exactly."""
    return ((1.0 / gt - t) / s).astype(np.float32)


def _anchor_pixels(rng: np.random.Generator, n: int, *, region=None):
    """N distinct pixel coords as (uv float32 [u=col,v=row], row_idx, col_idx)."""
    r0, r1, c0, c1 = region if region is not None else (0, H, 0, W)
    rows = rng.integers(r0, r1, size=n)
    cols = rng.integers(c0, c1, size=n)
    uv = np.stack([cols, rows], axis=1).astype(np.float32)
    return uv, rows, cols


# --------------------------------------------------------------------------------------
# Exact recovery
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("robust", [True, False])
def test_exact_recovery(robust):
    rng = np.random.default_rng(0)
    gt = _gt_gradient()
    pred = _pred_from_gt(gt)
    uv, rows, cols = _anchor_pixels(rng, 80)
    depth = gt[rows, cols]

    res = fit_scale_shift(pred, uv, depth, robust=robust)
    assert res.ok
    assert res.scale == pytest.approx(S_TRUE, abs=1e-4)
    assert res.shift == pytest.approx(T_TRUE, abs=1e-4)
    assert res.condition > 1e-3
    assert res.residual_rms < 1e-5

    depth_map = metric_from_relative(pred, res.scale, res.shift)
    m = depth_metrics(depth_map, gt)
    assert m["absrel"] < 1e-4
    assert m["delta1"] == pytest.approx(1.0)
    assert m["n_valid"] == H * W


# --------------------------------------------------------------------------------------
# Noise -> graceful degradation
# --------------------------------------------------------------------------------------


def test_noise_bounded_degradation():
    rng = np.random.default_rng(1)
    gt = _gt_gradient()
    pred = _pred_from_gt(gt)
    pred_noisy = pred + rng.normal(0.0, 0.01, size=pred.shape).astype(np.float32)

    uv, rows, cols = _anchor_pixels(rng, 200)
    depth = gt[rows, cols] * (1.0 + rng.normal(0.0, 0.02, size=rows.shape))

    res = fit_scale_shift(pred_noisy, uv, depth.astype(np.float32))
    assert res.ok
    assert res.scale == pytest.approx(S_TRUE, rel=0.1)

    depth_map = metric_from_relative(pred_noisy, res.scale, res.shift)
    m = depth_metrics(depth_map, gt)
    assert m["absrel"] < 0.1
    assert m["delta1"] > 0.9


# --------------------------------------------------------------------------------------
# Outliers -> robust recovers, plain LS does not, inliers flagged
# --------------------------------------------------------------------------------------


def test_outliers_robust_vs_plain():
    rng = np.random.default_rng(2)
    gt = _gt_gradient()
    pred = _pred_from_gt(gt)

    n = 200
    uv, rows, cols = _anchor_pixels(rng, n)
    depth = gt[rows, cols].astype(np.float64)

    n_out = int(0.30 * n)
    out_idx = rng.choice(n, size=n_out, replace=False)
    is_outlier = np.zeros(n, dtype=bool)
    is_outlier[out_idx] = True
    # Gross, high-leverage corruption: very-near depths -> huge inverse-depth residuals.
    depth[out_idx] = rng.uniform(0.05, 0.5, size=n_out)

    robust = fit_scale_shift(pred, uv, depth, robust=True)
    plain = fit_scale_shift(pred, uv, depth, robust=False)

    # Robust fit recovers scale; plain fit is dragged off.
    assert robust.scale == pytest.approx(S_TRUE, rel=0.1)
    assert abs(plain.scale - S_TRUE) > 0.1 * S_TRUE

    depth_map_r = metric_from_relative(pred, robust.scale, robust.shift)
    depth_map_p = metric_from_relative(pred, plain.scale, plain.shift)
    assert depth_metrics(depth_map_r, gt)["absrel"] < 0.1
    assert depth_metrics(depth_map_p, gt)["absrel"] > 0.2

    # inlier_mask flags the wild anchors and keeps the clean ones.
    assert robust.inlier_mask[is_outlier].mean() < 0.2  # most outliers rejected
    assert robust.inlier_mask[~is_outlier].mean() > 0.8  # most inliers kept


# --------------------------------------------------------------------------------------
# Degeneracy
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("n_same", [2, 3])
def test_degenerate_same_depth(n_same):
    gt = _gt_gradient()
    pred = _pred_from_gt(gt)
    # All anchors at the same depth -> scale unobservable.
    rows = np.array([10, 20, 30][:n_same])
    cols = np.array([10, 20, 30][:n_same])
    uv = np.stack([cols, rows], axis=1).astype(np.float32)
    depth = np.full(n_same, 7.0, dtype=np.float32)  # identical depth

    res = fit_scale_shift(pred, uv, depth)
    assert not res.ok
    assert "degenerate_condition" in res.flags or "singular_normal_matrix" in res.flags


def test_single_anchor_not_ok():
    gt = _gt_gradient()
    pred = _pred_from_gt(gt)
    res = fit_scale_shift(pred, np.array([[10.0, 10.0]], np.float32), np.array([5.0], np.float32))
    assert not res.ok
    assert res.flags == ["n<2"]


def test_zero_anchors_no_raise():
    gt = _gt_gradient()
    pred = _pred_from_gt(gt)
    res = fit_scale_shift(pred, np.zeros((0, 2), np.float32), np.zeros((0,), np.float32))
    assert not res.ok
    assert res.n_anchors == 0
    assert res.inlier_mask.shape == (0,)


# --------------------------------------------------------------------------------------
# Polarity flip
# --------------------------------------------------------------------------------------


def test_polarity_flip_detected():
    rng = np.random.default_rng(3)
    gt = _gt_gradient()
    pred = -_pred_from_gt(gt)  # negated polarity -> fitted s must go negative
    uv, rows, cols = _anchor_pixels(rng, 80)
    depth = gt[rows, cols]

    res = fit_scale_shift(pred, uv, depth)
    assert not res.ok
    assert "negative_scale" in res.flags
    assert res.scale < 0.0


# --------------------------------------------------------------------------------------
# Partial occlusion
# --------------------------------------------------------------------------------------


def test_partial_occlusion_clean_region_ok_then_corrupt_rejects():
    rng = np.random.default_rng(4)
    gt = _gt_gradient()
    pred = _pred_from_gt(gt)

    # Corrupt a contiguous 40% column band to a constant (blocked patch).
    cut = int(0.4 * W)
    pred_corrupt = pred.copy()
    pred_corrupt[:, :cut] = 0.5

    clean_mask = np.zeros((H, W), dtype=bool)
    clean_mask[:, cut:] = True

    # (a) anchors in the CLEAN region -> good fit, good metrics on clean region, gate ok.
    uv, rows, cols = _anchor_pixels(rng, 60, region=(0, H, cut, W))
    depth = gt[rows, cols]
    res = fit_scale_shift(pred_corrupt, uv, depth)
    assert res.ok

    depth_map = metric_from_relative(pred_corrupt, res.scale, res.shift)
    m = depth_metrics(depth_map, gt, mask=clean_mask)
    assert m["absrel"] < 1e-3

    verdict = gate_frame(pred_corrupt, res, anchors_n=len(rows), rgb=None)
    assert verdict.ok, verdict.reasons

    # (b) anchors ONLY inside the corrupted (constant) region -> residual explodes / fit
    #     degenerate -> gate rejects.
    uv_b, rows_b, cols_b = _anchor_pixels(rng, 60, region=(0, H, 0, cut))
    depth_b = gt[rows_b, cols_b]  # true depths vary, but pred is constant there
    res_b = fit_scale_shift(pred_corrupt, uv_b, depth_b)
    assert not res_b.ok
    verdict_b = gate_frame(pred_corrupt, res_b, anchors_n=len(rows_b), rgb=None)
    assert not verdict_b.ok
    assert verdict_b.reasons


# --------------------------------------------------------------------------------------
# Full block emulation
# --------------------------------------------------------------------------------------


def test_full_block_rejected():
    rng = np.random.default_rng(5)
    pred_flat = 0.5 + rng.normal(0.0, 1e-4, size=(H, W)).astype(np.float32)
    # Zero anchors -> alignment fails outright.
    res = fit_scale_shift(pred_flat, np.zeros((0, 2), np.float32), np.zeros((0,), np.float32))

    verdict = gate_frame(pred_flat, res, anchors_n=0, rgb=None)
    assert not verdict.ok
    joined = " ".join(verdict.reasons)
    assert "too few anchors" in joined
    assert "near-constant prediction" in joined


def test_gate_low_texture_rejected():
    rng = np.random.default_rng(6)
    gt = _gt_gradient()
    pred = _pred_from_gt(gt)
    uv, rows, cols = _anchor_pixels(rng, 60)
    res = fit_scale_shift(pred, uv, gt[rows, cols])
    assert res.ok

    flat_rgb = np.full((H, W, 3), 120, dtype=np.uint8)  # textureless frame
    verdict = gate_frame(pred, res, anchors_n=len(rows), rgb=flat_rgb)
    assert not verdict.ok
    assert any("low texture" in r for r in verdict.reasons)


# --------------------------------------------------------------------------------------
# metric_from_relative edge behavior
# --------------------------------------------------------------------------------------


def test_metric_from_relative_invalid_and_clamp():
    pred = np.array([[1.0, -10.0, 1e-3]], dtype=np.float32)
    # s=1, t=0: inv = [1, -10, 1e-3] -> depths [1, inf, clamp(1000->40)]
    out = metric_from_relative(pred, 1.0, 0.0, max_depth_m=40.0)
    assert out.dtype == np.float32
    assert out[0, 0] == pytest.approx(1.0)
    assert np.isinf(out[0, 1])  # non-positive inverse -> inf
    assert out[0, 2] == pytest.approx(40.0)  # far depth clamped


# --------------------------------------------------------------------------------------
# Metrics sanity + oracle vs anchor fit
# --------------------------------------------------------------------------------------


def test_depth_metrics_hand_computed():
    gt = np.array([[2.0, 4.0]], dtype=np.float32)
    pred = np.array([[2.2, 4.4]], dtype=np.float32)  # uniform +10%
    m = depth_metrics(pred, gt)
    assert m["absrel"] == pytest.approx(0.1)
    assert m["rmse"] == pytest.approx(np.sqrt(0.1))
    assert m["delta1"] == pytest.approx(1.0)  # ratio 1.1 < 1.25
    assert m["n_valid"] == 2


def test_metrics_ignores_invalid_pixels():
    gt = np.array([[2.0, np.inf, -1.0]], dtype=np.float32)
    pred = np.array([[2.0, 5.0, 5.0]], dtype=np.float32)
    m = depth_metrics(pred, gt)
    assert m["n_valid"] == 1
    assert m["absrel"] == pytest.approx(0.0)


def test_oracle_matches_dense_anchor_fit():
    gt = _gt_gradient()
    pred = _pred_from_gt(gt)

    s_o, t_o = oracle_scale_shift(pred, gt)
    assert s_o == pytest.approx(S_TRUE, abs=1e-4)
    assert t_o == pytest.approx(T_TRUE, abs=1e-4)

    # Dense anchors (every pixel) -> anchor fit must match the oracle fit.
    rows, cols = np.mgrid[0:H, 0:W]
    uv = np.stack([cols.ravel(), rows.ravel()], axis=1).astype(np.float32)
    res = fit_scale_shift(pred, uv, gt[rows.ravel(), cols.ravel()], robust=False)
    assert res.scale == pytest.approx(s_o, abs=1e-4)
    assert res.shift == pytest.approx(t_o, abs=1e-4)
