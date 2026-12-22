"""Scale/shift anchoring of affine-ambiguous relative depth (the method's core).

MiDaS-family networks (Depth-Anything here) predict *relative inverse depth*: a
disparity-like field ``pred_inv`` that is correct only up to an unknown positive affine
map ``true_inverse_depth = s * pred_inv + t``. A handful of *metric anchors* (pixels with
a known real depth — from AprilTag corners or, in calibration, ground truth) pin that map
down: we solve the 2-parameter least squares that best sends ``pred_inv`` at the anchor
pixels to the anchors' metric inverse depths ``1 / depth``. Once ``(s, t)`` are known,
``metric_from_relative`` turns the whole prediction into a metric depth map.

Everything happens in INVERSE-depth space (units 1/m), where the model is linear and the
fit is a stable 2x2 normal-equation solve. Two things make or break it and are handled
explicitly here:

  * **Degeneracy.** ``s`` is only observable if the anchors span a range of depths. If
    every anchor sits at (nearly) the same depth the fit is under-determined — ``s`` can
    be anything — so we measure the spread of the anchor inverse depths (``condition``)
    and refuse (``ok=False``) when it collapses. A rank-deficient normal matrix (all
    anchor predictions equal) is caught the same way.
  * **Robustness.** AprilTag-derived anchors carry occasional gross errors (bad corner,
    wrong pose branch). ``robust=True`` runs Huber IRLS: iteratively reweighted least
    squares with a MAD-scaled Huber threshold, so a minority of wild anchors is
    down-weighted out and reported via ``inlier_mask`` instead of dragging the fit.

Sign convention: disparity is higher-when-closer, and so is metric inverse depth, so a
correct fit has ``s > 0``. A fitted ``s <= 0`` means the network's polarity disagrees
with the anchors (a symptom of a bad frame / mislabeled anchors) and is rejected.

Pure numpy — no cv2, mujoco, or onnx. Import-light on purpose so the calibration tests
and any offline analysis can use it without the model or the sim.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# Minimum spread (std, in 1/m) of the anchor inverse depths for ``s`` to be observable.
# Below this the depths are effectively co-planar and scale is unrecoverable.
_MIN_CONDITION = 1e-3
# Huber tuning constant: 1.345*sigma keeps ~95% efficiency at the Gaussian while
# down-weighting outliers. sigma is a MAD-based robust scale (1.4826*MAD ~ Gaussian std).
_HUBER_K = 1.345
_MAD_TO_SIGMA = 1.4826
# Inliers for reporting/condition/residual: within 2.5 robust sigma of the fit.
_INLIER_SIGMA = 2.5
_TINY = 1e-12


@dataclass
class AlignResult:
    """Outcome of a scale/shift fit (see :func:`fit_scale_shift`).

    ``scale`` (s) and ``shift`` (t) define ``metric_inverse_depth = s*pred_inv + t``.
    ``residual_rms`` is the RMS fit residual over inliers, in inverse-depth space (1/m).
    ``condition`` is the std of the inlier anchor inverse depths (1/m) — a spread measure;
    small means the depths barely vary and ``s`` is ill-determined. ``inlier_mask`` is a
    per-anchor boolean (order matching the input anchors). ``ok`` is the single go/no-go
    flag; ``flags`` carries the human-readable reasons it is False (empty when ``ok``).
    """

    scale: float
    shift: float
    n_anchors: int
    n_inliers: int
    residual_rms: float
    condition: float
    inlier_mask: np.ndarray
    ok: bool
    flags: list[str] = field(default_factory=list)


def _sample_pred(pred_inv: np.ndarray, anchor_uv: np.ndarray) -> np.ndarray:
    """Nearest-pixel lookup of ``pred_inv`` at anchor ``(u=col, v=row)`` coordinates."""
    h, w = pred_inv.shape
    u = np.clip(np.round(anchor_uv[:, 0]).astype(np.int64), 0, w - 1)
    v = np.clip(np.round(anchor_uv[:, 1]).astype(np.int64), 0, h - 1)
    return pred_inv[v, u].astype(np.float64)


def _wls(x: np.ndarray, y: np.ndarray, w: np.ndarray) -> tuple[float, float, int]:
    """Weighted least squares fit of ``y ~ s*x + t``; returns (s, t, rank)."""
    a = np.stack([x, np.ones_like(x)], axis=1)
    sw = np.sqrt(w)
    sol, _, rank, _ = np.linalg.lstsq(a * sw[:, None], y * sw, rcond=None)
    return float(sol[0]), float(sol[1]), int(rank)


def fit_scale_shift(
    pred_inv: np.ndarray,
    anchor_uv: np.ndarray,
    anchor_depth_m: np.ndarray,
    *,
    robust: bool = True,
    max_iters: int = 20,
) -> AlignResult:
    """Fit ``(s, t)`` mapping ``pred_inv`` to metric inverse depth at the anchors.

    Minimizes ``sum_i (s*pred_inv[v_i,u_i] + t - 1/anchor_depth_m[i])^2``. With
    ``robust=True`` the solve is wrapped in Huber IRLS (MAD-scaled), so a minority of
    grossly-wrong anchors is down-weighted and flagged in ``inlier_mask`` rather than
    corrupting the fit; ``robust=False`` is a single plain least-squares pass.

    ``ok`` is False (with reasons in ``flags``) when there are fewer than 2 anchors, the
    normal matrix is rank-deficient (all anchor predictions equal), the anchor inverse
    depths barely spread (``condition`` below threshold — ``s`` unobservable), the fitted
    scale is non-positive (polarity disagreement), or the fitted map produces a
    non-positive inverse depth anywhere over the anchor range (would yield invalid depth).
    """
    anchor_uv = np.asarray(anchor_uv, dtype=np.float64).reshape(-1, 2)
    anchor_depth_m = np.asarray(anchor_depth_m, dtype=np.float64).reshape(-1)
    n = anchor_depth_m.shape[0]

    if n < 2:
        return AlignResult(
            scale=float("nan"),
            shift=float("nan"),
            n_anchors=n,
            n_inliers=0,
            residual_rms=float("inf"),
            condition=0.0,
            inlier_mask=np.zeros(n, dtype=bool),
            ok=False,
            flags=["n<2"],
        )

    x = _sample_pred(pred_inv, anchor_uv)
    y = 1.0 / anchor_depth_m  # metric inverse depth (1/m)

    w = np.ones(n, dtype=np.float64)
    s, t, rank = _wls(x, y, w)

    if robust and rank == 2:
        for _ in range(max_iters):
            r = s * x + t - y
            mad = np.median(np.abs(r - np.median(r)))
            sigma = _MAD_TO_SIGMA * mad
            if sigma <= _TINY:  # residuals collapsed to (near) zero — fit is exact
                break
            k = _HUBER_K * sigma
            a = np.abs(r)
            w = np.where(a <= k, 1.0, k / np.maximum(a, _TINY))
            s_new, t_new, rank = _wls(x, y, w)
            if rank < 2:
                break
            if abs(s_new - s) <= 1e-12 + 1e-9 * abs(s) and abs(t_new - t) <= 1e-12 + 1e-9 * abs(t):
                s, t = s_new, t_new
                break
            s, t = s_new, t_new

    # Inlier set from the final fit (robust sigma); used for condition + residual.
    r = s * x + t - y
    mad = np.median(np.abs(r - np.median(r)))
    sigma = _MAD_TO_SIGMA * mad
    thr = max(_INLIER_SIGMA * sigma, 1e-8)
    inlier_mask = np.abs(r) <= thr if robust else np.ones(n, dtype=bool)
    if not inlier_mask.any():  # degenerate guard — keep the closest anchors
        inlier_mask = np.abs(r) <= (np.median(np.abs(r)) + _TINY)

    y_in = y[inlier_mask]
    r_in = r[inlier_mask]
    condition = float(np.std(y_in)) if y_in.size else 0.0
    residual_rms = float(np.sqrt(np.mean(r_in**2))) if r_in.size else float("inf")

    flags: list[str] = []
    if rank < 2:
        flags.append("singular_normal_matrix")
    if condition < _MIN_CONDITION:
        flags.append("degenerate_condition")
    if not (s > 0.0):
        flags.append("negative_scale")
    # Non-positive fitted inverse depth anywhere over the anchor prediction range => the
    # implied metric depth would be invalid (infinite / negative).
    x_in = x[inlier_mask]
    if x_in.size:
        denom_min = min(s * float(x_in.min()) + t, s * float(x_in.max()) + t)
        if denom_min <= 0.0:
            flags.append("nonpositive_inverse")

    return AlignResult(
        scale=float(s),
        shift=float(t),
        n_anchors=n,
        n_inliers=int(inlier_mask.sum()),
        residual_rms=residual_rms,
        condition=condition,
        inlier_mask=inlier_mask,
        ok=len(flags) == 0,
        flags=flags,
    )


def metric_from_relative(
    pred_inv: np.ndarray,
    scale: float,
    shift: float,
    *,
    min_inv: float = 1e-6,
    max_depth_m: float = 40.0,
) -> np.ndarray:
    """Turn a relative-inverse-depth prediction into a metric depth map (meters).

    Computes ``1 / (scale*pred_inv + shift)``. Inverse depths at or below ``min_inv``
    (including non-positive ones, where the affine map has gone out of range) map to
    ``np.inf`` — an explicit "no metric depth" marker, per the z-depth-meters contract.
    Finite depths are clamped to ``max_depth_m`` so far background does not blow up.
    Output is float32 ``(H, W)``.
    """
    inv = scale * np.asarray(pred_inv, dtype=np.float64) + shift
    out = np.full(inv.shape, np.inf, dtype=np.float32)
    valid = inv >= min_inv
    out[valid] = np.minimum(1.0 / inv[valid], max_depth_m).astype(np.float32)
    return out
