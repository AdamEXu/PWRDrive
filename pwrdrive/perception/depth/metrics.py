"""Depth-accuracy metrics + an oracle scale/shift, for evaluating the anchoring method.

Standard monocular-depth error measures (AbsRel, RMSE, delta accuracies) over the valid
pixels of a predicted metric depth map against ground truth, plus
:func:`oracle_scale_shift` — the full-image least-squares affine fit of ``pred_inv`` to
``1/gt``. Experiments report the gap between the *anchor* fit (a few points; what the
robot can actually do) and this *oracle* fit (every pixel; the best affine could do), so a
poor result can be attributed to the anchoring rather than the network.

Valid pixels are finite and strictly positive in both maps (``np.inf`` marks "no depth").
Pure numpy — no cv2, mujoco, or onnx.
"""

from __future__ import annotations

import numpy as np


def _valid(pred_m: np.ndarray, gt_m: np.ndarray, mask: np.ndarray | None) -> np.ndarray:
    v = np.isfinite(pred_m) & np.isfinite(gt_m) & (pred_m > 0.0) & (gt_m > 0.0)
    if mask is not None:
        v &= mask.astype(bool)
    return v


def depth_metrics(
    pred_m: np.ndarray,
    gt_m: np.ndarray,
    *,
    mask: np.ndarray | None = None,
) -> dict:
    """AbsRel / RMSE / delta1 / delta2 over the valid (finite, >0) pixels.

    ``absrel = mean(|pred-gt|/gt)``, ``rmse = sqrt(mean((pred-gt)^2))``, and ``delta1`` /
    ``delta2`` are the fraction of pixels whose ``max(pred/gt, gt/pred)`` is below ``1.25``
    and ``1.25**2``. An optional ``mask`` further restricts the pixel set. Returns a dict
    with those four plus ``n_valid``; if no pixel is valid the errors are ``nan`` / 0.
    """
    pred_m = np.asarray(pred_m, dtype=np.float64)
    gt_m = np.asarray(gt_m, dtype=np.float64)
    v = _valid(pred_m, gt_m, mask)
    n = int(v.sum())
    if n == 0:
        return {"absrel": float("nan"), "rmse": float("nan"),
                "delta1": 0.0, "delta2": 0.0, "n_valid": 0}
    p = pred_m[v]
    g = gt_m[v]
    absrel = float(np.mean(np.abs(p - g) / g))
    rmse = float(np.sqrt(np.mean((p - g) ** 2)))
    ratio = np.maximum(p / g, g / p)
    delta1 = float(np.mean(ratio < 1.25))
    delta2 = float(np.mean(ratio < 1.25**2))
    return {"absrel": absrel, "rmse": rmse, "delta1": delta1,
            "delta2": delta2, "n_valid": n}


def oracle_scale_shift(pred_inv: np.ndarray, gt_m: np.ndarray) -> tuple[float, float]:
    """Full-image least-squares affine fit ``s*pred_inv + t ~ 1/gt`` (the best affine can do).

    Fit over every pixel where ``gt_m`` is finite and positive. Returns ``(s, t)`` — the
    dense-fit counterpart to the sparse :func:`~pwrdrive.perception.depth.align.fit_scale_shift`,
    so experiments can quote the anchor-vs-oracle gap. Falls back to ``(nan, nan)`` if the
    fit is under-determined (fewer than 2 valid pixels or no depth spread).
    """
    pred_inv = np.asarray(pred_inv, dtype=np.float64)
    gt_m = np.asarray(gt_m, dtype=np.float64)
    v = np.isfinite(gt_m) & (gt_m > 0.0) & np.isfinite(pred_inv)
    if int(v.sum()) < 2:
        return float("nan"), float("nan")
    x = pred_inv[v]
    y = 1.0 / gt_m[v]
    a = np.stack([x, np.ones_like(x)], axis=1)
    sol, _, rank, _ = np.linalg.lstsq(a, y, rcond=None)
    if rank < 2:
        return float("nan"), float("nan")
    return float(sol[0]), float(sol[1])
