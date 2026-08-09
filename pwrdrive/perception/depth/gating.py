"""Per-frame accept/reject gate for metric depth (drop the frames the method can't trust).

A depth estimate is only useful if the anchoring actually pinned it down. This gate turns
the diagnostics an :class:`~pwrdrive.perception.depth.align.AlignResult` already carries —
plus two cheap image checks — into a single go/no-go verdict with human-readable reasons,
so downstream consumers get depth *or* an explicit "not this frame" rather than silently
wrong numbers. It rejects on:

  * **too few anchors** — not enough metric points to constrain the affine fit reliably;
  * **a bad or degenerate fit** — ``align.ok`` is False, the anchor inverse depths barely
    spread (``condition``), or the fit residual is large;
  * **a near-constant prediction** — the blocked/occluded-lens signature: the network
    outputs a flat field, so its relative dynamic range collapses;
  * **low image texture** (only when ``rgb`` is supplied) — a textureless / blocked frame
    the network can only guess on, detected via Laplacian variance.

Thresholds are keyword args with sane defaults; every rejection appends a reason and the
measured value lands in ``stats``. Pure numpy — the Laplacian is a hand-rolled kernel, no
cv2/mujoco/onnx.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:  # avoid a runtime import; the gate only reads duck-typed attributes
    from pwrdrive.perception.depth.align import AlignResult


@dataclass
class GateVerdict:
    """Outcome of :func:`gate_frame`: ``ok`` go/no-go, ``reasons`` for any rejection, and
    ``stats`` with every measured quantity (thresholded or not) for logging."""

    ok: bool
    reasons: list[str]
    stats: dict


def _relative_dynamic_range(pred_inv: np.ndarray) -> float:
    """Robust (p1..p99) spread of the prediction, normalized by its magnitude.

    Scale-invariant to the network's arbitrary affine output, so one threshold works: a
    blocked/flat prediction collapses toward 0, a real scene sits well above it."""
    a = np.asarray(pred_inv, dtype=np.float64)
    lo, hi = np.percentile(a, [1.0, 99.0])
    scale = np.abs(np.median(a)) + 1e-9
    return float((hi - lo) / scale)


def _laplacian_variance(rgb: np.ndarray) -> float:
    """Variance of a 4-neighbor discrete Laplacian over grayscale (focus/texture measure).

    Low variance == flat / blurred / blocked frame. Hand-rolled (no cv2): luma grayscale,
    ``lap = 4*c - up - down - left - right`` on the interior, then variance."""
    a = np.asarray(rgb, dtype=np.float64)
    if a.ndim == 3:
        gray = a[:, :, 0] * 0.299 + a[:, :, 1] * 0.587 + a[:, :, 2] * 0.114
    else:
        gray = a
    lap = (
        4.0 * gray[1:-1, 1:-1]
        - gray[:-2, 1:-1]
        - gray[2:, 1:-1]
        - gray[1:-1, :-2]
        - gray[1:-1, 2:]
    )
    return float(np.var(lap))


def gate_frame(
    pred_inv: np.ndarray,
    align: AlignResult,
    anchors_n: int,
    rgb: np.ndarray | None = None,
    *,
    min_anchors: int = 4,
    max_residual: float = 0.05,
    min_condition: float = 0.02,
    min_pred_dynamic_range: float = 0.05,
    min_texture: float = 50.0,
) -> GateVerdict:
    """Accept or reject a metric-depth frame from its fit + prediction (+ optional image).

    Rejects when: fewer than ``min_anchors`` anchors; the alignment failed
    (``not align.ok``); the fit residual exceeds ``max_residual`` (1/m); the anchor inverse
    depths spread below ``min_condition`` (1/m); the prediction's relative dynamic range is
    below ``min_pred_dynamic_range`` (near-constant / blocked-lens); or, when ``rgb`` is
    given, its Laplacian variance is below ``min_texture``. Defaults are tuned for the
    800x600 pinhole frames; every rejection appends a reason and records the value in
    ``stats``.
    """
    reasons: list[str] = []
    stats: dict = {
        "anchors_n": int(anchors_n),
        "condition": float(align.condition),
        "residual_rms": float(align.residual_rms),
        "n_inliers": int(align.n_inliers),
        "scale": float(align.scale),
        "shift": float(align.shift),
        "align_ok": bool(align.ok),
        "align_flags": list(getattr(align, "flags", [])),
    }

    if anchors_n < min_anchors:
        reasons.append(f"too few anchors: {anchors_n} < {min_anchors}")

    if not align.ok:
        flags = ",".join(getattr(align, "flags", [])) or "unspecified"
        reasons.append(f"alignment failed ({flags})")

    if align.condition < min_condition:
        reasons.append(
            f"degenerate anchor spread: condition {align.condition:.4g} < {min_condition:.4g}"
        )

    if not np.isfinite(align.residual_rms) or align.residual_rms > max_residual:
        reasons.append(
            f"fit residual too high: {align.residual_rms:.4g} > {max_residual:.4g}"
        )

    dyn = _relative_dynamic_range(pred_inv)
    stats["pred_dynamic_range"] = dyn
    if dyn < min_pred_dynamic_range:
        reasons.append(
            f"near-constant prediction (blocked lens?): dyn-range {dyn:.4g} < {min_pred_dynamic_range:.4g}"
        )

    if rgb is not None:
        tex = _laplacian_variance(rgb)
        stats["texture"] = tex
        if tex < min_texture:
            reasons.append(f"low texture: laplacian var {tex:.4g} < {min_texture:.4g}")

    return GateVerdict(ok=len(reasons) == 0, reasons=reasons, stats=stats)
