"""The canonical single-frame metric-depth path: predict -> anchor -> fit -> gate -> score.

Every depth experiment funnels through :func:`run_frame`, so the ordering of the five steps
lives in exactly one place:

  1. **predict** — the ONNX network turns RGB into relative inverse depth (``pred_inv``).
  2. **anchor** — a handful of metric (pixel, z-depth) points, either from AprilTag corners
     (``anchor_source='apriltags'``) or idealized ground-truth samples
     (``anchor_source='truth<N>'``, e.g. ``'truth16'`` for 16 anchors).
  3. **fit** — :func:`~pwrdrive.perception.depth.align.fit_scale_shift` solves the 2-parameter
     affine map that sends ``pred_inv`` at the anchors to their metric inverse depths.
  4. **gate** — :func:`~pwrdrive.perception.depth.gating.gate_frame` turns the fit diagnostics
     (+ image texture) into a go/no-go verdict; a rejected frame still returns its (untrusted)
     depth so callers can inspect why.
  5. **metric depth + score** — apply the fit to the whole prediction, and, when ``depth_gt``
     is supplied, score against it (AbsRel/RMSE/deltas) and quote the anchor-vs-oracle gap.

This module imports the heavy pieces (``model``, ``anchors``) lazily via the caller-supplied
``estimator`` and a deferred import, so it stays out of the numpy-only import path.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

from pwrdrive.perception.depth.align import AlignResult, fit_scale_shift, metric_from_relative
from pwrdrive.perception.depth.gating import GateVerdict, gate_frame
from pwrdrive.perception.depth.metrics import depth_metrics, oracle_scale_shift

if TYPE_CHECKING:
    from pwrdrive.perception.depth.anchors import Anchor
    from pwrdrive.perception.depth.model import DepthEstimator

# ``truth<N>`` anchor-source spec, e.g. 'truth16' -> 16 ground-truth samples.
_TRUTH_RE = re.compile(r"^truth(\d+)$")
# Fixed seed so ground-truth anchor sampling is reproducible across runs.
_TRUTH_SEED = 0


@dataclass
class FrameResult:
    """Everything one frame produced, from raw prediction to (optional) accuracy.

    ``pred_inv`` is the network's relative inverse depth; ``anchors`` the metric points used;
    ``align`` the scale/shift fit; ``verdict`` the gate go/no-go; ``depth_m`` the metric depth
    map when the fit succeeded (``None`` when the fit was unusable). ``metrics`` is filled only
    when ``depth_gt`` was given — the standard depth errors plus ``oracle_scale``/``oracle_shift``
    and ``oracle_absrel`` (the best an affine fit could do) so callers can read the anchor-vs-oracle
    gap. ``latency_ms`` is the network inference time.
    """

    pred_inv: np.ndarray
    align: AlignResult
    verdict: GateVerdict
    depth_m: np.ndarray | None
    metrics: dict | None
    anchors: list[Anchor]
    latency_ms: float | None
    anchor_source: str = ""
    flags: list[str] = field(default_factory=list)


def _build_anchors(
    anchor_source: str,
    rgb: np.ndarray,
    cam: str,
    depth_gt: np.ndarray | None,
    geometry_source=None,
    est_pose: tuple[float, float, float] | None = None,
) -> list[Anchor]:
    from pwrdrive.perception.depth.anchors import (
        anchors_from_apriltags,
        anchors_from_truth,
    )

    if anchor_source == "apriltags":
        return anchors_from_apriltags(rgb, cam)

    if anchor_source == "geometry":
        # GPS-delocalization (the team-design primary): anchors from the estimated global
        # pose + known static field model. No tags required in frame.
        if geometry_source is None or est_pose is None:
            raise ValueError(
                "anchor_source='geometry' needs geometry_source (FieldGeometryAnchorSource)"
                " and est_pose=(x, y, yaw)"
            )
        return geometry_source.anchors(est_pose, cam, rng=np.random.default_rng(_TRUTH_SEED))

    m = _TRUTH_RE.match(anchor_source)
    if m is not None:
        if depth_gt is None:
            raise ValueError(
                f"anchor_source={anchor_source!r} needs depth_gt (ground-truth sampling)"
            )
        n = int(m.group(1))
        rng = np.random.default_rng(_TRUTH_SEED)
        return anchors_from_truth(depth_gt, n, rng=rng, strategy="stratified")

    raise ValueError(
        f"unknown anchor_source {anchor_source!r}; use 'apriltags', 'geometry', or"
        f" 'truth<N>' (e.g. 'truth16')"
    )


def run_frame(
    rgb: np.ndarray,
    cam: str,
    estimator: DepthEstimator,
    *,
    anchor_source: str,
    depth_gt: np.ndarray | None = None,
    gate_kwargs: dict | None = None,
    geometry_source=None,
    est_pose: tuple[float, float, float] | None = None,
) -> FrameResult:
    """Run the full predict -> anchor -> fit -> gate -> (score) path on one RGB frame.

    ``rgb`` is (H, W, 3) uint8 for camera ``cam``; ``estimator`` is a
    :class:`~pwrdrive.perception.depth.model.DepthEstimator`. ``anchor_source`` selects the
    metric anchors: ``'geometry'`` (GPS-delocalization — the estimated global pose plus the
    known static field model; pass ``geometry_source`` and ``est_pose``), ``'apriltags'``
    (detector corners), or ``'truth<N>'`` (N stratified ground-truth samples — requires
    ``depth_gt``). When ``depth_gt`` is supplied the result's ``metrics`` is filled,
    including the oracle (dense affine) fit for an anchor-vs-oracle gap. ``gate_kwargs``
    overrides :func:`gate_frame` thresholds.
    """
    from pwrdrive.perception.depth.anchors import anchors_to_arrays

    pred_inv = estimator.predict(rgb)
    latency_ms = estimator.last_latency_ms

    anchors = _build_anchors(anchor_source, rgb, cam, depth_gt, geometry_source, est_pose)
    uv, depth = anchors_to_arrays(anchors)
    align = fit_scale_shift(pred_inv, uv, depth)

    verdict = gate_frame(
        pred_inv, align, len(anchors), rgb, **(gate_kwargs or {})
    )

    depth_m = None
    if align.ok:
        depth_m = metric_from_relative(pred_inv, align.scale, align.shift)

    metrics: dict | None = None
    if depth_gt is not None:
        metrics = {}
        if depth_m is not None:
            metrics.update(depth_metrics(depth_m, depth_gt))
        else:
            metrics.update(
                {"absrel": float("nan"), "rmse": float("nan"),
                 "delta1": 0.0, "delta2": 0.0, "n_valid": 0}
            )
        # Oracle: best affine over the whole image, scored the same way (the anchor-fit
        # ceiling). Its gap to the anchor metrics attributes error to anchoring vs network.
        os, ot = oracle_scale_shift(pred_inv, depth_gt)
        metrics["oracle_scale"] = os
        metrics["oracle_shift"] = ot
        if np.isfinite(os) and np.isfinite(ot):
            oracle_m = metric_from_relative(pred_inv, os, ot)
            om = depth_metrics(oracle_m, depth_gt)
            metrics["oracle_absrel"] = om["absrel"]
            metrics["oracle_rmse"] = om["rmse"]
            metrics["oracle_delta1"] = om["delta1"]
        else:
            metrics["oracle_absrel"] = float("nan")
            metrics["oracle_rmse"] = float("nan")
            metrics["oracle_delta1"] = float("nan")

    return FrameResult(
        pred_inv=pred_inv,
        align=align,
        verdict=verdict,
        depth_m=depth_m,
        metrics=metrics,
        anchors=anchors,
        latency_ms=latency_ms,
        anchor_source=anchor_source,
        flags=list(align.flags),
    )
