"""End-to-end proof of the depth-calibration pipeline on ONE static sim frame.

Builds a headless static scene, finds the camera that actually sees AprilTags, grabs its
paired pinhole-RGB + ground-truth-depth frame, and runs the full metric-depth pipeline
(``run_frame``) TWICE — once with AprilTag-corner anchors, once with 16 idealized
ground-truth anchors — then prints a compact comparison table (provider, latency, tags,
anchors, fitted scale/shift, residual, gate verdict, and AbsRel/RMSE/delta1 for both anchor
sources plus the oracle affine ceiling). Finally it writes an RGB | pred-depth | gt-depth
side-by-side PNG to ``$CLAUDE_JOB_DIR/tmp/depth_smoke.png`` (falls back to /tmp).

Research-only smoke test; not part of any runtime path. Run: ``uv run python scripts/depth_smoke.py``.
"""

from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np

from pwrdrive.perception.depth import DepthEstimator, StaticScene, run_frame
from pwrdrive.perception.depth.anchors import anchors_from_apriltags
from pwrdrive.render.cameras import CAMERA_ORDER


def _out_dir() -> Path:
    job = os.environ.get("CLAUDE_JOB_DIR")
    base = Path(job) / "tmp" if job else Path("/tmp")
    base.mkdir(parents=True, exist_ok=True)
    return base


def _pick_tag_camera(scene: StaticScene) -> tuple[str, dict[str, int]]:
    """Grab each camera and count detected tags; return the camera with the most, plus counts."""
    counts: dict[str, int] = {}
    grabs: dict[str, object] = {}
    for cam in CAMERA_ORDER:
        rec = scene.grab(cam)
        grabs[cam] = rec
        counts[cam] = len(anchors_from_apriltags(rec.rgb, cam)) // 4  # 4 corners/tag
    best = max(CAMERA_ORDER, key=lambda c: counts[c])
    return best, counts, grabs[best]


def _colorize_inv(inv: np.ndarray) -> np.ndarray:
    """Relative inverse depth -> TURBO BGR (higher=closer -> warm)."""
    finite = np.isfinite(inv)
    lo, hi = np.percentile(inv[finite], [2, 98]) if finite.any() else (0.0, 1.0)
    norm = np.clip((inv - lo) / max(hi - lo, 1e-9), 0, 1)
    return cv2.applyColorMap((norm * 255).astype(np.uint8), cv2.COLORMAP_TURBO)


def _colorize_depth_m(depth: np.ndarray) -> np.ndarray:
    """Metric depth (m, inf=invalid) -> TURBO BGR by inverse depth (near=warm); invalid=black."""
    finite = np.isfinite(depth) & (depth > 0)
    inv = np.zeros_like(depth, dtype=np.float64)
    inv[finite] = 1.0 / depth[finite]
    lo, hi = np.percentile(inv[finite], [2, 98]) if finite.any() else (0.0, 1.0)
    norm = np.clip((inv - lo) / max(hi - lo, 1e-9), 0, 1)
    bgr = cv2.applyColorMap((norm * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    bgr[~finite] = 0
    return bgr


def _fmt(x, spec="8.4f"):
    try:
        if x is None or (isinstance(x, float) and not np.isfinite(x)):
            return f"{'--':>8}"
        return f"{x:{spec}}"
    except (TypeError, ValueError):
        return f"{str(x):>8}"


def main() -> None:
    out_dir = _out_dir()

    print("building static scene (headless, meshes if cached) ...")
    scene = StaticScene.build()
    try:
        cam, tag_counts, rec = _pick_tag_camera(scene)
    finally:
        pass
    print("tags per camera:", {c: tag_counts[c] for c in CAMERA_ORDER})
    print(f"selected camera: {cam} (robot_pose={rec.robot_pose}, t={rec.t:.3f}s)")

    print("loading ONNX depth estimator ...")
    est = DepthEstimator()

    results = {}
    for source in ("apriltags", "truth16"):
        results[source] = run_frame(
            rec.rgb, cam, est, anchor_source=source, depth_gt=rec.depth_gt
        )

    apr = results["apriltags"]
    tru = results["truth16"]
    n_tags = tag_counts[cam]

    # ---- table ----
    print()
    print("=" * 78)
    print(f"DEPTH-CALIBRATION SMOKE  camera={cam}  provider={est.active_provider}")
    print(f"inference latency: {est.last_latency_ms:.1f} ms   tags found: {n_tags}")
    print("=" * 78)
    hdr = f"{'metric':<18}{'apriltags':>14}{'truth16':>14}{'oracle':>14}"
    print(hdr)
    print("-" * 78)

    def row(label, a, t, o=None):
        print(f"{label:<18}{a:>14}{t:>14}{(o if o is not None else ''):>14}")

    row("anchors", str(len(apr.anchors)), str(len(tru.anchors)))
    row("scale (s)", _fmt(apr.align.scale, "10.5g"), _fmt(tru.align.scale, "10.5g"),
        _fmt(tru.metrics.get("oracle_scale"), "10.5g"))
    row("shift (t)", _fmt(apr.align.shift, "10.5g"), _fmt(tru.align.shift, "10.5g"),
        _fmt(tru.metrics.get("oracle_shift"), "10.5g"))
    row("residual_rms", _fmt(apr.align.residual_rms, "10.5g"),
        _fmt(tru.align.residual_rms, "10.5g"))
    row("condition", _fmt(apr.align.condition, "10.5g"),
        _fmt(tru.align.condition, "10.5g"))
    row("align.ok", str(apr.align.ok), str(tru.align.ok))
    row("gate.ok", str(apr.verdict.ok), str(tru.verdict.ok))
    row("absrel", _fmt(apr.metrics["absrel"]), _fmt(tru.metrics["absrel"]),
        _fmt(tru.metrics.get("oracle_absrel")))
    row("rmse (m)", _fmt(apr.metrics["rmse"]), _fmt(tru.metrics["rmse"]),
        _fmt(tru.metrics.get("oracle_rmse")))
    row("delta1", _fmt(apr.metrics["delta1"]), _fmt(tru.metrics["delta1"]),
        _fmt(tru.metrics.get("oracle_delta1")))
    row("n_valid", str(apr.metrics["n_valid"]), str(tru.metrics["n_valid"]))
    print("-" * 78)
    if apr.verdict.reasons:
        print("apriltags gate reasons:", "; ".join(apr.verdict.reasons))
    if tru.verdict.reasons:
        print("truth16 gate reasons:", "; ".join(tru.verdict.reasons))
    print("=" * 78)

    # ---- side-by-side PNG (RGB | pred depth | gt depth), using the truth16 fit ----
    rgb_bgr = cv2.cvtColor(rec.rgb, cv2.COLOR_RGB2BGR)
    pred_bgr = _colorize_inv(tru.pred_inv)
    gt_bgr = _colorize_depth_m(rec.depth_gt)

    def _label(img, text):
        img = img.copy()
        cv2.rectangle(img, (0, 0), (img.shape[1], 26), (0, 0, 0), -1)
        cv2.putText(img, text, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (255, 255, 255), 1, cv2.LINE_AA)
        return img

    panel = np.hstack([
        _label(rgb_bgr, f"RGB ({cam})"),
        _label(pred_bgr, "pred inv-depth"),
        _label(gt_bgr, "gt depth (z, m)"),
    ])
    out_png = out_dir / "depth_smoke.png"
    cv2.imwrite(str(out_png), panel)
    print(f"wrote {out_png}")

    scene.close()


if __name__ == "__main__":
    main()
