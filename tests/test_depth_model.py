"""Tests for the depth network wrapper + anchor extraction (research code).

The DepthEstimator tests run under the CPU provider explicitly so they are CI-safe; a
single non-asserting test reports whichever provider CoreML negotiates locally. The
AprilTag test synthesizes a detectable tag36h11 marker at a known pose (no sim / no GL)
and checks that the recovered corner z-depths match the analytic geometry.
"""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from pwrdrive.assets import apriltags
from pwrdrive.perception.calibration import CAMERA_CALIB
from pwrdrive.perception.depth.anchors import (
    DEFAULT_TAG_SIZE_M,
    Anchor,
    anchors_from_apriltags,
    anchors_from_truth,
    anchors_to_arrays,
)
from pwrdrive.perception.depth.model import DepthEstimator

# --------------------------------------------------------------------------------------
# DepthEstimator
# --------------------------------------------------------------------------------------


def _synthetic_rgb(h: int = 240, w: int = 320) -> np.ndarray:
    """A non-flat RGB frame (gradient + shapes) so the net produces varied depth."""
    yy, xx = np.mgrid[0:h, 0:w]
    r = (xx * 255 // w).astype(np.uint8)
    g = (yy * 255 // h).astype(np.uint8)
    b = ((xx + yy) * 255 // (w + h)).astype(np.uint8)
    img = np.stack([r, g, b], axis=2)
    cv2.circle(img, (w // 3, h // 2), min(h, w) // 5, (255, 255, 255), -1)
    cv2.rectangle(img, (2 * w // 3, h // 4), (2 * w // 3 + 60, h // 4 + 60), (0, 0, 0), -1)
    return img


def test_depth_estimator_cpu_predict():
    est = DepthEstimator(providers=["CPUExecutionProvider"])
    assert est.active_provider == "CPUExecutionProvider"

    rgb = _synthetic_rgb()
    inv = est.predict(rgb)

    assert inv.shape == rgb.shape[:2]
    assert inv.dtype == np.float32
    assert np.all(np.isfinite(inv))
    # A real scene prediction must not be constant.
    assert inv.std() > 1e-4
    assert est.last_latency_ms is not None and est.last_latency_ms > 0


def test_depth_estimator_coreml_informational(capsys):
    """Non-asserting: try the default (CoreML-preferred) provider and report it."""
    est = DepthEstimator()  # default provider preference: CoreML then CPU
    rgb = _synthetic_rgb(120, 160)
    est.predict(rgb)
    with capsys.disabled():
        print(
            f"\n[info] depth provider={est.active_provider} "
            f"latency={est.last_latency_ms:.1f} ms"
        )


def test_input_hw_must_be_multiple_of_14():
    with pytest.raises(ValueError, match="multiples of 14"):
        DepthEstimator(providers=["CPUExecutionProvider"], input_hw=(100, 100))
    with pytest.raises(ValueError, match="multiples of 14"):
        DepthEstimator(providers=["CPUExecutionProvider"], input_hw=(392, 500))


# --------------------------------------------------------------------------------------
# anchors_from_truth
# --------------------------------------------------------------------------------------


def _synthetic_depth(h: int = 60, w: int = 80) -> np.ndarray:
    """Depth ramp 1..5 m with an invalid (inf) block in one corner."""
    d = np.linspace(1.0, 5.0, w, dtype=np.float32)[None, :].repeat(h, axis=0).copy()
    d[:10, :10] = np.inf  # invalid region
    return d


def test_anchors_from_truth_respects_validity_and_n():
    depth = _synthetic_depth()
    rng = np.random.default_rng(0)
    got = anchors_from_truth(depth, 30, rng=rng, strategy="uniform")

    assert len(got) == 30
    for a in got:
        assert a.source == "truth"
        val = depth[int(a.v), int(a.u)]
        assert np.isfinite(val) and val > 0
        assert val == pytest.approx(a.depth_m)


def test_anchors_from_truth_stratified_covers_range():
    depth = _synthetic_depth()
    rng = np.random.default_rng(1)
    valid = depth[np.isfinite(depth)]
    lo, hi = valid.min(), valid.max()

    got = anchors_from_truth(depth, 20, rng=rng, strategy="stratified")
    depths = sorted(a.depth_m for a in got)
    # Stratified sampling must touch both the near and far ends of the depth range.
    assert depths[0] <= lo + 0.15 * (hi - lo)
    assert depths[-1] >= hi - 0.15 * (hi - lo)


def test_anchors_to_arrays_roundtrip():
    anchors = [
        Anchor(u=1.0, v=2.0, depth_m=3.0, source="truth"),
        Anchor(u=4.0, v=5.0, depth_m=6.0, source="apriltag", tag_id=7),
    ]
    uv, depth = anchors_to_arrays(anchors)
    assert uv.shape == (2, 2) and uv.dtype == np.float32
    assert depth.shape == (2,) and depth.dtype == np.float32
    assert uv[1].tolist() == [4.0, 5.0]
    assert depth.tolist() == [3.0, 6.0]

    uv0, d0 = anchors_to_arrays([])
    assert uv0.shape == (0, 2) and d0.shape == (0,)


# --------------------------------------------------------------------------------------
# anchors_from_apriltags (synthetic detectable tag)
# --------------------------------------------------------------------------------------


def _rot_y(theta: float) -> np.ndarray:
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float64)


def _render_synthetic_tag(cam: str, tag_id: int, R: np.ndarray, t: np.ndarray):
    """Warp a tag36h11 bitmap into an 800x600 pinhole frame at pose (R, t).

    Returns (rgb, analytic_corner_z) where analytic_corner_z is the z-depth of the four
    black-frame (tag_size) corners in ``det.corners`` order.
    """
    K = CAMERA_CALIB[cam].K
    W, H = CAMERA_CALIB[cam].width, CAMERA_CALIB[cam].height

    # 10x10 module bitmap; black-frame outer edge (8 modules) == tag_size.
    scale = 60
    grid = apriltags.tag_bitmap(tag_id, border=True)  # (10, 10)
    bmp = np.repeat(np.repeat(grid, scale, axis=0), scale, axis=1)
    bmp_rgb = np.repeat(bmp[:, :, None], 3, axis=2).astype(np.uint8)
    bh, bw = bmp_rgb.shape[:2]

    half = DEFAULT_TAG_SIZE_M / 2.0
    full = half * 10.0 / 8.0  # panel half-size (10 modules vs 8-module tag_size)

    def project(P):
        camp = R @ P + t
        uvw = K @ camp
        return uvw[:2] / uvw[2], camp[2]

    # Full-panel corners (source bitmap TL, TR, BR, BL) in tag frame: x right, y up.
    panel = [
        np.array([-full, full, 0.0]),
        np.array([full, full, 0.0]),
        np.array([full, -full, 0.0]),
        np.array([-full, -full, 0.0]),
    ]
    src = np.array([[0, 0], [bw, 0], [bw, bh], [0, bh]], dtype=np.float32)
    dst = np.array([project(P)[0] for P in panel], dtype=np.float32)

    Hmg = cv2.getPerspectiveTransform(src, dst)
    canvas = np.full((H, W, 3), 255, dtype=np.uint8)
    warped = cv2.warpPerspective(
        bmp_rgb, Hmg, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_TRANSPARENT
    )
    canvas = warped if warped.shape == canvas.shape else canvas

    # Analytic tag_size corners in det.corners order: (-1,1),(1,1),(1,-1),(-1,-1).
    signs = [(-1, 1), (1, 1), (1, -1), (-1, -1)]
    analytic_z = np.array(
        [project(np.array([sx * half, sy * half, 0.0]))[1] for sx, sy in signs]
    )
    return canvas, analytic_z


def test_anchors_from_apriltags_corner_depths():
    cam = "front_left"
    tag_id = 5
    # Face the camera (R_base = diag(1,-1,-1)) with a 12deg yaw tilt for depth variation.
    R = _rot_y(np.deg2rad(12.0)) @ np.diag([1.0, -1.0, -1.0]).astype(np.float64)
    t = np.array([0.05, 0.0, 1.1], dtype=np.float64)

    rgb, analytic_z = _render_synthetic_tag(cam, tag_id, R, t)

    got = anchors_from_apriltags(rgb, cam, tag_size_m=DEFAULT_TAG_SIZE_M)
    assert len(got) == 4, "expected 4 corner anchors from one detected tag"
    assert all(a.source == "apriltag" and a.tag_id == tag_id for a in got)

    recovered = np.array([a.depth_m for a in got])
    # Corner depths should match the analytic geometry within a few percent.
    rel = np.abs(recovered - analytic_z) / analytic_z
    assert rel.max() < 0.05, f"corner depth error {rel.max():.3f} (recovered={recovered}, analytic={analytic_z})"

    # All corners sit around the ~1.1 m placement distance.
    assert 0.9 < recovered.mean() < 1.4


def test_default_tag_size_is_black_frame():
    # 6.5 in black-frame outer edge (the detector's tag_size), not the 26.67 cm panel.
    assert pytest.approx(0.1651) == DEFAULT_TAG_SIZE_M
