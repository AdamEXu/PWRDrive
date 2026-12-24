"""Colour fuel detector tests.

Split into pure-geometry tests (always run) and end-to-end tests against real
MuJoCo-rendered frames (skipped without the converted mesh cache, like the other
render-dependent suites).

The end-to-end numbers pin a WORKING ENVELOPE rather than a single accuracy figure,
because the detector's accuracy is strongly range-dependent by construction: ground-plane
ranging error grows as r^2/(h*f), so a camera at 0.47 m is good to a few metres and the
rear pair at 0.25 m is half as good again. Asserting one global error number would hide
exactly the property a policy needs to know about.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from pwrdrive.perception.calibration import CAMERA_CALIB
from pwrdrive.perception.fuel_detect import (
    BALL_RADIUS,
    DetectorConfig,
    detect_fuel,
    detections_to_batch,
    label_blobs,
    yellowness,
)

CAL = CAMERA_CALIB["front_left"]


# -- pure ---------------------------------------------------------------------------------


def test_yellowness_separates_fuel_from_field_structure():
    """The threshold has to clear the tan hub, not just grey carpet -- that is what the
    naive value swallowed. Numbers are the sim's actual materials."""
    fuel = np.array([[[242, 209, 38]]], dtype=np.uint8)  # _FUEL_RGBA
    carpet = np.array([[[51, 56, 64]]], dtype=np.uint8)  # _CARPET_RGBA
    hub_tan = np.array([[[151, 116, 55]]], dtype=np.uint8)  # measured off a render
    white = np.array([[[230, 230, 230]]], dtype=np.uint8)

    assert yellowness(fuel)[0, 0] > 0.7
    assert yellowness(carpet)[0, 0] < 0.1
    assert yellowness(white)[0, 0] < 0.1
    # The discriminating case: tan structure must fall below the default threshold.
    assert yellowness(hub_tan)[0, 0] < DetectorConfig().chroma_min


def test_label_blobs_finds_separate_components():
    m = np.zeros((40, 60), dtype=bool)
    m[5:12, 5:12] = True
    m[20:30, 30:44] = True
    m[0, 59] = True  # below min_area, must be dropped
    blobs = label_blobs(m, min_area=10, max_area=10_000)
    assert len(blobs) == 2
    areas = sorted(b[0] for b in blobs)
    assert areas == [49, 140]


def test_label_blobs_joins_diagonally_touching_pixels():
    """8-connectivity: a diagonal chain of fuel pixels is one ball, not several."""
    m = np.zeros((20, 20), dtype=bool)
    for i in range(10):
        m[i, i] = True
        m[i, i + 1] = True
    blobs = label_blobs(m, min_area=5, max_area=10_000)
    assert len(blobs) == 1


def _synthetic_ball(range_m: float, cam_h: float = 0.4747, bearing: float = 0.0):
    """Render a filled circle where a ball at ``range_m`` would actually project.

    ``bearing`` is CCW-positive (i.e. to the camera's LEFT), matching the field-frame
    convention the detector emits. Note that a left-bearing target lands at DECREASING u,
    since image +x points right -- an easy sign to invert, which is what
    ``test_bearing_sign_convention_matches_field_frame`` exists to catch.
    """
    h, w = 600, 800
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:, :] = (51, 56, 64)  # carpet
    fx, fy = CAL.K[0, 0], CAL.K[1, 1]
    cx, cy = CAL.K[0, 2], CAL.K[1, 2]
    # Ball centre sits BALL_RADIUS off the floor.
    u = cx - fx * math.tan(bearing)
    v = cy + fy * (cam_h - BALL_RADIUS) / range_m
    r_px = fx * BALL_RADIUS / range_m
    yy, xx = np.mgrid[0:h, 0:w]
    img[((xx - u) ** 2 + (yy - v) ** 2) <= r_px**2] = (242, 209, 38)
    return img


@pytest.mark.parametrize("rng_m", [1.0, 1.5, 2.0, 3.0])
def test_synthetic_ball_range_recovered(rng_m):
    """Round-trip: project a ball, detect it, recover its range.

    Tolerance scales with r^2 because that is genuinely how ground-plane ranging behaves
    -- a flat tolerance would either fail at 3 m or be vacuous at 1 m.
    """
    cam_h = 0.4747
    img = _synthetic_ball(rng_m, cam_h)
    dets = detect_fuel(img, CAL, np.array([0.0, 0.0, cam_h]), cam_yaw=0.0)
    assert dets, f"no detection for a ball at {rng_m} m"
    best = min(dets, key=lambda d: abs(d.range_m - rng_m))
    tol = 0.10 + 0.06 * rng_m**2
    assert abs(best.range_m - rng_m) < tol, f"{best.range_m:.2f} vs {rng_m}"


def test_elevated_yellow_is_rejected():
    """A yellow marking part-way up a robot must not be reported as fuel.

    Its apparent contact line back-projects far past where it is, so the ball it would
    have to be is much smaller than the blob actually is -- the size-ratio gate catches
    this without needing a classifier.
    """
    h, w = 600, 800
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:, :] = (51, 56, 64)
    # A 60x60 px yellow patch just ABOVE the horizon: no floor intersection at all.
    cy = int(CAL.K[1, 2])
    img[cy - 80 : cy - 20, 380:440] = (242, 209, 38)
    dets = detect_fuel(img, CAL, np.array([0.0, 0.0, 0.4747]), cam_yaw=0.0)
    assert dets == []


def test_empty_frame_is_cheap_and_silent():
    img = np.zeros((600, 800, 3), dtype=np.uint8)
    img[:, :] = (51, 56, 64)
    assert detect_fuel(img, CAL, np.array([0.0, 0.0, 0.4747]), cam_yaw=0.0) == []


def test_detections_convert_to_a_belief_batch():
    """The detector must drop straight into the existing tracker."""
    from pwrdrive.belief import MultiTargetTracker, TargetKind

    img = _synthetic_ball(1.5)
    dets = detect_fuel(img, CAL, np.array([4.0, 4.0, 0.4747]), cam_yaw=0.0)
    assert dets
    batch = detections_to_batch(dets, t_capture=0.5, camera=0)
    assert len(batch) == len(dets)
    assert np.all(batch.kind == int(TargetKind.BALL))
    # Covariance must be positive definite or the Kalman update is meaningless.
    for c in batch.cov:
        assert np.all(np.linalg.eigvalsh(c) > 0)

    trk = MultiTargetTracker()
    for i in range(4):
        trk.update(detections_to_batch(dets, t_capture=0.5 + 0.1 * i, camera=0))
    snap = trk.snapshot(0.9)
    assert snap.ball_pos.shape[0] >= 1
    assert np.all(snap.ball_conf <= 1.0)


def test_bearing_sign_convention_matches_field_frame():
    """A ball to the camera's LEFT must land to the left in the field frame. Getting this
    mirrored is silent and catastrophic, so it gets its own test."""
    img = _synthetic_ball(2.0, bearing=math.radians(20.0))
    dets = detect_fuel(img, CAL, np.array([0.0, 0.0, 0.4747]), cam_yaw=0.0)
    assert dets
    d = max(dets, key=lambda d: d.area_px)
    assert d.field_xy[1] > 0.3, f"expected +y for a left-side ball, got {d.field_xy}"
    assert d.bearing_rad > 0.15


# -- end to end against MuJoCo ---------------------------------------------------------------

try:
    from pwrdrive.assets.scene import build_visual_assets

    build_visual_assets()
    _HAVE_SCENE = True
except Exception:
    _HAVE_SCENE = False


@pytest.mark.skipif(not _HAVE_SCENE, reason="converted mesh cache absent")
def test_end_to_end_near_field_accuracy():
    """Real rendered frames, mid-field where fuel is close and unoccluded.

    This is the regime the whole near-detector argument was about (the measured +23 point
    belief win was at <1.5 m), so it is the one worth pinning.
    """
    import warnings

    from pwrdrive.config.models import Config, RenderConfig, RobotEntry
    from pwrdrive.core.fuel import FuelState
    from pwrdrive.core.sim import Sim
    from pwrdrive.render.cameras import CAMERA_ORDER, FeedRenderer, reconciled_mounts

    warnings.filterwarnings("ignore")
    visual = build_visual_assets()
    cfg = Config(
        seed=7,
        render=RenderConfig(meshes=True),
        robots=(RobotEntry(name="r0", start_pose=(8.2, 2.0, 0.6), cameras=True),),
    )
    sim = Sim(cfg, visual=visual)
    st = sim.reset(7)
    fr = FeedRenderer(sim, 0)
    try:
        pose = st.robot_pose[0]
        ip = st.fuel_state == FuelState.IN_PLAY
        fp = st.fuel_pos[ip][:, :2]
        mounts = reconciled_mounts()
        dets = []
        for cam in CAMERA_ORDER:
            img = fr.render(cam)
            m = mounts[cam]
            c, s = math.cos(pose[2]), math.sin(pose[2])
            cxyz = np.array([pose[0] + c * m.x - s * m.y, pose[1] + s * m.x + c * m.y, m.z])
            dets += detect_fuel(img, CAMERA_CALIB[cam], cxyz, pose[2] + m.yaw, m.pitch)
    finally:
        fr.close()

    assert len(dets) >= 15, f"expected plenty of fuel visible here, got {len(dets)}"
    P = np.stack([d.field_xy for d in dets])
    err = np.linalg.norm(P[:, None, :] - fp[None, :, :], axis=2).min(axis=1)
    assert np.median(err) < 0.30, f"median position error {np.median(err):.2f} m"
    assert (err > 1.0).mean() < 0.20, f"ghost rate {(err > 1.0).mean():.0%}"

    # Recall against fuel that is genuinely close by.
    near = fp[np.linalg.norm(fp - pose[:2], axis=1) < 3.0]
    hit = (np.linalg.norm(near[:, None, :] - P[None, :, :], axis=2).min(axis=1) < 0.5).mean()
    assert hit > 0.5, f"recall within 3 m only {hit:.0%}"


@pytest.mark.skipif(not _HAVE_SCENE, reason="converted mesh cache absent")
def test_end_to_end_reports_nothing_rather_than_lying_when_fuel_is_far():
    """At a pose whose visible fuel is 8-17 m away, ground-plane ranging is worth metres
    per pixel. Reporting nothing is the correct behaviour; reporting confident garbage
    would poison the tracker."""
    import warnings

    from pwrdrive.config.models import Config, RenderConfig, RobotEntry
    from pwrdrive.core.fuel import FuelState
    from pwrdrive.core.sim import Sim
    from pwrdrive.render.cameras import CAMERA_ORDER, FeedRenderer, reconciled_mounts

    warnings.filterwarnings("ignore")
    visual = build_visual_assets()
    cfg = Config(
        seed=7,
        render=RenderConfig(meshes=True),
        robots=(RobotEntry(name="r0", start_pose=(2.0, 2.0, 0.8), cameras=True),),
    )
    sim = Sim(cfg, visual=visual)
    st = sim.reset(7)
    fr = FeedRenderer(sim, 0)
    try:
        pose = st.robot_pose[0]
        ip = st.fuel_state == FuelState.IN_PLAY
        fp = st.fuel_pos[ip][:, :2]
        mounts = reconciled_mounts()
        dets = []
        for cam in CAMERA_ORDER:
            img = fr.render(cam)
            m = mounts[cam]
            c, s = math.cos(pose[2]), math.sin(pose[2])
            cxyz = np.array([pose[0] + c * m.x - s * m.y, pose[1] + s * m.x + c * m.y, m.z])
            dets += detect_fuel(img, CAMERA_CALIB[cam], cxyz, pose[2] + m.yaw, m.pitch)
    finally:
        fr.close()

    if dets:
        P = np.stack([d.field_xy for d in dets])
        err = np.linalg.norm(P[:, None, :] - fp[None, :, :], axis=2).min(axis=1)
        assert np.median(err) < 1.5, (
            f"if it reports at long range it must not be wildly wrong: {np.median(err):.2f} m"
        )
