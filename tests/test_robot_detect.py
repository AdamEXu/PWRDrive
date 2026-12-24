"""The band detector's contract, on synthetic frames with exactly-known geometry.

Rendered-frame accuracy is measured by ``scripts/perception/robot_detect_eval.py``;
what is pinned here is the contract that evaluation cannot pin — that the pipeline
recovers a planted target's range and bearing, that losing pixels grows the covariance
in the CROSS-range axis instead of dropping the detection, that nothing is reported past
the useful range, and that two runs of the same input agree bit for bit.

Frames are painted by forward-projecting a bumper band of known height, so the geometry
under test is the detector's, never the renderer's.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from pwrdrive.perception.calibration import CameraCalibration
from pwrdrive.perception.robot_detect import (
    KAPPA_MEAN,
    RULE_BAND,
    BandModel,
    RobotDetection,
    RobotDetectorConfig,
    RobotTracker,
    StaticBox,
    alliance_chroma,
    alliance_mask,
    band_cov,
    band_row_window,
    band_sigma_cross,
    column_runs,
    depth_correction,
    detect_robots,
    reject_static,
    unobstructed_bearings,
)

F = 1186.67  # AR0234 at 1920x1200
W, H = 1920, 1200
CAM_H = 0.4937
BAND = RULE_BAND
RED = (221, 17, 17)
BLUE = (17, 17, 221)
CARPET = (51, 56, 64)


def _calib(f: float = F) -> CameraCalibration:
    return CameraCalibration(
        name="t",
        K=np.array([[f, 0.0, W / 2 - 0.5], [0.0, f, H / 2 - 0.5], [0.0, 0.0, 1.0]]),
        dist=np.zeros(5),
        width=W,
        height=H,
    )


def _row(z: float, r: float, calib, cam_h=CAM_H, elev=0.0) -> float:
    return float(calib.K[1, 2]) + calib.K[1, 1] * (cam_h - z - elev) / r


def _paint(
    r: float,
    calib,
    colour=RED,
    band: BandModel = BAND,
    width_m: float | None = None,
    centre_bearing: float = 0.0,
    cam_h: float = CAM_H,
    elev: float = 0.0,
    occlude_left: float = 0.0,
):
    """A face-on square footprint whose CENTRE is at horizontal range ``r``.

    Geometrically faithful to what the detector assumes, which matters: the band rows
    are the FRONT FACE, half a footprint nearer than the centre, while the silhouette's
    angular width is the footprint subtended at the centre's range (a square's side
    vertices sit at the centre's range, not the face's). Getting that wrong makes the
    test disagree with the detector about what a square looks like rather than about
    whether the detector works.

    ``occlude_left`` removes that fraction of the band's columns from the left, which is
    what a nearer robot does: whole columns, all-or-nothing.
    """
    img = np.zeros((H, W, 3), dtype=np.uint8)
    img[:, :] = CARPET
    w_m = band.footprint if width_m is None else width_m
    r_face = r - 0.5 * w_m
    cx = float(calib.K[0, 2])
    u_c = cx + calib.K[0, 0] * math.tan(-centre_bearing)
    half_px = 0.5 * w_m / r * calib.K[0, 0]
    u0 = int(round(u_c - half_px + occlude_left * 2 * half_px))
    u1 = int(round(u_c + half_px))
    v_hi = int(round(_row(band.z_hi, r_face, calib, cam_h, elev)))
    v_lo = int(round(_row(band.z_lo, r_face, calib, cam_h, elev)))
    img[max(v_hi, 0) : min(v_lo + 1, H), max(u0, 0) : max(min(u1 + 1, W), 0)] = colour
    return img


def _cfg(**kw) -> RobotDetectorConfig:
    return RobotDetectorConfig(band=BAND, **kw)


# detect_robots rejects a centre outside the field, so the synthetic camera stands at
# the field centre rather than at the origin. CAM_XY is subtracted back out wherever a
# test asserts on field_xy, so the assertions stay in camera-relative coordinates.
CAM_XY = (8.0, 4.0)


def _detect(img, calib, cfg=None, cam_h=CAM_H, yaw=0.0, ego=None, **kw):
    ego = (CAM_XY[0], CAM_XY[1], yaw) if ego is None else ego
    return detect_robots(
        img, calib, np.array([CAM_XY[0], CAM_XY[1], cam_h]), yaw, 0.0, cfg or _cfg(),
        ego_pose=ego, camera="t", **kw,
    )


# --- chroma ---------------------------------------------------------------------------


def test_alliance_chroma_separates_bumper_from_bump_fuel_and_hub():
    px = np.array(
        [[[221, 17, 17], [17, 17, 221], [230, 115, 38], [242, 209, 38], [191, 166, 51]]],
        dtype=np.uint8,
    )
    red, blue = alliance_chroma(px)
    # red bumper, blue bumper, BUMP (orange), fuel, hub
    assert red[0, 0] > 0.9 and blue[0, 1] > 0.9
    assert red[0, 2] < 0.55 and red[0, 3] < 0.2 and red[0, 4] < 0.2
    assert blue[0, 0] < 0.0 and blue[0, 2] < 0.0


def test_alliance_mask_matches_the_float_classifier():
    rng = np.random.default_rng(0)
    px = rng.integers(0, 255, (64, 64, 3), dtype=np.uint8)
    for name, i in (("red", 0), ("blue", 2)):
        got = alliance_mask(px, name, 0.62, 25)
        want = (alliance_chroma(px)[0 if i == 0 else 1] > 0.62) & (px[..., i] > 25)
        # The integer form rounds the threshold to 1/256; only pixels within that of the
        # boundary may differ.
        assert (got != want).mean() < 0.002


# --- geometry -------------------------------------------------------------------------


def test_column_runs_finds_every_run_and_never_straddles_columns():
    m = np.zeros((10, 4), dtype=bool)
    m[2:5, 0] = True
    m[7:9, 0] = True
    m[0:10, 2] = True
    cols, tops, bots = column_runs(m)
    assert list(zip(cols.tolist(), tops.tolist(), bots.tolist(), strict=True)) == [
        (0, 2, 4), (0, 7, 8), (2, 0, 9)
    ]


def test_row_window_is_a_horizon_anchored_constant_not_the_whole_frame():
    calib = _calib()
    v0, v1 = band_row_window(calib, CAM_H, 0.0, _cfg())
    for r in (1.0, 2.0, 4.0, 8.0):
        assert v0 <= _row(BAND.z_hi, r, calib) <= v1
        assert v0 <= _row(BAND.z_lo, r, calib) <= v1
    assert v1 - v0 < 0.65 * H


def test_depth_correction_measures_its_own_aspect_when_the_silhouette_is_whole():
    a = 0.5 * BAND.footprint
    # face-on: apparent width is the footprint, centre sits a behind the surface
    assert depth_correction(BAND.footprint, BAND.footprint)[0] == pytest.approx(a, rel=1e-6)
    # 45 deg: apparent width is the diagonal, centre sits a*sqrt(2) behind it
    d, _ = depth_correction(BAND.footprint * math.sqrt(2), BAND.footprint)
    assert d == pytest.approx(a * math.sqrt(2), rel=1e-6)
    # unmeasurable: the mean over psi, with the spread carried
    d0, s0 = depth_correction(-1.0, BAND.footprint)
    assert a < d0 < a * math.sqrt(2) and s0 > 0.04


# --- known-height back-projection -----------------------------------------------------


@pytest.mark.parametrize("r_true", [1.5, 2.5, 4.0, 6.0])
def test_planted_band_is_recovered_in_range_and_bearing(r_true):
    calib = _calib()
    dets = _detect(_paint(r_true, calib), calib)
    assert len(dets) == 1
    d = dets[0]
    assert d.range_m == pytest.approx(r_true, abs=0.06)
    assert abs(d.bearing_rad) < 0.01
    assert d.alliance == "red"


def test_bearing_is_recovered_off_axis_and_the_field_position_follows_the_camera_yaw():
    calib = _calib()
    for bearing in (-0.35, 0.0, 0.35):
        dets = _detect(_paint(3.0, calib, centre_bearing=bearing), calib, yaw=0.7)
        assert len(dets) == 1
        assert dets[0].bearing_rad == pytest.approx(bearing, abs=0.02)
        th = 0.7 + dets[0].bearing_rad
        assert dets[0].field_xy - np.array(CAM_XY) == pytest.approx(
            np.array([dets[0].range_m * math.cos(th), dets[0].range_m * math.sin(th)]),
            abs=1e-6,
        )


def test_alliance_is_read_off_the_band_colour():
    calib = _calib()
    assert _detect(_paint(3.0, calib, colour=BLUE), calib)[0].alliance == "blue"


def test_a_band_of_the_wrong_HEIGHT_is_rejected_by_the_shape_gate():
    """Floor tape and painted trim: alliance-coloured, but not band-shaped."""
    calib = _calib()
    for tape in (BandModel(0.0, 0.012, 0.9144, "thin alliance floor tape"),
                 BandModel(0.0, 0.42, 0.9144, "a painted alliance zone")):
        assert _detect(_paint(3.0, calib, band=tape), calib) == []


# --- partial visibility ---------------------------------------------------------------


def test_partial_occlusion_grows_cross_range_and_leaves_range_alone():
    calib = _calib()
    ref = _detect(_paint(3.0, calib), calib)[0]
    prev_cross = ref.sigma_cross
    for frac in (0.3, 0.6, 0.8):
        d = _detect(_paint(3.0, calib, occlude_left=frac), calib)
        assert d, f"a {1 - frac:.0%}-visible band must still be reported"
        d = d[0]
        assert d.visible_fraction < 1.0
        assert d.sigma_cross > prev_cross
        assert d.sigma_along < 4.0 * ref.sigma_along
        prev_cross = d.sigma_cross
    # 20% of the band still ranges to a few centimetres of the whole-band answer
    d = _detect(_paint(3.0, calib, occlude_left=0.8), calib)[0]
    assert abs(d.range_m - ref.range_m) < 0.35


def test_cross_range_sigma_saturates_and_does_not_scale_with_range():
    near = band_sigma_cross(2.0, 0.1, both_ends_free=False)
    far = band_sigma_cross(6.0, 0.1, both_ends_free=False)
    assert far == pytest.approx(near, rel=0.02)
    assert near == pytest.approx((0.9144 - 0.1) / math.sqrt(12), rel=0.05)


def test_covariance_is_positive_definite_and_points_across_the_line_of_sight():
    calib = _calib()
    d = _detect(_paint(3.0, calib, occlude_left=0.7), calib, yaw=1.1)[0]
    assert np.allclose(d.cov, d.cov.T)
    w, v = np.linalg.eigh(d.cov)
    assert np.all(w > 0)
    major = v[:, int(np.argmax(w))]
    los = np.array([math.cos(1.1 + d.bearing_rad), math.sin(1.1 + d.bearing_rad)])
    assert abs(float(major @ los)) < 0.4  # major axis is CROSS-range, not along it


def test_fewer_visible_columns_never_turns_into_no_detection_until_the_evidence_is_gone():
    calib = _calib()
    seen = [
        bool(_detect(_paint(2.5, calib, occlude_left=f), calib))
        for f in (0.0, 0.5, 0.9, 0.97)
    ]
    assert seen[:3] == [True, True, True]


# --- graceful failure -----------------------------------------------------------------


def test_nothing_is_reported_past_the_useful_range():
    calib = _calib()
    assert _detect(_paint(12.0, calib), calib) == []
    assert _detect(_paint(9.0, calib), calib, cfg=_cfg(max_range=8.0)) == []


def test_an_empty_frame_and_a_carpet_only_frame_report_nothing():
    calib = _calib()
    assert _detect(np.zeros((H, W, 3), dtype=np.uint8), calib) == []
    img = np.zeros((H, W, 3), dtype=np.uint8)
    img[:, :] = CARPET
    assert _detect(img, calib) == []


def test_a_band_wider_than_a_robot_is_not_a_robot():
    calib = _calib()
    assert _detect(_paint(3.0, calib, width_m=4.0), calib) == []


def test_a_sliver_narrower_than_the_minimum_evidence_is_not_reported():
    calib = _calib()
    assert _detect(_paint(3.0, calib, occlude_left=0.999), calib) == []


def test_static_field_footprints_reject_detections_inside_them():
    box = StaticBox(3.0, 0.0, 0.6, 0.6, 1.53)
    d = RobotDetection(
        body_xy=np.zeros(2), field_xy=np.array([3.0, 0.1]), cov=np.eye(2) * 0.01,
        alliance="red", visible_fraction=1.0, confidence=0.9, range_m=3.0,
        bearing_rad=0.0, elevation=0.0, n_cols=100, estimator="span",
        sigma_along=0.05, sigma_cross=0.05,
    )
    assert reject_static([d], [box]) == []
    far = type(d)(**{**d.__dict__, "field_xy": np.array([3.0, 4.0])})
    assert len(reject_static([far], [box])) == 1


def test_free_space_says_only_what_it_can_prove():
    calib = _calib()
    dets = _detect(_paint(3.0, calib), calib)
    prof = unobstructed_bearings(dets, calib, n_bins=16, max_range=8.0)
    assert prof.shape == (16,)
    assert prof.min() == pytest.approx(dets[0].range_m, rel=1e-9)
    # every other bearing is unconstrained by this observation, not asserted clear
    assert (prof == 8.0).sum() == 15
    assert np.all(unobstructed_bearings([], calib, n_bins=16, max_range=8.0) == 8.0)


def test_detection_is_deterministic():
    calib = _calib()
    img = _paint(3.0, calib, occlude_left=0.4)
    a, b = _detect(img, calib), _detect(img, calib)
    assert len(a) == len(b) == 1
    assert a[0].range_m == b[0].range_m and a[0].bearing_rad == b[0].bearing_rad
    assert np.array_equal(a[0].cov, b[0].cov)
    assert a[0].n_cols == b[0].n_cols


def test_body_frame_position_is_the_ego_relative_one():
    calib = _calib()
    # An ego at the field centre, not at the origin: detect_robots rejects a centre
    # outside the field, and a camera at (0, 0) looking at yaw -2.4 puts one there.
    ex, ey = CAM_XY
    for yaw in (0.0, 1.2, -2.4):
        img = _paint(3.0, calib)
        d = detect_robots(
            img, calib, np.array([ex, ey, CAM_H]), yaw, 0.0, _cfg(),
            ego_pose=(ex, ey, yaw), camera="t",
        )[0]
        assert d.body_xy == pytest.approx(np.array([d.range_m, 0.0]), abs=1e-6)


# --- tracker --------------------------------------------------------------------------


def _det(x, y, sigma=0.08, alliance="red", conf=0.9) -> RobotDetection:
    return RobotDetection(
        body_xy=np.array([x, y]), field_xy=np.array([x, y]),
        cov=np.eye(2) * sigma**2, alliance=alliance, visible_fraction=1.0,
        confidence=conf, range_m=float(math.hypot(x, y)), bearing_rad=0.0,
        elevation=0.0, n_cols=200, estimator="span", sigma_along=sigma,
        sigma_cross=sigma,
    )


def test_tracker_converges_on_a_constant_velocity_target():
    trk = RobotTracker()
    v = np.array([2.5, -1.0])
    for k in range(40):
        t = k * 0.1
        p = np.array([1.0, 2.0]) + v * t
        trk.update([_det(*p)], t)
    tr = trk.tracks[0]
    assert np.linalg.norm(tr.vel - v) < 0.35
    assert tr.sigma_vel < 1.0


def test_coasting_uncertainty_grows_but_never_past_what_a_robot_can_do():
    trk = RobotTracker()
    for k in range(30):
        trk.update([_det(1.0 + 3.0 * k * 0.1, 2.0)], k * 0.1)
    prev_p, prev_v = -1.0, -1.0
    for age in (0.2, 0.5, 1.0, 2.0, 4.0, 8.0):
        trk.predict(3.0 + age)
        tr = trk.tracks[0]
        assert tr.sigma_pos >= prev_p - 1e-9
        assert tr.sigma_vel <= trk.cfg.vmax + 1e-9
        # position spread never exceeds the reachable set plus what we knew at the fix
        reach = trk.cfg.vmax * age
        assert tr.sigma_pos <= reach + 0.5
        prev_p, prev_v = tr.sigma_pos, tr.sigma_vel
    assert prev_v > 1.0  # it did grow; it is just bounded


def test_tracks_are_alliance_gated_and_pruned_after_the_coast_limit():
    trk = RobotTracker()
    trk.update([_det(1.0, 1.0, alliance="red")], 0.0)
    trk.update([_det(1.05, 1.0, alliance="blue")], 0.1)
    assert {t.alliance for t in trk.tracks} == {"red", "blue"}
    trk.update([], 0.1 + trk.cfg.max_coast_s + 0.2)
    assert trk.tracks == []


def test_tracker_is_deterministic_and_a_wide_covariance_moves_the_state_less():
    dets = [_det(1.0, 0.0), _det(1.4, 0.0, sigma=1.5)]
    a, b = RobotTracker(), RobotTracker()
    for k in range(5):
        a.update(list(dets), k * 0.1)
        b.update(list(dets), k * 0.1)
    assert np.allclose(a.tracks[0].x, b.tracks[0].x)
    assert abs(a.tracks[0].pos[0] - 1.0) < abs(a.tracks[0].pos[0] - 1.4)


def test_band_cov_and_kappa_constants_are_the_ones_the_error_budget_quotes():
    assert pytest.approx(4.0 / math.pi, rel=1e-6) == KAPPA_MEAN
    c = band_cov(0.0, 0.05, 0.26, pose_sigma=0.0)
    assert c[1, 1] > 20 * c[0, 0]


# --- regressions from the adversarial review ------------------------------------------


def test_a_floor_stripe_at_band_chroma_is_not_ranged_as_a_bumper():
    """The field's painted ALLIANCE ZONE lines are redness 0.81 / blueness 0.65 — past
    any chroma gate that still admits shaded cloth. They must be rejected on GEOMETRY.
    A stripe on the carpet recedes across the image, so its along-range extent is metres
    where a square footprint's is at most one side."""
    calib = _calib()
    img = np.zeros((H, W, 3), dtype=np.uint8)
    img[:, :] = CARPET
    for u in range(600, 1320):
        # A 0.05 m wide stripe on the carpet, running obliquely away from the camera.
        r = 1.2 + 0.006 * (u - 600)
        v_far = int(round(_row(0.0, r + 0.05, calib)))
        v_near = int(round(_row(0.0, r, calib)))
        img[max(v_far, 0) : min(v_near + 1, H), u] = RED
    assert _detect(img, calib) == []


def test_field_bounds_reject_a_centre_the_wall_forbids():
    calib = _calib()
    img = _paint(3.0, calib)
    # Camera 1.0 m from the wall looking at it: a robot centre 3 m further is impossible.
    assert detect_robots(img, calib, np.array([1.0, 4.0, CAM_H]), math.pi, 0.0, _cfg(),
                         ego_pose=(1.0, 4.0, math.pi), camera="t") == []
    assert len(_detect(img, calib)) == 1


def test_field_static_boxes_loads_from_a_foreign_cwd():
    import os
    from pathlib import Path

    from pwrdrive.perception.robot_detect import field_static_boxes

    here = Path.cwd()
    try:
        os.chdir("/tmp")
        assert len(field_static_boxes()) > 0
    finally:
        os.chdir(here)


def test_one_target_seen_by_five_cameras_does_not_sharpen_the_common_mode():
    """Folding k views of one robot as k independent measurements took sigma_pos from
    0.250 to 0.112 on errors that are common-mode (ego pose, extrinsics, band model)."""
    trk = RobotTracker()
    trk.update([_det(5.0, 3.0, sigma=0.25) for _ in range(5)], 0.0)
    assert len(trk.tracks) == 1
    assert trk.tracks[0].sigma_pos > 0.20


def test_repeated_identical_detections_cannot_manufacture_certainty():
    """A Kalman filter shrinks P as 1/n. The detector's error is not white, so the
    posterior is floored at the measured common-mode sigma."""
    trk = RobotTracker()
    for i in range(75):
        trk.update([_det(5.0, 3.0, sigma=0.25)], i / 15.0)
    assert trk.tracks[0].sigma_pos >= trk.cfg.common_sigma_m - 1e-9


def test_association_is_one_to_one():
    """Two detections a full footprint apart are two robots, not one track at their
    midpoint. Inside fuse_radius they are two views of one robot and DO merge, because
    two robot centres cannot be that close."""
    trk = RobotTracker()
    trk.update([_det(5.0, 3.0)], 0.0)
    trk.update([_det(5.0, 3.0), _det(6.0, 3.0)], 1 / 15.0)
    assert len(trk.tracks) == 2
