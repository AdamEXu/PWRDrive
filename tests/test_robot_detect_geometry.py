"""Round-trip the BUMPER ZONE range estimators against forward projection.

Projects a band edge at a known (range, elevation) into a known camera, then checks the
estimators recover it. These are the load-bearing claims in docs/robot_detection.md; the
rendered-frame path cannot check them yet because the sim's bumper mesh sits at
z in [-0.044, 0.083] instead of the rule band (see that doc, "sim prerequisite").
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from pwrdrive.perception.calibration import CameraCalibration
from pwrdrive.perception.robot_detect import (
    BAND_H,
    BAND_HI,
    BAND_LO,
    BUMP_CREST,
    band_cov,
    band_range_from_edge,
    band_range_from_span,
    band_sigma_cross,
    band_sigma_range,
)

F = 1186.67  # AR0234 at 1920x1200 (calibration.paraxial_focal_px)


def _calib(f: float = F, w: int = 1920, h: int = 1200) -> CameraCalibration:
    return CameraCalibration(
        name="t",
        K=np.array([[f, 0.0, w / 2 - 0.5], [0.0, f, h / 2 - 0.5], [0.0, 0.0, 1.0]]),
        dist=np.zeros(5),
        width=w,
        height=h,
    )


def _project(fwd: float, lat: float, z: float, cam_h: float, pitch: float, calib):
    """Forward model: a point at forward/lateral offsets and height z -> (u, v)."""
    drop = cam_h - z
    cp, sp = math.cos(pitch), math.sin(pitch)
    # camera axes: forward/down rotate by pitch; lateral is untouched.
    zc = fwd * cp + drop * sp
    yc = -fwd * sp + drop * cp
    return (calib.K[0, 0] * (lat / zc) + calib.K[0, 2],
            calib.K[1, 1] * (yc / zc) + calib.K[1, 2])


@pytest.mark.parametrize("cam_h", [0.4937, 0.2527, 0.4747])
@pytest.mark.parametrize("pitch_deg", [0.0, 10.0, 20.0])
@pytest.mark.parametrize("fwd", [1.0, 2.5, 6.0])
def test_edge_range_round_trips(cam_h, pitch_deg, fwd):
    calib = _calib()
    pitch = math.radians(pitch_deg)
    u, v = _project(fwd, 0.0, BAND_HI, cam_h, pitch, calib)
    assert band_range_from_edge(u, v, BAND_HI, cam_h, calib, pitch) == pytest.approx(
        fwd, rel=1e-6
    )


@pytest.mark.parametrize("lat", [0.0, 0.6, -1.2])
def test_edge_range_is_horizontal_distance_not_axial(lat):
    calib = _calib()
    fwd, cam_h = 3.0, 0.4937
    u, v = _project(fwd, lat, BAND_LO, cam_h, 0.0, calib)
    got = band_range_from_edge(u, v, BAND_LO, cam_h, calib, 0.0)
    assert got == pytest.approx(math.hypot(fwd, lat), rel=1e-6)


@pytest.mark.parametrize("cam_h", [0.4937, 0.2527])
@pytest.mark.parametrize("pitch_deg", [0.0, 15.0])
@pytest.mark.parametrize("elev", [0.0, BUMP_CREST])
@pytest.mark.parametrize("fwd", [1.5, 4.0])
def test_span_recovers_range_and_elevation(cam_h, pitch_deg, elev, fwd):
    """The span estimator must be exact regardless of mount height, pitch, or the target
    standing on a BUMP — that immunity is the reason it exists."""
    calib = _calib()
    pitch = math.radians(pitch_deg)
    _, v_t = _project(fwd, 0.0, BAND_HI + elev, cam_h, pitch, calib)
    u, v_b = _project(fwd, 0.0, BAND_LO + elev, cam_h, pitch, calib)
    r, e = band_range_from_span(u, v_t, v_b, cam_h, calib, pitch)
    assert r == pytest.approx(fwd, rel=1e-6)
    assert e == pytest.approx(elev, abs=1e-6)


def test_edge_estimator_is_biased_by_bump_and_span_is_not():
    """Quantifies the bias docs/robot_detection.md §3 budgets: ~1.9x from a front plate."""
    calib = _calib()
    cam_h, fwd = 0.4937, 3.0
    u, v = _project(fwd, 0.0, BAND_HI + BUMP_CREST, cam_h, 0.0, calib)
    naive = band_range_from_edge(u, v, BAND_HI, cam_h, calib, 0.0)
    expected = (cam_h - BAND_HI) / (cam_h - BAND_HI - BUMP_CREST)
    assert naive / fwd == pytest.approx(expected, rel=1e-6)
    assert naive / fwd > 1.9
    corrected = band_range_from_edge(u, v, BAND_HI, cam_h, calib, 0.0, elevation=BUMP_CREST)
    assert corrected == pytest.approx(fwd, rel=1e-6)


def test_rear_plate_looking_up_at_a_bumped_robot():
    """Drop 0.2527 - 0.14605 - 0.16542 = -0.055 m: the band top is ABOVE the camera.

    Ranging still works when the elevation is supplied, and an uncorrected call (which
    assumes flat carpet, so a positive drop, from a ray that rises) is rejected outright
    rather than returning a plausible wrong number.
    """
    calib = _calib()
    cam_h, fwd = 0.2527, 3.0
    u, v = _project(fwd, 0.0, BAND_HI + BUMP_CREST, cam_h, 0.0, calib)
    assert v < calib.K[1, 2]  # above the horizon row
    assert band_range_from_edge(u, v, BAND_HI, cam_h, calib, 0.0,
                                elevation=BUMP_CREST) == pytest.approx(fwd, rel=1e-6)
    assert band_range_from_edge(u, v, BAND_HI, cam_h, calib, 0.0) == math.inf


def test_sigma_range_law_and_column_averaging():
    r, f = 4.0, F
    drop = 0.4937 - BAND_HI
    s1 = band_sigma_range(r, drop, f, 1.0, n_cols=1)
    assert s1 == pytest.approx(r * r / (f * drop), rel=1e-9)
    assert band_sigma_range(r, drop, f, 1.0, n_cols=100) == pytest.approx(s1 / 10.0, rel=1e-9)
    # a rear plate is 3.3x worse on the same pixel
    rear = band_sigma_range(r, 0.2527 - BAND_HI, f, 1.0)
    assert rear / s1 == pytest.approx((0.4937 - BAND_HI) / (0.2527 - BAND_HI), rel=1e-9)
    # span ranging is the edge law with drop -> BAND_H
    assert band_sigma_range(r, BAND_H, f, 1.0) > 4 * s1


def test_cross_range_widens_on_truncation_and_range_does_not():
    r = 3.0
    full = band_sigma_cross(r, 0.9144, both_ends_free=True)
    cut = band_sigma_cross(r, 0.09144, both_ends_free=False)
    assert cut > 10 * full
    assert cut == pytest.approx(math.hypot(r * 0.002, (0.9144 - 0.09144) / math.sqrt(12)), rel=1e-9)
    # range sigma from the same 10%-visible band is still centimetres
    n_cols = int(F * 0.9144 / r * 0.1)
    assert band_sigma_range(r, 0.4937 - BAND_HI, F, 1.0, n_cols) < 0.01


def test_cov_is_anisotropic_and_rotates_with_bearing():
    c0 = band_cov(0.0, sigma_along=0.4, sigma_cross=0.05, pose_sigma=0.0)
    assert c0[0, 0] == pytest.approx(0.16)
    assert c0[1, 1] == pytest.approx(0.0025)
    c90 = band_cov(math.pi / 2, sigma_along=0.4, sigma_cross=0.05, pose_sigma=0.0)
    assert c90[1, 1] == pytest.approx(0.16)
    for c in (c0, c90, band_cov(0.7, 0.4, 0.05)):
        assert np.all(np.linalg.eigvalsh(c) > 0)
        assert np.allclose(c, c.T)
