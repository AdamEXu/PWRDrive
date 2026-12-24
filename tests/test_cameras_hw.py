"""The AR0234 hardware model: derived intrinsics, rig switching, mount provenance."""

from __future__ import annotations

import importlib
import math
import os

import numpy as np
import pytest

from pwrdrive.perception import calibration as calib


def _hfov(c):
    """HFOV in degrees through the full lens model (Newton-inverted Brown-Conrady)."""
    fx, k1 = float(c.K[0, 0]), float(c.dist[0])
    r_d = (c.width / 2.0) / fx
    r_u = r_d
    for _ in range(200):
        r_u = r_d / (1.0 + k1 * r_u * r_u)
    return 2.0 * math.degrees(math.atan(r_u))


def test_efl_over_pixel_pitch_predicts_the_measured_ov2311_focal_length():
    """The derivation used for the AR0234 is validated on the one rig that HAS a
    measured calibration: 2.8 mm / 3 um must land within 3% of the team's fx."""
    pred = calib.paraxial_focal_px(calib.OV2311, calib.OV2311_LENS, (800, 600))
    for c in calib.OV2311_CALIB.values():
        assert abs(pred / c.K[0, 0] - 1.0) < 0.03


def test_vendor_hfov_is_further_from_the_measurement_than_the_derivation():
    """The B0322 datasheet claims 75 deg(H); the measured K says 82.6. Recorded as a
    test because it is the reason vendor FOV figures are not used to build intrinsics."""
    measured = _hfov(calib.OV2311_CALIB["front_left"])
    derived = 2 * math.degrees(math.atan(
        400.0 / calib.paraxial_focal_px(calib.OV2311, calib.OV2311_LENS, (800, 600))))
    vendor = calib.OV2311_LENS.vendor_fov_dhv_deg[1]
    assert abs(derived - measured) < abs(vendor - measured)


def test_ar0234_efl_model_matches_the_optics():
    c = calib.ar0234_calib()["front_left"]
    assert (c.width, c.height) == (1920, 1200)
    assert c.K[0, 0] == pytest.approx(3.56e3 / 3.0, rel=1e-9)
    assert np.allclose(c.dist, 0.0)
    assert _hfov(c) == pytest.approx(77.94, abs=0.05)


def test_ar0234_vendor_bracket_hits_the_quoted_hfov_but_not_the_quoted_vfov():
    """The vendor triple 98(D)/85(H)/69(V) is not realisable: fitting H leaves V ~13 deg
    short. This test pins the contradiction so it cannot be quietly assumed away."""
    c = calib.ar0234_calib(model="vendor")["front_left"]
    assert _hfov(c) == pytest.approx(85.0, abs=0.05)
    fx, k1 = float(c.K[0, 0]), float(c.dist[0])
    assert k1 < 0  # barrel
    r_d, r_u = 600.0 / fx, 600.0 / fx
    for _ in range(200):
        r_u = r_d / (1.0 + k1 * r_u * r_u)
    vfov = 2 * math.degrees(math.atan(r_u))
    assert vfov == pytest.approx(55.5, abs=0.2)
    assert calib.AR0234_LENS.vendor_fov_dhv_deg[2] - vfov > 10.0


def test_binned_mode_scales_focal_length_with_width():
    full = calib.ar0234_calib(calib.RIG_RES["ar0234_5cam"])["front_left"]
    binned = calib.ar0234_calib(calib.RIG_RES["ar0234_5cam_binned"])["front_left"]
    assert binned.K[0, 0] == pytest.approx(full.K[0, 0] / 2.0)
    assert _hfov(binned) == pytest.approx(_hfov(full), abs=0.05)


def test_default_rig_is_unchanged_ov2311():
    from pwrdrive.render import cameras

    assert calib.ACTIVE_RIG == "ov2311_4cam"
    assert cameras.CAMERA_RES == (800, 600)
    assert cameras.CAMERA_ORDER == cameras.OV2311_CAMERA_ORDER
    assert cameras.CAMERA_CALIB is calib.OV2311_CALIB


def test_mount_provenance_is_explicit_and_only_built_plates_are_as_built():
    from pwrdrive.render import cameras

    built = cameras.ov2311_mounts()
    for name, x, y, z, yaw_deg, _pitch, status in cameras.AR0234_MOUNTS:
        assert status in ("AS_BUILT", "PROPOSED")
        if status == "AS_BUILT":
            m = built[name]
            assert (x, y, z) == pytest.approx((m.x, m.y, m.z))
            assert math.radians(yaw_deg) == pytest.approx(m.yaw)
        else:
            assert name not in built
    assert sum(s == "PROPOSED" for *_, s in cameras.AR0234_MOUNTS) == 1


def test_no_mount_may_exceed_the_trench_clear_opening():
    """The field, not the budget, caps mount height: a camera above the trench ceiling
    cannot be driven under the trench (assets/field/rebuilt_2026.toml ceiling_z)."""
    from pwrdrive.render import cameras

    for name, _x, _y, z, *_ in cameras.AR0234_MOUNTS:
        assert z < cameras.TRENCH_CEILING_Z, name
        if name.startswith("front"):
            assert z <= cameras.FRONT_MOUNT_Z_MAX, name


def test_rig_env_var_switches_resolution_mounts_and_count(monkeypatch):
    monkeypatch.setenv("PWRDRIVE_CAMERA_RIG", "ar0234_5cam")
    c = importlib.reload(calib)
    try:
        assert c.CALIB_RES == (1920, 1200)
        assert len(c.CAMERA_CALIB) == 5
        assert "rear_left_out" in c.CAMERA_CALIB
    finally:
        monkeypatch.delenv("PWRDRIVE_CAMERA_RIG", raising=False)
        importlib.reload(calib)
    assert calib.ACTIVE_RIG == "ov2311_4cam"


def test_unknown_rig_is_rejected(monkeypatch):
    monkeypatch.setenv("PWRDRIVE_CAMERA_RIG", "nope")
    with pytest.raises(ValueError):
        importlib.reload(calib)
    monkeypatch.delenv("PWRDRIVE_CAMERA_RIG", raising=False)
    importlib.reload(calib)


def test_both_sensors_are_global_shutter():
    """docs/camera_hardware.md §7: the upgrade removes no rolling-shutter skew."""
    assert calib.OV2311.global_shutter and calib.AR0234.global_shutter
    assert not calib.OV2311.colour and calib.AR0234.colour


def test_env_default_is_not_set_in_this_process():
    assert "PWRDRIVE_CAMERA_RIG" not in os.environ
