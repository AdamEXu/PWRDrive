"""Camera fovy math + mount-reconciliation tests (build step 5 deliverable 4, 7).

Asserts:
  * fovy is derived from the intrinsics (fy + 600px height -> ~66.8 deg), not hardcoded.
  * the documented CAD<->robot-code mapping (the 52.9 deg signature -> -axis relation)
    reproduces the config yaws, and the per-camera z assignment is as documented.
"""

from __future__ import annotations

import math

import pytest

from pwrdrive.render import cameras


def test_fovy_from_intrinsics_matches_spec():
    """fy ~= 455.17, 600px height -> ~66.8 deg vertical fovy (DESIGN §5)."""
    fovy = math.degrees(cameras.fovy_from_intrinsics(455.171, 600))
    assert fovy == pytest.approx(66.8, abs=0.2)


def test_all_camera_fovy_near_66_8():
    for cam in cameras.CAMERA_ORDER:
        assert cameras.fovy_degrees(cam) == pytest.approx(66.8, abs=0.5)


def test_fovy_is_computed_not_hardcoded():
    """Doubling fy should halve the tangent -> a distinctly smaller fovy (proves the
    value tracks the intrinsics rather than a constant)."""
    base = cameras.fovy_from_intrinsics(455.171, 600)
    tighter = cameras.fovy_from_intrinsics(455.171 * 2, 600)
    assert tighter < base


def test_52_9_signature_maps_plate_c_to_front_right():
    """The documented anchor: Plate C's horizontal axis (+52.9 deg) maps to the config
    front_right yaw (-52.904 deg) via yaw = -axis_cad, pinning Plate C <-> front_right."""
    plate_c_axis_deg = cameras.CAD_PLATES["C"][3]
    mapped_yaw = -plate_c_axis_deg
    config_front_right_yaw = math.degrees(cameras._CONFIG_EXTRINSICS["front_right"][2])
    assert mapped_yaw == pytest.approx(config_front_right_yaw, abs=0.1)
    assert cameras.CAMERA_PLATE["front_right"] == "C"


def test_mount_z_heights_from_cad_plates():
    """Final mount z = the assigned CAD plate's z; pitch 0 (all plates vertical)."""
    mounts = cameras.reconciled_mounts()
    # front plates higher (~0.475 / 0.494), rear plate lower (~0.253).
    assert mounts["front_left"].z == pytest.approx(0.4747, abs=1e-3)
    assert mounts["front_right"].z == pytest.approx(0.4937, abs=1e-3)
    assert mounts["rear_right"].z == pytest.approx(0.2527, abs=1e-3)
    # rear_left is the unmatched camera -> borrows its pair (rear) plate's height.
    assert mounts["rear_left"].z == pytest.approx(mounts["rear_right"].z, abs=1e-6)
    for m in mounts.values():
        assert m.pitch == 0.0


def test_mount_xy_yaw_come_from_config():
    """x/y/yaw are the config extrinsics (authoritative); only z comes from CAD."""
    mounts = cameras.reconciled_mounts()
    for name, (x, y, yaw) in cameras._CONFIG_EXTRINSICS.items():
        m = mounts[name]
        assert m.x == pytest.approx(x)
        assert m.y == pytest.approx(y)
        assert m.yaw == pytest.approx(yaw)


def test_mount_quat_is_level_and_forward():
    """The mount quaternion must produce a horizontal (level) camera aimed along yaw."""
    import numpy as np

    for name, m in cameras.reconciled_mounts().items():
        w, x, y, z = m.quat()
        # rotation matrix from quat
        rot = np.array(
            [
                [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
            ]
        )
        forward = -rot[:, 2]  # MuJoCo camera looks along -Z
        assert forward[2] == pytest.approx(0.0, abs=1e-6), f"{name} not level"
        assert forward[0] == pytest.approx(math.cos(m.yaw), abs=1e-6)
        assert forward[1] == pytest.approx(math.sin(m.yaw), abs=1e-6)
