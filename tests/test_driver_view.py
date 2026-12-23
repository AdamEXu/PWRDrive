"""Driver-station view tests (DESIGN §5).

Pure geometry: where the eye stands, which way it looks, and what counts as the driver's
own station. No renderer, no GL — the MuJoCo model is only built for the geom-set test.
"""

from __future__ import annotations

import math

import pytest

from pwrdrive.config import load_config
from pwrdrive.core.model import load_field
from pwrdrive.render.driver_view import (
    DEFAULT_EYE_HEIGHT,
    DEFAULT_HFOV_DEG,
    driver_eye,
    station_depth,
    station_geom_ids,
)


@pytest.fixture(scope="module")
def field():
    return load_field(load_config(None).field_file)


def test_eye_stands_behind_its_own_alliance_wall(field):
    blue = driver_eye(field, "blue")
    red = driver_eye(field, "red")
    assert blue.pos[0] < 0.0  # outside the field, behind the blue wall plane
    assert red.pos[0] > field.length
    # Centred on the alliance wall, at standing eye height.
    assert blue.pos[1] == pytest.approx(field.width / 2.0)
    assert red.pos[1] == pytest.approx(field.width / 2.0)
    assert blue.pos[2] == pytest.approx(DEFAULT_EYE_HEIGHT)
    # A driver on the raised driver-station platform, not a crane over the field.
    assert 1.5 <= blue.pos[2] <= 2.5


def test_alliances_are_exact_mirrors(field):
    blue, red = driver_eye(field, "blue"), driver_eye(field, "red")
    assert blue.pos[0] + red.pos[0] == pytest.approx(field.length)
    assert blue.pos[1:] == pytest.approx(red.pos[1:])
    assert blue.azimuth_deg == pytest.approx(0.0)  # looking +x, down the field
    assert abs(red.azimuth_deg) == pytest.approx(180.0)
    assert blue.elevation_deg == pytest.approx(red.elevation_deg)


def test_eye_looks_into_the_field_and_downward(field):
    for alliance in ("blue", "red"):
        eye = driver_eye(field, alliance)
        fx, fy, fz = eye.forward
        # Straight down the long axis, tilted down at the carpet the robot drives on.
        assert abs(fy) < 1e-9
        assert -0.5 < fz < 0.0
        toward_center = math.copysign(1.0, field.center[0] - eye.pos[0])
        assert math.copysign(1.0, fx) == toward_center
        # The look ray reaches the field interior in front of the eye.
        assert 0.0 < eye.target[0] < field.length


def test_fovy_narrows_with_a_wider_buffer(field):
    eye = driver_eye(field, "blue")
    assert eye.hfov_deg == DEFAULT_HFOV_DEG
    square = eye.fovy_deg(1.0)
    wide = eye.fovy_deg(16 / 9)
    assert square == pytest.approx(DEFAULT_HFOV_DEG)
    assert wide < square
    # Round-trip: the horizontal extent of the derived vertical FOV is the requested hfov.
    hfov = 2 * math.degrees(math.atan(math.tan(math.radians(wide) / 2) * 16 / 9))
    assert hfov == pytest.approx(DEFAULT_HFOV_DEG)


def test_eye_height_and_fov_are_configurable(field):
    eye = driver_eye(field, "blue", eye_height=1.52, hfov_deg=60.0)
    assert eye.pos[2] == pytest.approx(1.52)
    assert eye.hfov_deg == 60.0


def test_station_depth_is_the_tower_not_the_full_length_guardrail(field):
    # The TOWER is the deepest thing standing on either alliance wall (CAD: 1.1445 m in);
    # the guardrails also touch the wall plane but run the whole field and must not count.
    for alliance in ("blue", "red"):
        assert station_depth(field, alliance) == pytest.approx(1.1445, abs=1e-3)


def test_hidden_station_geoms_are_the_drivers_own_structures(field):
    import mujoco

    from pwrdrive.core.model import build_model

    model = build_model(load_config(None))
    names = {
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid)
        for gid in station_geom_ids(model, field, "blue")
    }
    assert "alliance_wall_blue" in names  # the clear polycarb a driver looks through
    assert {"tower_blue_base", "tower_blue_upright_lo", "tower_blue_rung2"} <= names
    assert "alliance_wall_red" not in names  # the far end is the backdrop; keep it
    assert not any(name and name.startswith("tower_red") for name in names)
    assert "carpet" not in names  # infinite plane at the blue corner: never hide the floor
    assert all(name is None or "robot" not in name for name in names)
