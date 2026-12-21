import math

import numpy as np
import pytest

from pwrdrive.learned_driving import arena_kernel as ak
from pwrdrive.learned_driving.field import (
    DEFAULT_FIELD,
    LANE_CLEARANCE,
    NAV_MAX,
    OUR_HALF,
    REPO_ROOT,
    bump_extra,
    load_field,
)
from pwrdrive.learned_driving.geometry import (
    in_passage,
    in_zone,
    keepout_gap,
    leg_cost,
    push_to_free,
    route,
    route_table,
    structure_gap,
)
from pwrdrive.learned_driving.route_eval import best_time, polyline

PLAN = REPO_ROOT / "assets" / "field" / "rebuilt_2026_plan.toml"
LOW_TRENCH = (4.6256, 0.6387)  # centre of blue's low trench opening


@pytest.fixture(scope="module")
def ours():
    return load_field(PLAN).arrays


@pytest.fixture(scope="module")
def crossing():
    return load_field(PLAN, bump_mps=1.5).arrays


def cost(F, start, goal):
    table = np.empty(NAV_MAX)
    route_table(F, goal[0], goal[1], table)
    return route(F, table, start[0], start[1], goal[0], goal[1])[0]


def through_passage(F, pts):
    for a, b in zip(pts[:-1], pts[1:], strict=True):
        for f in np.linspace(0.0, 1.0, 50):
            x, y = a + f * (b - a)
            if any(in_passage(F, k, x, y) for k in range(len(F.lane))):
                return True
    return False


def over_bump(F, pts):
    for a, b in zip(pts[:-1], pts[1:], strict=True):
        for f in np.linspace(0.0, 1.0, 50):
            x, y = a + f * (b - a)
            if any(in_zone(F, z, x, y) for z in range(len(F.zone_n))):
                return True
    return False


def test_every_trench_has_a_lane_our_robot_fits_square_on(ours):
    assert len(ours.lane) == 4
    for b in ours.lane:
        across = b[3] - b[1]
        opening = b[7] - b[5]
        assert across == pytest.approx(opening - 2 * (OUR_HALF + LANE_CLEARANCE))
        assert across > 0.25
        mid = (0.5 * (b[0] + b[2]), 0.5 * (b[1] + b[3]))
        assert structure_gap(ours, *mid, 0.0, OUR_HALF) >= 0.17
        assert structure_gap(ours, *mid, math.radians(45.0), OUR_HALF) < 0.0


def test_a_robot_wider_than_the_opening_gets_no_lane():
    assert len(load_field(PLAN, half=0.62).arrays.lane) == 0


def test_routes_go_through_the_trench(ours):
    pts = polyline(ours, (2.0, 2.0), (7.0, 1.0))
    assert through_passage(ours, pts)
    assert cost(ours, (2.0, 2.0), (7.0, 1.0)) < 6.0


def test_bumps_are_closed_to_our_robot(ours):
    pts = polyline(ours, (2.0, 4.0), (7.0, 4.0))
    assert not over_bump(ours, pts)
    assert through_passage(ours, pts)
    assert keepout_gap(ours, 4.6256, 2.5, 0.0, OUR_HALF) < 0.0
    assert structure_gap(ours, 4.6256, 2.5, 0.0, OUR_HALF) > 0.0


def test_a_robot_that_crosses_bumps_pays_their_time(crossing):
    pts = polyline(crossing, (2.0, 4.0), (7.0, 4.0))
    assert over_bump(crossing, pts)
    length = float(np.sum(np.hypot(*np.diff(pts, axis=0).T)))
    assert cost(crossing, (2.0, 4.0), (7.0, 4.0)) > length + 1.0
    v, cap, a = crossing.route_mps, crossing.bump_mps, crossing.route_accel
    inside = 1.1276
    assert leg_cost(crossing, 4.0, 2.5, 5.3, 2.5) == pytest.approx(
        1.3 + bump_extra(inside, v, cap, a)
    )


def test_targets_in_a_trench_are_reachable(ours):
    assert push_to_free(ours, *LOW_TRENCH, ours.route_radius) == pytest.approx(LOW_TRENCH)
    assert cost(ours, (2.0, 2.0), LOW_TRENCH) < 1e8
    assert cost(ours, (8.0, 2.0), LOW_TRENCH) < 1e8
    before = load_field(PLAN, half=None, zones=False).arrays
    x, y = push_to_free(before, 4.6, 7.44, before.route_radius)
    assert not (4.0287 <= x <= 5.2225 and y > 6.8056)


def test_fields_without_passages_or_bumps_are_unchanged():
    a = load_field(DEFAULT_FIELD).arrays
    b = load_field(DEFAULT_FIELD, half=None, bump_mps=1.5, zones=False).arrays
    for name in ("nav", "nav_d", "grown_h", "grown_n"):
        np.testing.assert_array_equal(getattr(a, name), getattr(b, name))
    assert len(a.lane) == 0 and len(a.zone_n) == 0
    assert leg_cost(a, 1.0, 2.0, 4.0, 6.0) == 5.0


def test_best_time_slows_for_corners_and_bumps(crossing):
    straight = best_time(crossing, np.array([[6.0, 1.0], [10.0, 1.0]]), 4.0, 6.0, 0.0)
    assert straight == pytest.approx(2 * 4.0 / 6.0 + (4.0 - 4.0**2 / 6.0) / 4.0, rel=0.01)
    bent = best_time(crossing, np.array([[6.0, 1.0], [8.0, 1.0], [8.0, 3.0]]), 4.0, 6.0, 0.0)
    assert bent > straight + 0.2
    over = np.array([[3.5, 2.5], [5.8, 2.5]])
    assert best_time(crossing, over, 4.0, 6.0, 1.5) > best_time(crossing, over, 4.0, 6.0, 0.0)


def world_with(F, x, y, vx, other=False):
    S = np.zeros(2, ak.WORLD)
    i = 1 if other else 0
    S["x"][0, i], S["y"][0, i], S["vx"][0, i], S["half"][0, i] = x, y, vx, OUR_HALF
    return S, i


def test_our_robot_high_centres_on_a_bump(ours):
    S, i = world_with(ours, 4.062 - OUR_HALF + 0.12, 2.5, 1.0)
    ak._on_bumps(S[0], ours, i)
    assert S["stuck"][0, i] == 1 and S["vx"][0, i] == 0.0
    for _ in range(int(ak.BUMP_STUCK_S / 0.02) - 1):
        S["vx"][0, i] = 1.0
        ak._on_bumps(S[0], ours, i)
        assert S["vx"][0, i] == 0.0
    S["vx"][0, i] = 1.0
    ak._on_bumps(S[0], ours, i)
    ak._on_bumps(S[0], ours, i)
    assert S["vx"][0, i] == 0.0, "freed, it may back off the bump but not drive on"
    S["vx"][0, i] = -1.0
    ak._on_bumps(S[0], ours, i)
    assert S["vx"][0, i] == -1.0
    assert S["stuck"][0, i] == 1


def test_other_robots_cross_bumps_at_their_speed(ours):
    S, i = world_with(ours, 4.6, 2.5, 3.0, other=True)
    ak._on_bumps(S[0], ours, i)
    assert math.hypot(S["vx"][0, i], S["vy"][0, i]) == pytest.approx(ours.other_mps)
    assert S["stuck"][0, i] == 0
