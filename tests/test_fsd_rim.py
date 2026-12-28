"""Self-driving on the 2026 field with its official sizes: shots have to clear the hub's rim, the
bump has a sharp crest and the depot has bars."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest
from test_fsd_rules import SIDES, at, ours

from pwrdrive.config.models import Config, RobotEntry
from pwrdrive.core import aiming
from pwrdrive.fsd.crest import PERCHED_TICKS
from pwrdrive.fsd.goals import Plan
from pwrdrive.fsd.pilot import Pilot

pytestmark = [pytest.mark.build("box"), pytest.mark.field("2026_v2")]


@pytest.fixture(params=SIDES)
def rig(request):
    rig = at(request.param, 32.0, False)
    rig.side = request.param
    return rig


def goes_in(pilot, x, y, vx=0.0, vy=0.0) -> bool:
    pose = x, y, pilot._z, 0.0
    return aiming.shot(pilot.config, pose, (vx, vy, 0.0), pilot._hub, robot=0).ok


def test_the_nearest_place_to_score_from_is_where_the_shooter_says(rig):
    pilot, rim = rig.pilot, rig.pilot.goals.rim
    (hx, hy), out = rim.hub, 1.0 if rig.side == "red" else -1.0
    for across, near in ((0.0, rim.standing), (1.6, rim.passing)):
        assert goes_in(pilot, hx + out * (near + 0.05), hy, 0.0, across), across
        assert not goes_in(pilot, hx + out * (near - 0.05), hy, 0.0, across), across


def test_every_spot_to_score_from_clears_the_rim(rig):
    pilot = rig.pilot
    for x, y in pilot.goals.spots:
        assert goes_in(pilot, x, y) and pilot.goals.may_launch(x, y, 0.0), (x, y)


def test_a_ball_is_fetched_only_where_it_can_be_scored(rig):
    goals, start = rig.pilot.goals, ours(rig.side, 1.2, 2.2)[:2]
    here = rig.pilot.field.distances(*start)
    for depth, fetched in ((3.2, False), (1.9, True)):
        x, y, _ = ours(rig.side, depth, 3.2)
        state = SimpleNamespace(fuel_state=np.zeros(1), fuel_pos=np.array([[x, y, 0.075]]),
                                fuel_vel=np.zeros((1, 3)))  # fmt: skip
        goal = goals.pickup(start, None, state, np.zeros((0, 4)), here, Plan.SCORE, False)
        assert (goal is not None) == fetched, depth


@pytest.mark.parametrize("lean", (-0.03, 0.03))
def test_astride_the_crest_it_leaves_the_way_it_leans(rig, lean):
    crest = 4.6256
    rig.place(*ours(rig.side, crest + lean, 5.6, 0.0), 0.0, 0.0)
    rig.pilot.go_to(*ours(rig.side, crest - math.copysign(2.6, lean), 5.6)[:2])
    for _ in range(400):
        rig.step()
        x = ours(rig.side, *rig.state.robot_pose[0])[0]
        if abs(x - crest) > 0.9:
            assert (x > crest) == (lean > 0.0)
            return
    pytest.fail(f"still on the bump, at {x:.2f}")


@pytest.mark.parametrize("lean", (-0.03, 0.03))
def test_a_robot_in_the_way_does_not_turn_it_back_onto_the_crest(rig, lean):
    x, y, _ = ours(rig.side, 4.6256 + lean, 5.6)
    down = math.copysign(1.0, x - ours(rig.side, 4.6256, 5.6)[0])
    there = np.array([[x + 1.2 * down, y, 0.0, 0.0, 0.0]])
    rig.pilot.crest.perched = PERCHED_TICKS
    assert rig.pilot._off_bump(x, y, 0.0, there) == down


def with_another(side: str, x: float):
    them = RobotEntry(name="them", alliance="red" if side == "blue" else "blue", control="human",
                      start_pose=ours(side, x, 5.6))  # fmt: skip
    rig = at(side, 32.0, False, others=(them,))
    rig.side = side
    return rig


@pytest.mark.parametrize("side", SIDES)
def test_stopped_on_a_slope_it_turns_back_from_a_robot_below(side):
    rig = with_another(side, 4.6256 + 1.45)
    rig.place(*ours(side, 4.6256 + 0.4, 5.6, math.pi), 0.0, 0.0)
    goal = ours(side, 2.2, 5.6)[:2]
    rig.pilot.go_to(*goal)
    before = rig.state.robot_pose[1, :2].copy()
    for _ in range(300):
        rig.step()
        if math.dist(rig.state.robot_pose[0, :2], goal) < 0.6:
            break
    else:
        pytest.fail(f"not there after 6 s, at {rig.state.robot_pose[0]}")
    assert math.dist(rig.state.robot_pose[1, :2], before) < 0.5


LIMITS = ((0.0, 0.137), (math.pi / 8, 0.246), (math.pi / 4, 0.277), (math.pi, 0.137))


@pytest.mark.parametrize("yaw, limit", LIMITS)
def test_only_near_the_crest_does_a_robot_at_rest_hang(rig, yaw, limit):
    pilot = rig.pilot
    for lean in (-1.0, 1.0):
        for off, hangs in ((limit - 0.01, True), (limit + 0.01, False)):
            x, y, heading = ours(rig.side, 4.6256 + lean * off, 5.6, yaw)
            pilot.crest.reset()
            for _ in range(PERCHED_TICKS):
                hung = pilot.crest.hangs(x, y, heading, 0.0)
            assert hung == hangs, (lean, off)


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("lean", (-1.0, 1.0))
@pytest.mark.parametrize("yaw, limit", LIMITS)
def test_once_leaving_the_crest_it_goes_on_past_the_limit(side, yaw, limit, lean):
    crest = 4.6256
    rig = with_another(side, crest + lean * 1.6)
    x, y, heading = ours(rig.side, crest + lean * (limit - 0.01), 5.6, yaw)
    rig.place(x, y, heading, 0.0, 0.0)
    rig.pilot.go_to(*ours(rig.side, crest - lean * 2.6, 5.6)[:2])
    rig.pilot.crest.perched = PERCHED_TICKS
    farthest = 0.0
    for _ in range(150):
        rig.step()
        off = lean * (ours(rig.side, *rig.state.robot_pose[0])[0] - crest)
        assert off > farthest - 0.05, "turned back uphill"
        farthest = max(farthest, off)
        if off > 0.6:
            return
    pytest.fail(f"still on the bump, {farthest:.2f} m off its crest")


def test_whether_a_crest_is_sharp_is_told_from_its_width(rig, tmp_path):
    text = Config().field_file.with_name("rebuilt_2026_v2.toml").read_text()
    assert text.count("crest_x = 0.00816") == 4
    path = tmp_path / "wide.toml"
    path.write_text(text.replace("crest_x = 0.00816", "crest_x = 0.1"))
    wide = rig.pilot.config.model_copy(update={"field_file": path})
    assert rig.pilot.crest.sharp
    assert not Pilot(wide, rig.pilot.field).crest.sharp


@pytest.mark.parametrize("pose", ((0.89, 5.4, 1.52), (0.81, 5.68, -0.12), (0.67, 6.29, -1.09)))
def test_at_rest_in_the_depot_it_gets_out_over_the_bars(rig, pose):
    rig.place(*ours(rig.side, *pose), 0.0, 0.0)
    rig.pilot.go_to(*ours(rig.side, 2.6, 5.0)[:2])
    for _ in range(200):
        rig.step()
        if ours(rig.side, *rig.state.robot_pose[0])[0] > 1.35:
            return
    pytest.fail(f"still in the depot, at {rig.state.robot_pose[0]}")


def test_no_route_leads_between_the_posts_of_the_tower_and_the_wall(rig):
    field = rig.pilot.field
    a, b = (ours(rig.side, 0.55, y)[:2] for y in (5.0, 2.4))
    route = field.descend(field.distances(*b), *a)
    beside = route[np.abs(route[:, 1] - ours(rig.side, 0.0, 3.7455)[1]) < 0.4]
    depth = beside[:, 0] if rig.side == "blue" else field.length - beside[:, 0]
    assert len(depth) and depth.min() > 1.4


@pytest.mark.parametrize("pose", ((0.53, 4.36, -1.42), (0.53, 3.3, 1.65), (0.55, 3.9, -1.5)))
def test_wedged_behind_the_posts_of_the_tower_it_gets_out(rig, pose):
    rig.place(*ours(rig.side, *pose), 0.0, 0.0)
    rig.pilot.go_to(*ours(rig.side, 2.6, 3.7)[:2])
    for _ in range(300):
        rig.step()
        if ours(rig.side, *rig.state.robot_pose[0])[0] > 1.4:
            return
    pytest.fail(f"still behind the tower, at {rig.state.robot_pose[0]}")
