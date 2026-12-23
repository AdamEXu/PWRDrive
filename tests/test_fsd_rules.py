"""Self-driving by the game manual: where it launches at the hub from (G407), when the hub pays
(section 6.4.1, tables 6-2 and 6-3, and the 3 s of section 6.5), and passes to its own side."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest

from pwrdrive.config.models import Config, RobotEntry, ShootingConfig, ShotPolicy
from pwrdrive.core import ballistics
from pwrdrive.core.intake import PathState
from pwrdrive.core.match import MatchFSM
from pwrdrive.core.scoring import Alliance
from pwrdrive.core.shooting import ShotEvent
from pwrdrive.core.sim import Controls, Sim
from pwrdrive.fsd import shifts
from pwrdrive.fsd.field_map import HALF
from pwrdrive.fsd.rig import Rig, mirrored
from pwrdrive.fsd.shown import overlay
from pwrdrive.record import ParquetRecorder, SessionReader

SIDES = ("blue", "red")
LENGTH, WIDTH, LINE = 16.541, 8.069, 4.0033
RED, BLUE = 0, 1


def alone(side: str, **shooting) -> Config:
    """One robot and the shooter's defaults, under which a ready ball leaves by itself: what
    `pwrdrive run --fsd --config FILE` plays when FILE does not say otherwise."""
    config = Config(
        robots=(RobotEntry(name="us", alliance="blue", control="human",
                           start_pose=(2.4, 4.0345, 0.0)),),
        shooting=ShootingConfig(**shooting),
    )  # fmt: skip
    render = config.render.model_copy(update={"meshes": False})
    config = config.model_copy(update={"render": render})
    return mirrored(config) if side == "red" else config


def ours(side: str, x: float, y: float, yaw: float = 0.0) -> tuple[float, float, float]:
    """A pose given as blue sees it."""
    if side == "blue":
        return x, y, yaw
    return LENGTH - x, WIDTH - y, math.remainder(yaw + math.pi, math.tau)


def reaches(side: str, pose) -> tuple[float, float]:
    """The nearest and farthest the bumpers are from our wall."""
    x = pose[0] if side == "blue" else LENGTH - pose[0]
    reach = HALF * (abs(math.cos(pose[2])) + abs(math.sin(pose[2])))
    return x - reach, x + reach


def shots(rig: Rig, seconds: float, landed: list | None = None):
    """(pose the ball left from, whether it was aimed at our hub, event) for each launch.
    `landed` gets where each pass came down."""
    hub = rig.pilot.hub_xy
    for _ in range(round(seconds * 50)):
        pose = rig.state.robot_pose[0].copy()
        rig.step()
        for e in rig.sim.last_events:
            if isinstance(e, ShotEvent) and e.kind == "FIRED":
                fl = rig.sim._shooting._flights[-1]
                yield pose, ballistics.opening_pass(fl.p0, fl.v0, hub, 1.8288, 1.2)[0], e
            elif isinstance(e, ShotEvent) and e.kind == "PASSED" and landed is not None:
                landed.append(e.data[1:])


def told(elapsed: float, data: int, active=(True, True)):
    return SimpleNamespace(elapsed=elapsed, game_data=data, hub_active=active)


@pytest.mark.parametrize("side", (RED, BLUE))
@pytest.mark.parametrize("first_off", (RED, BLUE))
def test_the_shifts_are_those_of_table_6_3(side, first_off):
    off = [(30, 55), (80, 105)] if side == first_off else [(55, 80), (105, 130)]
    for t in np.arange(0.0, 160.0, 0.5):
        now = shifts.hub(told(t, first_off), side)
        assert now.on == (not any(a <= t < b for a, b in off))
        edges = [e for span in off for e in span if e > t] + [160.0]
        assert now.left == pytest.approx(min(edges) - t)
        assert shifts.pays(told(t, first_off), side, 0.0) == (
            not any(a + 3.0 < t < b for a, b in off)
        )
    assert shifts.pays(told(159.0, first_off), side, 2.0)
    assert not shifts.pays(told(159.0, first_off), side, 5.0)


def test_before_the_field_says_who_is_first_only_the_common_time_is_counted_on():
    assert shifts.hub(told(10.0, -1), BLUE) == shifts.Hub(True, 20.0)
    assert shifts.hub(told(24.0, -1), RED) == shifts.Hub(True, 6.0)


def test_without_game_data_the_lights_tell():
    assert shifts.hub(told(40.0, -1, (True, False)), BLUE) == shifts.Hub(False, 15.0)
    assert shifts.hub(told(40.0, -1, (True, False)), RED) == shifts.Hub(True, 15.0)
    assert shifts.hub(told(60.0, -1, (True, False)), BLUE) == shifts.Hub(False, 20.0)


@pytest.mark.parametrize("seed", range(4))
def test_the_simulator_runs_the_same_shifts(seed):
    fsm = MatchFSM(np.random.default_rng(seed))
    for tick in range(0, 8000):
        fsm.update(tick)
        if tick % 25:
            continue
        data = {None: -1, "R": RED, "B": BLUE}[fsm.game_data]
        for side, alliance in ((RED, Alliance.RED), (BLUE, Alliance.BLUE)):
            assert shifts.hub(told(fsm.t, data), side).on == fsm._hub_active[alliance]


@pytest.fixture(scope="module", params=SIDES)
def rig(request):
    rig = Rig(3, alone(request.param))
    rig.side = request.param
    return rig


def test_our_zone_is_told_from_the_bumpers_on_either_side_of_the_field(rig):
    goals, side = rig.pilot.goals, rig.side
    for yaw in (0.0, 0.4, math.pi / 4, 2.0):
        reach = HALF * (abs(math.cos(yaw)) + abs(math.sin(yaw)))
        for depth, may, some in (
            (LINE - reach - 0.12, True, True),
            (LINE - reach + 0.02, False, True),
            (LINE, False, True),
            (LINE + reach + 0.02, False, False),
            (8.0, False, False),
            (LENGTH - 2.0, False, False),
        ):
            x, y, turned = ours(side, depth, 4.0, yaw)
            assert goals.may_launch(x, y, turned) == may, (depth, yaw)
            assert goals.bumpers_in_zone(x, turned) == some, (depth, yaw)


@pytest.mark.parametrize("start", ((8.0, 1.5), (5.9, 6.2), (3.99, 0.64)))
def test_a_loaded_robot_engaged_outside_shoots_only_once_all_of_it_is_home(rig, start):
    rig.pilot.disengage()
    rig.state = rig.sim.reset(3)
    rig.sim.start_match()
    rig.place(*ours(rig.side, *start), 0.0, 0.0)
    assert rig.pilot.engage(rig.state) == ""
    fired = list(shots(rig, 14.0))
    assert len(fired) >= 3
    for pose, at_hub, e in fired:
        assert at_hub and e.data[2]
        assert reaches(rig.side, pose)[1] < LINE


@pytest.fixture
def hub_off(monkeypatch):
    monkeypatch.setattr(shifts, "hub", lambda match, side: shifts.Hub(False, 20.0))
    monkeypatch.setattr(shifts, "pays", lambda match, side, after: False)


@pytest.mark.parametrize("side", SIDES)
def test_with_the_hub_off_balls_are_passed_home_past_the_hub_without_a_foul(side, hub_off):
    rig = Rig(5, alone(side, policy=ShotPolicy.MISS_EJECT))
    rig.place(*ours(side, 6.6, 1.6), 0.0, 0.0)
    rig.pilot.engage(rig.state)
    down: list = []
    fired = list(shots(rig, 14.0, down))
    for pose, at_hub, _ in fired:
        assert not at_hub and reaches(side, pose)[0] > LINE
    m = rig.state.match
    assert len(fired) >= 3 and len(down) >= 3
    assert all(ours(side, x, y)[0] < LINE for x, y in down)
    assert not m.foul_points.any() and not m.match_points.any()


@pytest.mark.parametrize("side", SIDES)
def test_a_loaded_robot_at_home_waits_there_when_the_hub_is_about_to_come_on(side, monkeypatch):
    monkeypatch.setattr(shifts, "hub", lambda match, side: shifts.Hub(False, 6.0))
    monkeypatch.setattr(shifts, "pays", lambda match, side, after: False)
    rig = Rig(5, alone(side))
    rig.pilot.engage(rig.state)
    for _ in range(200):
        rig.step()
        assert reaches(side, rig.state.robot_pose[0])[1] < LINE + 0.1
    assert rig.state.robot_hopper[0] >= 3


@pytest.mark.parametrize("side", SIDES)
def test_with_the_hub_off_nothing_is_launched_from_home(side, hub_off):
    rig = Rig(6, alone(side))
    rig.pilot.engage(rig.state)
    for pose, at_hub, _ in shots(rig, 6.0):
        assert not at_hub and reaches(side, pose)[0] > LINE


def test_a_recording_keeps_where_the_turret_was_pointed(tmp_path):
    config = alone("blue")
    sim = Sim(config)
    kept = ParquetRecorder(config, tmp_path / "s.parquet")
    states, state = [], sim.reset(9)
    sim.start_match()
    for tick in range(130):
        controls = Controls.zeros(1)
        if tick >= 20:
            controls.aim = np.array([[2.0, 7.0]])
            controls.shoot[:] = tick > 60
        state = sim.step(controls)
        kept.record(tick, state, controls, list(sim.last_events))
        states.append(state)
    kept.close()
    reader = SessionReader(tmp_path / "s.parquet")
    assert np.isnan(reader.controls_at(5).aim).all()
    assert reader.controls_at(100).aim.tolist() == [[2.0, 7.0]]
    again = Sim(config)
    again.reset(9)
    again.start_match()
    for was, controls in zip(states, reader.iter_controls(), strict=True):
        now = again.step(controls)
        assert np.array_equal(now.fuel_pos, was.fuel_pos)
    assert states[-1].robot_hopper[0] < 3


def test_a_robot_given_a_point_to_aim_at_fires_only_when_told():
    rig = Rig(7, alone("blue"))
    rig.pilot.engage(rig.state)
    rig.pilot._may_fire = lambda state: False
    assert not list(shots(rig, 4.0)) and rig.state.robot_hopper[0] >= 3


def test_a_ball_stuck_in_the_mouth_behind_a_jam_is_spat_out():
    rig = Rig(8, alone("blue"))
    intake = rig.sim._intake
    rig.sim.step(Controls.zeros(1))
    front, middle, last = rig.sim.fuel.hoppers[0]
    for ball, s, stuck in ((front, 0.749, PathState.JAMMED_END), (middle, 0.599, PathState.MOVING),
                           (last, -0.106, PathState.JAMMED_INTAKE)):  # fmt: skip
        intake._s[ball], intake._path_state[ball] = s, stuck
    rig.state = rig.sim.state()
    rig.pilot.engage(rig.state)
    assert len(list(shots(rig, 20.0))) >= 3


def test_the_window_says_whose_hub_it_is_and_why_the_robot_does_what_it_does(rig):
    rig.pilot.disengage()
    assert overlay(rig.pilot, rig.state) == {}
    rig.state = rig.sim.reset(3)
    rig.sim.start_match()
    rig.pilot.engage(rig.state)
    for _ in range(25):
        rig.step()
    shown, name = overlay(rig.pilot, rig.state), rig.side.upper()
    left = math.ceil(30.0 - rig.state.match.elapsed)
    assert shown["fsd_status"].endswith(f": hub on, {left} s left")
    assert shown["fsd_detail"][1] == f"our hub ({name}) ON, {left} s left"
    assert shown["fsd_detail"][2].startswith(name)
    x0, _, x1, _, on, _ = shown["fsd_hub"]
    assert on and x0 < rig.pilot.hub_xy[0] < x1
    assert (shown["fsd_zone"][0] == 0.0) == (rig.side == "blue")
