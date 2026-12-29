"""Self-driving by the game manual: where it launches at the hub from (G407), when the hub pays
(section 6.4.1, tables 6-2 and 6-3, and the 3 s of section 6.5), and passes to its own side."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest

from pwrdrive.config.models import Config, RobotEntry, ShootingConfig, ShotPolicy
from pwrdrive.core import ballistics, passing
from pwrdrive.core.intake import PathState
from pwrdrive.core.match import AUTO_DURATION, PAUSE_DURATION, MatchFSM
from pwrdrive.core.model import load_field
from pwrdrive.core.scoring import Alliance
from pwrdrive.core.shooting import ShotEvent
from pwrdrive.core.sim import Controls, Sim
from pwrdrive.fsd import shifts
from pwrdrive.fsd.field_map import HALF
from pwrdrive.fsd.goals import Plan, fastest_shot
from pwrdrive.fsd.rig import Rig, mirrored
from pwrdrive.fsd.shown import overlay
from pwrdrive.record import ParquetRecorder, SessionReader

SIDES = ("blue", "red")
LENGTH, WIDTH = 16.541, 8.069
LINE = load_field(Config().field_file).alliance_zone("blue")[2]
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
def test_engaged_outside_it_passes_or_goes_home_but_never_shoots_from_there(rig, start):
    rig.pilot.disengage()
    rig.state = rig.sim.reset(3)
    rig.sim.start_match()
    rig.place(*ours(rig.side, *start), 0.0, 0.0)
    assert rig.pilot.engage(rig.state) == ""
    fired = list(shots(rig, 14.0))
    assert len(fired) >= 3
    for pose, at_hub, e in fired:
        assert at_hub or not e.data[2]
        assert not at_hub or reaches(rig.side, pose)[1] < LINE


def no_jams(config: Config) -> Config:
    never = {"jam_intake_rate": 0.0, "jam_end_rate": 0.0, "jam_shover_rate": 0.0}
    return config.model_copy(update={
        "mechanism": config.mechanism.model_copy(update=never),
        "intake": config.intake.model_copy(update={"jam_slow_extra": 0.0}),
    })  # fmt: skip


def at(side: str, elapsed: float, off_first: bool, seed: int = 5, others: tuple = ()) -> Rig:
    """A match that has got to `elapsed`, with our hub the one that is off in SHIFT 1 or not."""
    config = no_jams(alone(side))
    rig = Rig(seed, config.model_copy(update={"robots": (*config.robots, *others)}))
    fsm = rig.sim._fsm
    fsm.game_data, fsm.game_data_latched = "RB"[(side == "blue") == off_first], True
    pause = PAUSE_DURATION if elapsed > AUTO_DURATION else 0.0
    rig.sim._match_start_tick -= round((elapsed + pause) * 50)
    rig.step()
    assert rig.pilot.engage(rig.state) == ""
    return rig


class Seen:
    """What went through the robot: when each ball was taken in, launched at the hub and counted."""

    def __init__(self, rig: Rig, seconds: float):
        self.taken, self.launched, self.counted, self.wasted = [], [], [], []
        self.missed = []
        self.elsewhere, self.inside = [], []
        self.said = ""
        for _ in range(round(seconds * 50)):
            before = rig.state
            rig.step()
            now, pose = float(rig.state.match.elapsed), before.robot_pose[0]
            near, far = reaches(rig.side, pose)
            home = near < LINE
            if rig.pilot.engaged:
                self.said = rig.pilot.doing(rig.state)[0]
            self.inside.append((now, home, int(rig.state.robot_hopper[0]), far < LINE))
            for e in rig.sim.last_events:
                kind = getattr(e, "kind", "")
                if kind == "CAPTURE":
                    self.taken.append((now, home))
                elif kind == "FIRED":
                    fl = rig.sim._shooting._flights[-1]
                    hub = rig.pilot.hub_xy
                    if ballistics.opening_pass(fl.p0, fl.v0, hub, 1.8288, 1.2)[0]:
                        assert reaches(rig.side, pose)[1] < LINE
                        self.launched.append(now)
                    else:
                        self.elsewhere.append(now)
                elif kind == "ARRIVAL":
                    (self.counted if e.data[2] else self.wasted).append(now)
                elif kind == "MISSED":
                    self.wasted.append(now)
                    self.missed.append(now)


def played(side: str, *args, seconds: float) -> Seen:
    rig = at(side, *args)
    rig.side = side
    return Seen(rig, seconds)


@pytest.mark.parametrize("side", SIDES)
def test_the_first_balls_are_launched_before_the_hub_comes_on_and_count_just_after(side):
    seen = played(side, 44.0, True, seconds=16.0)
    assert any(t < 55.0 for t in seen.launched)
    assert sum(55.0 <= t < 58.0 for t in seen.counted) >= 2
    assert not seen.wasted


@pytest.mark.parametrize("side", SIDES)
def test_it_shoots_until_the_grace_period_ends_and_is_empty_by_then(side):
    rig = at(side, 50.0, False)
    rig.side = side
    sim = rig.sim
    spots = [(d, y) for d in np.arange(1.6, 3.3, 0.5) for y in np.arange(1.0, 7.1, 0.5)]
    for ball, spot in zip(np.flatnonzero(rig.state.fuel_state == 0), spots, strict=False):
        q, v = sim.fuel.qpos_slice(ball), sim.fuel.dof_slice(ball)
        sim._data.qpos[q.start : q.start + 3] = *ours(side, *spot)[:2], 0.075
        sim._data.qvel[v] = 0.0
    seen = Seen(rig, 9.0)
    assert sum(t > 55.0 for t in seen.counted) >= 2 and seen.wasted == seen.missed
    assert len(seen.missed) <= 1
    assert all(n == 0 for t, _, n, whole in seen.inside if whole and t > 58.0)


@pytest.mark.parametrize("side", SIDES)
def test_nothing_is_inside_when_the_match_ends(side):
    seen = played(side, 150.0, True, seconds=9.9)
    assert seen.counted and not seen.wasted
    assert max(t for t, _ in seen.taken) < 160.0 - Config().feed_times(0)[0]
    assert seen.said.startswith(("Scoring", "Shooting the last balls", "Too late"))
    assert seen.inside[-1][2] == 0


@pytest.mark.parametrize("side", SIDES)
def test_it_leaves_our_zone_only_once_it_is_empty(side, monkeypatch):
    rig = at(side, 32.0, False)
    rig.side = side
    monkeypatch.setattr(rig.pilot.goals, "stock", lambda state, avoid=(): 0)
    assert rig.state.robot_hopper[0] == 3
    seen = Seen(rig, 12.0)
    left = [t for t, home, _, _ in seen.inside if not home]
    assert left and next(n for t, _, n, _ in seen.inside if t == left[0]) == 0
    assert len([t for t in seen.launched if t < left[0]]) >= 3 and not seen.wasted


@pytest.mark.parametrize("speed", (1.0, 1.6, 2.4))
@pytest.mark.parametrize("lane, y", (("trench", 0.64), ("bump", 2.5)))
@pytest.mark.parametrize("side", SIDES)
def test_a_ball_taken_in_just_inside_the_line_is_not_shot_at_the_hub_from_outside(
    side, lane, y, speed
):
    rig = at(side, 32.0, False)
    rig.place(*ours(side, 3.0, y), 0.0, 0.0)
    sim, own = rig.sim, rig.pilot.drive
    ball = int(np.flatnonzero(rig.state.fuel_state == 0)[0])
    q, v = sim.fuel.qpos_slice(ball), sim.fuel.dof_slice(ball)
    at_x = 4.7 if lane == "trench" else 3.7
    sim._data.qpos[q.start : q.start + 3] = *ours(side, at_x, y)[:2], 0.075
    sim._data.qvel[v] = 0.0
    out = speed if side == "blue" else -speed

    def driven_out(state):
        d = own(state)
        d.vx, d.vy, d.omega = out, 0.0, 0.0
        d.intake = d.shoot = state.fuel_state[ball] == 0 and state.tick < rig.start + 100
        return d

    rig.start, rig.pilot.drive = rig.state.tick, driven_out
    outside, launched, taken_inside = [], 0, False
    for _ in range(200):
        pose = rig.state.robot_pose[0].copy()
        rig.step()
        for e in rig.sim.last_events:
            kind = getattr(e, "kind", "")
            if kind == "CAPTURE" and e.data[0] == ball:
                taken_inside = reaches(side, pose)[0] < LINE
            elif kind == "FIRED":
                fl, launched = sim._shooting._flights[-1], launched + 1
                at_hub = ballistics.opening_pass(fl.p0, fl.v0, rig.pilot.hub_xy, 1.8288, 1.2)[0]
                assert not at_hub or reaches(side, pose)[1] < LINE
                if reaches(side, pose)[0] > LINE:
                    outside.append(e.data[0])
    assert launched >= 3
    if lane == "trench":  # on the bump the ball is gone before the robot is off it
        assert taken_inside and ball in outside


@pytest.mark.parametrize("side", SIDES)
def test_a_ball_still_inside_when_the_hub_stops_counting_goes_to_our_side(side):
    rig = at(side, 58.5, False)
    rig.side = side
    rig.place(*ours(side, 1.6, 5.6), 0.0, 0.0)
    down: list = []
    fired = list(shots(rig, 6.0, down))
    assert len(fired) >= 3 and not any(at_hub for _, at_hub, _ in fired)
    assert len(down) >= 3 and all(ours(side, x, y)[0] < LINE for x, y in down)


def test_the_intake_runs_only_for_balls_that_will_be_launched_to_some_use(monkeypatch):
    rig = at("blue", 32.0, False)
    pilot = rig.pilot
    for spot, clock, use in (
        ((2.0, 4.0), 32.0, True),  # at home, hub on
        ((2.0, 4.0), 57.0, False),  # at home, counted too late
        ((2.0, 4.0), 74.0, False),  # at home, counted too early
        ((2.0, 4.0), 77.5, True),  # at home, in the hub just after it comes on
        ((3.9, 4.0), 32.0, False),  # across the line
        ((8.0, 1.5), 60.0, True),  # outside, a pass
        ((6.2, 4.0), 60.0, False),  # outside, the hub in the way
        ((8.0, 1.5), 32.0, True),
        ((8.0, 1.5), 155.0, False),  # nobody gets to shoot that one any more
        ((2.0, 4.0), 159.0, False),
    ):
        monkeypatch.setattr(pilot, "_ahead", lambda after, spot=spot: spot)
        state = SimpleNamespace(match=told(clock, RED))
        assert pilot._useful(state, 2.2) == use, (spot, clock)


def test_what_the_shooter_can_do_decides_where_balls_are_taken_in(monkeypatch):
    pilot = at("blue", 32.0, False).pilot
    hub = pilot.hub_xy
    state = SimpleNamespace(match=told(32.0, RED))
    monkeypatch.setattr(pilot, "_ahead", lambda after: (2.0 + after, 4.0))
    assert not pilot._useful(state, 1.0)  # too close to the hub by then
    monkeypatch.setattr(pilot, "_ahead", lambda after: (3.0 - after, 4.0))
    assert pilot._useful(state, 1.0)

    def not_away(config, pose, way, top, to, passes, robot):
        return top, SimpleNamespace(ok=np.dot(way, np.subtract(hub, pose[:2])) > 0.0, flight=1.0)

    monkeypatch.setattr("pwrdrive.fsd.pilot.fastest_shot", not_away)
    assert not pilot._useful(state, 1.0)


def test_it_slows_down_for_a_shot_only_where_the_ball_would_not_go_in():
    pilot = at("blue", 32.0, False).pilot
    x, y = pilot.hub_xy
    near = 2.2 if pilot.goals.rim is None else 2.8
    for off, way, top, least, most in (
        (near, (1.0, 0.0), 2.4, 0.3, 1.5),
        (2.2, (0.0, 1.0), 2.4, 2.4, 2.4),
        (2.2, (-1.0, 0.0), 2.4, 2.4, 2.4),
        (4.0, (1.0, 0.0), 2.4, 2.4, 2.4),
    ):
        speed, shot = fastest_shot(pilot.config, (x - off, y, 0.25, 0.0), way, top, pilot._hub)
        assert shot.ok and least <= speed <= most, (off, way)
    assert not fastest_shot(pilot.config, (x - 1.0, y, 0.25, 0.0), (1.0, 0.0), 2.4, pilot._hub)[
        1
    ].ok


@pytest.mark.parametrize("side", SIDES)
def test_it_shoots_at_the_speed_it_drives_at(side):
    rig = at(side, 32.0, False)
    rig.side = side
    speeds, own = [], rig.step

    def step():
        speed = float(np.hypot(*rig.state.robot_vel[0, :2]))
        own()
        if any(getattr(e, "kind", "") == "FIRED" for e in rig.sim.last_events):
            speeds.append(speed)

    rig.step = step
    seen = Seen(rig, 26.0)
    assert len(seen.counted) >= 10 and len(seen.missed) <= 1 and seen.wasted == seen.missed
    assert max(speeds) > 1.5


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
    for _, at_hub, _ in fired:
        assert not at_hub
    m = rig.state.match
    assert len(fired) >= 3 and len(down) >= 3
    assert sum(ours(side, x, y)[0] < LINE for x, y in down) >= 0.8 * len(down)
    assert not m.foul_points.any() and not m.match_points.any()


@pytest.mark.parametrize("side", SIDES)
def test_with_the_hub_off_a_ball_let_go_comes_down_on_the_field(side, hub_off):
    rig = Rig(5, alone(side))
    gun, rpm = passing.gun_of(rig.config, 0), 2500.0
    rig.pilot.engage(rig.state)
    still = ((3.8, 0.7), (3.8, 7.3), (2.4, 3.9), (3.2, 4.0), (13.2, 3.4), (14.5, 4.6))
    moving = ((3.8, 0.7, 0, 3), (3.8, 7.3, 0, -3), (14.5, 4.6, 0, 3), (6.6, 1.6, -3, 0))
    for x, y, *vel in (*((*at, 0, 0) for at in still), *moving):
        state = rig.state.copy()
        state.robot_pose[0] = ours(side, x, y)
        state.robot_vel[0, :2] = vx, vy = np.multiply(vel, 1.0 if side == "blue" else -1.0)
        state.robot_flywheel_rpm[0] = rpm
        aim = rig.pilot.drive(state).aim
        assert rig.pilot.engaged
        x, y = state.robot_pose[0, :2]
        plain = rig.pilot.goals.pass_aim(x, y)
        before, after = (passing.comes_down(gun, x, y, vx, vy, rpm, *to) for to in (plain, aim))
        assert not (0.0 < before[0] < LENGTH and 0.0 < before[1] < WIDTH), (x, y, before)
        assert 0.6 < after[0] < LENGTH - 0.6 and 0.6 < after[1] < WIDTH - 0.6, (x, y, after)


def test_with_another_shooter_a_pass_keeps_its_aim(hub_off):
    config = alone("blue")
    other = config.our_shooter.model_copy(update={"enabled": False})
    rig = Rig(5, config.model_copy(update={"our_shooter": other}))
    rig.place(*ours("blue", 3.8, 0.7), 0.0, 0.0)
    rig.pilot.engage(rig.state)
    x, y = rig.state.robot_pose[0, :2]
    assert rig.pilot.drive(rig.state).aim == rig.pilot.goals.pass_aim(x, y)


@pytest.mark.parametrize("side", SIDES)
def test_with_the_hub_about_to_come_on_it_waits_at_home_with_nothing_inside(side, monkeypatch):
    monkeypatch.setattr(shifts, "hub", lambda match, side: shifts.Hub(False, 7.0))
    monkeypatch.setattr(shifts, "pays", lambda match, side, after: False)
    rig = Rig(5, no_jams(alone(side)))
    rig.side = side
    rig.pilot.engage(rig.state)
    seen = Seen(rig, 8.0)
    assert not seen.launched and not seen.taken and len(seen.elsewhere) == 3
    assert all(home for _, home, _, _ in seen.inside) and seen.inside[-1][2] == 0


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
    assert reader.controls_at(5).aim is None
    assert reader.controls_at(100).aim.tolist() == [[2.0, 7.0]]
    again = Sim(config)
    again.reset(9)
    again.start_match()
    for was, controls in zip(states, reader.iter_controls(), strict=True):
        now = again.step(controls)
        assert np.array_equal(now.fuel_pos, was.fuel_pos)
    assert states[-1].robot_hopper[0] < 3


def test_a_robot_given_a_point_to_aim_at_fires_only_when_told():
    config = alone("blue")
    storing = config.robots[0].model_copy(update={"stores_balls": True})
    rig = Rig(7, config.model_copy(update={"robots": (storing,)}))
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


@pytest.mark.parametrize("side", SIDES)
def test_a_jam_does_not_keep_it_at_home_while_the_hub_is_off(side):
    rig = at(side, 27.0, True)
    rig.place(*ours(side, 0.8, 6.43, math.pi), 0.0, 0.0)
    rig.pilot._may_fire = lambda state: False
    intake = rig.sim._intake
    for ball in rig.sim.fuel.hoppers[0]:
        intake._s[ball], intake._path_state[ball] = -0.12, PathState.JAMMED_INTAKE
    for _ in range(13 * 50):
        rig.step()
    assert reaches(side, rig.state.robot_pose[0])[0] > LINE


def test_home_and_empty_it_no_longer_says_that_it_passes(rig):
    pilot, tick = rig.pilot, int(rig.state.tick)
    pilot._last_pass, pilot._last_score, pilot._held = tick, tick - 500, 0
    pilot.plan = Plan.SCORE
    assert not pilot.doing(rig.state)[0].startswith("Passing")
    pilot.plan = Plan.PASS
    assert pilot.doing(rig.state)[0].startswith("Passing")


@pytest.mark.parametrize("side", SIDES)
def test_it_stops_saying_scoring_the_moment_shots_stop_counting(side):
    for elapsed, scoring in ((32.5, True), (33.5, False)):
        rig = at(side, elapsed, True)
        pilot, tick = rig.pilot, int(rig.state.tick)
        pilot._last_score, pilot._last_pass, pilot.plan = tick, tick - 500, Plan.SCORE
        assert (pilot.doing(rig.state)[0] == "Scoring") == scoring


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
    x = rig.state.fuel_pos[(rig.state.fuel_state == 0) & (rig.state.fuel_pos[:, 2] < 0.3), 0]
    ours_ = int(((x if rig.side == "blue" else LENGTH - x) < LINE).sum())
    count, through = (int(word.split()[0]) for word in shown["fsd_detail"][0].split(", "))
    assert abs(count - ours_) <= 1 and through == rig.state.robot_hopper[0]
    x0, _, x1, _, on, _ = shown["fsd_hub"]
    assert on and x0 < rig.pilot.hub_xy[0] < x1
    assert (shown["fsd_zone"][0] == 0.0) == (rig.side == "blue")


@pytest.mark.parametrize("side", SIDES)
def test_it_gets_off_a_bump_crest_that_its_intake_came_to_rest_on(side):
    rig = at(side, 32.0, False)
    way = 1.0 if side == "blue" else -1.0
    rig.place(*ours(side, 4.9, 5.39, -1.57), -0.9 * way, -0.5 * way)
    for _ in range(200):
        rig.step()
        x = ours(side, *rig.state.robot_pose[0])[0]
        if abs(x - 4.62) > 1.0:
            return
    pytest.fail(f"still on the bump, at {x:.2f}")
