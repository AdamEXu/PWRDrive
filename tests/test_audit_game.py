from __future__ import annotations

import dataclasses
import math
import os
import subprocess
import sys
from pathlib import Path

import mujoco
import numpy as np
import pytest

from pwrdrive.config.models import (
    Config,
    DomainRandomization,
    FuelConfig,
    MatchConfig,
    ObservationConfig,
    OurIntakeConfig,
    RobotEntry,
    ShooterConfig,
    ShootingConfig,
)
from pwrdrive.core.fuel import FuelState
from pwrdrive.core.match import EventType
from pwrdrive.core.shooter import ShooterSystem
from pwrdrive.core.sim import (
    WRIST_CMD_BOTTOM,
    WRIST_CMD_MIDDLE,
    Controls,
    Sim,
)

pytestmark = pytest.mark.filterwarnings("ignore:.*ALLIANCE ZONE")
box = pytest.mark.build("box")

UP = math.pi / 2
TICK = 0.02
CENTRE = (8.2705, 4.0345)
OLD_FIELD = Config().field_file.with_name("rebuilt_2026.toml")
MOUTH = 0.58
FEED_PER_TICK = 0.7487 / 110
NO_FUEL = FuelConfig(pool_size=0, depot_count=0, chute_count=0, preload=0)


def _loose(n: int, preload: int = 0) -> FuelConfig:
    return FuelConfig(pool_size=n, depot_count=0, chute_count=0, preload=preload)


class Dice:
    """Plays the intake's random stream from a list, so a stated chance is met to the digit."""

    def __init__(self, *rolls, then=0.99):
        self.rolls, self.then = list(rolls), then

    def random(self):
        return self.rolls.pop(0) if self.rolls else self.then

    def uniform(self, lo, hi):
        return (lo + hi) / 2.0


def _sim(*poses, fuel=NO_FUEL, seed=0, alliances=None, **sections) -> Sim:
    alliances = alliances or ["blue"] * len(poses)
    robots = tuple(
        RobotEntry(name=f"r{i}", alliance=a, start_pose=p, stores_balls=True)
        for i, (p, a) in enumerate(zip(poses, alliances, strict=True))
    )
    old = OurIntakeConfig(enabled=False)
    sim = Sim(Config(seed=0, fuel=fuel, robots=robots, our_intake=old, **sections))
    sim.reset(seed)
    return sim


def _controls(n=1, **flags) -> Controls:
    c = Controls.zeros(n)
    for name, value in flags.items():
        getattr(c, name)[:] = value
    return c


def _put(sim: Sim, ball: int, robot: int = 0, ahead: float = MOUTH, left: float = 0.0) -> None:
    x, y, yaw = sim.state().robot_pose[robot]
    c, s = math.cos(yaw), math.sin(yaw)
    q = sim.fuel.qpos_slice(ball)
    sim._data.qpos[q.start : q.start + 3] = (
        x + c * ahead - s * left,
        y + s * ahead + c * left,
        0.075,
    )
    sim._data.qvel[sim.fuel.dof_slice(ball)] = 0.0
    mujoco.mj_forward(sim.model, sim._data)


def _ball_seen_from(state, ball: int, robot: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """(position, velocity) of a ball as (ahead, left, up) of the robot."""
    yaw = state.robot_pose[robot, 2]
    c, s = math.cos(yaw), math.sin(yaw)
    turn = np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])
    at = state.fuel_pos[ball] - np.append(state.robot_pose[robot, :2], 0.0)
    return turn @ at, turn @ state.fuel_vel[ball]


def _kinds(sim: Sim) -> list[tuple[str, int]]:
    return [(e.kind, e.robot) for e in sim.last_events if hasattr(e, "kind")]


@box
def test_504_balls_are_staged_24_per_depot_24_per_chute_3_per_robot_and_the_rest_midfield():
    ends = ((2.4, 4.03, 0.0), (14.1, 4.03, math.pi))
    sim = _sim(*ends, fuel=FuelConfig(), alliances=["blue", "red"])
    s = sim.state()
    loose = s.fuel_state == FuelState.IN_PLAY
    x, y = s.fuel_pos[:, 0], s.fuel_pos[:, 1]

    def inside(cx, cy, half_x, half_y):
        return int((loose & (abs(x - cx) < half_x) & (abs(y - cy) < half_y)).sum())

    assert len(s.fuel_state) == 504
    assert inside(0.343, 5.965, 0.343, 0.534) == 24, "blue depot"
    assert inside(16.198, 2.104, 0.343, 0.534) == 24, "red depot"
    assert [len(c) for c in sim.fuel.chutes] == [24, 24], "blue and red chute"
    assert s.robot_hopper.tolist() == [3, 3]
    assert [int((s.fuel_owner == i).sum()) for i in (0, 1)] == [3, 3]
    assert inside(*CENTRE, 0.915, 2.617) == 402, "neutral box, 1.83 by 5.23 m"


@box
def test_the_neutral_pile_is_one_layer_over_the_whole_box():
    sim = _sim((2.4, 4.03, 0.0), fuel=FuelConfig())
    s = sim.state()
    pile = s.fuel_pos[(s.fuel_state == FuelState.IN_PLAY) & (abs(s.fuel_pos[:, 0] - 8.27) < 2.0)]
    assert len(pile) == 405
    span = np.ptp(pile[:, :2], axis=0)
    assert span == pytest.approx([1.67, 4.97], abs=0.03)
    assert pile[:, :2].mean(axis=0) == pytest.approx(CENTRE, abs=0.03)
    assert pile[:, 2].max() < 0.08, "a ball lies on top of the others"


@box
def test_the_seed_jitters_every_staged_ball_in_both_directions():
    still = FuelConfig(settle_time=0.0)

    def staged(seed):
        s = _sim((2.4, 4.03, 0.0), fuel=still, seed=seed, field_file=OLD_FIELD).state()
        return s.fuel_pos[s.fuel_state == FuelState.IN_PLAY][:, :2]

    one, again, two = staged(1), staged(1), staged(2)
    assert np.array_equal(one, again)
    for name, balls in {"depots": slice(0, 48), "neutral box": slice(48, None)}.items():
        moved = np.abs(two - one)[balls]
        assert (moved > 1e-5).mean(axis=0).min() > 0.95, f"balls without jitter: {name}"
        assert 0.006 < moved.max() <= 0.008, f"jitter of the {name} is not 4 mm each way"


@box
def test_the_session_starts_at_zero_after_0_4_seconds_of_settling():
    pop = {}
    for settle in (0.4, 0.0):
        fuel = FuelConfig() if settle else FuelConfig(settle_time=0.0)
        sim = _sim((2.4, 4.03, 0.0), fuel=fuel, field_file=OLD_FIELD)
        s = sim.state()
        assert (s.tick, s.sim_time, sim._data.time) == (0, 0.0, 0.0)
        s = sim.step(_controls())
        assert (s.tick, s.sim_time) == (1, 0.02)
        assert sim._data.time == pytest.approx(0.02)
        loose = s.fuel_state == FuelState.IN_PLAY
        pop[settle] = float(np.linalg.norm(s.fuel_vel[loose], axis=1).max())
    assert pop[0.4] < 0.2
    assert pop[0.0] > 1.0, "without settling the pile pops, so settling was at work"


def _ticks_to_capture(sim: Sim, limit: int = 30) -> int | None:
    c = _controls(intake_active=True)
    for t in range(1, limit + 1):
        if sim.step(c).robot_hopper[0]:
            return t
    return None


@box
@pytest.mark.parametrize(("roll", "taken_at"), [(0.349, 3), (0.351, None)])
def test_a_ball_in_the_mouth_is_taken_on_the_third_tick_at_a_chance_of_0_35(roll, taken_at):
    sim = _sim((8.27, 4.03, 0.0), fuel=_loose(1))
    _put(sim, 0)
    sim._rng = Dice(then=roll)
    assert _ticks_to_capture(sim) == taken_at


@box
def test_dwell_starts_again_when_the_ball_leaves_the_roller():
    sim = _sim((8.27, 4.03, 0.0), fuel=_loose(1))
    sim._rng = Dice(then=0.0)
    c = _controls(intake_active=True)
    for _ in range(4):
        _put(sim, 0)
        for _ in range(2):
            assert sim.step(c).robot_hopper[0] == 0
        _put(sim, 0, ahead=1.5)
        sim.step(c)
    _put(sim, 0)
    assert _ticks_to_capture(sim) == 3


@box
@pytest.mark.parametrize("side", [1, -1])
def test_the_roller_takes_balls_up_to_its_ends_and_no_further(side):
    def taken(**at):
        sim = _sim((8.27, 4.03, 0.0), fuel=_loose(1))
        _put(sim, 0, **at)
        sim._rng = Dice(then=0.0)
        return _ticks_to_capture(sim) is not None

    assert taken(left=side * 0.37)
    assert not taken(left=side * 0.42)
    assert taken(ahead=0.70, left=side * 0.1)
    assert not taken(ahead=0.73, left=side * 0.1)


@box
def test_the_roller_is_where_the_arm_is_not_on_the_carpet():
    taken = {}
    for angle in (0.005, 0.100, 0.338):
        sim = _sim((8.27, 4.03, 0.0), fuel=_loose(1))
        _put(sim, 0)
        on, off = np.ones(1, dtype=bool), np.zeros(1, dtype=bool)
        for t in range(10):
            sim.intake.tick(
                sim._data, t, sim._robot_pose4(), on, off, on, Dice(then=0.0),
                wrist_u=np.array([angle]),
            )  # fmt: skip
        taken[angle] = int(sim.fuel.hopper_counts()[0])
    assert taken == {0.005: 1, 0.100: 0, 0.338: 0}


@box
def test_the_seed_decides_when_a_ball_is_taken():
    sim = _sim((8.27, 4.03, 0.0), fuel=_loose(1))

    def wait(seed):
        sim.reset(seed)
        _put(sim, 0)
        return _ticks_to_capture(sim)

    waits = [wait(seed) for seed in range(40)]
    assert waits == [wait(seed) for seed in range(40)]
    assert len(set(waits)) >= 4, f"every seed gives the same ticks: {set(waits)}"
    assert min(waits) == 3
    assert np.mean(waits) == pytest.approx(3 + 0.65 / 0.35, abs=1.1)


def _overrun(yaw: float, left: float, speed: float, preload: int = 0):
    """Drive over one ball the roller fails to take: its (position, velocity) per tick."""
    start = {0.0: (6.4, 4.03), UP: (8.27, 2.2), math.pi: (10.1, 4.03)}[yaw]
    sim = _sim((*start, yaw), fuel=_loose(1 + preload, preload))
    held = sim.state().robot_hopper[0]
    assert held == preload
    _put(sim, 0, ahead=1.4, left=left)
    sim._rng = Dice(then=0.99)
    heading = np.array([math.cos(yaw), math.sin(yaw)])
    c = _controls(intake_active=True)
    c.chassis[0, :2] = speed * heading
    seen = []
    for _ in range(75):
        s = sim.step(c)
        seen.append(np.concatenate(_ball_seen_from(s, 0)))
        assert s.fuel_state[0] == FuelState.IN_PLAY
    assert float(s.robot_vel[0, :2] @ heading) > 0.9 * speed
    return np.array(seen)


@box
@pytest.mark.parametrize("yaw", [0.0, UP, math.pi])
@pytest.mark.parametrize("side", [1, -1])
@pytest.mark.parametrize("preload", [0, 3])
def test_an_overrun_ball_leaves_at_0_9_mps_over_the_end_of_the_roller_it_is_nearer(
    yaw, side, preload
):
    seen = _overrun(yaw, 0.05 * side, 3.0, preload)
    thrown = int(np.argmax(np.abs(seen[:, 4]) > 0.3))
    assert thrown > 0, "the ball was never thrown"
    assert abs(seen[:thrown, 1] - 0.05 * side).max() < 0.01
    assert seen[thrown, 4] == pytest.approx(0.89 * side, abs=0.05)
    assert side * seen[thrown + 25, 1] > 0.37, "the ball is still in front of the roller"


@box
def test_a_ball_is_thrown_from_1_1_mps_and_worked_on_below():
    sideways = {v: np.abs(_overrun(0.0, 0.05, v)[:, 4]).max() for v in (1.0, 1.2)}
    assert sideways[1.0] < 0.05
    assert sideways[1.2] > 0.8


@box
def test_a_thrown_ball_is_left_alone_for_0_12_seconds_and_then_met_afresh():
    thrown = np.flatnonzero(np.diff(_overrun(0.0, 0.05, 1.2)[:, 4]) > 0.01)
    assert thrown[1] - thrown[0] == 6 + 3 - 1, "six ticks of rest, then three of contact"


@box
@pytest.mark.parametrize(("speed", "chance"), [(0.0, 0.42), (1.0, 0.08)])
def test_the_chance_of_a_jam_at_the_mouth(speed, chance):
    for roll, jams in ((chance - 0.01, 1), (chance + 0.01, 0)):
        sim = _sim((7.0, 4.03, 0.0), fuel=_loose(1))
        _put(sim, 0, ahead=MOUTH if speed == 0.0 else 1.6)
        sim._rng = Dice(0.0, roll)
        c = _controls(intake_active=True)
        c.chassis[0, 0] = speed
        for _ in range(80):
            s = sim.step(c)
            if s.robot_hopper[0]:
                break
        assert s.robot_hopper[0] == 1
        assert s.robot_vel[0, 0] == pytest.approx(speed, abs=0.05)
        assert s.robot_path_jammed[0] == jams


def _jam_at_the_end(roll: float = 0.0):
    sim = _sim((2.4, 4.03, 0.0), fuel=_loose(6))
    for ball in range(6):
        _put(sim, ball, ahead=-1.5, left=0.3 * ball - 0.75)
    sim.start_match()
    _put(sim, 0)
    sim._rng = Dice(0.0, 0.5, roll)
    c = _controls(intake_active=True)
    for _ in range(120):
        s = sim.step(c)
    return sim, s


def _feed(sim: Sim, ball: int, *rolls, ticks: int):
    """Put a ball in the mouth, take it in, and run on. -> (state, fired balls, jams seen)."""
    _put(sim, ball)
    sim._rng = Dice(0.0, 0.5, *rolls)
    fired, jams = [], []
    for _ in range(ticks):
        s = sim.step(_controls(intake_active=True))
        fired += [e.data[0] for e in sim.last_events if getattr(e, "kind", "") == "FIRED"]
        jams.append(int(s.robot_path_jammed[0]))
    return s, fired, jams


@box
def test_the_chance_of_a_jam_at_the_path_end_is_0_08():
    sim, s = _jam_at_the_end(0.079)
    assert (s.robot_hopper[0], s.robot_path_jammed[0]) == (1, 1)
    assert sim.intake.path_s(0) == pytest.approx(0.7487, abs=1e-3)
    _, s = _jam_at_the_end(0.081)
    assert (s.robot_hopper[0], s.robot_path_jammed[0]) == (0, 0)


@box
@pytest.mark.parametrize(("roll", "left"), [(0.079, 1), (0.081, 0)])
def test_the_ball_that_shoves_jams_itself_at_a_chance_of_0_08(roll, left):
    sim, _ = _jam_at_the_end()
    s, fired, _ = _feed(sim, 1, roll, 0.5, 0.5, ticks=250)
    assert fired == ([0] if left else [0, 1])
    assert (s.robot_hopper[0], s.robot_path_jammed[0]) == (left, left)


@box
def test_one_new_ball_clears_one_jam_only():
    sim, _ = _jam_at_the_end()
    _feed(sim, 1, ticks=30)
    s, fired, _ = _feed(sim, 2, 0.5, 0.5, 0.0, ticks=600)
    assert fired == [0]
    assert (s.robot_hopper[0], s.robot_path_jammed[0]) == (2, 1)


@box
def test_a_jammed_path_of_three_still_takes_the_ball_that_shoves_it():
    sim, _ = _jam_at_the_end()
    for ball in (1, 2):
        _feed(sim, ball, ticks=30)
    s, fired, _ = _feed(sim, 3, ticks=4)
    assert (s.robot_hopper[0], s.robot_path_jammed[0], fired) == (4, 1, [])
    fired = []
    for _ in range(200):
        s = sim.step(_controls())
        fired += [e.data[0] for e in sim.last_events if getattr(e, "kind", "") == "FIRED"]
    assert fired == [0, 1, 2, 3]


@box
def test_unclog_empties_a_jammed_path():
    sim, s = _jam_at_the_end()
    assert s.robot_path_jammed[0] == 1
    s = sim.step(_controls(extake=True))
    assert (s.robot_hopper[0], s.robot_path_jammed[0]) == (0, 0)
    at, velocity = _ball_seen_from(s, 0)
    assert at[0] > 0.5
    assert velocity[0] > 1.0


def _preloaded(*alliances, **sections) -> Sim:
    poses = {"blue": (2.4, 4.03, 0.0), "red": (14.14, 4.03, math.pi)}
    sim = _sim(
        *(poses[a] for a in alliances),
        fuel=_loose(3 * len(alliances), 3),
        alliances=list(alliances),
        **sections,
    )
    sim._rng = Dice(then=0.99)
    return sim


@box
def test_a_ball_fires_when_it_is_at_the_muzzle_and_not_before():
    sim = _preloaded("blue")
    sim.start_match()
    last, left_from = {}, {}
    for _ in range(140):
        front = sim.fuel.hoppers[0][:1]
        last.update({b: sim.intake.path_s(b) for b in front})
        s = sim.step(_controls())
        left_from.update({b: last[b] for b in front if s.fuel_state[b] == FuelState.IN_FLIGHT})
    assert len(left_from) == 3
    for ball, came_to in left_from.items():
        assert came_to > 0.7487 - 2 * FEED_PER_TICK, f"ball {ball} left {came_to} m up the path"


@box
@pytest.mark.parametrize("match", [False, True])
@pytest.mark.parametrize("shooter", [0, 1])
def test_manual_fire_waits_for_the_trigger_of_its_own_robot(match, shooter):
    sim = _preloaded("blue", "red", shooting=ShootingConfig(manual_fire=True))
    if match:
        sim.start_match()
    else:
        sim.step(_controls(2, intake_active=True))
    fired = []
    for _ in range(150):
        s = sim.step(_controls(2))
        fired += [k for k in _kinds(sim) if k[0] == "FIRED"]
    assert fired == []
    assert s.robot_hopper.tolist() == [3, 3]
    c = _controls(2)
    c.shoot[shooter] = True
    for _ in range(150):
        s = sim.step(c)
        fired += [k for k in _kinds(sim) if k[0] == "FIRED"]
    assert fired == [("FIRED", shooter)] * 3
    assert s.robot_hopper[1 - shooter] == 3


@box
def test_the_auto_volley_leaves_1_3_seconds_after_the_start_of_the_match():
    sim = _preloaded("blue")
    for _ in range(100):
        s = sim.step(_controls())
        assert _kinds(sim) == []
    assert s.robot_hopper[0] == 3
    sim.start_match()
    fired = []
    for t in range(150):
        sim.step(_controls())
        fired += [t] * _kinds(sim).count(("FIRED", 0))
    assert len(fired) == 3
    assert fired[0] == pytest.approx((0.7487 - 0.30) / FEED_PER_TICK, abs=2)
    assert np.diff(fired) == pytest.approx(0.15 / FEED_PER_TICK, abs=3)


@box
@pytest.mark.parametrize(("flag", "fired"), [("intake_active", 3), ("extake", 0), ("shoot", 0)])
def test_only_the_intake_releases_the_preloads_before_the_match(flag, fired):
    sim = _preloaded("blue")
    sim.step(_controls(**{flag: True}))
    held = int(sim.state().robot_hopper[0])
    assert held == (2 if flag == "extake" else 3)
    count = 0
    for _ in range(200):
        s = sim.step(_controls())
        count += _kinds(sim).count(("FIRED", 0))
    assert s.match.match_state == 0
    assert count == fired
    assert s.robot_hopper[0] == held - fired


@box
@pytest.mark.parametrize("yaw", [0.0, UP, math.pi, -UP])
def test_unclog_throws_the_ball_out_in_front_of_the_mouth(yaw):
    sim = _sim((8.27, 4.03, yaw), fuel=_loose(3, 3))
    column = list(sim.fuel.hoppers[0])
    s = sim.step(_controls(extake=True))
    assert s.fuel_state[column].tolist() == [1, 1, 0], "the ball at the mouth is the last one"
    at, velocity = _ball_seen_from(s, column[-1])
    assert at[:2] == pytest.approx([0.61, 0.0], abs=0.03)
    assert velocity[0] == pytest.approx(1.5, abs=0.21)
    assert abs(velocity[1]) < 0.21


@box
def test_unclog_ejects_from_the_mouth_backwards_one_ball_per_5_ticks_for_each_robot():
    sim = _sim((8.27, 2.0, 0.0), (8.27, 6.0, 0.0), fuel=_loose(6, 3))
    columns = [list(h) for h in sim.fuel.hoppers]
    out = [[], []]
    for t in range(20):
        c = _controls(2)
        c.extake[:] = (True, t >= 2)
        before = [list(h) for h in sim.fuel.hoppers]
        sim.step(c)
        for robot in (0, 1):
            gone = set(before[robot]) - set(sim.fuel.hoppers[robot])
            out[robot] += [(t, ball) for ball in gone]
    assert out[0] == list(zip((0, 5, 10), columns[0][::-1], strict=True))
    assert out[1] == list(zip((2, 7, 12), columns[1][::-1], strict=True))


@box
def test_jams_at_the_mouth_and_at_the_end_are_counted_for_their_own_robot():
    sim = _sim((7.0, 2.0, 0.0), (7.0, 6.0, 0.0), fuel=_loose(3))
    _put(sim, 0, robot=1)
    _put(sim, 1, robot=0, ahead=2.0)
    _put(sim, 2, robot=0, ahead=2.0, left=0.5)
    sim._rng = Dice(0.0, 0.0)
    c = _controls(2, intake_active=True)
    for _ in range(4):
        s = sim.step(c)
    assert s.robot_hopper.tolist() == [0, 1]
    assert s.robot_path_jammed.tolist() == [0, 1], "a jam at the mouth"
    _put(sim, 1, robot=0)
    sim._rng = Dice(0.0, 0.5, 0.0)
    for _ in range(130):
        s = sim.step(c)
    assert s.robot_hopper.tolist() == [1, 1]
    assert s.robot_path_jammed.tolist() == [1, 1], "a jam at the path end"


@box
def test_the_exit_flag_and_the_dry_feed_counter_belong_to_one_robot():
    sim = _preloaded("blue", "red", shooting=ShootingConfig(manual_fire=True))
    sim.start_match()
    c = _controls(2)
    c.intake_active[1] = True
    dry, exits = 0, [0, 0]
    for t in range(170):
        c.shoot[:] = (t >= 70, t >= 80)
        s = sim.step(c)
        fired = [_kinds(sim).count(("FIRED", i)) for i in (0, 1)]
        assert s.robot_shot_exit.tolist() == [bool(f) for f in fired]
        dry = 0 if fired[1] else dry + 1
        assert s.robot_feed_dry.tolist() == [0, dry]
        assert fired != [1, 1], "both robots fire at once, so their flags cannot be told apart"
        exits = np.add(exits, fired)
    assert exits.tolist() == [3, 3]


def _wheels(distance: float, armed: bool = True) -> ShooterSystem:
    wheels = ShooterSystem(ShooterConfig(), 1, TICK)
    wheels.snap_to(np.array([distance]), np.zeros(1), np.array([armed]))
    return wheels


@pytest.mark.parametrize(
    ("distance", "rpm"),
    [(0.0, 1928.0), (2.0, 2198.0), (5.0, 2603.0), (7.9, 2994.5), (8.0, 3000.0), (12.0, 3000.0)],
)
def test_wheel_speed_commanded_at_a_distance(distance, rpm):
    assert _wheels(distance).setpoint[0] == pytest.approx(rpm, abs=0.1)
    assert _wheels(distance, armed=False).setpoint[0] == 1500.0


@box
def test_the_running_sim_commands_the_wheels_for_its_distance_and_idles_them_when_empty():
    sim = _preloaded("blue")
    sim.start_match()
    s = sim.step(_controls())
    x, y, yaw = s.robot_pose[0]
    launch = sim.config.launch(0)
    ox, oy = launch.turret_offset[:2]
    turret = (
        x + ox * math.cos(yaw) - oy * math.sin(yaw),
        y + ox * math.sin(yaw) + oy * math.cos(yaw),
    )
    away = math.dist((4.6256, 4.0345), turret) - launch.muzzle_radius
    firm = 2.17  # m, a shorter shot is thrown a little harder
    assert s.robot_flywheel_sp[0] == pytest.approx(1928.0 + 135.0 * max(away, firm), abs=3.0)
    for _ in range(200):
        s = sim.step(_controls())
    assert s.robot_hopper[0] == 0
    assert s.robot_flywheel_sp[0] == 1500.0


def test_the_wheels_climb_5813_rpm_per_second_and_only_coast_down():
    wheels = _wheels(5.0)
    wheels.spin_down()
    far = (np.array([5.0]), np.zeros(1), np.array([True]))
    for _ in range(10):
        wheels.update(*far)
    assert wheels.rpm[0] == pytest.approx(5813.0 * 0.2, abs=1.0)
    wheels = _wheels(12.0)
    assert wheels.rpm[0] == pytest.approx(3000.0)
    for _ in range(50):
        wheels.update(np.array([12.0]), np.zeros(1), np.array([False]))
    assert wheels.rpm[0] == pytest.approx(3000.0 * math.exp(-0.197), rel=0.002)


def test_a_ball_costs_the_leader_12_7_percent_and_the_follower_15():
    wheels = _wheels(5.0)
    wheels.on_shot(0)
    assert wheels.rpm[0] / 2603.0 == pytest.approx([1 - 0.127, 1 - 0.14986], abs=1e-4)


HALF, CORNER = 0.4572, 0.6466


def _auto(*robots) -> Sim:
    poses = [(8.27 + over, 1.5 + 2.5 * i, yaw) for i, (_, over, yaw) in enumerate(robots)]
    alliances = [alliance for alliance, _, _ in robots]
    return _sim(*poses, alliances=alliances, match=MatchConfig(practice_mode=False))


def _fouls(sim: Sim, ticks: int) -> tuple[list, list[int]]:
    got = []
    for _ in range(ticks):
        s = sim.step(_controls(len(sim.config.robots)))
        got += [e.data for e in sim.last_events if getattr(e, "type", "") is EventType.G403_FOUL]
    return got, s.match.foul_points.tolist()


@box
@pytest.mark.parametrize(
    ("alliance", "side", "points"), [("blue", 1, [15, 0]), ("red", -1, [0, 15])]
)
@pytest.mark.parametrize(("yaw", "reach"), [(0.0, HALF), (UP / 2, CORNER)])
def test_g403_is_called_when_the_last_corner_is_over_the_line(alliance, side, points, yaw, reach):
    for over, wanted in ((-0.03, [0, 0]), (0.03, points)):
        sim = _auto((alliance, side * (reach + over), yaw))
        calls, score = _fouls(sim, 30)
        assert abs(sim.state().robot_pose[0, 0] - 8.27) == pytest.approx(reach + over, abs=0.01)
        assert score == wanted
        assert len(calls) == (1 if any(wanted) else 0)


@box
def test_g403_is_called_once_for_each_robot_and_never_after_auto():
    sim = _auto(("blue", 0.6, 0.0), ("blue", 0.7, 0.0), ("red", -0.6, 0.0))
    calls, score = _fouls(sim, 60)
    assert [c[0] for c in calls] == [0, 1, 2]
    assert score == [30, 15]
    sim = _auto(("blue", -0.6, 0.0))
    assert _fouls(sim, 1001) == ([], [0, 0])
    assert sim.state().match.match_state == 2
    qa = sim._qpos_adr[0]
    sim._data.qpos[qa] = 8.27 + 0.8
    calls, score = _fouls(sim, 30)
    assert sim.state().robot_pose[0, 0] > 8.27 + HALF
    assert (calls, score) == ([], [0, 0])


@box
def test_one_step_is_20_ms_of_physics_in_substeps_of_4():
    sim = _sim((8.27, 4.03, 0.0))
    assert sim.model.opt.timestep == 0.004
    for tick in range(1, 6):
        before = sim._data.time
        s = sim.step(_controls())
        assert sim._data.time - before == pytest.approx(0.020, abs=1e-9)
        assert (s.tick, s.sim_time) == (tick, pytest.approx(0.02 * tick, abs=1e-9))


@box
def test_the_drive_force_follows_the_wheels_within_a_step():
    for command, axis, speed in ((3.5, 0, 0.179), (7.6, 2, 0.416)):
        sim = _sim((5.95, 4.03, 0.0))
        c = _controls(wrist_cmd=WRIST_CMD_BOTTOM)
        c.chassis[0, axis] = command
        sim.step(c)
        s = sim.step(c)
        assert s.robot_vel[0, (0, 1, 5)[axis]] == pytest.approx(speed, rel=0.01)
        amps = np.abs(sim.module_drive_state()[1][0])
        assert amps == pytest.approx([62.3 if axis == 0 else 63.4] * 4, abs=1.0), "launch amps"


@box
def test_the_seed_of_reset_decides_the_session_not_the_seed_of_the_config():
    sim = _sim((2.4, 4.03, 0.0), fuel=FuelConfig())
    one = sim.reset(1).fuel_pos
    two = sim.reset(2).fuel_pos
    assert np.array_equal(one, sim.reset(1).fuel_pos)
    assert not np.array_equal(one, two)


ROBOT_FIELDS = {
    "robot_pose": ("float64", 3), "robot_z": "float64", "robot_quat": ("float64", 4),
    "robot_vel": ("float64", 6), "robot_last_controls": ("float64", 3), "robot_hopper": "int16",
    "robot_intake_impacts": "int32", "robot_intake_down": "bool",
    "robot_intake_damage": "float32", "robot_intake_destroyed": "bool",
    "robot_flywheel_rpm": ("float64", 2), "robot_flywheel_sp": "float64",
    "robot_spun_up": "bool", "robot_turret": "float64", "robot_turret_err": "float64",
    "robot_path_jammed": "uint8", "robot_shot_exit": "bool", "robot_feed_dry": "int32",
}  # fmt: skip
BALL_FIELDS = {
    "fuel_pos": ("float32", 3), "fuel_vel": ("float32", 3),
    "fuel_state": "uint8", "fuel_owner": "int16",
}  # fmt: skip
MATCH_FIELDS = {
    "hub_status": "int8", "hub_active": "bool", "hub_deactivated_at": "float32",
    "match_points": "int32", "auto_fuel": "int32", "teleop_fuel": "int32",
    "tower_points": "int32", "foul_points": "int32", "rp_total": "int32",
    "rp_flags": ("bool", 5),
}  # fmt: skip
CONTROL_FIELDS = {
    "chassis": ("float64", 3), "intake_active": "bool", "extake": "bool", "shoot": "bool",
    "wrist_cmd": "int8",
}  # fmt: skip


def _arrays(block) -> dict[str, np.ndarray]:
    values = {f.name: getattr(block, f.name) for f in dataclasses.fields(block)}
    return {k: v for k, v in values.items() if isinstance(v, np.ndarray)}


def _layout(block) -> dict[str, tuple]:
    return {k: (v.dtype.name, v.shape) for k, v in _arrays(block).items()}


def _expected(fields: dict, rows: int) -> dict[str, tuple]:
    wide = {k: v if isinstance(v, tuple) else (v,) for k, v in fields.items()}
    return {k: (v[0], (rows, *v[1:])) for k, v in wide.items()}


def _bytes(state) -> dict[str, bytes]:
    blocks = {**_arrays(state), **{f"match.{k}": v for k, v in _arrays(state.match).items()}}
    scalars = [state.tick, state.sim_time, state.match.clock, state.match.game_data]
    return {k: v.tobytes() for k, v in blocks.items()} | {"scalars": repr(scalars).encode()}


@box
def test_state_v7_and_controls_v3_have_these_columns_on_every_tick():
    sim = _preloaded("blue", "red")
    c = Controls.zeros(2)
    assert c.schema == "CONTROL_SCHEMA_V3"
    assert _layout(c) == _expected(CONTROL_FIELDS, 2)
    assert c.wrist_cmd.tolist() == [-1, -1], "the wrist follows the intake button"
    states = [sim.state()]
    sim.start_match()
    for _ in range(100):
        states.append(sim.step(_controls(2, intake_active=True)))
    assert states[-1].robot_hopper.sum() < 6, "no ball left, the scenario did not run"
    for s in states:
        assert s.schema == "STATE_SCHEMA_V7"
        assert _layout(s) == _expected(ROBOT_FIELDS, 2) | _expected(BALL_FIELDS, 6)
        assert _layout(s.match) == _expected(MATCH_FIELDS, 2)


@box
def test_a_state_keeps_its_values_and_its_copy_has_its_own():
    sim = _preloaded("blue", "red")
    sim.start_match()
    c = _controls(2, intake_active=True, chassis=(0.5, 0.2, 0.3))
    for _ in range(20):
        s = sim.step(c)
    kept, copied = _bytes(s), s.copy()
    assert _bytes(copied) == kept
    for _ in range(200):
        later = sim.step(c)
    changed = {k for k, v in _bytes(later).items() if v != kept[k]}
    assert {"robot_feed_dry", "robot_turret", "fuel_state", "match.auto_fuel"} <= changed
    assert _bytes(s) == kept, "a State changed after it was returned"
    for block, twin in ((s, copied), (s.match, copied.match)):
        for name, values in _arrays(block).items():
            assert not np.shares_memory(values, getattr(twin, name)), name


def _session(sim: Sim, seed: int) -> tuple[list[dict], dict[str, int]]:
    s = sim.reset(seed)
    rows, seen = [_bytes(s)], {}
    for t in range(330):
        if t == 120:
            _put(sim, 0)
        c = _controls(2, intake_active=t > 40)
        c.chassis[0] = (0.6 * math.sin(t / 20), 0.5 * math.cos(t / 31), 0.4)
        c.chassis[1] = (0.5 * math.cos(t / 17), -0.4, 0.2)
        rows.append(_bytes(sim.step(c)))
        for kind, _ in _kinds(sim):
            seen[kind] = seen.get(kind, 0) + 1
    seen["FED"] = 8 - sum(len(chute) for chute in sim.fuel.chutes)
    return rows, seen


@box
def test_a_session_replays_bit_for_bit_in_a_fresh_sim_and_in_a_used_one():
    fuel = FuelConfig(pool_size=24, depot_count=0, chute_count=4, preload=3)
    cfg = Config(
        fuel=fuel,
        robots=(
            RobotEntry(name="b", alliance="blue", start_pose=(2.0, 1.8, 0.0)),
            RobotEntry(name="r", alliance="red", start_pose=(14.5, 6.2, math.pi)),
        ),
        match=MatchConfig(practice_mode=False),
    )
    sim = Sim(cfg)
    first, seen = _session(sim, 3)
    assert min(seen.get(k, 0) for k in ("FIRED", "RECIRC", "CAPTURE", "FED")) > 0, seen
    sim.reset(9)
    for _ in range(12):
        sim.step(_controls(2, wrist_cmd=WRIST_CMD_MIDDLE, chassis=(3.0, 3.0, 2.0)))
    assert [len(chute) for chute in sim.fuel.chutes] == [3, 3], "no feed left half done"
    for name, other in {"used": sim, "fresh": Sim(cfg)}.items():
        again, _ = _session(other, 3)
        for t, (a, b) in enumerate(zip(first, again, strict=True)):
            assert a == b, f"{name} sim, tick {t}: {[k for k in a if a[k] != b[k]]}"
    other, _ = _session(sim, 4)
    assert other[-1] != first[-1]


@box
def test_the_seed_breaks_the_tie_after_auto():
    sim = _sim((2.4, 4.03, 0.0), match=MatchConfig(practice_mode=False))

    def loser(seed):
        sim.reset(seed)
        sim._match_start_tick = -1149  # the tie is broken 23 s into the match
        for _ in range(3):
            s = sim.step(_controls())
        assert s.match.game_data_latched
        assert s.match.auto_fuel.tolist() == [0, 0]
        return s.match.game_data

    picks = [loser(seed) for seed in range(24)]
    assert picks == [loser(seed) for seed in range(24)]
    assert set(picks) == {0, 1}


NOMINAL = {
    "mass": 57.0, "moi": 6.4, "wheel_cof": 1.2, "drive_efficiency": 0.9,
    "battery_v_oc": 11.42, "battery_r_pack": 0.05, "steer_k": 4.0,
}  # fmt: skip
RANGES = {
    "mass": (50.0, 68.0), "moi": (5.2, 8.8), "wheel_cof": (0.85, 1.35),
    "drive_efficiency": (0.76, 1.04), "battery_v_oc": (10.8, 12.4),
    "battery_r_pack": (0.035, 0.075), "steer_k": (2.9, 4.3),
    "module_angle_offset": (-0.02618, 0.02618), "latency_ticks": (1, 3),
}  # fmt: skip


def _drawn_as(**changes) -> DomainRandomization:
    quiet = {k: (v, v) for k, v in NOMINAL.items()} | {
        "drive_efficiency_module_spread": 0.0, "module_angle_deg": 0.0,
        "latency_ticks": (1, 1), "tick_overrun_p": 0.0, "obs_gyro_bias": 0.0,
        "obs_gyro_drift": (0.0, 0.0), "obs_gyro_noise": (0.0, 0.0), "obs_gyro_hold_hz": (0.0,),
        "obs_vel_noise": (0.0, 0.0), "obs_pose_noise": (0.0, 0.0), "obs_pose_scale": (1.0, 1.0),
        "obs_latency_ticks": (0, 0),
    }  # fmt: skip
    return DomainRandomization(enabled=True, **quiet | changes)


SIX = tuple((2.0 + 6.0 * (i % 2), 1.2 + 2.8 * (i // 2), 0.0) for i in range(6))


@box
def test_every_robot_draws_its_own_plant_from_the_whole_of_these_ranges():
    sim = _sim(*SIX, dr=DomainRandomization(enabled=True))
    draws = {name: [] for name in RANGES}
    for seed in range(60):
        sim.reset(seed)
        for name in RANGES:
            value = np.asarray(getattr(sim.domain, name))
            draws[name].append(value)
            if name != "latency_ticks":
                assert len(np.unique(value)) == value.size, f"robots share their {name}"
    for name, (low, high) in RANGES.items():
        got, slack = np.array(draws[name]), 0.08 * (high - low)
        assert low <= got.min() <= low + slack, f"lowest {name}: {got.min()}"
        assert high - slack <= got.max() <= high, f"highest {name}: {got.max()}"
        assert got.mean() == pytest.approx((low + high) / 2, abs=slack), f"mean {name}"


def _driven(command, ticks, **changes) -> dict[str, np.ndarray]:
    sim = _sim((5.95, 4.03, 0.0), dr=_drawn_as(**changes))
    rows = []
    for _ in range(ticks):
        s = sim.step(_controls(chassis=command, wrist_cmd=WRIST_CMD_BOTTOM))
        bus = sim.module_drive_state()[2][0]
        rows.append((*s.robot_vel[0, [0, 1, 5]], bus, sim.module_state()[0][0, 0]))
    names = ("vx", "vy", "spin", "bus", "wheel angle")
    return dict(zip(names, np.array(rows).T, strict=True))


AHEAD, LEFT, SPIN = (3.5, 0.0, 0.0), (0.0, 2.0, 0.0), (0.0, 0.0, 7.6)


@box
@pytest.mark.parametrize(
    ("name", "command", "measure", "tick", "low", "high"),
    [
        ("mass", AHEAD, "vx", 9, (50.0, 1.259), (68.0, 0.992)),
        ("moi", SPIN, "spin", 9, (5.2, 2.020), (8.8, 1.678)),
        ("wheel_cof", AHEAD, "vx", 9, (0.3, 0.530), (1.2, 1.139)),
        ("drive_efficiency", AHEAD, "vx", 9, (0.8, 1.039), (1.0, 1.235)),
        ("battery_v_oc", AHEAD, "bus", 24, (10.8, 8.00), (12.4, 9.60)),
        ("battery_r_pack", AHEAD, "bus", 24, (0.035, 9.46), (0.075, 7.22)),
        ("steer_k", LEFT, "wheel angle", 9, (2.9, 0.639), (4.3, 0.843)),
        ("latency_ticks", AHEAD, "vx", 4, (1, 0.607), (3, 0.336)),
    ],
)
def test_a_drawn_value_changes_the_drive_by_this_much(name, command, measure, tick, low, high):
    for value, wanted in (low, high):
        got = _driven(command, 25, **{name: (value, value)})[measure][tick]
        assert got == pytest.approx(wanted, rel=0.015), f"{name} = {value}"


@box
@pytest.mark.parametrize(("cof", "left_over"), [(0.85, 1.341), (1.2, 1.053), (1.35, 0.798)])
def test_a_shoved_robot_scrubs_off_its_speed_with_the_drawn_grip(cof, left_over):
    sim = _sim((5.95, 4.03, 0.0), dr=_drawn_as(wheel_cof=(cof, cof)))
    ahead = _controls(chassis=(0.5, 0.0, 0.0), wrist_cmd=WRIST_CMD_BOTTOM)
    for _ in range(5):
        sim.step(ahead)
    sim._data.qvel[sim._qvel_adr[0] + 1] = 2.0
    for _ in range(4):
        s = sim.step(ahead)
    assert s.robot_vel[0, 1] == pytest.approx(left_over, abs=0.03)


@box
def test_a_drawn_wheel_angle_error_pushes_the_robot_off_its_line():
    assert np.abs(_driven(AHEAD, 25)["vy"]).max() < 1e-3
    assert np.abs(_driven(AHEAD, 25, module_angle_deg=1.5)["vy"]).max() > 5e-3


@box
def test_control_loops_overrun_on_one_tick_in_830_when_randomized():
    sim = _sim(*SIX, dr=DomainRandomization(enabled=True))
    command = np.zeros((6, 3))
    starts = held = 0
    before = np.zeros(6, dtype=bool)
    for _ in range(20_000):
        sim._drivetrain.begin_tick(command)
        now = sim._drivetrain.held_ticks()
        starts += int((now & ~before).sum())
        held += int(now.sum())
        before = now
    assert starts == pytest.approx(120_000 * 0.0012, rel=0.25)
    assert held / starts == pytest.approx(2.95, rel=0.2)


def _errors(ticks: int, **sensors) -> tuple[np.ndarray, np.ndarray]:
    """Reported minus true (pose, velocity) of six idle robots, per tick."""
    sim = _sim(*SIX, observation=ObservationConfig(**sensors))
    pose, vel = [], []
    for _ in range(ticks):
        s = sim.step(_controls(6))
        seen = sim.observation()
        pose.append(seen.pose - s.robot_pose)
        vel.append(seen.vel - s.robot_vel[:, [0, 1, 5]])
    return np.array(pose), np.array(vel)


@box
def test_sensor_noise_has_the_configured_size_on_every_channel():
    pose, vel = _errors(300, gyro_noise=0.01, vel_noise=0.02, pose_noise=0.03)
    assert vel.std(axis=(0, 1)) == pytest.approx([0.02, 0.02, 0.01], rel=0.08)
    assert pose[..., :2].std(axis=(0, 1)) == pytest.approx([0.03, 0.03], rel=0.08)
    assert np.abs(vel.mean(axis=(0, 1))).max() < 0.002


@box
def test_the_gyro_bias_walks_by_the_configured_drift_per_root_second():
    _, vel = _errors(300, gyro_drift=0.01)
    bias = vel[..., 2]
    assert np.diff(bias, axis=0).std() == pytest.approx(0.01 * math.sqrt(TICK), rel=0.08)
    assert np.abs(vel[..., :2]).max() == 0.0


@box
def test_a_gyro_biased_to_the_left_walks_the_position_to_the_left():
    sim = _sim((5.95, 4.03, 0.0), observation=ObservationConfig(gyro_bias=0.05))
    for _ in range(75):
        s = sim.step(_controls(chassis=(3.0, 0.0, 0.0)))
    seen = sim.observation()
    assert s.robot_pose[0, 0] - 5.95 > 3.0
    assert seen.pose[0, 2] - s.robot_pose[0, 2] == pytest.approx(0.075, abs=0.001)
    assert seen.pose[0, 1] - s.robot_pose[0, 1] == pytest.approx(0.157, abs=0.008)


@box
def test_a_10_hz_gyro_reports_a_new_rate_every_fifth_tick():
    _, vel = _errors(60, gyro_noise=0.01, gyro_hold_hz=10.0)
    new = np.flatnonzero(np.abs(np.diff(vel[..., 2], axis=0)).max(axis=1) > 1e-3) + 1
    assert new.tolist() == list(range(5, 60, 5))


@box
def test_each_robot_sees_itself_as_late_as_its_own_draw():
    sim = _sim(*SIX, dr=_drawn_as(obs_latency_ticks=(0, 2)))
    late = sim.domain.obs_latency_ticks
    assert set(late.tolist()) == {0, 1, 2}
    truth = []
    for _ in range(12):
        s = sim.step(_controls(6, chassis=(2.0, 1.0, 1.0)))
        truth.append((s.robot_pose[:, :2], s.robot_vel[:, [0, 1, 5]]))
        seen = sim.observation()
    for robot, ticks in enumerate(late):
        where, speed = (seen.pose[robot, :2], seen.vel[robot])
        errors = [np.abs(speed - truth[-1 - k][1][robot]).max() for k in range(3)]
        assert errors[ticks] == 0.0, f"robot {robot} is not {ticks} ticks late"
        assert np.count_nonzero(errors) == 2
        assert where == pytest.approx(truth[-1 - ticks][0][robot], abs=0.002)


@box
def test_without_a_sensor_model_every_robot_sees_the_truth_from_the_first_state():
    sim = _sim((2.4, 4.03, 0.0), (8.0, 6.0, 1.0), fuel=FuelConfig())
    s = sim.state()
    for _ in range(20):
        seen = sim.observation()
        assert np.array_equal(seen.pose, s.robot_pose)
        assert np.array_equal(seen.vel, s.robot_vel[:, [0, 1, 5]])
        s = sim.step(_controls(2, chassis=(2.0, 1.0, 1.0)))
    assert np.abs(s.robot_vel[:, 0]).min() > 0.5


@box
def test_debug_readouts_show_the_modules_the_bus_and_the_weight_of_each_robot():
    sim = _sim((5.95, 2.03, 0.0), (5.95, 6.03, 0.0))

    def drive(vx, vy, ticks):
        c = _controls(2, wrist_cmd=WRIST_CMD_BOTTOM)
        c.chassis[0, :2] = (vx, vy)
        for _ in range(ticks):
            sim.step(c)
        angle, speed, wanted = sim.module_state()
        rolling, amps, bus = sim.module_drive_state()
        assert not amps[1].any(), "the parked robot draws drive current"
        assert bus[1] == pytest.approx(11.42, abs=0.01)
        weight = sim._drivetrain.wheel_normals()
        return [readout[0] for readout in (angle, speed, wanted, rolling, amps, bus, weight)]

    _, speed, _, rolling, amps, bus, weight = drive(3.5, 0.0, 10)
    assert speed == pytest.approx([3.5] * 4)
    assert rolling == pytest.approx([1.12] * 4, abs=0.05)
    assert amps == pytest.approx([34.5] * 4, rel=0.05)
    assert bus == pytest.approx(8.65, abs=0.05)
    assert weight.sum() == pytest.approx(57.0 * 9.81, rel=0.02)
    assert weight[2:].min() > 2.0 * weight[:2].max(), "the load goes to the rear at launch"
    *_, amps, _, weight = drive(0.0, 0.0, 4)
    assert amps == pytest.approx([-70.0] * 4), "braking current is negative"
    assert weight[:2].min() > 5.0 * weight[2:].max(), "the load goes to the front in braking"
    drive(0.0, 0.0, 40)
    angle, _, wanted, *_, weight = drive(0.0, 2.0, 10)
    assert wanted == pytest.approx([UP] * 4, abs=1e-3)
    assert 0.5 < angle.min() <= angle.max() < 1.2, "a wheel turns, it does not jump"
    assert weight[[1, 3]].min() > 1.5 * weight[[0, 2]].max(), "the load goes to the right"
    _, speed, _, rolling, *_ = drive(-2.0, 0.0, 30)
    assert speed == pytest.approx([-2.0] * 4)
    assert rolling.max() < -1.0


@box
def test_the_brownout_count_stays_after_the_bus_has_recovered():
    sim = _sim((5.95, 2.03, 0.0), (5.95, 6.03, 0.0), dr=_drawn_as(battery_r_pack=(0.09, 0.09)))
    c = _controls(2, wrist_cmd=WRIST_CMD_BOTTOM)
    c.chassis[0, 0] = 3.5
    for _ in range(40):
        sim.step(c)
    trips = sim.brownout_count().tolist()
    assert trips[0] > 0
    assert trips[1] == 0
    for _ in range(50):
        sim.step(_controls(2, wrist_cmd=WRIST_CMD_BOTTOM))
    assert not sim.power_state()[3].any()
    assert sim.brownout_count()[0] >= trips[0]
    sim.reset(0)
    assert sim.brownout_count().tolist() == [0, 0]


@box
def test_the_sampled_domain_is_the_one_the_physics_runs_on():
    sim = _sim(*SIX, dr=DomainRandomization(enabled=True))
    weighed = [float(sim.model.body(f"robot{i}").mass[0]) for i in range(6)]
    assert sim.domain.mass.tolist() == weighed
    assert len(set(weighed)) == 6


@box
def test_odometry_is_scaled_in_every_direction():
    for command in ((2.0, 0.0, 0.0), (0.0, 2.0, 0.0), (-1.5, -1.5, 0.0)):
        sim = _sim((8.27, 4.03, 0.0), observation=ObservationConfig(pose_scale=0.9))
        for _ in range(40):
            s = sim.step(_controls(chassis=command))
        went = s.robot_pose[0, :2] - (8.27, 4.03)
        seen = sim.observation().pose[0, :2] - (8.27, 4.03)
        assert np.linalg.norm(went) > 0.8
        assert seen == pytest.approx(0.9 * went, abs=0.01)


HEADLESS_MATCH = """
import sys
import warnings

from pwrdrive.config.models import Config, MatchConfig, RobotEntry
from pwrdrive.core.sim import Controls, Sim

warnings.simplefilter("ignore")
poses = {"blue": (2.4, 4.03, 0.0), "red": (14.14, 4.03, 3.14159)}
robots = tuple(RobotEntry(name=a, alliance=a, start_pose=p) for a, p in poses.items())
sim = Sim(Config(robots=robots, match=MatchConfig(practice_mode=False)))
sim.reset(0)
controls = Controls.zeros(2)
controls.intake_active[:] = True
kinds = set()
for _ in range(110):
    state = sim.step(controls)
    sim.observation()
    kinds |= {getattr(e, "kind", "") for e in sim.last_events}
print("EVENTS", *sorted(kinds - {""}))
print("MODULES", *sorted(sys.modules))
"""


def test_a_headless_match_loads_nothing_of_the_simulator_but_its_core():
    run = subprocess.run(
        [sys.executable, "-c", HEADLESS_MATCH],
        env={**os.environ, "MUJOCO_GL": "disable"},
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert run.returncode == 0, run.stderr[-2000:]
    lines = dict(line.split(" ", 1) for line in run.stdout.splitlines())
    assert "FIRED" in lines["EVENTS"]
    loaded = {tuple(name.split(".")) for name in lines["MODULES"].split()}
    ours = {name[1] for name in loaded if name[0] == "pwrdrive" and len(name) > 1}
    assert ours == {"config", "core", "dynamics"}
    assert not {name[0] for name in loaded} & {"pygame", "OpenGL", "glfw", "cv2", "matplotlib"}
