"""Our robot's feed, turret, launch and wheel check, as measured on the real one."""

from __future__ import annotations

import math

import numpy as np
import pytest

from pwrdrive.config.models import (
    Config,
    FuelConfig,
    MatchConfig,
    OurShooterConfig,
    RobotEntry,
    ShooterConfig,
    ShootingConfig,
    SpinupCheck,
)
from pwrdrive.core import aiming
from pwrdrive.core.intake import FireRequest, PathState
from pwrdrive.core.match import TICK_DT
from pwrdrive.core.shooter import ShooterSystem
from pwrdrive.core.sim import Controls, Sim

OURS = OurShooterConfig()
HUB = (4.6256, 4.0345, 1.8288)
ARMED = np.array([True])


def system(**changes) -> ShooterSystem:
    return ShooterSystem(ShooterConfig(), 1, TICK_DT, OurShooterConfig(**changes))


def rig(robots: int = 1, pose=(2.4, 4.0345, 0.0), balls: int = 20, **config) -> Sim:
    others = [RobotEntry(name=f"o{i}", control="idle", start_pose=(2.4, 1.0 + 1.2 * i, 0.0),
                         cameras=False) for i in range(1, robots)]  # fmt: skip
    sim = Sim(Config(
        fuel=FuelConfig(pool_size=balls, depot_count=0, chute_count=0, preload=0),
        match=MatchConfig(practice_mode=True),
        our_intake={"jam_rate": 0.0, "jam_rate_abreast": 0.0, "jam_end_rate": 0.0},
        robots=(RobotEntry(name="ours", control="idle", start_pose=pose), *others), **config,
    ))  # fmt: skip
    sim.reset(0)
    sim.start_match()
    return sim


def supply(sim: Sim, balls: int, ticks: int) -> tuple[list[int], list[int], list[bool]]:
    """Balls laid at the start of the lane as soon as there is room: when each was taken, when it
    left and whether it goes in."""
    taken, left, into = [], [], []
    for t in range(ticks):
        if len(taken) < balls and sim.intake._lane_has_room(0):
            ball = len(taken)
            sim.fuel.capture(sim._data, ball, 0)
            sim.intake._s[ball], sim.intake._path_state[ball] = 0.0, PathState.MOVING
            taken.append(t)
        sim.step(Controls.zeros(1))
        for e in sim.last_events:
            if getattr(e, "kind", "") == "FIRED":
                left.append(t)
                into.append(e.data[2])
    return taken, left, into


def test_a_ball_on_its_own_leaves_half_a_second_after_it_was_taken():
    (taken,), (left,), _ = supply(rig(), 1, 60)
    assert (left - taken) * TICK_DT == pytest.approx(0.5, abs=0.03)
    assert Config().feed_times(0)[0] == pytest.approx(0.5, abs=0.04)


def test_a_full_supply_leaves_at_four_to_five_a_second_and_goes_in():
    _, left, into = supply(rig(), 20, 330)
    gaps = np.diff(left) * TICK_DT
    assert len(left) == 20 and all(into)
    assert 4.0 < 1.0 / gaps.mean() < 5.0
    assert gaps.min() >= Config().feed_times(0)[1] - 1e-9


def test_the_path_never_holds_more_than_five():
    sim = rig(shooting={"enabled": False})
    supply(sim, 20, 120)
    assert len(sim.fuel.hoppers[0]) == 5


def test_the_ball_leaves_half_a_metre_up_just_ahead_of_the_turrets_axis():
    sim = rig(robots=2)
    pose = sim._robot_pose4()
    for robot, height, reach in ((0, 0.50, 0.02), (1, 0.397, 0.128)):
        point, azimuth = sim.shooting.muzzle(pose, robot)
        out = point - sim.shooting._turret_point(pose, robot)
        assert point[2] == pytest.approx(height, abs=0.01)
        assert out[:2] @ (math.cos(azimuth), math.sin(azimuth)) == pytest.approx(reach)


def swing(sh: ShooterSystem, angle: float, ticks: int = 60) -> np.ndarray:
    out = [float(sh.turret[0])]
    for _ in range(ticks):
        sh.update(np.array([3.0]), np.array([angle]), ARMED)
        out.append(float(sh.turret[0]))
    return np.unwrap(out)


def test_the_turret_swings_172_degrees_in_about_a_quarter_second_within_its_limits():
    path = swing(system(), math.radians(172.0))
    rate = np.diff(path) / TICK_DT
    there = np.flatnonzero(np.abs(path - math.radians(172.0)) < 0.08)[0] * TICK_DT
    assert 0.20 <= there <= 0.32
    assert 14.0 < rate.max() <= OURS.max_rate + 1e-9
    assert np.abs(np.diff(rate, prepend=0.0)).max() <= OURS.max_accel * TICK_DT + 1e-9
    assert path.max() < math.radians(172.0) + 0.02
    assert path[-1] == pytest.approx(math.radians(172.0), abs=1e-3)


def test_the_turret_has_no_stop_and_takes_the_short_way_round():
    sh = system()
    swing(sh, math.radians(170.0))
    path = swing(sh, math.radians(-170.0))
    assert abs(path[-1] - path[0]) == pytest.approx(math.radians(20.0), abs=1e-3)


@pytest.mark.parametrize("omega", (0.5, 2.0, 7.6))
def test_the_turret_trails_a_turning_robot_as_measured(omega):
    sh, target = system(), 0.0
    for _ in range(100):
        target -= omega * TICK_DT
        sh.update(np.array([3.0]), np.array([target]), ARMED)
    assert np.degrees(abs(sh.turret_error()[0])) / omega == pytest.approx(1.66, abs=0.02)


@pytest.mark.parametrize("check", SpinupCheck)
def test_the_wheels_are_checked_before_every_ball_or_once_until_the_robot_runs_empty(check):
    sh = system(spinup_check=check)
    at, ahead = np.array([3.0]), np.zeros(1)
    sh.snap_to(at, ahead, ARMED)
    assert sh.wheels_ready()[0]
    sh.on_shot(0)
    sh.update(at, ahead, ARMED)
    assert not sh.spun_up()[0]
    assert sh.wheels_ready()[0] == (check is SpinupCheck.BURST)
    sh.update(at, ahead, np.array([False]))
    sh.update(at, ahead, ARMED)
    assert not sh.wheels_ready()[0]


def test_a_burst_starts_only_once_the_wheels_are_up():
    sim = rig()
    sim.shooting.shooter.spin_down()
    sim.fuel.capture(sim._data, 0, 0)
    sim.intake._s[0], sim.intake._path_state[0] = sim.intake._lane.length, PathState.READY
    args = np.zeros(1, bool), sim._fsm, sim._rng_shooting
    events = sim.shooting.tick(sim._data, 0, sim._robot_pose4(), [FireRequest(0, 0)], *args)
    assert [(e.kind, e.data) for e in events] == [("HELD", ("spinup",))]


def test_every_other_robot_and_the_option_keep_the_common_shooter():
    sh = ShooterSystem(ShooterConfig(), 2, TICK_DT, OURS)
    for _ in range(3):
        sh.update(np.full(2, 3.0), np.full(2, 2.0), np.ones(2, bool))
    assert sh.turret[1] == pytest.approx(3 * 4.0 * TICK_DT)
    assert sh.turret[0] > 1.5 * sh.turret[1]
    assert not sh.wheels_ready()[1]
    c = Config(our_shooter={"enabled": False})
    assert c.launch(0) is c.shooting and Config().launch(1) == ShootingConfig()
    assert Config().feed_times(1) == (2.20, pytest.approx(0.44, abs=0.01))


def test_the_aim_is_for_the_robot_that_asks():
    pose = (HUB[0] - 3.0, HUB[1], 0.25, 0.0)
    for robot in (0, 1):
        c = Config().launch(robot)
        shot = aiming.shot(Config(), pose, (0.0, 0.0, 0.0), HUB, robot=robot)
        assert shot.distance == pytest.approx(3.0 - c.turret_offset[0] - c.muzzle_radius, abs=1e-3)


def test_the_last_ball_of_a_burst_from_the_shortest_range_still_goes_in():
    ranges = np.arange(1.0, 2.0, 0.01)
    shortest = next(r for r in ranges if aiming.shot(
        Config(), (HUB[0] - r, HUB[1], 0.25, 0.0), (0.0, 0.0, 0.0), HUB).ok)  # fmt: skip
    assert shortest < 1.45
    _, left, into = supply(rig(pose=(HUB[0] - shortest, HUB[1], 0.0)), 8, 160)
    assert len(left) == 8 and all(into)


def test_every_robot_named_has_the_shooter():
    both = OurShooterConfig(robot=(1, 3))
    sh = ShooterSystem(ShooterConfig(), 4, TICK_DT, both)
    assert list(np.isfinite(sh._max_accel)) == list(sh._checks_once) == [False, True, False, True]
    c = Config(our_shooter={"robot": [1, 3]}, our_intake={"robot": [1, 3]})
    assert [c.launch(i) is c.our_shooter for i in range(4)] == [False, True, False, True]
    assert c.feed_times(3) == Config().feed_times(0) and c.feed_times(0) == Config().feed_times(1)
    assert Config.model_validate_json(c.model_dump_json()) == c
