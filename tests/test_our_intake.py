"""Our robot's intake takes only what it touches, and no faster than it can."""

from __future__ import annotations

import math

import mujoco
import numpy as np
import pytest

from pwrdrive.config.models import (
    Config,
    FuelConfig,
    MatchConfig,
    OurIntakeConfig,
    RobotEntry,
    ShootingConfig,
)
from pwrdrive.core.fuel import FuelState
from pwrdrive.core.sim import Controls, Sim
from scripts.intake_bench import Case, run

R = 0.075
C = OurIntakeConfig()
REACH = C.roller_x + C.roller_radius + R
X0, Y0 = 5.9, 4.0345


def rig(balls, *others, intake=True, pose=(X0, Y0, 0.0), manual=False, shoots=True,
        **ours) -> Sim:  # fmt: skip
    """Our robot at `pose` with `balls` at (ahead, left, up) of it, all at rest."""
    robots = (RobotEntry(name="ours", control="idle", start_pose=pose, cameras=False), *others)
    sim = Sim(Config(
        fuel=FuelConfig(pool_size=max(len(balls), 1), depot_count=0, chute_count=0, preload=0),
        match=MatchConfig(practice_mode=True),
        shooting=ShootingConfig(manual_fire=manual, enabled=shoots),
        our_intake=OurIntakeConfig(enabled=intake, **ours),
        robots=robots,
    ))  # fmt: skip
    sim.reset(0)
    sim.start_match()
    c, s = math.cos(pose[2]), math.sin(pose[2])
    for ball in range(max(len(balls), 1)):
        f, o, z = balls[ball] if balls else (-2.0, 0.0, R)
        q = sim.fuel.qpos_slice(ball).start
        sim._data.qpos[q : q + 3] = pose[0] + c * f - s * o, pose[1] + s * f + c * o, z
        sim._data.qvel[sim.fuel.dof_slice(ball)] = 0.0
    mujoco.mj_forward(sim.model, sim._data)
    return sim


def controls(sim: Sim, *chassis, intake=True) -> Controls:
    c = Controls.zeros(sim.config.num_robots)
    c.intake_active[0] = intake
    c.chassis[0, : len(chassis)] = chassis
    return c


def captured(sim: Sim) -> list[int]:
    return [int(e.data[0]) for e in sim.last_events if getattr(e, "kind", "") == "CAPTURE"]


UNTOUCHED = {
    "just ahead of the roller": (REACH + 0.01, 0.0, R),
    "ahead and aside": (REACH + 0.01, 0.25, R),
    "beside the plate": (0.55, C.half_width + C.plate_radius + R + 0.01, R),
    "beside the bumper": (0.0, 0.457 + R + 0.01, R),
    "behind the robot": (-0.55, 0.0, R),
}


@pytest.mark.parametrize("where", UNTOUCHED)
def test_a_ball_it_does_not_touch_does_not_move(where):
    sim = rig([UNTOUCHED[where]])
    q = sim.fuel.qpos_slice(0).start
    before = sim._data.qpos[q : q + 7].copy()
    body = sim.fuel.ball_bodies[0]
    for _ in range(100):
        sim.step(controls(sim))
        assert not sim._data.xfrc_applied[body].any()
    assert not captured(sim)
    assert np.abs(sim._data.qpos[q : q + 7] - before).max() < 2e-3


def test_the_robot_takes_the_reaction_of_every_force_on_a_ball():
    sim = rig([(0.62, y, R) for y in (-0.3, -0.12, 0.05, 0.26)])
    ours, d = sim.intake.ours, sim._data
    ours.command(d, 1.0, 0.0)
    ours.speed = C.surface_speed
    d.xfrc_applied[:] = 0.0
    ours.apply_substep(d, 0.004)
    bodies = np.append(sim.fuel.ball_bodies[:4], ours._body)
    f, t = d.xfrc_applied[bodies, :3], d.xfrc_applied[bodies, 3:]
    assert np.abs(f[:4]).max() > 5.0
    assert np.abs(f.sum(axis=0)).max() < 1e-9
    moment = (np.cross(d.xipos[bodies], f) + t).sum(axis=0)
    assert np.abs(moment).max() < 1e-9


@pytest.fixture(scope="module")
def flows() -> dict:
    """Driven through loose fuel and a pile, with every position on every tick."""
    out = {}
    for kind, speed in (("loose", 1.0), ("loose", 3.0), ("pile", 1.0)):
        rows = [run((Case(kind, speed), "new", seed, seed == 40, {})) for seed in range(40, 43)]
        out[kind, speed] = rows
    return out


def _tracks(row: dict):
    """The robot's pose and each ball's place in its frame, per tick."""
    sim = rig([])
    seat = int(sim.model.joint("robot0_free").qposadr[0])
    q = row["qpos"]
    first = sim.fuel.qpos_slice(0).start
    count = (q.shape[1] - 7) // 7
    balls = q[:, first : first + 7 * count].reshape(len(q), -1, 7)[:, :, :3]
    x, y = q[:, seat], q[:, seat + 1]
    yaw = 2.0 * np.arctan2(q[:, seat + 6], q[:, seat + 3])
    dx, dy = balls[:, :, 0] - x[:, None], balls[:, :, 1] - y[:, None]
    cy, sy = np.cos(yaw)[:, None], np.sin(yaw)[:, None]
    return np.stack([cy * dx + sy * dy, cy * dy - sy * dx, balls[:, :, 2]], axis=-1)


@pytest.mark.parametrize("layout", [("loose", 1.0), ("pile", 1.0)])
def test_no_ball_jumps_or_enters_the_robot_but_by_the_mouth(flows, layout):
    at = _tracks(flows[layout][0])
    step = np.linalg.norm(np.diff(at, axis=0), axis=2)
    low = (at[1:, :, 2] < 0.4) & (at[:-1, :, 2] < 0.4)
    near = np.abs(at[1:, :, :2]).max(axis=2) < 1.0
    # A tick at the roller's own speed over the ball, 6 m/s, is 0.12 m.
    assert step[low & near].max() < 0.13
    inside = (np.abs(at[:, :, 0]) < 0.457 - R) & (np.abs(at[:, :, 1]) < 0.457 - R)
    inside &= (at[:, :, 2] < 0.4) & (at[:, :, 2] > 0.0)
    entered = inside[1:] & ~inside[:-1]
    ticks, balls = np.nonzero(entered)
    assert len(ticks) >= 5
    assert np.abs(at[ticks, balls, 1]).max() < C.half_width
    assert at[ticks, balls, 0].min() > 0.3


def test_it_takes_no_more_than_the_lane_carries(flows):
    for (_, speed), rows in flows.items():
        for row in rows:
            assert row["caught"] <= row["offered"]
            if row["caught"] > 2:
                assert (row["caught"] - 1) / row["span"] < C.lane_speed / (2 * R) + 0.3, speed


def test_it_misses_more_at_speed_and_in_a_pile(flows):
    share = {k: np.mean([r["caught"] / r["offered"] for r in v]) for k, v in flows.items()}
    assert share["loose", 1.0] > 0.7
    assert share["loose", 3.0] < share["loose", 1.0] - 0.2
    assert share["pile", 1.0] < share["loose", 1.0] - 0.2


@pytest.mark.parametrize(
    ("case", "caught"),
    [
        (Case("single", 1.5), 3),
        (Case("single", 1.5, 0.0, 0.26), 3),
        (Case("single", 1.5, 0.0, 0.42), 0),
        (Case("single", 1.5, 90.0), 0),
        (Case("wall", 1.0), 3),
    ],
    ids=["middle", "near its edge", "outside its width", "sideways", "against a wall"],
)
def test_what_it_catches_of_single_balls(case, caught):
    assert sum(run((case, "new", seed, False, {}))["caught"] for seed in range(40, 43)) == caught


@pytest.mark.parametrize("how", ["roller off", "backwards"])
def test_a_ball_is_not_taken_unless_the_roller_runs_inwards(how):
    sim = rig([(1.4, 0.0, R)])
    c = controls(sim, 1.0, intake=False)
    c.extake[0] = how == "backwards"
    c.wrist_cmd[0] = 1
    for _ in range(100):
        sim.step(c)
        assert not captured(sim)
        assert sim.intake.ours.speed < 0.5


def test_when_nothing_is_shot_it_fills_up_and_then_takes_no_more():
    balls = [(0.9 + 0.16 * k, y, R) for k in range(10) for y in (-0.16, 0.0, 0.16)]
    sim = rig(balls, shoots=False, jam_rate=0.0, jam_rate_abreast=0.0, jam_end_rate=0.0)
    fits = sim.config.in_transit
    for _ in range(300):
        sim.step(controls(sim, 0.6))
        at = [sim.intake.path_s(b) for b in sim.fuel.hoppers[0]]
        assert len(at) <= fits
        assert np.all(-np.diff(at) > 2 * R - 1e-9)
    assert len(at) >= fits - 1
    assert (sim.fuel.state == FuelState.IN_PLAY).sum() == len(balls) - len(at)


def test_it_takes_no_ball_from_behind_another_robot():
    other = RobotEntry(name="other", control="idle", alliance="red",
                       start_pose=(X0 + 1.4, Y0, math.pi / 2), cameras=False)  # fmt: skip
    sim = rig([(1.4 + 0.457 + R + 0.02, 0.0, R)], other)
    for _ in range(100):
        sim.step(controls(sim, 0.8))
        assert not captured(sim)
    assert sim.fuel.state[0] == FuelState.IN_PLAY


def test_only_ours_has_it_and_the_option_takes_it_away():
    other = RobotEntry(name="other", control="idle", alliance="red", start_pose=(12.0, 4.0, 0.0))
    with_it, without = rig([], other), rig([], other, intake=False)
    names = lambda sim: {sim.model.geom(i).name for i in range(sim.model.ngeom)}  # noqa: E731
    extra = names(with_it) - names(without)
    assert extra and all(n.startswith("robot0_") for n in extra)
    assert without.intake.ours is None
    assert not names(without) - names(with_it)


DRIVES = {
    "carpet": ((5.9, 4.0345, 0.0), [(3.0, 0.0, 0.0)] * 40 + [(0.0, 3.0, 4.0)] * 60),
    "over a bump": ((2.6, 5.5, 0.0), [(4.0, 0.0, 0.0)] * 90),
    "a bump on edge": ((2.6, 5.5, 0.8), [(4.5, 0.0, 0.0)] * 90),
}


@pytest.mark.parametrize("where", DRIVES)
def test_the_robot_drives_and_tips_as_before_when_it_touches_nothing(where):
    pose, way = DRIVES[where]
    paths = []
    for intake in (True, False):
        sim = rig([(-2.0, 0.0, R)], intake=intake, pose=pose)
        seat = int(sim.model.joint("robot0_free").qposadr[0])
        path = []
        for chassis in way:
            sim.step(controls(sim, *chassis, intake=False))
            path.append(sim._data.qpos[seat : seat + 7].copy())
        paths.append(np.array(path))
    assert np.abs(paths[0] - paths[1]).max() < 1e-9


def test_it_pushes_a_robot_as_before_with_the_intake_up():
    ends = []
    for intake in (True, False):
        other = RobotEntry(name="other", control="idle", alliance="red",
                           start_pose=(8.8, Y0, math.pi / 2), cameras=False)  # fmt: skip
        sim = rig([(2.0, 0.0, R)], other, intake=intake, pose=(10.0, Y0, 0.0))
        for _ in range(120):
            sim.step(controls(sim, -2.5, intake=False))
        ends.append(sim.state().robot_pose[:, :2].copy())
    assert np.abs(ends[0] - ends[1]).max() < 1e-9
    assert ends[0][1, 0] < 8.6


@pytest.mark.parametrize("let_go", ["intake", "shoot"])
def test_balls_flow_through_at_the_feeds_gap_and_all_leave_after_the_driver_lets_go(let_go):
    balls = [(0.9 + 0.17 * k, 0.0, R) for k in range(16)]
    sim = rig(balls, pose=(2.4, 1.2, math.pi / 2), manual=True, jam_rate=0.0, jam_end_rate=0.0)
    c = controls(sim, 0.0, 1.0)
    c.shoot[0] = True
    shots, taken = [], 0
    for t in range(250):
        if t == 120:
            getattr(c, "intake_active" if let_go == "intake" else "shoot")[0] = False
            taken = 0
        sim.step(c)
        taken += len(captured(sim))
        shots += [t] * sum(getattr(e, "kind", "") == "FIRED" for e in sim.last_events)
    assert len(shots) >= 8
    assert np.median(np.diff(shots)) * 0.02 == pytest.approx(sim.config.feed_times(0)[1], abs=0.03)
    assert taken == 0
    assert sim.state().robot_hopper[0] == 0
