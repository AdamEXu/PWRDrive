"""What may differ from the config in each robot, in both simulators: its shooting rate, the scatter
of its shots, the balls its intake refuses, the pose, height and speeds it aims by and when it
readies its shooter."""

from __future__ import annotations

import math

import numpy as np
import pytest

from pwrdrive.core.fuel import FuelState
from pwrdrive.core.shooter import BY_BALL, READIED, SPREAD, STOWED
from pwrdrive.sim2d import match_game as mg
from pwrdrive.sim2d import match_physics as mp
from pwrdrive.sim2d.simref import Sim2d
from pwrdrive.simref.api import FLYING, HELD, ROBOT, STRUCTURE, Command
from pwrdrive.simref.behaviours.base import ball, scenario
from pwrdrive.simref.mujoco_sim import MujocoSim
from pwrdrive.simref.scenario import ARM_DOWN, AT_MOUTH, AT_MUZZLE, Robot

HOME = (2.4, 4.0345, 0.0)
OPEN, AWAY = (8.27, 3.0, 0.0), (8.27, 7.0, 0.0)


class World:
    def __init__(self, kind):
        self.sim = kind()
        self.mujoco = kind is MujocoSim

    def start(self, *poses, seed=0, balls=(), ours=(0,), spare=1):
        robots = [Robot("blue" if k % 2 == 0 else "red", p) for k, p in enumerate(poses)]
        s = scenario(0, robots, balls=list(balls), rules="manual", ours=ours, spare=spare)
        s.seed = seed
        self.frame, self.n = self.sim.start(s), len(robots)
        options = self.options()
        options["rate"][:] = 1.0
        options["scatter"][:] = options["refuse"][:] = 0.0

    def options(self):
        s = self.sim.sim
        if self.mujoco:
            return dict(rate=s.intake.rate, refuse=s.intake.refuse, scatter=s.shooting.scatter,
                        believed=s.shooting.believed, readied=s.shooting.readied,
                        gauged=s.shooting.gauged, gauge=s.shooting.gauge)  # fmt: skip
        G = s.game
        return dict(rate=G.rate[0], refuse=G.refuse[0], scatter=G.scatter[0],
                    believed=G.perr[0], readied=G.readied[0],
                    gauged=G.gauged[0], gauge=G.gauge[0])  # fmt: skip

    def tell(self, robot=0, **values):
        for name, value in values.items():
            self.options()[name][robot] = value

    def step(self, ticks=1, *chassis, intake=(), give=None):
        c = Command.zeros(self.n)
        for i, v in enumerate(chassis):
            c.chassis[i] = v
        c.intake_active[list(intake)] = True
        c.wrist_cmd[:] = ARM_DOWN
        if give is not None:
            c.give[0] = give
        for _ in range(ticks):
            self.frame = self.sim.step(c)
            c.give[:] = 0
        return self.frame

    def velocity(self, b):
        s = self.sim.sim
        if not self.mujoco:
            flying = s.balls.state[0, b] == mp.FLYING
            return (s.game.v0 if flying else s.balls.vel)[0, b].copy()
        if s.fuel.state[b] == FuelState.IN_FLIGHT:
            return next(f.v0 for f in s.shooting.pending_flights() if f.ball == b).copy()
        return s._data.qvel[s.fuel.dof_slice(b)][:3].copy()


@pytest.fixture(
    params=(pytest.param(MujocoSim, marks=pytest.mark.build("box")), Sim2d),
    ids=("mujoco", "sim2d"),
)
def world(request):
    return World(request.param)


def launches(w, shots, every):
    """Direction and speed of balls that leave one by one."""
    out = []
    for _ in range(shots):
        w.step(give=AT_MUZZLE)
        for _ in range(every):
            was = w.frame.ball_state.copy()
            f = w.step()
            for b in np.flatnonzero((f.ball_state == FLYING) & (was != FLYING)):
                x, y, z = w.velocity(b)
                out.append((math.atan2(y, x), math.hypot(x, y, z)))
    return np.array(out)


def test_as_it_stands_nothing_differs(world):
    world.sim.start(scenario(0, [Robot("blue", HOME)]))
    options = world.options()
    assert (options["rate"] == 1.0).all() and (options["readied"] == BY_BALL).all()
    assert not any(options[k].any() for k in ("scatter", "refuse", "believed", "gauged"))


def test_the_rate_is_a_multiple_of_the_configs(world):
    gaps = {}
    for rate in (1.0, 0.5):
        world.start(HOME, spare=12)
        world.tell(rate=rate)
        left, was = [], 0
        for t in range(500):
            flown = int((world.step(give=AT_MOUTH if t < 400 else None).ball_state == FLYING).sum())
            if flown > was:
                left.append(t)
            was = flown
        gaps[rate] = np.median(np.diff(left))
        assert len(left) >= 5
    assert gaps[0.5] == pytest.approx(2.0 * gaps[1.0], rel=0.12)


def test_shots_scatter_by_that_much_and_by_the_seed(world):
    def shots(scatter, seed, count):
        world.start(HOME, seed=seed, spare=count)
        world.tell(scatter=scatter)
        return launches(world, count, 40)

    still, wide, again = shots(0.0, 1, 12), shots(1.0, 1, 60), shots(1.0, 1, 12)
    assert len(still) == 12 and len(wide) == 60
    assert np.ptp(still[4:], axis=0).max() < 0.03
    np.testing.assert_array_equal(again, wide[:12])
    assert not np.array_equal(shots(1.0, 2, 12), again)
    turned, faster = wide[:, 0] - still[-1, 0], wide[:, 1] / still[-1, 1] - 1.0
    assert turned.std() == pytest.approx(SPREAD[0], rel=0.3)
    assert faster.std() == pytest.approx(SPREAD[1], rel=0.3)
    assert abs(turned.mean()) < 0.025 and abs(faster.mean()) < 0.0125


@pytest.mark.build("box")
def test_the_robot_that_holds_strays_back_does_not_know_its_scatter(monkeypatch):
    world = World(MujocoSim)
    world.start(HOME, spare=12)
    world.tell(scatter=1.0)
    asked = []
    shooting = world.sim.sim.shooting
    monkeypatch.setattr(shooting, "_strays", lambda i, p0, v0: asked.append(v0) and False)
    left = launches(world, 12, 40)
    asked = np.array(asked)
    assert np.arctan2(asked[4:, 1], asked[4:, 0]).std() < 0.005 < 0.02 < left[4:, 0].std()


def test_a_refused_ball_bounces_off_ahead(world):
    for refuse in (0.0, 1.0):
        world.start(OPEN, AWAY, balls=[ball(9.17, 3.0)])
        world.tell(refuse=refuse)
        fastest, held = 0.0, False
        for _ in range(90):
            f = world.step(1, (0.6, 0.0, 0.0), intake=[0])
            held |= f.ball_state[0] == HELD
            fastest = max(fastest, world.velocity(0)[0])
        assert held == (refuse == 0.0)
    assert fastest > 1.0


def test_each_robot_refuses_for_itself(world):
    world.start(OPEN, AWAY, balls=[ball(9.17, 3.0), ball(9.17, 7.0)], ours=(0, 1))
    world.tell(1, refuse=1.0)
    taken = set()
    for _ in range(90):
        f = world.step(1, (0.6, 0.0, 0.0), (0.6, 0.0, 0.0), intake=[0, 1])
        taken |= set(f.ball_owner[f.ball_state == HELD].tolist())
    assert taken == {0}


def test_it_aims_from_where_it_believes_it_is(world):
    def aimed(pose, error):
        world.start(pose)
        world.tell(believed=error, readied=READIED)
        f = world.step(100)
        return float(f.turret[0]), f.rpm[0].mean()

    x, y, yaw = HOME
    for dx, dy, turn in ((0.0, 0.8, 0.0), (-0.7, 0.0, 0.0), (0.0, 0.0, 0.3)):
        there, far = aimed((x + dx, y + dy, yaw + turn), 0.0)
        got, rpm = aimed(HOME, (dx, dy, turn))
        assert got == pytest.approx(there, abs=0.02) and rpm == pytest.approx(far, rel=0.01)
    assert abs(aimed(HOME, 0.0)[0] - got) > 0.25


def aims(world, speed, gauge=None):
    """Wheel speed and turret target, tick by tick, of a robot that takes itself to stand still."""
    world.start(HOME)
    world.tell(readied=READIED)
    if gauge is not None:
        world.tell(gauged=True, gauge=gauge)
    s, out = world.sim.sim, []
    for _ in range(60):
        world.tell(believed=HOME - world.frame.pose[0])
        f = world.step(1, speed)
        to = s.shooting.shooter.turret_target if world.mujoco else s.game.turret_to[0]
        out.append((f.rpm_set[0], to[0]))
    return np.array(out)


def test_told_its_height_and_speeds_it_aims_by_those_and_not_the_true_ones(world):
    fast, still, told = (0.4, 1.5, 0.8), (0.0, 0.0, 0.0), (0.27, 0.5, -0.9, 0.3)
    np.testing.assert_allclose(aims(world, fast, told), aims(world, still, told), atol=1e-9)
    assert np.abs(aims(world, fast) - aims(world, still))[-1].min() > 0.01


def test_the_shooter_is_readied_by_a_ball_or_as_told(world):
    def rpm(readied, give):
        world.start(HOME)
        world.tell(readied=readied)
        world.step(give=give)
        flew = False
        for _ in range(100):
            flew |= FLYING in world.step().ball_state
        return world.frame.rpm[0].mean(), flew

    idle, _ = rpm(BY_BALL, None)
    ready, _ = rpm(READIED, None)
    assert ready > 1.2 * idle
    assert rpm(BY_BALL, AT_MUZZLE)[1] and rpm(READIED, AT_MUZZLE)[1]
    stowed, flew = rpm(STOWED, AT_MUZZLE)
    assert stowed == pytest.approx(idle, rel=0.01) and not flew


def test_a_new_match_keeps_the_robot_and_forgets_its_state(world):
    world.start(HOME)
    world.tell(rate=0.5, scatter=0.7, refuse=0.1, believed=0.2, readied=READIED, gauged=True)
    s = world.sim.sim
    s.reset(1) if world.mujoco else s.reset(np.array([HOME]), 1, stage=False)
    o = world.options()
    assert (o["rate"][0], o["scatter"][0], o["refuse"][0]) == (0.5, 0.7, 0.1)
    assert not o["believed"].any() and not o["gauged"].any() and o["readied"][0] == BY_BALL


@pytest.mark.parametrize("what", ("wall", "robot"))
def test_whoever_counts_the_hard_hits_in_2d_finds_each_once(what):
    world = World(Sim2d)
    poses = [(14.6, 6.0, 0.0)] if what == "wall" else [(7.5, 4.03, 0.0), (9.6, 4.03, math.pi / 2)]
    world.start(*poses)
    E = world.sim.sim.game.episodes[0, 0]
    found, longest = [], 0.0
    for v, ticks in ((2.0, 60), (-1.5, 40), (2.0, 60)):
        for _ in range(ticks):
            touch = world.step(1, (v, 0.0, 0.0)).touch[0]
            for q in E[E[:, 0] != 0.0]:
                longest = max(longest, q[6])
            for q in E[(E[:, 0] != 0.0) & (E[:, mg.COUNTED] == 0.0) & (E[:, 1] >= 1.2)]:
                found.append(int(q[mg.STRUCK]))
            E[E[:, 0] != 0.0, mg.COUNTED] = 1.0
    assert found.count(-1 if what == "wall" else 1) == len(found) == 2
    assert longest > 2 and touch & (STRUCTURE if what == "wall" else ROBOT)
