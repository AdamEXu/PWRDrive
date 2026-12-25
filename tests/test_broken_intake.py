"""A destroyed intake takes in and moves no ball until the match is reset, in both simulators, and
self-driving plays on without it."""

from __future__ import annotations

import copy
import math
from types import SimpleNamespace

import numpy as np
import pytest

from pwrdrive.config import load_config
from pwrdrive.core import fouls as fl
from pwrdrive.core.fuel import FuelState
from pwrdrive.fsd.goals import Kind, Plan
from pwrdrive.fsd.rig import CONFIG, Rig, mirrored
from pwrdrive.sim2d import match_physics as mp
from pwrdrive.sim2d.simref import Sim2d
from pwrdrive.simref.api import FLYING, HELD, Command
from pwrdrive.simref.behaviours.base import ball, scenario
from pwrdrive.simref.mujoco_sim import MujocoSim
from pwrdrive.simref.scenario import ARM_DOWN, ARM_UP, AT_MOUTH, Robot

BOX = pytest.mark.build("box")
OPEN = (8.27, 3.0, 0.0)  # clear carpet
AWAY = (8.27, 7.0, 0.0)


class World:
    """One of the simulators and what a test asks of it."""

    def __init__(self, kind):
        self.sim = kind()

    def start(self, *poses, balls=(), rules="manual", **more):
        robots = [Robot("blue" if k % 2 == 0 else "red", p) for k, p in enumerate(poses)]
        self.frame = self.sim.start(scenario(0, robots, balls=list(balls), rules=rules, **more))
        self.n = len(robots)

    def step(self, ticks, *chassis, intake=(), extake=(), arm=ARM_DOWN, give=()):
        c = Command.zeros(self.n)
        for i, v in enumerate(chassis):
            c.chassis[i] = v
        c.intake_active[list(intake)], c.extake[list(extake)] = True, True
        c.wrist_cmd[:] = arm
        c.give[list(give)] = AT_MOUTH
        for _ in range(ticks):
            self.frame = self.sim.step(c)
            c.give[:] = 0
        return self.frame

    def takers(self, ticks, *chassis, **more):
        """The robots that take a ball in within that time."""
        out = set()
        for _ in range(ticks):
            f = self.step(1, *chassis, **more)
            out |= set(f.ball_owner[f.ball_state == HELD].tolist())
        return out

    def destroy(self, i):
        if isinstance(self.sim, MujocoSim):
            self.sim.sim._intake_damage[i], self.sim.sim._intake_destroyed[i] = 1.0, True
        else:
            self.sim.sim.game.damage[0, i] = 1.0

    def ball_before(self, i, ahead=0.9, b=0):
        x, y, yaw = self.frame.pose[i]
        at = np.array([x + ahead * math.cos(yaw), y + ahead * math.sin(yaw), 0.077])
        if isinstance(self.sim, MujocoSim):
            s = self.sim.sim
            s.fuel._activate_ball(s._data, b, at, np.zeros(3))
            s.fuel.state[b], s.fuel.owner[b] = FuelState.IN_PLAY, -1
        else:
            F = self.sim.sim.balls
            F.pos[0, b], F.vel[0, b], F.state[0, b] = at, 0.0, mp.FIELD


@pytest.fixture(params=(pytest.param(MujocoSim, marks=BOX), Sim2d), ids=("mujoco", "sim2d"))
def world(request):
    return World(request.param)


def ram(w):
    w.start((13.2, 6.0, 0.0), spare=1)
    for _ in range(8):
        w.step(150, (4.0, 0.0, 0.0))
        w.step(80, (-2.0, 0.0, 0.0))
        if w.frame.damage[0] >= 1.0:
            break
    return 0


def rammed_by_a_robot(w):
    w.start((8.27, 3.0, math.pi / 2), (8.27, 7.0, 0.0), spare=1)
    w.step(110, (0.0, 0.0, 0.0), (0.0, -4.4, 0.0))
    w.step(80, (0.0, 0.0, 0.0), (0.0, 2.0, 0.0))
    return 0


def over_bumps(w):
    w.start((2.9, 2.4, 0.0), spare=1)
    for _ in range(12):
        if w.frame.damage[0] >= 1.0:
            break
        w.step(150, (2.5, 0.0, 0.0))
        w.step(150, (-2.5, 0.0, 0.0), arm=ARM_UP)
        w.step(60)
    w.step(60, (-1.0, 0.0, 0.0))
    return 0


def under_a_trench(w):
    w.start((2.8, 0.6387, 0.0), spare=1)
    w.step(160, arm=ARM_UP)
    w.step(60, (2.0, 0.0, 0.0), arm=ARM_UP)
    w.step(100, (-1.0, 0.0, 0.0))
    return 0


@pytest.mark.parametrize("breaks", (ram, rammed_by_a_robot, over_bumps, under_a_trench))
def test_an_intake_broken_in_any_way_takes_in_nothing(world, breaks):
    i = breaks(world)
    assert world.frame.damage[i] >= 1.0, "the intake did not break"
    world.step(80)
    world.ball_before(i)
    yaw = world.frame.pose[i, 2]
    ahead = 0.6 * math.cos(yaw), 0.6 * math.sin(yaw), 0.0
    assert not world.takers(90, *[ahead] * (i + 1), intake=[i])
    assert world.frame.damage[i] >= 1.0


@pytest.mark.parametrize("robot", (0, 1), ids=("ours", "another"))
def test_only_the_broken_intake_moves_balls(world, robot):
    for broken in (False, True):
        world.start(OPEN, AWAY, spare=1)
        if broken:
            world.destroy(robot)
        world.step(20)
        world.ball_before(robot, 0.66)
        before = world.step(1).ball_pos[0].copy()
        if broken:
            assert not world.takers(60, intake=[robot])
            assert np.hypot(*(world.frame.ball_pos[0] - before)[:2]) < 0.05
        else:
            assert world.takers(60, intake=[robot]) == {robot}


def test_each_robot_like_ours_loses_only_its_own_intake(world):
    world.start(OPEN, AWAY, (6.27, 5.0, 0.0), spare=3, ours=(0, 1, 2))
    world.destroy(1)
    world.step(20)
    for i in range(3):
        world.ball_before(i, b=i)
    assert world.takers(90, *[(0.6, 0.0, 0.0)] * 3, intake=[0, 1, 2]) == {0, 2}


@pytest.mark.parametrize("robot", (0, 1), ids=("ours", "another"))
def test_balls_inside_go_out_through_the_shooter_and_not_the_intake(world, robot):
    world.start(OPEN, AWAY, spare=1)
    world.step(1, give=[robot])
    assert world.frame.held[robot] == 1
    world.destroy(robot)
    assert world.step(4, extake=[robot]).held[robot] == 1
    seen = [world.step(1).ball_state[0] for _ in range(250)]
    assert FLYING in seen or world.frame.jammed[robot]


def test_the_next_match_has_a_whole_intake(world):
    world.start(OPEN, spare=1)
    world.destroy(0)
    world.step(5)
    world.start(OPEN, balls=[ball(9.17, 3.0)])
    assert world.takers(90, (0.6, 0.0, 0.0), intake=[0]) == {0}
    assert world.frame.damage[0] == 0.0


def test_under_the_old_rules_it_works_on(world):
    world.start(OPEN, spare=1, rules="old")
    world.destroy(0)
    world.step(20)
    world.ball_before(0)
    assert world.takers(90, (0.6, 0.0, 0.0), intake=[0]) == {0}


@pytest.fixture(scope="module", params=("blue", "red"))
def rig(request):
    config = load_config(CONFIG)
    return Rig(3, config if request.param == "blue" else mirrored(config))


def _destroy(rig):
    rig.sim._intake_damage[0], rig.sim._intake_destroyed[0] = 1.0, True
    rig.state = rig.sim.state()


def test_self_driving_defends_once_its_intake_is_broken(rig):
    pilot = rig.pilot
    while int(rig.state.match.match_state) != 2:
        rig.step()
    rig.step()
    assert pilot.engage(rig.state) == ""
    for _ in range(150):
        rig.step()
    assert pilot.engaged and pilot.plan is not Plan.DEFEND
    _destroy(rig)
    charged = rig.sim.fouls.count[0, 0].copy()
    near, moved, defended = [], 0.0, 0
    for _ in range(1500):
        was, taken = rig.state.robot_pose[0, :2].copy(), int(rig.state.robot_hopper[0])
        rig.step()
        s = rig.state
        assert pilot.engaged and int(s.robot_hopper[0]) <= taken
        assert not s.robot_intake_down[0] or defended < 60
        assert all(g is None or g.kind is not Kind.PICKUP for g in (pilot.goal, pilot.beyond))
        moved += float(np.hypot(*(s.robot_pose[0, :2] - was)))
        if pilot.plan is Plan.DEFEND:
            defended += 1
            near.append(min(np.hypot(*(s.robot_pose[3:, :2] - s.robot_pose[0, :2]).T)))
    assert defended > 1000 and moved > 8.0
    assert np.median(near[500:]) < 3.0, "it is not near any opponent"
    assert (rig.sim.fouls.count[0, 0] - charged)[[fl.G403, fl.G416, fl.G420]].sum() == 0
    assert "defending" in pilot.doing(rig.state)[0]
    state = rig.state
    whole = copy.copy(state)
    whole.robot_intake_destroyed = np.zeros_like(state.robot_intake_destroyed)
    pilot.drive(whole)
    assert pilot.stop is None and pilot.plan is not Plan.DEFEND
    pilot.disengage()
    pilot.preview(state)
    assert pilot.path is not None
    pilot.refresh(state)
    assert pilot.ahead(state, 20, 0.1).shape == (20, 2)
    assert pilot.engage(state) == ""


def test_self_driving_waits_out_auto_on_its_own_side():
    rig = Rig(4)
    _destroy(rig)
    assert rig.pilot.engage(rig.state) == ""
    for _ in range(900):
        rig.step()
        assert rig.pilot.engaged and rig.state.robot_pose[0, 0] < 8.27
    assert rig.sim.fouls.count[0, 0].sum() == 0


def test_the_post_is_between_the_opponent_and_its_hub(rig):
    g = rig.pilot.goals
    flip = (lambda x, y: (g.length - x, g.width - y)) if g.red else (lambda x, y: (x, y))
    for at in ((8.27, 2.0), (10.0, 6.0), (14.0, 4.0), (15.5, 1.5)):
        post = g.post(flip(6.0, 5.5), *flip(*at))
        x, y = flip(*post.xy)
        assert 0.5 < math.hypot(x - at[0], y - at[1]) < 2.3
        late = flip(*g.post(flip(6.0, 5.5), *flip(*at), climbs=True).xy)
        assert g.length - late[0] >= 3.7
        assert g.field.clearance(*post.xy) >= 0.6


def test_the_post_is_never_beside_the_opponent(rig):
    g = rig.pilot.goals
    for x in np.arange(0.8, g.length - 0.7, 0.4):
        for y in np.arange(0.8, g.width - 0.7, 0.4):
            if g.field.clearance(x, y) >= 0.5:
                for climbs in (False, True):
                    post = g.post((8.27, 3.0), x, y, climbs)
                    assert post.distance(x, y) >= 1.5, (x, y, climbs, post.xy)


def test_the_nearest_opponent_is_marked_and_kept():
    from pwrdrive.fsd.goals import Goals

    mark = lambda *a: Goals.mark(SimpleNamespace(), *a)  # noqa: E731
    them, none = np.array([(9.0, 2.0), (10.0, 6.0), (14.0, 4.0)]), np.zeros(3)
    assert mark((8.0, 3.0), them, none) == 0
    assert mark((8.0, 3.0), them, np.array([0, 3, 0])) == 1
    assert mark((8.5, 4.0), them, none, 1) == 1
