"""Whole matches in the fast simulator: what the kit in `pwrdrive.simref` does not look at."""

import json
import math

import mujoco
import numpy as np
import pytest

from pwrdrive.core import aiming, strikes
from pwrdrive.core.model import build_model
from pwrdrive.fuel_map import geometry as fg
from pwrdrive.fuel_map.config import field_occluders, load
from pwrdrive.fuel_map.fast import CLEAN, FastFuelMap
from pwrdrive.sim2d import match_config as mc
from pwrdrive.sim2d import match_game as mg
from pwrdrive.sim2d import match_physics as mp
from pwrdrive.sim2d.match import MatchSim
from pwrdrive.sim2d.simref import Sim2d
from pwrdrive.simref.api import FIELD, HELD, run
from pwrdrive.simref.behaviours import ALL
from pwrdrive.simref.behaviours.base import ball, go, scenario
from pwrdrive.simref.behaviours.matches import match
from pwrdrive.simref.drivers import config_of
from pwrdrive.simref.mujoco_sim import MujocoSim
from pwrdrive.simref.scenario import Robot, Scenario

SCENE = match("script", 160)
POSES = np.array([r.pose for r in SCENE.robots])
SCRIPTED = np.array([True, True, False, True, True, False])


@pytest.fixture(scope="module")
def config():
    return config_of(SCENE)


def play(sim, ticks, each=None):
    who = np.tile(SCRIPTED, (sim.worlds, 1))
    for _ in range(ticks):
        sim.scripted(who)
        sim.step()
        if each:
            each()


def test_a_match_depends_on_its_seed_alone(config):
    seeds = np.array([11, 12, 13], np.uint64)
    many = MatchSim(config, 3, threads=2)
    many.reset(POSES, seeds)
    many.start()
    play(many, 150)
    alone = MatchSim(config, 1)
    for w in (0, 2):
        alone.reset(POSES, seeds[w : w + 1])
        alone.start()
        play(alone, 150)
        np.testing.assert_array_equal(alone.balls.pos[0], many.balls.pos[w])
        np.testing.assert_array_equal(alone.bots.pos[0], many.bots.pos[w])


def test_resetting_one_world_leaves_the_others_alone(config):
    a, b = (MatchSim(config, 2, threads=1) for _ in range(2))
    for sim in (a, b):
        sim.reset(POSES, np.array([1, 2], np.uint64))
        sim.start()
        play(sim, 60)
    a.reset(POSES, np.array([6], np.uint64), which=[False, True])
    np.testing.assert_array_equal(a.balls.pos[0], b.balls.pos[0])
    assert a.game.tick[1] == 0 or a.game.clock[1] < 0
    play(a, 60)
    play(b, 60)
    np.testing.assert_array_equal(a.balls.pos[0], b.balls.pos[0])


def test_no_ball_is_lost_and_ours_holds_no_more_than_flow_through_it(config):
    sim = MatchSim(config, 2, threads=1)
    sim.reset(POSES, 3)
    sim.start()
    inside = []

    def look():
        F, G = sim.balls, sim.game
        assert np.isfinite(F.pos).all() and np.isfinite(sim.bots.pos).all()
        held = (F.state == mp.HELD).sum(1)
        assert (held == G.path_n.sum(1)).all()
        lying = F.pos[F.state == mp.FIELD]
        assert lying[:, 2].min() > 0.0
        assert (lying[:, 0] > -1.0).all() and (lying[:, 0] < 17.6).all()
        inside.append(G.path_n[:, 0].copy())

    play(sim, 1200, look)
    assert 1 <= np.max(inside) <= sim.rules.intake.limit_flow


def test_the_aim_is_the_shared_one(config):
    rules, game, rng = mc.rules(config, strikes.NONE), mc.game(1, 1, 1), np.random.default_rng(0)
    hubs, high = rules.field.hub, rules.field.open_z
    for k in range(300):
        game.alliance[0, 0] = k % 2
        pose = rng.uniform((1.0, 0.5, -3.1), (15.5, 7.5, 3.1))
        vel = rng.uniform(-3.5, 3.5, 3)
        aim = np.full(2, np.nan) if k % 3 else rng.uniform((0, 0), (16, 8))
        z = 0.13 if k % 5 else rng.uniform(1.0, 2.0)
        hub = hubs[k % 2]
        there = (*hub, high) if mg.at_own_hub(hub, aim) else (*aim, mp.BALL_R)
        want = aiming.shot(config, (pose[0], pose[1], z, pose[2]), vel, there, robot=0)
        got = mg.aim_at(game, rules, 0, 0, pose, z, *vel, aim)
        assert got[0] == pytest.approx(want.distance, abs=1e-9)
        assert abs(math.remainder(got[1] - want.turret, math.tau)) < 1e-9
        assert abs(math.remainder(got[2] - want.azimuth, math.tau)) < 1e-9


@pytest.mark.parametrize(
    "name, condition, ticks, close",
    [
        ("robot pushing one ball", "3 m/s", 80, 0.002),
        ("balls between a robot and a wall", "five balls, 1.5 m/s", 105, 0.01),
        ("taking in one ball", "1 m/s, sideways", 100, 0.002),
    ],
)
def test_one_run_goes_as_in_mujoco(name, condition, ticks, close):
    scene = next(s for s in ALL[name].scenarios("check", 1) if s.condition == condition)
    theirs, ours = run(MujocoSim(), scene), run(Sim2d(), scene)
    np.testing.assert_allclose(ours.ball_pos[:ticks], theirs.ball_pos[:ticks], atol=close)
    np.testing.assert_allclose(ours.pose[:ticks, :, :2], theirs.pose[:ticks, :, :2], atol=close)


def nose_to_nose(model, i, j, gap):
    """How stiff MuJoCo makes each contact of robots i and j, by the parts that touch."""
    data, found = mujoco.MjData(model), {}
    for robot, x, turn in ((i, 8.0 - gap / 2, (1, 0, 0, 0)), (j, 8.0 + gap / 2, (0, 0, 0, 1))):
        at = model.joint(f"robot{robot}_free").qposadr[0]
        data.qpos[at : at + 2], data.qpos[at + 3 : at + 7] = (x, 4.0), turn
    mujoco.mj_forward(model, data)
    for c in data.contact:
        names = [model.geom(int(g)).name for g in c.geom]
        if {n.split("_")[0] for n in names} == {f"robot{i}", f"robot{j}"}:
            found[frozenset(names)] = [*c.solref, *c.solimp[:3]]
    return found


def test_an_intake_is_as_stiff_as_in_mujoco_whoever_carries_it(config):
    assert config.our_intake.robot == 0
    empty = dict(pool_size=0, depot_count=0, chute_count=0, preload=0)
    model = build_model(config.model_copy(update={"fuel": config.fuel.model_copy(update=empty)}))
    table = MatchSim(config, 1).body.contact[:, :5]
    for i, two_arms in ((0, mp.P_TWO_ARMS), (2, mp.P_ARM)):
        arms, close = (nose_to_nose(model, i, 1, gap) for gap in (1.2, 1.0))
        both = frozenset((f"robot{i}_intake", "robot1_intake"))
        np.testing.assert_allclose(table[two_arms], arms[both], atol=1e-12)
        for a, b in ((i, 1), (1, i)):
            kind = mp.P_OUR_ARM if a == 0 else mp.P_ARM
            met = close[frozenset((f"robot{a}_intake", f"robot{b}_box"))]
            np.testing.assert_allclose(table[kind], met, atol=1e-12)


@pytest.mark.parametrize("first", [0, 1], ids=["ours and another", "two others"])
def test_two_robots_nose_to_nose_part_as_in_mujoco(first):
    aside = [Robot("blue", (1.5, 7.0, 0.0))] * first
    robots = [*aside, Robot("blue", (6.9, 4.0, 0.0)), Robot("red", (9.3, 4.0, math.pi))]
    drive = [go(0, first, 3.0, intake=True), go(0, first + 1, -3.0, intake=True)]
    scene = scenario(60, robots, schedule=drive)
    theirs, ours = run(MujocoSim(), scene), run(Sim2d(), scene)
    assert (theirs.touch[:, first] > 0).any()
    np.testing.assert_allclose(ours.pose[..., :2], theirs.pose[..., :2], atol=0.003)


@pytest.mark.parametrize("gap, speed", [(1.2, 1.5), (0.9, 3.0)])
def test_two_of_ours_meet_intake_to_intake_as_in_mujoco(gap, speed):
    robots = [Robot("blue", (1.5, 7.0, 0.0)), Robot("blue", (8.27 - gap, 4.0, 0.0)),
              Robot("red", (1.5, 1.0, 0.0)), Robot("red", (8.27 + gap, 4.1, math.pi))]  # fmt: skip
    drive = [go(0, 1, speed, intake=True), go(0, 3, -speed, intake=True)]
    scene = scenario(60, robots, schedule=drive, ours=(1, 3), balls=[ball(8.0, 4.0)])
    theirs, ours = run(MujocoSim(), scene), run(Sim2d(), scene)
    assert (theirs.touch[:, 1] > 0).any()
    taken = [[(c.robot, c.tick) for c in rec.went(FIELD, HELD)] for rec in (theirs, ours)]
    assert taken[0] == taken[1] and taken[0]
    before = taken[0][0][1]
    np.testing.assert_allclose(ours.pose[..., :2], theirs.pose[..., :2], atol=0.005)
    np.testing.assert_allclose(ours.ball_pos[:before], theirs.ball_pos[:before], atol=0.01)


def test_four_of_ours_on_both_alliances(config):
    which = (0, 1, 3, 4)
    parts = {k: getattr(config, k).model_copy(update={"robot": which})
             for k in ("our_intake", "our_shooter")}  # fmt: skip
    sim = MatchSim(config.model_copy(update=parts), 2, threads=1)
    ours = np.isin(np.arange(6), which)
    np.testing.assert_array_equal(sim.bots.ours, np.tile(ours, (2, 1)))
    np.testing.assert_array_equal(sim.game.stores, np.tile(~ours, (2, 1)))
    np.testing.assert_array_equal(sim.rules.launch.check_once, ours)
    sim.reset(POSES, 3)
    sim.start()
    shot = np.zeros(6, int)

    def look():
        shot[:] += sim.game.left.sum(0)
        assert (sim.game.path_n.sum(1) == (sim.balls.state == mp.HELD).sum(1)).all()

    play(sim, 1000, look)
    assert (shot[list(which)] > 0).all()


def test_a_scenario_says_which_robots_are_like_ours_only_if_it_is_not_the_first():
    s = scenario(1, [Robot("blue", (1, 1, 0))] * 2)
    assert "ours" not in s.to_json() and Scenario.from_json(s.to_json()) == s
    s.ours = (0, 1)
    assert Scenario.from_json(json.loads(json.dumps(s.to_json()))).ours == s.ours


def test_what_the_fuel_map_gets(config):
    sim = MatchSim(config, 2, threads=1)
    sim.reset(POSES, 0)
    balls, pose, others = sim.true_fuel(viewer=1)
    assert balls.shape == (2, sim.pool, 3) and pose.shape == (2, 6) and others.shape == (2, 5, 6)
    shown = np.isfinite(balls).all(-1)
    assert (shown == (sim.balls.state == mp.FIELD)).all() and shown.sum(1).min() > 300
    np.testing.assert_allclose(pose[:, :3], np.tile(POSES[1], (2, 1)), atol=1e-3)
    assert abs(pose[:, 3:]).max() < 0.01
    np.testing.assert_allclose(others[0, :, :2], np.delete(POSES, 1, 0)[:, :2], atol=1e-3)


def test_the_fuel_map_puts_its_cameras_where_the_robot_is(config):
    sim = MatchSim(config, 1, threads=1)
    sim.reset(POSES, 0)
    yaw, pitch, roll = sim.state.pose[0, 1, 2], 0.2, -0.1
    quat = np.array([1.0, 0.0, 0.0, 0.0])
    for angle, axis in ((yaw, (0, 0, 1)), (pitch, (0, 1, 0)), (roll, (1, 0, 0))):
        turn, so_far = np.empty(4), quat.copy()
        mujoco.mju_axisAngle2Quat(turn, np.array(axis, float), angle)
        mujoco.mju_mulQuat(quat, so_far, turn)
    sim.bots.quat[0, 1] = quat
    turned = np.empty(9)
    mujoco.mju_quat2Mat(turned, quat)
    _, pose, _ = sim.true_fuel(viewer=1)
    cam = np.zeros(fg.CAM_SIZE)
    cam[fg.C_X] = 1.0
    axes, at = np.empty((3, 3)), np.empty(3)
    fg.camera_frame(cam, pose[0], axes, at)
    turned = turned.reshape(3, 3)
    np.testing.assert_allclose(axes, turned @ [[0, 0, 1], [-1, 0, 0], [0, -1, 0]], atol=1e-6)
    rests = sim.bots.pos[0, 1] - (0.0, 0.0, sim.body.rest)
    np.testing.assert_allclose(at, rests + turned[:, 0], atol=1e-6)


def test_the_fuel_map_of_a_match_shows_the_balls_that_lie_there(config):
    sim = MatchSim(config, 1, threads=1)
    sim.reset(POSES, 0)
    cfg = load().but(fps=1e6)
    balls, pose, others = sim.true_fuel(viewer=1)
    static = field_occluders()
    fast = FastFuelMap(cfg, 1, balls=sim.pool, robots=5, static=static, limits=CLEAN)
    fast.step(balls, pose, pose, others, 0.08)
    lie = np.zeros(cfg.shape)
    for x, y, _ in balls[0][np.isfinite(balls[0]).all(-1)]:
        fg.splat(lie, 0.0, 0.0, cfg.memory_cell, x, y, 1.0)
    seen = fast.seen[0] > 0.5
    assert fast.amount[0].sum() > 10
    assert np.corrcoef(fast.amount[0][seen], lie[seen])[0, 1] > 0.6
