"""Whole matches in the fast simulator: what the kit in `pwrdrive.simref` does not look at."""

import math

import numpy as np
import pytest

from pwrdrive.core import aiming
from pwrdrive.sim2d import match_config as mc
from pwrdrive.sim2d import match_game as mg
from pwrdrive.sim2d import match_physics as mp
from pwrdrive.sim2d.match import MatchSim
from pwrdrive.sim2d.simref import Sim2d
from pwrdrive.simref.api import run
from pwrdrive.simref.behaviours import ALL
from pwrdrive.simref.behaviours.matches import match
from pwrdrive.simref.drivers import config_of
from pwrdrive.simref.mujoco_sim import MujocoSim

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
    rules, game, rng = mc.rules(config), mc.game(1, 1, 1), np.random.default_rng(0)
    hubs, high = rules.field.hub, rules.field.open_z
    for k in range(300):
        game.alliance[0, 0] = k % 2
        pose = rng.uniform((1.0, 0.5, -3.1), (15.5, 7.5, 3.1))
        vel = rng.uniform(-3.5, 3.5, 3)
        aim = np.full(2, np.nan) if k % 3 else rng.uniform((0, 0), (16, 8))
        hub = hubs[k % 2]
        there = (*hub, high) if mg.at_own_hub(hub, aim) else (*aim, mp.BALL_R)
        want = aiming.shot(config, (pose[0], pose[1], 0.13, pose[2]), vel, there, robot=0)
        got = mg.aim_at(game, rules, 0, 0, pose, 0.13, *vel, aim)
        assert got[0] == pytest.approx(want.distance, abs=1e-9)
        assert abs(math.remainder(got[1] - want.turret, math.tau)) < 1e-9
        assert abs(math.remainder(got[2] - want.azimuth, math.tau)) < 1e-9


@pytest.mark.parametrize(
    "name, condition, ticks, close",
    [
        ("robot pushing one ball", "3 m/s", 80, 0.002),
        ("balls between a robot and a wall", "five balls, 1.5 m/s", 200, 0.01),
        ("taking in one ball", "1 m/s, sideways", 100, 0.002),
    ],
)
def test_one_run_goes_as_in_mujoco(name, condition, ticks, close):
    scene = next(s for s in ALL[name].scenarios("check", 1) if s.condition == condition)
    theirs, ours = run(MujocoSim(), scene), run(Sim2d(), scene)
    np.testing.assert_allclose(ours.ball_pos[:ticks], theirs.ball_pos[:ticks], atol=close)
    np.testing.assert_allclose(ours.pose[:ticks, :, :2], theirs.pose[:ticks, :, :2], atol=close)


def test_what_the_fuel_map_gets(config):
    sim = MatchSim(config, 2, threads=1)
    sim.reset(POSES, 0)
    balls, pose, others = sim.true_fuel(viewer=1)
    assert balls.shape == (2, sim.pool, 3) and pose.shape == (2, 6) and others.shape == (2, 5, 6)
    shown = np.isfinite(balls).all(-1)
    assert (shown == (sim.balls.state == mp.FIELD)).all() and shown.sum(1).min() > 300
    np.testing.assert_allclose(pose[:, [0, 1, 5]], np.tile(POSES[1], (2, 1)), atol=1e-3)
    assert abs(pose[:, 2:5]).max() < 0.01
    np.testing.assert_allclose(others[0, :, :2], np.delete(POSES, 1, 0)[:, :2], atol=1e-3)
