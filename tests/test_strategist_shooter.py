"""The speeds and the height a shooter aims by, in both simulators: its own estimate if any."""

from dataclasses import replace

import numpy as np
import pytest

from pwrdrive.config.models import OthersConfig
from pwrdrive.learned_driving import pose_error as pe
from pwrdrive.sim2d import match_game as mg
from pwrdrive.sim2d.match import MatchSim
from pwrdrive.sim2d.simref import Sim2d
from pwrdrive.simref.api import Command
from pwrdrive.simref.behaviours.base import scenario
from pwrdrive.simref.behaviours.matches import match as whole
from pwrdrive.simref.drivers import config_of
from pwrdrive.simref.mujoco_sim import MujocoSim
from pwrdrive.simref.scenario import Robot
from pwrdrive.strategist import heat
from pwrdrive.strategist.interface import Interface
from pwrdrive.strategist.mujoco_match import MujocoInterface, MujocoMatch
from pwrdrive.strategist.setup import FIELD, config_for

HOME = np.array([2.4, 3.0, 0.3])
BOX = pytest.mark.build("box")


def aims(kind, speed, gauge=None, ticks=60):
    """(wheel speed, turret target) of every tick of a robot that drives at `speed`, with the pose
    `HOME` believed all the time."""
    kit = kind()
    frame = kit.start(scenario(0, [Robot("blue", tuple(HOME))], rules="manual", spare=1))
    sim, out = kit.sim, []
    s, G = getattr(sim, "shooting", None), getattr(sim, "game", None)
    believed, readied = (s.believed[0], s.readied) if s else (G.perr[0, 0], G.readied[0])
    if gauge is not None:
        on, values = (s.gauged, s.gauge[0]) if s else (G.gauged[0], G.gauge[0, 0])
        on[0], values[:] = True, gauge
    readied[0] = mg.READIED
    c = Command.zeros(1)
    c.chassis[0] = speed
    for _ in range(ticks):
        believed[:] = HOME - frame.pose[0]
        frame = kit.step(c)
        to = s.shooter.turret_target[0] if s else G.turret_to[0, 0]
        out.append((frame.rpm_set[0], to))
    return np.array(out)


@pytest.mark.parametrize("kind", (pytest.param(MujocoSim, marks=BOX), Sim2d))
def test_a_shooter_with_its_own_estimate_does_not_see_the_true_speed(kind):
    fast, told = (0.4, 1.5, 0.8), (0.27, 0.5, -0.9, 0.3)
    np.testing.assert_allclose(aims(kind, fast, told), aims(kind, (0, 0, 0), told), atol=1e-9)
    assert np.abs(aims(kind, fast) - aims(kind, (0, 0, 0)))[-1].min() > 0.01


@pytest.mark.build("box")
def test_both_simulators_aim_alike_by_an_estimate():
    for told in ((0.25, 1.2, -1.5, 0.6), (0.38, -0.8, 1.0, -1.1)):
        a, b = (aims(kind, (0, 0, 0), told, 3) for kind in (MujocoSim, Sim2d))
        np.testing.assert_allclose(a, b, atol=1e-9)


@pytest.mark.build("box")
def test_in_both_a_strategists_shooter_is_told_what_its_robot_estimates():
    robot = Robot("red", (14.141, 1.3, np.pi), drive="fsd", auto="idle")
    s = replace(whole("fsd", 160), robots=[robot], ours=(0,), rules="manual", field_name=FIELD)
    config = config_of(s).model_copy(update={"others": OthersConfig(strength=0.5)})
    told = []
    for match, base in ((MatchSim, Interface), (MujocoMatch, MujocoInterface)):
        sim = match(config, 1)
        play = base(sim, np.array([True]), sensing="real", seed=4, scripted=np.zeros(1, bool))
        for _ in range(2):
            sim.reset(np.array([s.robots[0].pose]), np.array([7], np.uint64))
            if match is MujocoMatch:
                assert not sim.mujoco.shooting.gauged.any()
                assert not sim.mujoco.shooting.believed.any()
            sim.start()
            play.rng = np.random.default_rng(4)
            play.reset()
            for _ in range(12):
                play.step()
        v, G = play.V[0, mg.RED], sim.game
        assert G.gauged[0, 0]
        now, was = (v["e_out"][0, (v["tick"] - k) % pe.RING] for k in (0, 1))
        o = now + heat.WHEELS_AGE * (was - now)
        want = (heat.REST_Z, -o[3], -o[4], o[5])
        np.testing.assert_allclose(G.gauge[0, 0], want, atol=1e-12)
        told.append(G.gauge[0, 0].copy())
        if match is MujocoMatch:
            was = G.gauge[0].copy()
            play.play(1)
            np.testing.assert_array_equal(sim.mujoco.shooting.gauge, was)
            assert sim.mujoco.shooting.gauged.all()
    np.testing.assert_allclose(*told, atol=0.01)


@pytest.mark.build("box")
def test_a_match_in_mujoco_counts_the_balls_left_in_the_chutes():
    config, poses = config_for((0,))
    sim = MujocoMatch(config)
    sim.reset(poses, 1)
    before = sim.game.chute_n[0].copy()
    sim.step()
    left = sim.game.chute_n[0]
    assert left.tolist() == [len(balls) for balls in sim.mujoco._fuel.chutes]
    assert (left < before).all()
