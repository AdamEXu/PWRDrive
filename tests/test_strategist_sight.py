"""The list of balls, with which what the map of the fuel costs is measured."""

from dataclasses import replace

import numpy as np
import pytest

from pwrdrive.sim2d import match_physics as mp
from pwrdrive.sim2d.match import MatchSim
from pwrdrive.simref.behaviours.matches import match
from pwrdrive.simref.drivers import config_of
from pwrdrive.strategist import kernel as sk
from pwrdrive.strategist import sight
from pwrdrive.strategist.interface import Interface

W, ME = 16, 0
POSES = np.array([r.pose for r in match("fsd", 160).robots])


class Eyes:
    def __init__(self, cameras=sight.CAMERAS[0]):
        config = config_of(replace(match("fsd", 160), rules="manual"))
        self.sim = s = MatchSim(config, W, threads=1)
        self.sight = sight.sight(True, W, 6, s.balls.state.shape[1], s.body.half,
                                 config.robot_params.robot_height, 3, cameras,
                                 config.field_file)  # fmt: skip

    def look(self):
        s = self.sim
        s._each(sight.look_part, s.state, s.bots, s.body, s.balls, s.game, self.sight,
                np.tile(np.arange(6) == ME, (W, 1)))  # fmt: skip


@pytest.fixture(scope="module")
def eyes():
    return Eyes()


def put(eyes, balls, at=(8.27, 4.03, 0.0)):
    """Our robot in the open, the others away, and only these balls lying about."""
    sim = eyes.sim
    poses = POSES.copy()
    poses[ME] = at
    sim.reset(poses, np.arange(W))
    sim.balls.state[:] = mp.WAITING
    for k, (x, y) in enumerate(balls):
        sim.balls.pos[:, k], sim.balls.vel[:, k] = (x, y, 0.075), 0.0
        sim.balls.state[:, k] = mp.FIELD
    sight.forget(eyes.sight, np.arange(W), np.random.default_rng(1))


def looks(eyes, n):
    for _ in range(n):
        eyes.sim.game.tick[:] += 4
        eyes.look()
    return eyes.sight.at[:, ME] >= 0


def test_it_knows_the_balls_its_cameras_reach_and_about_where(eyes):
    near, far = (10.3, 6.0), (15.8, 4.0)
    put(eyes, [near, far])
    known = looks(eyes, 6)
    assert known[:, 0].mean() > 0.9 and not known[:, 1].any()
    E, k = eyes.sight, known[:, 0]
    off = np.hypot(E.x[k, ME, 0] - near[0], E.y[k, ME, 0] - near[1])
    assert 0.005 < np.median(off) < 0.25 and off.max() < 0.8


def test_the_monochrome_cameras_find_no_balls():
    eyes = Eyes(sight.CAMERAS[1])
    put(eyes, [(10.3, 6.0)])
    assert not looks(eyes, 6).any()


def test_a_hub_hides_what_is_behind_it(eyes):
    put(eyes, [(3.6, 4.03), (6.7, 6.5)], at=(6.4, 4.03, 0.75 * np.pi))
    known = looks(eyes, 6)
    assert not known[:, 0].any() and known[:, 1].mean() > 0.9


def test_a_ball_seen_is_remembered_for_a_short_while(eyes):
    put(eyes, [(10.3, 6.0)])
    assert looks(eyes, 6)[:, 0].mean() > 0.9
    eyes.sim.state.pose[:, ME, :2] = 1.5, 1.5
    held = looks(eyes, int(sight.MEMORY_S / 0.08) - 4)[:, 0]
    assert held.mean() > 0.9
    assert not looks(eyes, 6)[:, 0].any()


def test_a_ball_that_is_gone_is_forgotten_once_its_place_is_seen(eyes):
    put(eyes, [(10.3, 6.0)])
    looks(eyes, 6)
    eyes.sim.balls.state[:, 0] = mp.WAITING
    assert looks(eyes, 3)[:, 0].mean() < 0.1


def test_what_the_robot_stands_on_is_not_waited_for(eyes):
    put(eyes, [(10.3, 6.0)])
    looks(eyes, 6)
    eyes.sim.balls.state[:, 0] = mp.HELD
    eyes.sim.state.pose[:, ME, :2] = 10.0, 6.0
    assert not looks(eyes, 1)[:, 0].any()


def test_choices_use_only_balls_it_knows_of(eyes):
    play = Interface(eyes.sim, np.arange(6) == ME, sensing="real", fuel="list")
    put(eyes, [(10.3, 6.0)])
    play.reset()
    F, B, E = play.F, play.sim.balls, play.sight
    cell = sk.cell_of(F, F.length - 10.3, F.width - 6.0)
    E.at[:] = -1
    assert sk.fuel_in(E, B, 0, ME, 0, F, cell) == -1
    E.x[0, ME, 0], E.y[0, ME, 0], E.at[0, ME, 0] = 10.3, 6.0, 5
    assert sk.fuel_in(E, B, 0, ME, 0, F, cell) == 0
