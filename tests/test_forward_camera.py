"""The hypothetical forward camera, `RobotSightConfig.forward_camera`: off, nothing changes."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from pwrdrive.config.models import Config, RobotEntry, RobotSightConfig
from pwrdrive.fakerobot.robot_sight import RobotSight, camera_layout
from pwrdrive.fuel_map.config import load
from pwrdrive.sim2d import match_physics as mp
from pwrdrive.sim2d.match import MatchSim
from pwrdrive.strategist import sight, stamp, tracks
from pwrdrive.strategist.interface import Interface, told_by
from pwrdrive.strategist.mujoco_match import MujocoInterface, MujocoMatch
from pwrdrive.strategist.setup import config_for

ME, PARTNER = 0, 2
HERE = np.array([6.6, 4.03])
OTHERS = [(15.8, 0.8, 0), (15.8, 7.2, 0), (15.0, 0.8, 0), (15.0, 7.2, 0)]
SIMS = {"sim2d": (MatchSim, Interface), "mujoco": (MujocoMatch, MujocoInterface)}


@pytest.fixture(scope="module", params=SIMS)
def plays(request):
    """An interface without the camera and one with it."""
    sim, interface = SIMS[request.param]
    return [
        interface(sim(config_for((ME,), forward=on)[0], 1), np.arange(6) == ME,
                  sensing="real", seed=5)
        for on in (False, True)
    ]  # fmt: skip


def put(play, degrees, away=1.6):
    """The partner so far off the nose, all standing in the open."""
    a = np.radians(degrees)
    partner = (*(HERE + away * np.array([np.cos(a), np.sin(a)])), 0.0)
    poses = np.array([(*HERE, 0.0), OTHERS[0], partner, *OTHERS[1:]], float)
    play.sim.reset(poses, np.array([3], np.uint64))
    play.rng = np.random.default_rng(5)
    play.reset()


def knows(play):
    for _ in range(12):
        play.sense()
    return bool(play.tracks.known[0, ME, PARTNER])


@pytest.mark.parametrize("degrees", [-7.0, -4.0, 0.0])
def test_a_partner_in_the_gap_is_known_only_with_it(plays, degrees):
    known = []
    for play in plays:
        put(play, degrees)
        known.append(knows(play))
    assert known == [False, True]


@pytest.mark.parametrize("degrees", [-45.0, 45.0])
def test_a_partner_beside_the_gap_is_known_either_way(plays, degrees):
    for play in plays:
        put(play, degrees)
        assert knows(play)


def test_a_partner_against_the_nose_is_known_only_with_it(plays):
    known = []
    for play in plays:
        put(play, 0.0, 1.0)
        known.append(knows(play))
    assert known == [False, True]


def test_another_robot_hides_the_partner_from_it_too(plays):
    play = plays[1]
    put(play, 0.0, 3.0)
    play.sim.state.pose[0, 1] = *(HERE + (1.4, 0.0)), 0.5 * np.pi
    assert not knows(play)


def test_the_built_cameras_draw_the_same_errors_with_it(plays):
    for play in plays:
        put(play, 0.0)
    a, b = (p.sight for p in plays)
    np.testing.assert_array_equal(a.mount, b.mount[:, :, : sight.FITTED])
    np.testing.assert_array_equal(a.draw, b.draw)
    np.testing.assert_array_equal(plays[0].tracks.rng, plays[1].tracks.rng)
    assert b.mount[:, :, sight.FITTED :].any()


def test_a_ball_in_the_gap_is_seen_only_with_it(plays):
    seen = []
    for play in plays:
        put(play, 90.0)
        B, E = play.sim.balls, play.sight
        B.state[:] = mp.WAITING
        B.pos[0, 0], B.vel[0, 0], B.state[0, 0] = (*(HERE + (2.5, 0.0)), 0.075), 0.0, mp.FIELD
        sight.forget(E, np.arange(1), np.random.default_rng(1))
        for _ in range(8):
            play.sim.game.tick[:] += 4
            play.sim._each(sight.look_part, play.sim.state, play.sim.bots, play.sim.body, B,
                           play.sim.game, E, play.brain.learns)  # fmt: skip
        seen.append(bool(E.at[0, ME, 0] >= 0))
    assert seen == [False, True]


def test_the_dash_feed_knows_a_partner_in_the_gap_only_with_it():
    shown = []
    for on in (False, True):
        robots = tuple(RobotEntry(name=str(i)) for i in range(2))
        config = Config(robots=robots, robot_sight=RobotSightConfig(forward_camera=on))
        eyes = RobotSight(SimpleNamespace(config=config), 0, [1], [1, 1])
        poses = np.array([(*HERE, 0.0), (*(HERE + (3.0, -0.2)), 0.0)])
        for k in range(50):
            eyes.step(SimpleNamespace(robot_pose=poses, sim_time=0.02 * k))
        shown.append(eyes.shown[0] > 0.5)
    assert shown == [False, True]


def test_it_is_off_unless_asked_for():
    assert not RobotSightConfig().forward_camera and not Config().robot_sight.forward_camera
    assert "robot_sight" not in Config().model_dump()
    config = config_for((ME,))[0]
    assert not config.robot_sight.forward_camera
    plain = tracks.tracks(True, config, 1, 6, (0.4, 0.4), np.zeros((0, 6)), 0.6)
    np.testing.assert_array_equal(plain.cams, camera_layout())
    assert len(plain.cams) == 4 and sight.camera_rows(load(), False).shape[0] == 4
    np.testing.assert_array_equal(camera_layout(True)[:4], camera_layout())
    np.testing.assert_array_equal(sight.camera_rows(load(), True)[:4], load().cameras)


def test_matches_with_it_are_told_apart_and_the_policy_is_still_taken():
    off, on = (told_by(config_for((ME,), forward=f)[0]) for f in (False, True))
    assert stamp.FORWARD not in json.dumps(off) and stamp.tag(on) != stamp.tag(off)
    assert stamp.without_forward(on) == off == stamp.without_forward(off)
