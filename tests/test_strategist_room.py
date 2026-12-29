"""The room that the strategist's interface leaves to the robots it has tracks of."""

import numpy as np
import pytest
from test_strategist_steer import ME, SCENE, STEP, Net, aside, begin, send

from pwrdrive.sim2d import match_game as mg
from pwrdrive.sim2d.match import MatchSim
from pwrdrive.simref.drivers import config_of
from pwrdrive.strategist import steer

IT = 0


@pytest.fixture(scope="module")
def sim():
    return MatchSim(config_of(SCENE), 1, threads=1)


def alone(x=6.6, y=4.0, yaw=0.0):
    poses = aside()
    poses[ME] = x, y, yaw
    return poses


def facing(sim, gap, speed=(0.0, 0.0), age=0.0, aside=0.0):
    """(ux, uy) allowed to a robot that stands with another one `gap` ahead of it, whose
    path it is off by 0.1 m to the side `aside`."""
    play = begin(sim, alone(), Net(0.0, 0.0, 0.0))
    v = play.V[0, mg.BLUE]
    x, y, yaw = v["x"][ME], v["y"][ME], v["yaw"][ME]
    v["vx"][ME] = v["vy"][ME] = 0.0
    v["track"][ME, :, :2] = 1000.0
    far = steer._reach(np.cos(yaw), np.sin(yaw), yaw, True) + steer.OTHER + steer.ROOM + gap
    v["track"][ME, IT] = x + far * np.cos(yaw), y + far * np.sin(yaw) - 0.1 * aside, *speed
    v["sage"][ME] = age
    return lambda ux, uy: steer.give_room(play.V[0][mg.BLUE], ME, True, ux, uy)


def test_only_the_speed_toward_a_robot_is_held(sim):
    held = facing(sim, 0.1)
    ux, uy = held(2.0, 1.0)
    assert ux == pytest.approx(steer.ROOM_GAIN * 0.1, abs=0.02)
    assert uy == pytest.approx(1.0, abs=0.02)
    assert held(-1.0, 1.0) == (-1.0, 1.0)
    assert facing(sim, 2.0)(2.0, 1.0) == (2.0, 1.0)


def test_it_yields_to_one_that_comes_and_follows_one_that_goes(sim):
    assert facing(sim, 0.1, (-1.5, 0.0))(0.0, 0.0)[0] == pytest.approx(-steer.YIELD, abs=0.02)
    slow, fast = facing(sim, 0.1)(2.0, 0.0)[0], facing(sim, 0.1, (1.5, 0.0))(2.0, 0.0)[0]
    assert fast == pytest.approx(slow + steer.FOLLOW * 1.5, abs=0.02)


def test_an_old_track_holds_nothing(sim):
    assert facing(sim, 0.0, age=steer.FRESH_S + 0.1)(2.0, 0.0) == (2.0, 0.0)


def ahead(sim, room, steps, net=(0.6, 0.0, 0.0)):
    """A driver that wants straight on, with a robot parked 2 m ahead: where it is every step."""
    poses = alone(6.4)
    poses[IT] = 8.4, 4.0, 0.0
    play = begin(sim, poses, Net(*net), room=room, near=False)
    xs = []
    for _ in range(steps):
        send(play, 10.0, 4.0, 1.8, stop=False)
        play.step()
        xs.append(float(play.V["x"][0, mg.BLUE, ME]))
    return play, np.array(xs)


def test_it_does_not_run_into_a_parked_robot(sim):
    steps = round((1.5 + 0.5 * steer.HELD_S) / STEP)
    assert ahead(sim, False, steps)[0].stats.bumps[0, ME] == 1
    assert ahead(sim, True, steps)[0].stats.bumped[0, ME] == 0


def test_a_parked_robot_does_not_stop_it_for_good(sim):
    play, xs = ahead(sim, True, 100)
    assert play.stats.bumped[0, ME] >= 1
    assert xs[-1] > xs[30] + 0.5


@pytest.mark.parametrize("side", [-1.0, 1.0])
def test_it_steps_out_of_the_path_of_one_that_comes(sim, side):
    held = facing(sim, 0.1, (-1.5, 0.0), aside=side)
    assert side * held(0.0, 0.0)[1] == pytest.approx(steer.STEP_ASIDE, abs=0.1)
    slow = facing(sim, 0.1, (-0.9 * steer.COMES, 0.0), aside=side)
    assert abs(slow(0.0, 0.0)[1]) < 0.3
