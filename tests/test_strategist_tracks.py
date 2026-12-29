"""What the robot knows of the other robots behind the strategist's interface."""

import numpy as np
import pytest

from pwrdrive.learned_driving import arena_kernel as ak
from pwrdrive.learned_driving import pose_error as pe
from pwrdrive.sim2d import match_game as mg
from pwrdrive.strategist import kernel as sk
from pwrdrive.strategist import tracks
from pwrdrive.strategist.interface import Interface
from pwrdrive.strategist.setup import config_for
from pwrdrive.strategist.watch import Watch

ME, FOE = 0, 4
HIDDEN = (2.6, 4.03), (2.2, 4.2)  # the blue hub stands between
HERE = (6.6, 4.03, 0.0)


class Coast:
    def act(self, obs, active):
        return np.zeros((len(obs), 3), np.float32)


@pytest.fixture(scope="module")
def play():
    from pwrdrive.sim2d.match import MatchSim

    config, _ = config_for((ME,))
    play = Interface(MatchSim(config, 2, threads=1), np.arange(6) == ME, sensing="real", seed=5)
    play.policy = Coast()
    return play


def place(play, foe):
    """Ours in the open, one opponent at `foe`, the rest in the far corners, all standing."""
    poses = np.array([HERE, (15.8, 0.8, 0), (15.8, 7.2, 0), (15.0, 0.8, 0), (*foe, 0.0),
                      (15.0, 7.2, 0)], float)  # fmt: skip
    play.sim.reset(poses, np.array([1, 2], np.uint64))
    play.rng = np.random.default_rng(5)
    play.reset()


def look(play, times):
    for _ in range(times):
        play.sense()
    return play.tracks.known[:, ME, FOE]


def told(play):
    """All that the driver, the safety filter and the strategist are given."""
    watch = Watch(play)
    watch.start()
    s, who = play.sim, np.arange(6)[None].repeat(2, 0) == ME
    s._each(sk.observe_part, s.state, s.game, play.V, play.F, play.K, play.tracks, play.brain,
            play.obs)  # fmt: skip
    maps, flat, _ = watch.observe(who)
    rows = []
    for w in range(2):
        v, o = play.V[w, s.game.alliance[w, ME]], play.obs[w, ME].astype(float)
        tracks.for_filter(play.tracks, v, w, ME, 0.0, 0.0, 5.0, o)
        rows.append(o)
    return [play.obs[:, ME].copy(), maps, flat, np.array(rows)]


def test_a_robot_in_the_open_is_known_and_about_where_it_is(play):
    place(play, (6.6, 6.0))
    assert look(play, 12).all()
    at = play.tracks.at[:, ME, FOE]
    for w in range(2):
        v = play.V[w, play.sim.game.alliance[w, ME]]
        assert np.hypot(at[w, 0] - v["x"][FOE], at[w, 1] - v["y"][FOE]) < 1.0


def test_a_track_is_as_sure_as_the_distance_it_measured(play):
    place(play, (6.6, 6.0))
    T, v = play.tracks, play.V[0, play.sim.game.alliance[0, ME]]
    T.rough[:] = 3.0
    look(play, 12)
    for _ in range(20):
        look(play, 1)
        if T.age[0, ME, FOE] == 0.0:
            break
    T.rough[:] = 1.0
    x, y = v["sx"][ME, FOE], v["sy"][ME, FOE]
    measured, true = np.hypot(*(v["e_seen"][ME, :2] - (x, y))), 1.97
    assert T.sigma[0, ME, FOE] == tracks._strays(measured) != tracks._strays(true)


def test_a_hidden_robot_can_be_anywhere_and_nothing_it_is_told_changes(play):
    out = []
    for at in HIDDEN:
        place(play, at)
        assert not look(play, 40).any()
        out.append(told(play))
        shown = play.obs[:, ME, ak.OBS_TRACKS :: ak.TRACK_SIZE]
        assert np.isfinite(shown).all()
    for a, b in zip(*out, strict=True):
        assert np.array_equal(a, b)


def test_the_same_robot_in_the_open_does_change_it(play):
    place(play, (6.6, 6.0))
    look(play, 40)
    one = told(play)
    place(play, (6.9, 6.0))
    look(play, 40)
    for a, b in zip(one, told(play), strict=True):
        assert not np.array_equal(a, b)


def test_a_robot_that_goes_out_of_sight_is_kept_a_short_while(play):
    place(play, (6.6, 6.0))
    assert look(play, 12).all()
    play.sim.state.pose[:, FOE, :2] = HIDDEN[0]
    assert look(play, 6).all()
    assert not look(play, 25).any()


def test_a_shot_is_aimed_from_where_the_robot_believes_itself(play):
    place(play, (15.8, 4.0))
    play.sim.start()
    for _ in range(3):
        play.step()
    for w in range(2):
        a = play.sim.game.alliance[w, ME]
        v, s = play.V[w, a], -1.0 if a == mg.RED else 1.0
        now, was = (v["e_out"][ME, (v["tick"] - k) % pe.RING, :3] for k in (0, 1))
        e = v["e_err"][ME] + np.array([0.7, 0.7, 0.5]) * (was - now)
        assert np.allclose(play.sim.game.perr[w, ME], (s * e[0], s * e[1], e[2]))
        assert np.abs(e).max() > 0.0


def test_a_hit_is_charged_to_the_robot_that_brought_the_speed():
    from types import SimpleNamespace

    touch = SimpleNamespace(a=0, b=1, nx=1.0, ny=0.0)
    apart = SimpleNamespace(touch=np.full((2, 2), 10.0), stouch=np.full(2, 10.0))
    names = ("bumped", "rammed", "rams", "bumps", "walled", "crashed")
    for speeds, at_fault in (((3.0, 0.0), 0), ((0.0, -3.0), 1), ((1.0, -2.0), 1), ((3.0, 1.0), 0)):
        Z = SimpleNamespace(**{k: np.zeros((1, 2), np.int64) for k in names})
        sk._bump.py_func(touch, apart, Z, 0, np.array(speeds), np.zeros(2))
        assert Z.rams[0].tolist() == Z.bumps[0].tolist() == [at_fault == 0, at_fault == 1]
        assert Z.rammed[0].tolist() == [1, 1]
