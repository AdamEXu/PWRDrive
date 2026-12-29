"""Contacts and pins behind the strategist's interface are the robot's own estimate."""

import copy

import numpy as np
import pytest

from pwrdrive.learned_driving import arena_kernel as ak
from pwrdrive.strategist import kernel as sk
from pwrdrive.strategist import stamp, tracks
from pwrdrive.strategist.interface import Interface, told_by
from pwrdrive.strategist.setup import config_for
from pwrdrive.strategist.watch import AT, NUMBERS, OTHER, Watch

ME, FOE = 0, 4
CORNERS = [(15.8, 0.8, 0), (15.8, 7.2, 0), (15.0, 0.8, 0), (1.0, 7.2, 0), (15.0, 7.2, 0)]
APART = 1.2  # m between the centres of two robots side by side that do not touch
W = 6


@pytest.fixture(scope="module")
def play():
    from pwrdrive.sim2d.match import MatchSim

    config, _ = config_for((ME,))
    return Interface(MatchSim(config, W, threads=1), np.arange(6) == ME, sensing="real", seed=5,
                     scripted=np.zeros(6, bool))  # fmt: skip


def place(play, me, foe, blind=False):
    poses = np.array([me, *CORNERS], float)
    poses[FOE] = foe
    play.sim.reset(poses, np.arange(1, W + 1, dtype=np.uint64))
    play.sim.start()
    play.sim.game.began[:] = play.sim.game.tick - 2500
    play.rng = np.random.default_rng(5)
    play.reset()
    play.sim.command.chassis[:] = play.brain.held[:] = 0.0
    if blind:
        play.tracks.blind[:] = 1e6
        play.heat.amount[:] = 0.0
    watch = Watch(play)
    watch.start()
    return watch


def run(play, watch, seconds, me=(0, 0, 0), foe=(0, 0, 0), each=None):
    play.brain.held[:, ME] = me
    play.sim.command.chassis[:, FOE] = foe
    for _ in range(round(seconds / 0.08)):
        play.step()
        watch.step()
        if each:
            each()


def record(play, w):
    return play.V[w, play.sim.game.alliance[w, ME]]


def told(play, watch):
    """All that the strategist, the driver, the safety filter and the hand-written strategy read."""
    s, who = play.sim, np.tile(np.arange(6) == ME, (W, 1))
    out = list(watch.observe(who))
    s._each(sk.observe_part, s.state, s.game, play.V, play.F, play.K, play.tracks, play.brain,
            play.obs)  # fmt: skip
    out.append(play.obs[:, ME].copy())
    for w in range(W):
        o = play.obs[w, ME].astype(float)
        tracks.for_filter(play.tracks, record(play, w), w, ME, 0.0, 0.0, 3.0, o)
        out.append(o)
    return [np.array(x) for x in out]


def same(a, b):
    return all(np.array_equal(x, y) for x, y in zip(a, b, strict=True))


def test_the_true_contacts_are_read_by_nothing_that_is_told_to_the_robot(play):
    watch = place(play, (6.6, 6.0, 0.0), (6.6, 6.0 - APART, 0.0))
    run(play, watch, 1.0)
    told(play, watch)
    out, memory = [], copy.deepcopy(watch.memory)
    for seconds in (0.0, 2.5):
        for now, was in zip(watch.memory, memory, strict=True):
            now[...] = was
        play.V["touch"], play.V["stouch"] = 2.5 - seconds, 2.5 - seconds
        play.V["pin"] = play.V["hold"] = seconds
        out.append(told(play, watch))
        assert (play.V["pin"] == seconds).all() and (play.V["touch"] == 2.5 - seconds).all()
    assert same(*out)


def shown(flat, name):
    return flat[:, len(NUMBERS) + OTHER.index(name) :: len(OTHER)]


def test_the_push_of_a_robot_that_it_does_not_see_is_not_told(play):
    watch = place(play, (6.6, 0.5, 0.0), (6.6, 0.5 + APART, 0.0), blind=True)
    run(play, watch, 2.0, foe=(0, -1.5, 0))
    for w in range(W):
        assert record(play, w)["touch"][ME, FOE] < 0.1 and record(play, w)["pin"][FOE, ME] > 1.0
    _, flat, _, obs, *rows = told(play, watch)
    assert not flat[:, [AT["pinning"], AT["pinned"]]].any()
    assert not any(shown(flat, k).any() for k in ("pin_us", "pin_it", "touch"))
    for o in (*obs, *rows):
        others = o[ak.OBS_TRACKS : ak.OBS_CAST].reshape(-1, ak.TRACK_SIZE)
        assert not others[:, 16:19].any()


@pytest.mark.parametrize("me,foe,push,back,felt", [
    ((6.6, 6.0), (6.6, 6.0 - APART), (0, -1.5, 0), (0, 0, 0), True),
    ((6.6, 6.0), (6.6, 6.0 - APART), (0, 0, 0), (0, 1.5, 0), True),
    ((6.6, 6.0), (6.6, 2.5), (0, -1.5, 0), (0, 0, 0), False),
    ((6.6, 0.8), (6.6, 0.8 + 1.4), (0, -1.5, 0), (0, 0, 0), False),
])  # fmt: skip
def test_a_push_between_it_and_a_robot_it_sees_is_felt(play, me, foe, push, back, felt):
    """And neither driving freely nor pushing against a wall beside a robot is."""
    watch = place(play, (*me, 0.0), (*foe, 0.0))
    run(play, watch, 1.0)
    run(play, watch, 0.8, push, back)
    true = [record(play, w)["touch"][ME, FOE] < 0.5 for w in range(W)]
    assert np.all(np.array(true) == felt)
    flat = watch.observe(np.tile(np.arange(6) == ME, (W, 1)))[1]
    told_of = shown(flat, "touch").any(1)
    assert np.array_equal(told_of, play.tracks.touch[:, ME, FOE] < 0.5)
    assert told_of.mean() >= 0.8 if felt else not told_of.any()


@pytest.mark.parametrize("mine", [True, False])
def test_the_time_of_a_pin_is_about_the_true_one(play, mine):
    """Held against a wall for 2.5 s, which ours tries to leave, then let go; the count goes on
    until they are far apart. One that stands still while it is squeezed feels nothing."""
    wall, off, T, rows = (6.6, 0.5, 0.0), (6.6, 0.5 + APART, 0.0), play.tracks, []
    watch = place(play, *((off, wall) if mine else (wall, off)))
    a, b = (ME, FOE) if mine else (FOE, ME)

    def note():
        true = [record(play, w)["pin"][a, b] for w in range(W)]
        rows.append((true, (T.pin if mine else T.pinned)[:, ME, FOE].copy()))

    run(play, watch, 0.8, each=note)
    for push, seconds in ((-1.5, 2.5), (0.5, 1.0)):
        pinner, still = (0, push, 0), (0, 0.0 if mine else 0.4, 0)
        run(play, watch, seconds, *((pinner, still) if mine else (still, pinner)), note)
    true, felt = np.moveaxis(np.array(rows), 1, 0)
    flat = watch.observe(np.tile(np.arange(6) == ME, (W, 1)))[1]
    told_of = flat[:, AT["pinning" if mine else "pinned"]] * 3.0
    assert np.allclose(told_of, np.minimum(felt[-1], 6.0), atol=1e-5)
    error = np.abs(true - felt)
    print("pin", "of ours" if mine else "of theirs", "true", true[-1].round(2), "felt",
          felt[-1].round(2), "mean error", error.mean().round(2), "worst",
          error.max().round(2))  # fmt: skip
    assert (true[-1] > 2.0).all()
    assert np.median(error[-1]) < 0.5 and error.mean() < 0.5


def test_what_was_made_with_true_contacts_has_another_stamp():
    now = told_by(config_for((ME,))[0])
    before = copy.deepcopy(now)
    del before["tracks"]["contact"]
    assert stamp.tag(now) != stamp.tag(before)
    with pytest.raises(SystemExit):
        stamp.check(before, now, "a recording")
