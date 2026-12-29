"""What a match starts from is what a team knows before it."""

import numpy as np
import pytest

from pwrdrive.sim2d import match_physics as mp
from pwrdrive.simref.drivers import as_state
from pwrdrive.strategist import kernel as sk
from pwrdrive.strategist.interface import Interface
from pwrdrive.strategist.watch import Watch
from scripts.strategist_experiment import in_2d
from scripts.strategist_mujoco_inputs import begin, blocked, told

FIRST_DECISION = 288


def first_decision(me, seed, unseen):
    """(all it is told at its first decision, the balls no camera of its could show)."""
    kit, play, dealer = begin(in_2d, Interface, me, seed)
    kit.sim.driven[:] = False
    sim, F, G, H = kit.sim, kit.sim.balls, kit.sim.game, play.heat
    if unseen is None:
        balls = F.pos[0].copy()
        balls[:, 2] += 0.02
        off = np.hypot(*(balls[:, :2] - sim.state.pose[0, me, :2]).T) > 8.6
        unseen = (F.state[0] == mp.FIELD) & (off | hides(sim, me, balls, H))
    else:
        F.state[0, unseen], F.pos[0, unseen] = mp.WAITING, (-50.0, -50.0, -5.0)
        G.damage[0, np.arange(sim.robots) != me] = 0.5
    sim.start()
    play.reset()
    dealer.after(0)
    watch = Watch(play)
    watch.start()
    play.brain.drives[:] = play.brain.fuels[:] = False
    for _ in range(FIRST_DECISION):
        play.play(sk.DECISION)
        play.sense()
        play.look()
        watch.step()
    play.engage(me)
    return told(play, watch, as_state(kit._frame(), int(G.tick[0]), G.left[0].copy()), me), unseen


def hides(sim, me, balls, H):
    x, y, yaw = sim.state.pose[0, me]
    out = np.ones(len(balls), bool)
    for dx, dy, turn in ((0, 0, 0), (0.1, 0, 0), (-0.1, 0, 0), (0, 0.1, 0), (0, -0.1, 0),
                         (0, 0, 0.03), (0, 0, -0.03)):  # fmt: skip
        out &= blocked(H.cams[:, :3], np.array([x + dx, y + dy, yaw + turn]), balls, H.static)
    return out


@pytest.mark.parametrize("me", (0, 1, 4))
def test_no_unseen_ball_shows_in_the_first_decision(me):
    seed = 970_800 + me
    as_it_is, unseen = first_decision(me, seed, None)
    assert unseen.sum() > 30
    other, _ = first_decision(me, seed, unseen)
    for k, (a, b) in enumerate(zip(as_it_is, other, strict=True)):
        np.testing.assert_array_equal(a, b, err_msg=str(k))


def test_every_match_starts_from_the_same_layout():
    starts = []
    for seed in (970_810, 970_816):
        _, play, _ = begin(in_2d, Interface, 4, seed)
        play.sim.start()
        play.reset()
        watch = Watch(play)
        watch.start()
        starts.append(watch.memory.believed[0].copy())
    np.testing.assert_array_equal(*starts)
    lying = (play.sim.balls.state[0] == mp.FIELD).sum()
    assert (starts[0].sum(1) == lying).all()
