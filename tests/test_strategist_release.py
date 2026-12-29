"""An opponent that the strategist's robot presses on is let go before a pin is called (G418)."""

import numpy as np
import pytest
from test_strategist_steer import SCENE, Net

from pwrdrive.core.fouls import G418
from pwrdrive.learned_driving.geometry import in_gap
from pwrdrive.sim2d import match_game as mg
from pwrdrive.sim2d.match import MatchSim
from pwrdrive.simref.drivers import config_of
from pwrdrive.strategist import kernel as sk
from pwrdrive.strategist import steer, tracks
from pwrdrive.strategist.interface import Interface

ME, FOE, PARTNER = 3, 0, 4
HELD = 0.95  # m between the centres of two robots side by side that just touch


@pytest.fixture(scope="module")
def sim():
    return MatchSim(config_of(SCENE), 1, threads=1)


def begin(sim, me, foe, lets=True, seed=0, partner=(1.0, 7.2, 0.0), sensing="real"):
    poses = np.array([foe, (15.8, 0.8, 0), (15.8, 7.2, 0), me, partner, (1.0, 0.8, 0)], float)
    play = Interface(sim, np.arange(6) == ME, scripted=np.zeros(6, bool), sensing=sensing,
                     room=False, near=False, bumps=False, lets=lets, seed=seed)  # fmt: skip
    play.policy = Net(0.0, 0.0, 0.0)
    sim.reset(poses, seed + 1)
    sim.start()
    sim.game.began[:] = sim.game.tick - 2500
    play.reset()
    sim.command.chassis[:] = 0.0
    return play


def drive(play, seconds, net, goal, foe=(0.0, 0.0), partner=(0.0, 0.0)):
    """Presses on with `net`, bound for `goal`: rows of (distance, leave, G418 of ours)."""
    rows = []
    play.policy = Net(*net)
    c = play.sim.command.chassis
    for _ in range(round(seconds / (sk.DECISION * sk.TICK))):
        play.choose(np.arange(6)[None] == ME, None, sk.CLOSED, 1.8, point=np.array(goal))
        c[0, FOE, :2], c[0, PARTNER, :2] = foe, partner
        play.step()
        p = play.sim.state.pose[0]
        rows.append((np.hypot(*(p[ME] - p[FOE])[:2]), play.tracks.leave[0, ME, FOE],
                     play.sim.fouls.count[0, ME, G418]))  # fmt: skip
    return np.array(rows)


IN_THE_OPEN = dict(me=(6.6, 5.0, 0.0), foe=(6.6 + HELD, 5.0, 0.0))
AT_THE_WALL = dict(me=(6.6, 0.5 + HELD, 0.0), foe=(6.6, 0.5, 0.0))


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("scene,net,goal,flees", [
    (AT_THE_WALL, (0.0, -0.5, 0.0), (6.6, 0.8), (0.0, 0.0)),
    (IN_THE_OPEN, (0.6, 0.0, 0.0), (10.5, 5.0), (-0.6, 0.0)),
])  # fmt: skip
def test_a_robot_it_drives_into_is_let_go_in_time(sim, scene, net, goal, flees, seed):
    before = drive(begin(sim, **scene, lets=False, seed=seed), 6.0, net, goal, flees)
    after = drive(begin(sim, **scene, seed=seed), 6.0, net, goal, flees)
    assert after[-1, 2] == 0
    if scene is AT_THE_WALL:
        assert before[-1, 2] >= 1
        assert (after[:, 1] != tracks.FREE).any()


def test_it_mostly_gets_out_from_between_a_partner_and_the_robot_it_pins(sim):
    """The partner pushes on all the time, so not always: 29 of 40 seeds."""
    scene = AT_THE_WALL | dict(partner=(6.6, 0.5 + 2 * HELD, 0.0))
    push = dict(net=(0.0, -0.5, 0.0), goal=(6.6, 0.8), partner=(0.0, -0.8))
    calls = {lets: [drive(begin(sim, **scene, lets=lets, seed=s), 5.0, **push)[-1, 2] > 0
                    for s in range(10)] for lets in (False, True)}  # fmt: skip
    assert all(calls[False]) and sum(calls[True]) <= 4


@pytest.mark.parametrize("touches,leaves", [(True, True), (False, False)])
def test_a_felt_touch_counts_though_the_track_seems_to_move(sim, touches, leaves):
    """Seed 1002116: a robot that stood, tracked at 0.9 m/s, was pressed on uncounted for 0.6 s."""
    play = begin(sim, **IN_THE_OPEN)
    T, v = play.tracks, play.V[0, mg.BLUE]
    o = v["e_out"][ME, v["tick"] % 32].copy()
    T.known[0, ME, FOE], T.age[0, ME, FOE] = True, 0.0
    T.at[0, ME, FOE] = o[0] + HELD, o[1], 0.9, 0.0
    T.sent[0, ME, 0] = 1.0, 0.0, 0.0
    T.touch[0, ME, FOE] = 0.0 if touches else 9.0
    for _ in range(round(tracks.LET_GO / sk.TICK) + 1):
        tracks._press(T, play.V[0][mg.BLUE], play.K, 0, ME, FOE, o)
    assert (T.leave[0, ME, FOE] != tracks.FREE) == leaves


def test_the_goal_and_the_driver_go_on_while_it_leaves(sim):
    play = begin(sim, **AT_THE_WALL)
    rows = drive(play, 1.5, (0.0, -0.5, 0.0), (6.6, 0.8))
    assert rows[-1, 1] != tracks.FREE
    goal = play.brain.goal[0, ME].copy()
    play.step()
    assert np.array_equal(play.brain.goal[0, ME], goal)
    assert play.brain.drives[0, ME] and np.isfinite(play.brain.held[0, ME]).all()
    assert np.hypot(*play.brain.held[0, ME, :2]) > 0.5


def test_it_comes_back_when_the_count_is_over(sim):
    play = begin(sim, **AT_THE_WALL)
    push = (0.0, -0.5, 0.0), (6.6, 0.8)
    drive(play, 2.0, *push)
    play.sim.state.pose[0, FOE, :2] = 15.0, 6.0
    rows = drive(play, tracks.GIVE_UP_S + 1.0, *push)
    assert rows[-1, 1] == tracks.FREE


def test_passing_a_robot_or_standing_by_one_does_not_set_it_off(sim):
    by = drive(begin(sim, (6.6, 2.4, 0.0), (6.6, 0.5, 0.0)), 4.0, (0, 0, 0), (6.6, 2.4))
    past = drive(begin(sim, (5.9, 1.6, 0.0), (7.2, 0.5, 0.0)), 2.0, (0.7, 0, 0), (9.6, 1.6))
    assert not by[:, 1].any() and not past[:, 1].any()


def leaves(play, x, y, yaw, foe, slow, last=(0.0, 0.0)):
    """The command, m/s, of a robot at (x, y) that lets the one at `foe` go."""
    T, A, v = play.tracks, play.brain, play.V[0, mg.BLUE]
    v["x"][ME], v["y"][ME], v["yaw"][ME] = x, y, yaw
    v["vx"][ME] = v["vy"][ME] = 0.0
    v["max_speed"][ME] = 3.0
    v["track"][ME, FOE, :4], v["sage"][ME] = (*foe, 0.0, 0.0), 9.0
    v["sage"][ME, FOE] = 0.0
    T.leave[0, ME] = tracks.FREE
    T.leave[0, ME, FOE], T.left[0, ME, FOE], T.beside[0, ME, FOE, 0] = tracks.CLEAR, 0.0, HELD
    A.mix[0, ME], A.slow[0, ME], A.sent[0, ME, 0, :2] = 1.0, slow, last
    V, top = play.V[0][mg.BLUE], v["max_speed"][ME]
    want = np.zeros(3)
    return top * sk._let_go(V, play.F, play.K, T, A, 0, ME, want, True, False)[:2], V


def test_at_a_wall_it_leaves_at_full_speed_along_it_and_slowly_toward_it(sim):
    play = begin(sim, **IN_THE_OPEN)
    rng, slowed = np.random.default_rng(0), 0
    for _ in range(1500):
        yaw, turn, last = rng.uniform(-np.pi, np.pi, 3)
        x = steer._reach(-1.0, 0.0, yaw, True) + rng.uniform(0.0, 0.8)
        foe = x + HELD * np.cos(turn), 2.4 + HELD * np.sin(turn)
        gone = 3.0 * np.cos(last), 3.0 * np.sin(last)
        free, V = leaves(play, x, 2.4, yaw, foe, False, gone)
        share = steer.wall_share(V, play.F, ME, True, *free)
        held, V = leaves(play, x, 2.4, yaw, foe, True, gone)
        assert held[1] == pytest.approx(free[1])
        assert steer.wall_share(V, play.F, ME, True, *held) == pytest.approx(1.0)
        slowed += share < 1.0
    assert slowed > 5


def test_it_does_not_leave_through_the_gap_behind_a_tower(sim):
    play = begin(sim, **IN_THE_OPEN)
    low, high = play.F.gap[0, 1], play.F.gap[0, 3]
    for x in (0.47, 0.5, 0.55, 0.6):
        for y in (high + 0.6, high + 0.75, low - 0.6, low - 0.75):
            up = 1.0 if y > high else -1.0
            command, _ = leaves(play, x, y, 0.0, (x, y + up * HELD), True)
            ahead = np.array((x, y)) + steer.LEAVE_AHEAD * command / np.hypot(*command)
            assert not in_gap(play.F, *ahead)


def test_what_the_policies_are_told_of_pins_is_as_before(sim):
    seen = []
    for lets in (False, True):
        play = begin(sim, **AT_THE_WALL, lets=lets)
        drive(play, 0.6, (0.0, -0.5, 0.0), (6.6, 0.8))
        play.sim._each(sk.observe_part, play.sim.state, play.sim.game, play.V, play.F, play.K,
                       play.tracks, play.brain, play.obs)  # fmt: skip
        seen.append((play.obs[0, ME].copy(), play.tracks.pin[0, ME].copy()))
        assert mg.state_of(play.sim.game, 0) == mg.TELEOP
    assert np.array_equal(seen[0][0], seen[1][0]) and np.array_equal(seen[0][1], seen[1][1])
