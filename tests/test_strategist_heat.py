"""The fuel map of the strategist's robots: nothing in it but what their cameras could see."""

from dataclasses import replace

import numpy as np
import pytest

from pwrdrive.fuel_map import fast
from pwrdrive.fuel_map import geometry as fg
from pwrdrive.fuel_map.config import ride
from pwrdrive.sim2d import match_game as mg
from pwrdrive.sim2d import match_physics as mp
from pwrdrive.sim2d.match import MatchSim
from pwrdrive.simref.behaviours.matches import match
from pwrdrive.simref.drivers import as_state, config_of
from pwrdrive.strategist import heat
from pwrdrive.strategist import kernel as sk
from pwrdrive.strategist.interface import Interface
from pwrdrive.strategist.watch import Watch
from scripts import strategist_experiment as ex
from scripts.strategist_mujoco_inputs import begin

W, ME = 8, 0
POSES = np.array([r.pose for r in match("fsd", 160).robots])
CLEAN = np.array([fast.CLEAN[k][0] for k in fast.NAMES])
OPEN = (8.27, 4.03, 0.0)
BY_HUB = (6.4, 4.03, 0.75 * np.pi)  # the blue hub hides (3.6, 4.03)


@pytest.fixture(scope="module")
def play():
    config = config_of(replace(match("fsd", 160), rules="manual"))
    return Interface(MatchSim(config, W, threads=1), np.arange(6) == ME, sensing="real", seed=3)


def put(play, balls, at=OPEN, clean=True, others=POSES):
    sim = play.sim
    poses = np.array(others, float)
    poses[ME] = at
    sim.reset(poses, np.arange(W))
    sim.start()
    sim.balls.state[:] = mp.WAITING
    for k, xyz in enumerate(balls):
        lay(play, k, xyz)
    play.rng = np.random.default_rng(1)
    play.reset()
    heat.forget(play.heat, np.arange(W), np.random.default_rng(1))
    if clean:
        play.heat.strength[:], play.heat.tilt[:] = CLEAN, 0.0


def lay(play, k, xyz, state=mp.FIELD):
    B = play.sim.balls
    B.pos[:, k], B.vel[:, k], B.state[:, k] = (*xyz, 0.075)[:3], 0.0, state


def looks(play, n):
    for _ in range(n):
        play.sim.game.tick[:] += 4
        play.look()


def around(play, x, y, w=0):
    return heat.around(play.heat, w, ME, x, y)


def test_moving_balls_the_cameras_cannot_see_changes_no_input(play):
    """Not what the strategist, the driver, the goals, the intake or the hand-written strategy
    read, with every fault of the cameras switched on."""
    seen, there = [(6.7, 6.5), (7.0, 5.0), (7.1, 5.1)], []
    for hidden in ([(3.6, 4.03), (15.8, 1.0)], [(3.4, 3.8), (14.9, 7.2)]):
        put(play, [*seen, (3.6, 4.03), (15.8, 1.0)], at=BY_HUB, clean=False)
        watch = Watch(play)
        watch.start()
        for k, xy in enumerate(hidden):
            lay(play, len(seen) + k, xy)
        looks(play, 12)
        me = np.arange(6)[None].repeat(W, 0) == ME
        out = [a.copy() for a in watch.observe(me)]
        for cell in range(0, sk.CELLS, 5):
            play.choose(me, cell, sk.LOB)
            out += [a[:, ME].copy() for a in (play.brain.goal, play.brain.ball, play.brain.lay)]
        out += [play.heat.amount.copy(), play.heat.load.copy()]
        state = type("State", (), {})()
        for name, v in (("fuel_pos", None), ("fuel_vel", None), ("fuel_state", np.zeros(80))):
            setattr(state, name, v)
        state.robot_hopper = np.array([3, 1, 1, 1, 1, 1])
        told = heat.known(play.heat, state, ME)
        out += [told.fuel_pos, told.fuel_state, told.robot_hopper]
        there.append(out)
    assert play.heat.amount[:, ME].sum() > W
    for a, b in zip(*there, strict=True):
        np.testing.assert_array_equal(a, b)


def test_a_ball_on_the_floor_is_found_about_where_it_lies(play):
    put(play, [(10.3, 6.0)])
    looks(play, 6)
    m, x, y = around(play, 10.3, 6.0)
    assert m == pytest.approx(1.0, abs=0.35) and np.hypot(x - 10.3, y - 6.0) < 0.2


def test_a_ball_in_the_air_or_on_a_bump_lands_too_far_away(play):
    for up in (0.18, 0.24):
        put(play, [(10.3, 6.0, up)])
        looks(play, 6)
        row, col = np.nonzero(play.heat.amount[0, ME] > 0.05)
        assert len(col) and around(play, 10.3, 6.0)[0] < 0.5
        assert np.hypot((col + 0.5) * 0.25 - 8.27, (row + 0.5) * 0.25 - 4.03).min() > 2.9


def test_the_balls_in_another_robot_show_as_the_yellow_that_can_be_seen_of_them(play):
    """And not as their number: one behind another adds nothing."""
    others = POSES.copy()
    others[3] = 10.0, 5.7, 0.0
    B, H, out = play.sim.balls, play.heat, []
    at = np.array(others[3][:2])
    away = (at - OPEN[:2]) / np.linalg.norm(at - OPEN[:2])
    aside = np.array((-away[1], away[0]))
    places = {
        "none": [], "one": [at], "behind": [at + 0.05 * k * away for k in range(5)],
        "beside": [at - 0.13 * aside, at + 0.13 * aside],
    }  # fmt: skip
    for held in places.values():
        put(play, [(*xy, 0.4) for xy in held], others=others)
        looks(play, 1)
        H.shows[:] = True
        B.state[:, : len(held)], B.owner[:, : len(held)] = mp.HELD, 3
        for k, xy in enumerate(held):
            B.pos[:, k] = *xy, 0.4
        looks(play, 6)
        patch = H.patches[0, ME, fast.PATCHES + 2].copy()
        out.append((patch, H.amount[:, ME].sum()))
        H.shows[:] = False
        looks(play, 1)
        assert not H.patches[:, ME, fast.PATCHES + 2, 0].any()
    (none, no), (one, some), (behind, _), (beside, _) = out
    assert none[0] == 0.0 and no == 0.0 and one[0] == 1.0 and some > 0.0
    np.testing.assert_allclose(behind, one, atol=1e-5)
    assert beside[3] > one[3] + 0.1


def test_images_are_laid_out_by_what_an_imu_tells_and_not_by_the_true_tilt_and_height(play):
    put(play, [], clean=False)
    H, T, tilt = play.heat, play.sim.bots, []
    T.pos[:, ME, 2] += 0.1
    for k in range(12):
        heat.forget(H, np.arange(W), np.random.default_rng(k))
        looks(play, 2)
        tilt.append(H.prev_est[:, ME, fg.P_PITCH : fg.P_ROLL + 1].copy())
        assert (H.prev_est[:, ME, fg.P_Z] == 0.0).all()
    one_sigma = np.degrees(np.std(tilt))
    assert one_sigma == pytest.approx(np.hypot(heat.TILT_BIAS, heat.TILT_NOISE), rel=0.25)
    for x, y, yaw in ((4.6, 5.6, 0.3), (4.3, 2.4, 1.2), (8.0, 4.0, 0.0)):
        assert heat.riding(H.bumps, x, y, yaw) == pytest.approx(ride(x, y, yaw, H.bumps)[2])


def test_shots_are_felt_and_some_are_missed_or_imagined(play):
    put(play, [])
    G, A, many = play.sim.game, play.brain, 20000
    assert (A.dull[0, ME] == sk.DULL).all()

    def felt(left, readied):
        G.left[0, ME], G.readied[0, ME], A.felt[0, ME] = left, readied, 0
        for _ in range(many):
            sk.feel(G, A, 0, ME)
        return A.felt[0, ME] / many

    assert felt(True, mg.READIED) == pytest.approx(1.0 - sk.DULL[0], abs=0.01)
    assert felt(False, mg.READIED) == pytest.approx(sk.DULL[1] * mg.TICK, rel=0.6)
    assert felt(False, mg.STOWED) == 0.0
    G.left[0, ME] = False
    A.felt[0, ME], play.stats.hub[0, ME] = 0, 7
    looks(play, 1)
    assert play.heat.load[0, ME] == 0.0
    A.felt[0, ME] = 2
    looks(play, 1)
    assert play.heat.load[0, ME] == pytest.approx(2 * heat.PER_SHOT)


def test_a_place_empties_only_when_a_camera_looks_at_it(play):
    put(play, [(10.3, 6.0)])
    looks(play, 6)
    H = play.heat
    was = H.amount.copy(), H.seen.copy()
    put(play, [], at=(2.0, 1.5, 0.0))
    looks(play, 1)
    H.amount[:], H.seen[:] = was
    looks(play, 10)
    assert around(play, 10.3, 6.0)[0] == pytest.approx(np.exp(-0.8 / 3.0), abs=0.3)
    put(play, [(10.3, 6.0)])
    looks(play, 6)
    lay(play, 0, (1.0, 1.0), mp.WAITING)
    looks(play, 8)
    assert around(play, 10.3, 6.0)[0] < 0.1


def test_a_ball_that_is_missed_stays_missed_for_a_while():
    t = np.arange(0, 60, 0.08)
    out = np.array([[heat._missed(5, b, x, 0.2) for x in t] for b in range(40)])
    assert 0.12 < out.mean() < 0.28
    changes = (out[:, 1:] != out[:, :-1]).mean()
    assert changes < 0.03


def test_the_guess_of_what_is_in_the_robot_uses_the_map_and_its_shots(play):
    H = play.heat
    put(play, [])
    H.amount[0, ME] = 0.0
    H.amount[0, ME, 16, 35] = 2.0  # (8.875, 4.125), at the mouth
    est = np.array([8.27, 4.03, 0.0, 0.0, 0.0, 0.0])

    def guess(open_, felt, goes=True):
        heat._guess(H, 0, ME, est, 0.0, open_, felt, goes, 0.08)
        return H.load[0, ME]

    assert guess(False, 0) == 0.0
    first = guess(True, 0)
    assert first == pytest.approx(2 * heat.PER_YELLOW) and H.amount[0, ME].sum() == 0.0
    assert guess(True, 0, goes=False) == first
    assert guess(True, 1) > first
    for _ in range(50):
        guess(True, 1)
    assert H.load[0, ME] < 0.1


def test_the_guess_starts_with_the_preload_which_stays_until_the_match_runs(play):
    put(play, [])
    play.sim.reset(POSES, np.arange(W))
    play.reset()
    held = play.sim.game.path_n[:, ME]
    assert (held > 0).all()
    looks(play, 5)
    np.testing.assert_array_equal(play.heat.load[:, ME], held)


@pytest.mark.parametrize("me", (1, 4))
def test_a_preload_that_sat_auto_out_is_still_in_the_guess(me):
    """As a match test plays it: idle in AUTO, whose false dips are no shots, then either arm."""
    kit, play, dealer = begin(ex.in_2d, Interface, me, 970_840 + me)
    sim, G, H = kit.sim, kit.sim.game, play.heat
    sim.start()
    play.reset()
    dealer.after(0)
    play.brain.drives[:] = play.brain.fuels[:] = False
    for k in range(288):
        if k == 100:
            play.brain.felt[0, me] += 1
        play.play(sk.DECISION)
        play.sense()
        play.look()
        assert H.load[0, me] == G.path_n[0, me] == 3
    assert mg.state_of(G, 0) == mg.TELEOP
    play.engage(me)
    state = as_state(kit._frame(), int(G.tick[0]), G.left[0].copy())
    assert play.informed(state, me).robot_hopper[me] == 3
    for _ in range(25):
        play.play(sk.DECISION)
        play.look()
    assert H.load[0, me] < 2.0


def test_a_robot_that_plays_auto_does_not_keep_its_preload_in_the_guess(play):
    put(play, [])
    G = play.sim.game
    play.sim.reset(POSES, np.arange(W))
    play.sim.start()
    play.reset()
    idle, G.auto_idle[:, ME], G.clock[:] = G.auto_idle[:, ME].copy(), False, 5
    looks(play, 25)
    assert mg.state_of(G, 0) == mg.AUTO and (play.heat.load[:, ME] < 1.0).all()
    G.auto_idle[:, ME] = idle


def test_the_guess_follows_what_is_truly_in_the_robot():
    """Matches of the hand-written strategy that the numbers of the guess were not fitted to; in
    one by itself it is off by up to 1.05 balls."""
    pairs = []

    def started(watch):
        p, step = watch.play, watch.step

        def stepped():
            G, i = p.sim.game, int(np.flatnonzero(p.brain.learns[0])[0])
            if G.running[0] and mg.state_of(G, 0) == mg.TELEOP:
                pairs.append((p.heat.load[0, i], G.path_n[0, i]))
            step()

        watch.step = stepped

    for seed in range(970_820, 970_824):
        ex.play(seed, started=started)
    guess, true = np.array(pairs, float).T
    assert np.corrcoef(guess, true)[0, 1] > 0.5 and np.abs(guess - true).mean() < 1.0


def test_the_intake_does_not_know_how_many_balls_are_in_the_robot(play):
    put(play, [], at=(2.0, 4.0, 0.0))
    G, A, C = play.sim.game, play.brain, play.sim.command
    out = []
    for truly in (0, 5):
        G.path_n[:, ME], A.fuel[:, ME] = truly, sk.HUB
        v = play.V[0, G.alliance[0, ME]]
        sk._fuel_tick(v, G, C, A, play.R, play.F, play.heat, 0, ME)
        out.append((bool(C.intake[0, ME]), bool(C.shoot[0, ME])))
    assert out[0] == out[1]


@pytest.mark.parametrize("fuels", [True, False])
def test_whoever_commands_the_intake_it_clears_the_map_and_fills_the_guess(play, fuels):
    """`fuels` False: as the hand-written strategy does it, by commands of its own."""
    put(play, [], at=(14.5, 4.03, 0.0))
    G = play.sim.game
    idle, G.auto_idle[:, ME] = G.auto_idle[:, ME].copy(), False
    looks(play, 1)
    H, A, C = play.heat, play.brain, play.sim.command
    A.drives[:, ME], A.fuels[:, ME], A.fuel[:, ME] = False, fuels, sk.HUB
    C.intake[:, ME], C.arm[:, ME] = True, sk.DOWN
    play.play(4)
    assert A.open[:, ME].all()
    H.amount[:, ME, 16, 60] = 2.0
    play.look()
    assert (H.load[:, ME] > 1.0).all() and (H.amount[:, ME, 16, 60] < 0.1).all()
    A.fuel[:, ME], C.intake[:, ME] = sk.CLOSED, False
    play.play(1)
    assert not A.open[:, ME].any()
    A.drives[:, ME] = A.fuels[:, ME] = True
    G.auto_idle[:, ME] = idle


def test_what_changes_on_the_floor_shows_after_the_delay_of_the_cameras_and_no_sooner(play):
    G, H, lag = play.sim.game, play.heat, 0.05
    for appears in (True, False):
        put(play, [] if appears else [(10.3, 6.0)])
        H.strength[..., fast.S_LAG] = lag
        looks(play, 6)
        amount = lambda: np.array([around(play, 10.3, 6.0, w)[0] for w in range(W)])  # noqa: E731
        before = amount()
        lay(play, 0, (10.3, 6.0), mp.FIELD if appears else mp.WAITING)
        shown = []
        for _ in range(6):
            G.tick[:] += 1
            play.look()
            shown.append(np.abs(amount() - before) > 0.3)
        assert not np.any(shown[: int(lag / 0.02) + 1])
        assert np.all(shown[-1])


def test_the_delay_is_that_measured_on_the_robot(play):
    lag = []
    for k in range(20):
        heat.forget(play.heat, np.arange(W), np.random.default_rng(k))
        lag.append(play.heat.strength[..., fast.S_LAG].copy())
    lag = np.array(lag)
    assert 0.043 < lag.mean() < 0.056 and lag.min() > 0.02 and lag.max() < 0.075
    assert (heat.PAST - 1) * 0.02 > 0.07 + 1 / heat.FPS
