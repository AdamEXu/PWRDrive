"""Ordinary steering under the strategist's interface: near goals, walls and bumps."""

from dataclasses import replace

import numpy as np
import pytest

from pwrdrive.learned_driving.field import OUR_HALF
from pwrdrive.sim2d import match_game as mg
from pwrdrive.sim2d.match import MatchSim
from pwrdrive.sim2d.robots import load_robots
from pwrdrive.simref.behaviours.matches import match
from pwrdrive.simref.drivers import config_of
from pwrdrive.strategist import kernel as sk
from pwrdrive.strategist import steer
from pwrdrive.strategist.interface import Interface

SCENE = replace(match("fsd", 160), rules="manual", ours=(0, 3))
POSES = np.array([r.pose for r in SCENE.robots])
ME = 3  # blue: its own frame is the field's
STEP = sk.DECISION * sk.TICK


class Net:
    """A driver that always wants the same."""

    def __init__(self, *want):
        self.want = want

    def act(self, obs, who=None):
        return np.tile(np.array(self.want, np.float32), (len(obs), 1))


@pytest.fixture(scope="module")
def sim():
    return MatchSim(config_of(SCENE), 1, threads=1)


def begin(sim, poses, net, me=ME, **options):
    play = Interface(sim, np.arange(6) == me, scripted=np.zeros(6, bool), **options)
    play.policy = net
    sim.reset(poses, 1)
    sim.start()
    play.reset()
    play.brain.drives[:] = play.brain.fuels[:] = False
    while mg.state_of(sim.game, 0) != mg.TELEOP:
        sim.command.chassis[:] = 0.0
        play.play(20)
    play.engage(me)
    return play


def send(play, x, y, cap=3.0, stop=True):
    play.choose(np.arange(6)[None] == ME, None, sk.CLOSED, cap, point=np.array((x, y)))
    sk.set_goal(play.V[0, mg.BLUE], play.F, play.brain, 0, ME, x, y, stop, np.nan)


def aside():
    poses = POSES.copy()
    poses[:, 1] = np.where(np.arange(6) < 3, 0.8, 7.2)
    poses[:, 0] = (14.0, 15.0, 16.0, 6.3, 1.0, 2.2)
    poses[ME] = 6.3, 3.0, 0.0
    return poses


def test_the_command_does_not_jump_when_steering_changes_hands(sim):
    play = begin(sim, aside(), Net(0.0, -1.0, 1.0), shield=False)
    A, mixes = play.brain, []
    here = play.V["x"][0, mg.BLUE, ME], play.V["y"][0, mg.BLUE, ME]
    was = A.sent[0, ME, 0].copy()
    for k in range(60):
        far = 15 <= k < 30 or k >= 45
        send(play, here[0] + (4.0 if far else 1.0), 4.0)
        play.step()
        now, mix = A.sent[0, ME, 0], A.mix[0, ME]
        if mix > 0.0 or (mixes and mixes[-1] > 0.0):
            assert np.hypot(*(now - was)[:2]) <= steer.SLEW * STEP + 1e-6
            assert abs(now[2] - was[2]) <= steer.SPIN_SLEW * STEP + 1e-6
        mixes.append(mix)
        was = now.copy()
    turns = np.diff(np.array(mixes) > 0.5).nonzero()[0]
    assert len(turns) >= 3


@pytest.mark.parametrize("cap", sk.CAPS)
def test_ordinary_steering_gets_there_under_the_cap(sim, cap):
    play = begin(sim, aside(), Net(0.0, 0.0, 0.0))
    A = play.brain
    goal = np.array((7.8, 3.6))
    for _ in range(60):
        send(play, *goal, cap)
        play.step()
        assert np.hypot(*A.held[0, ME, :2]) <= cap + 1e-9
    at = play.V["x"][0, mg.BLUE, ME], play.V["y"][0, mg.BLUE, ME]
    assert np.hypot(*(goal - at)) < 0.35


def test_another_robot_in_the_way_is_left_to_the_learned_driver(sim):
    poses = aside()
    poses[0] = 7.6, 3.0, 0.0
    play = begin(sim, poses, Net(0.0, 0.0, 0.0))
    for _ in range(12):
        send(play, 8.0, 3.0)
        play.step()
    assert play.brain.mix[0, ME] == 0.0


@pytest.mark.parametrize("stop", [False, True])
def test_a_place_to_drive_through_is_left_to_the_learned_driver(sim, stop):
    play = begin(sim, aside(), Net(0.0, 0.0, 0.0))
    send(play, 7.8, 3.6, stop=stop)
    play.step()
    assert (play.brain.mix[0, ME] > 0.0) == stop


def shut_in(open_trench):
    F = Interface(MatchSim(config_of(SCENE), 1, threads=1), np.arange(6) == ME).F
    mine = [b for b in F.lane if b[0] < 0.5 * F.length]
    poses = POSES.copy()
    poses[:3, :2] = (14.0, 2.0), (14.5, 4.0), (14.0, 6.0)
    poses[ME] = 2.4, 3.2, 0.0
    for i, b in zip((4, 5), mine, strict=True):
        poses[i] = 0.5 * (b[0] + b[2]), 0.5 * (b[1] + b[3]), 0.0
    if open_trench:
        poses[5, :2] = 1.0, 6.5
    return poses


@pytest.mark.parametrize("me", [ME, 0])
@pytest.mark.parametrize("open_trench", [False, True])
def test_a_robot_shut_in_at_home_leaves_over_a_bump(sim, open_trench, me):
    poses = shut_in(open_trench)
    if me == 0:
        poses = np.roll(poses, 3, axis=0)
        F = Interface(sim, np.arange(6) == me).F
        poses = np.column_stack(
            (F.length - poses[:, 0], F.width - poses[:, 1], poses[:, 2] + np.pi)
        )
    play = begin(sim, poses, Net(0.0, 0.0, 0.0), me=me)
    A, side = play.brain, play.sim.game.alliance[0, me]
    crossed = False
    for _ in range(150):
        play.choose(np.arange(6)[None] == me, None, sk.HUB, 1.8, point=np.array((7.5, 3.2)))
        play.step()
        crossed |= A.over[0, me] == steer.CROSSING
    x = play.V["x"][0, side, me]
    assert crossed != open_trench
    assert (x > 5.2) != open_trench
    assert play.stats.illegal[0, me] == 0
    assert A.over[0, me] == steer.FREE


# --- off the walls ------------------------------------------------------------------------


def outline(yaw, down):
    """Points around the robot, with its lowered intake."""
    shapes, names = load_robots().shapes, load_robots().names
    k = names.index("4765 intake down" if down else "4765 intake stowed")
    around = np.linspace(0.0, 2.0 * np.pi, 721)
    ring = np.column_stack((np.cos(around), np.sin(around)))
    out = []
    for p in range(shapes.parts[k]):
        corners = shapes.verts[k, p, : shapes.count[k, p]]
        out.append((corners[:, None] + shapes.radius[k, p] * ring).reshape(-1, 2))
    c, s = np.cos(yaw), np.sin(yaw)
    return np.concatenate(out) @ np.array(((c, s), (-s, c)))


@pytest.mark.parametrize("down", [False, True])
def test_the_reach_is_that_of_the_robot_with_its_intake(down):
    for yaw in np.linspace(-3.0, 3.0, 13):
        points = outline(yaw, down)
        for way in np.linspace(0.0, 6.0, 13):
            n = np.array((np.cos(way), np.sin(way)))
            assert steer._reach(*n, yaw, down) == pytest.approx((points @ n).max(), abs=2e-3)


def test_only_the_speed_toward_a_wall_is_held(sim):
    play = begin(sim, aside(), Net(0.0, 0.0, 0.0))
    v, F = play.V[0, mg.BLUE], play.F
    v["vx"][ME] = v["vy"][ME] = v["w"][ME] = 0.0
    v["x"][ME], v["y"][ME], v["yaw"][ME] = 8.27, 0.70, -np.pi / 2

    def held(ux, uy, down=True):
        return steer.keep_off(play.V[0][mg.BLUE], F, ME, True, False, down, True, ux, uy, 0.0)[:2]

    assert held(1.0, -1.0)[0] == 1.0 and -0.2 < held(1.0, -1.0)[1] <= 0.0
    assert held(1.0, -1.0, down=False)[1] < -0.4
    assert held(-1.0, 1.0) == (-1.0, 1.0)
    v["y"][ME] = 0.55
    assert held(1.0, 0.0)[0] == 1.0 and 0.0 < held(1.0, 0.0)[1] <= steer.BACK_OFF


def toward_our_wall(sim, left, yaw=np.pi, down=True, believed=0.0, slow=True):
    """What is left of a fast command toward our wall and along it, by a robot whose reach ends
    `left` m from the wall and which takes itself to be `believed` m further out."""
    play = begin(sim, aside(), Net(0.0, 0.0, 0.0))
    v = play.V[0, mg.BLUE]
    v["vx"][ME] = v["vy"][ME] = v["w"][ME] = 0.0
    v["x"][ME] = steer._reach(-1.0, 0.0, yaw, down) + left + believed
    v["y"][ME], v["yaw"][ME] = 2.0, yaw
    held = steer.keep_off(play.V[0][mg.BLUE], play.F, ME, True, True, down, slow, -1.8, 1.8, 0.0)
    return held[:2]


@pytest.mark.parametrize("left", [0.15, 0.2, 0.29])
def test_the_lowered_intake_comes_slowly_to_a_wall_and_goes_fast_along_it(sim, left):
    ux, uy = toward_our_wall(sim, left)
    assert ux == pytest.approx(-steer.WALL_SPEED) and uy == 1.8


def test_only_the_lowered_intake_near_a_wall_is_slowed(sim):
    free = min(np.sqrt(2.0 * steer.CLOSE_BRAKE * 0.25), steer.CLOSE_GAIN * 0.25)
    assert toward_our_wall(sim, 0.25, down=False)[0] == pytest.approx(-free, abs=1e-6)
    assert toward_our_wall(sim, 0.25, slow=False)[0] == pytest.approx(-free, abs=1e-6)
    assert toward_our_wall(sim, 0.25, yaw=0.0)[0] == pytest.approx(-free, abs=1e-6)
    assert toward_our_wall(sim, 0.8)[0] < -1.7


def test_a_pose_that_is_off_still_brings_the_intake_slowly_to_the_wall(sim):
    for off in (0.1, 0.2, 0.3):
        assert toward_our_wall(sim, 0.0, believed=off)[0] >= -steer.WALL_SPEED - 1e-6


def test_a_command_turned_at_a_wall_after_that_is_slowed_the_way_it_goes(sim):
    play = begin(sim, aside(), Net(0.0, 0.0, 0.0))
    v = play.V[0, mg.BLUE]
    v["vx"][ME] = v["vy"][ME] = v["w"][ME] = 0.0
    v["x"][ME] = steer._reach(-1.0, 0.0, np.pi, True) + 0.2
    v["y"][ME], v["yaw"][ME] = 2.0, np.pi

    def share(ux, uy, down=True):
        return steer.wall_share(play.V[0][mg.BLUE], play.F, ME, down, ux, uy)

    assert share(-1.6, 0.8) == pytest.approx(0.5 * steer.WALL_SPEED / 0.8)
    assert share(-steer.WALL_SPEED, 1.6) == share(1.8, 0.0) == share(-1.6, 0.8, False) == 1.0


@pytest.mark.parametrize("left", [0.1, 0.25])
def test_nothing_after_the_steering_sends_the_intake_fast_at_a_wall(sim, left):
    poses = aside()
    poses[ME] = steer._reach(-1.0, 0.0, np.pi, True) + left, 2.0, np.pi
    play = begin(sim, poses, Net(-1.0, 0.0, 0.0), shield=False, room=False)
    A = play.brain
    for _ in range(6):
        send(play, 0.7, 5.5, 1.8)
        A.mix[0, ME] = 0.3
        A.sent[0, ME, 0] = -1.8, 0.0, 0.0
        play.step()
        assert -A.held[0, ME, 0] <= steer.WALL_SPEED + 1e-6


@pytest.mark.parametrize("shield", [False, True])
def test_the_learned_driver_alone_cannot_send_the_intake_fast_at_a_wall(sim, shield):
    def held(left, lifts, slow=True):
        poses = aside()
        poses[ME] = steer._reach(-1.0, 0.0, np.pi, True) + left, 2.0, np.pi
        play = begin(sim, poses, Net(-1.0, 0.4, 0.0), shield=shield, room=False, near=False,
                     slow=slow)  # fmt: skip
        send(play, 0.7, 5.5, 1.8)
        if lifts:
            sim.command.arm[0, ME] = sk.UP
        play.drive()
        A = play.brain
        assert A.mix[0, ME] == 0.0
        np.testing.assert_allclose(A.sent[0, ME, 0], A.held[0, ME])
        return A.held[0, ME].copy()

    slow, free = held(0.05, False), held(0.05, False, slow=False)
    assert -free[0] > 1.2
    assert -slow[0] == pytest.approx(steer.WALL_SPEED)
    np.testing.assert_allclose(slow[1:], free[1:])
    np.testing.assert_array_equal(held(0.05, True), held(0.05, True, slow=False))
    np.testing.assert_array_equal(held(1.5, False), held(1.5, False, slow=False))


def test_the_slow_wall_does_not_hold_a_robot_that_backs_out_or_leaves_behind_a_tower(sim):
    play = begin(sim, aside(), Net(0.0, 0.0, 0.0))
    v, F = play.V[0, mg.BLUE], play.F
    v["vx"][ME] = v["vy"][ME] = v["w"][ME] = 0.0
    for yaw in np.linspace(-np.pi, np.pi, 25):
        for left in (-0.1, 0.0, 0.2):
            v["x"][ME] = steer._reach(-1.0, 0.0, yaw, True) + left
            v["y"][ME], v["yaw"][ME] = 2.0, yaw
            away = 1.8 * np.cos(0.4), 1.8 * np.sin(0.4)
            assert steer.wall_share(play.V[0][mg.BLUE], F, ME, True, *away) == 1.0
        for x in (0.49, 0.55, 0.62):
            for y in (3.4, 3.7, 3.8, 4.1):
                v["x"][ME], v["y"][ME] = x, y
                corners = sk.way_to(F, x, y, 0.64, 2.3)
                way = corners[1] - corners[0]
                command = 1.8 * way / np.hypot(*way)
                assert steer.wall_share(play.V[0][mg.BLUE], F, ME, True, *command) == 1.0


def test_a_trench_is_entered_past_the_corner_of_its_post(sim):
    play = begin(sim, aside(), Net(0.0, 0.0, 0.0))
    v, F = play.V[0, mg.BLUE], play.F
    v["vx"][ME] = v["vy"][ME] = v["w"][ME] = 0.0

    def held(y):
        v["x"][ME], v["y"][ME], v["yaw"][ME] = 5.96, y, np.pi
        V = play.V[0][mg.BLUE]
        return steer.keep_off(V, F, ME, False, False, True, True, -1.8, 0.0, 0.0)[:2]

    assert held(0.64)[0] == -1.8
    ux, uy = held(0.77)
    assert ux == -1.8 and -steer.BACK_OFF <= uy < 0.0
    assert held(1.1)[0] > -0.5


def test_the_same_cells_can_be_chosen_with_room_for_the_intake(sim):
    F = Interface(sim, np.arange(6) == ME).F
    now, ok = sk.cell_spots(F, OUR_HALF, True)
    was, could = sk.cell_spots(F, OUR_HALF, True, False)
    assert (ok == could).all()
    np.testing.assert_array_equal(np.isnan(now[:, 2]), np.isnan(was[:, 2]))


def along_the_wall(sim, nose, start, cells, steps=30):
    """Ticks against a structure and the places reached, sent to cells at the guard rail."""
    poses = aside()
    poses[:3, :2] = (14.0, 4.0), (15.0, 4.0), (16.0, 5.0)
    poses[ME] = start
    play = begin(sim, poses, Net(0.0, 0.0, 0.0), nose=nose)
    at = []
    for cell in cells:
        for _ in range(steps):
            play.choose(np.arange(6)[None] == ME, np.full((1, 6), cell), sk.HUB, 1.8)
            play.step()
        goal = play.brain.goal[0, ME]
        x, y = play.V["x"][0, mg.BLUE, ME], play.V["y"][0, mg.BLUE, ME]
        at.append(float(np.hypot(goal[0] - x, goal[1] - y)))
    return play, at


WALL_CELLS = [sk.CELLS_Y * i for i in (9, 11, 10, 12)]


def test_it_goes_along_a_wall_with_its_intake_down_and_hardly_touches_it(sim):
    starts = (6.6, 2.0, 0.0), (6.6, 1.6, 0.0), (7.0, 2.2, 0.0), (7.4, 1.8, 3.0)
    touches, ticks = {True: 0, False: 0}, {True: 0, False: 0}
    for nose in (True, False):
        for start in starts:
            play, at = along_the_wall(sim, nose, start, WALL_CELLS)
            assert max(at) < 0.15
            touches[nose] += play.stats.scraped[0, ME]
            ticks[nose] += play.stats.leant[0, ME]
    assert touches[True] <= 1.5 * len(starts) and touches[True] < touches[False]
    assert 2 * ticks[True] < ticks[False]


@pytest.mark.parametrize("yaw", [-np.pi / 2, 0.0, 2.5])
def test_from_against_a_wall_it_goes_where_it_is_sent(sim, yaw):
    y = 0.64 if yaw < 0.0 else 0.47 if yaw == 0.0 else 0.66
    play, at = along_the_wall(sim, True, (7.0, y, yaw), WALL_CELLS[1:3])
    assert max(at) < 0.15


def unjammed(play, sent, moving=0.0, on=True, down=True, seconds=3.0, asked=(0.0, 0.0)):
    """What `steer.unjam` makes of `sent` over and over, for a robot that moves at `moving`."""
    v = play.V[0][mg.BLUE]
    v["vx"][ME], v["vy"][ME], v["w"][ME], v["yaw"][ME] = moving, 0.0, 0.0, 0.0
    jam, last, out = np.zeros(8), np.array(sent), []
    asked = np.array(asked)
    for _ in range(round(seconds / STEP)):
        got = steer.unjam(v, play.F, jam, last, asked, on, ME, down, STEP, *sent)
        last = np.array(got[:3])
        out.append(got)
    return np.array([g[:3] for g in out]), np.array([g[3] for g in out])


SENT = (1.2, -0.9, 4.0)


def test_a_robot_that_stands_stops_turning_and_then_backs_out(sim):
    play = begin(sim, aside(), Net(0.0, 0.0, 0.0))
    out, backs = unjammed(play, SENT)
    t = STEP * np.arange(1, len(out) + 1)
    before = t < steer.NO_SPIN_S - 0.01
    np.testing.assert_allclose(out[before], np.tile(SENT, (before.sum(), 1)))
    still = (t > steer.NO_SPIN_S + STEP) & (t < steer.BACK_S)
    np.testing.assert_allclose(out[still], np.tile((1.2, -0.9, 0.0), (still.sum(), 1)))
    way = -steer.BACK_SPEED * np.array(SENT[:2]) / 1.5
    np.testing.assert_allclose(out[backs][:, :2], np.tile(way, (backs.sum(), 1)))
    first = np.flatnonzero(backs)[0]
    spell = np.flatnonzero(~backs[first:])[0]
    assert spell * STEP == pytest.approx(steer.BACK_FOR_S, abs=STEP)
    undone = out[first : first + spell, 2]
    assert (undone < 0.0).all() and (undone >= -steer.BACK_SPIN).all()
    np.testing.assert_allclose(out[first + spell :][~backs[first + spell :]][:, 2], 0.0)


@pytest.mark.parametrize("sent, moving, on", [(SENT, 0.5, True), ((0.3, 0.2, 4.0), 0.0, True),
                                              (SENT, 0.0, False)])  # fmt: skip
def test_one_that_moves_or_is_held_still_on_purpose_is_left_alone(sim, sent, moving, on):
    play = begin(sim, aside(), Net(0.0, 0.0, 0.0))
    out, backs = unjammed(play, sent, moving, on)
    assert not backs.any()
    np.testing.assert_allclose(out, np.tile(sent, (len(out), 1)))


@pytest.mark.parametrize("x, y", [(8.27, 4.0), (3.0, 4.0)])
def test_a_robot_that_starts_is_not_taken_for_one_that_is_caught(sim, x, y):
    ways = []
    for frees in (True, False):
        poses = POSES.copy()
        poses[:, :2] = (14.0, 1.0), (15.0, 4.0), (13.0, 6.0), (3.0, 1.0), (1.0, 6.0), (2.0, 1.0)
        poses[ME] = x, y, 0.0
        play = begin(sim, poses, Net(0.0, 1.0, 0.8), near=False, frees=frees)
        for _ in range(12):
            play.step()
        ways.append(sim.state.pose[0, ME].copy())
    np.testing.assert_array_equal(*ways)


@pytest.mark.parametrize("off", [-0.7, 0.7])
def test_free_at_a_trench_it_turns_square_before_it_goes_on(sim, off):
    play = begin(sim, aside(), Net(0.0, 0.0, 0.0))
    v = play.V[0][mg.BLUE]
    v["vx"][ME] = v["vy"][ME] = v["w"][ME] = 0.0
    v["x"][ME], v["y"][ME], v["tx"][ME], v["ty"][ME] = 5.6, 7.42, 2.0, 6.0
    jam = np.zeros(8)

    def sent(yaw):
        jam[:3] = 0.0, 0.0, steer.CALM_S
        v["yaw"][ME] = yaw
        return steer.unjam(
            v, play.F, jam, np.zeros(3), np.zeros(2), True, ME, True, STEP, -0.8, 0.0, 2.0
        )

    ux, uy, spin, _ = sent(np.pi + off)
    assert ux == uy == 0.0 and spin * off < 0.0
    assert sent(np.pi + 0.1 * off)[0] == -0.8


@pytest.mark.parametrize("gap, backs_out", [(0.05, False), (0.6, True)])
def test_it_does_not_back_out_beside_a_robot(sim, gap, backs_out):
    play = begin(sim, aside(), Net(0.0, 0.0, 0.0))
    v = play.V[0][mg.BLUE]
    v["track"][ME, 0, :2] = v["x"][ME] - OUR_HALF - steer.HALF_OTHER - gap, v["y"][ME]
    out, backs = unjammed(play, SENT, down=False)
    assert backs.any() == backs_out
    stops = STEP * (1 + np.flatnonzero(out[:, 2] == 0.0)[0])
    assert stops >= (steer.NO_SPIN_S if backs_out else steer.BACK_S) - 1e-9


@pytest.mark.parametrize("me", [ME, 0])
@pytest.mark.parametrize("frees", [True, False])
def test_what_a_robot_that_is_held_is_sent(sim, me, frees):
    poses = POSES.copy()
    poses[:, :2] = (14.0, 1.0), (15.0, 4.0), (13.0, 6.0), (3.0, 1.0), (1.0, 6.0), (2.0, 3.0)
    poses[me] = 8.27, 4.0, 0.0
    play = begin(sim, poses, Net(0.5, 0.0, 0.8), me=me, near=False, shield=False, frees=frees)
    A, S, a, sent = play.brain, sim.state, sim.game.alliance[0, me], []
    here = S.pose[0, me].copy()
    for _ in range(18):
        play.drive()
        play.play(sk.DECISION)
        S.pose[0, me], S.vel[0, me] = here, 0.0
        sk.copy_poses(play.V[0][a], S, play.F, 0, a)
        play.sense()
        play.look()
        sent.append(A.sent[0, me, 0].copy())
    sent = np.array(sent)
    assert sent[0, 0] > 0.5 and sent[0, 2] > 1.0
    if frees:
        assert (sent[:, 2] == 0.0).any()
        assert sent[:, 0].min() == pytest.approx(-steer.BACK_SPEED)
        assert sent[:, 2].min() == pytest.approx(-steer.BACK_SPIN)
    else:
        np.testing.assert_allclose(sent, np.tile(sent[0], (len(sent), 1)))


@pytest.mark.parametrize("asks, gap, backs_out", [(1.5, 3.0, True), (0.3, 3.0, False),
                                                  (1.5, 0.5, False)])  # fmt: skip
def test_one_the_filter_holds_counts_by_what_was_asked(sim, asks, gap, backs_out):
    play = begin(sim, aside(), Net(0.0, 0.0, 0.0))
    v = play.V[0][mg.BLUE]
    v["track"][ME, 0, :2] = v["x"][ME] + OUR_HALF + steer.HALF_OTHER + gap, v["y"][ME]
    out, backs = unjammed(play, (0.1, 0.0, 0.0), down=False, asked=(asks, 0.0))
    assert backs.any() == backs_out
    if backs_out:
        assert out[np.flatnonzero(backs)[0], 0] == pytest.approx(-steer.BACK_SPEED)


MOUTHS = [(3.65, 0.95, 1.0), (3.65, 7.12, 1.0), (5.6, 0.95, -1.0), (5.6, 7.12, -1.0)]


@pytest.mark.parametrize("x, y, into", MOUTHS)
@pytest.mark.parametrize("moving, stuck", [(0.25, True), (0.6, False)])
def test_one_that_creeps_in_a_mouth_goes_in_again_along_the_wall(sim, x, y, into, moving, stuck):
    play = begin(sim, aside(), Net(0.0, 0.0, 0.0))
    v = play.V[0][mg.BLUE]
    v["x"][ME], v["y"][ME], v["tx"][ME], v["ty"][ME] = x, y, x + 4.0 * into, y
    wall = 1.0 if y > 4.0 else -1.0
    out, backs = unjammed(play, (1.5 * into, -0.5 * wall, 0.0), moving, seconds=2.0)
    assert backs.any() == stuck
    if stuck:
        first = np.flatnonzero(backs)[0]
        assert (first + 1) * STEP == pytest.approx(steer.MOUTH_S, abs=1e-6)
        assert out[first, 0] * into < -0.5 and out[first, 1] * wall > 0.2
        again = first + np.flatnonzero(~backs[first:])[0]
        assert out[again, 0] * into == steer.ENTERS and out[again, 1] * wall == steer.TO_WALL
        on = again + round(steer.SHIFT_S / STEP) + 2
        assert out[on, 0] * into == 1.5 and out[on, 1] == 0.0


@pytest.mark.parametrize("gap, backs_out", [(-0.05, False), (0.1, True)])
def test_in_a_mouth_only_a_robot_that_touches_it_holds_it_back(sim, gap, backs_out):
    play = begin(sim, aside(), Net(0.0, 0.0, 0.0))
    v = play.V[0][mg.BLUE]
    v["x"][ME], v["y"][ME], v["tx"][ME], v["ty"][ME] = 3.65, 0.95, 7.0, 0.95
    v["track"][ME, 0, :2] = 3.65, 0.95 + OUR_HALF + steer.HALF_OTHER + gap
    _, backs = unjammed(play, (1.5, 0.0, 0.0), 0.25, down=False, seconds=0.8)
    assert backs.any() == backs_out


def test_in_a_mouth_a_robot_that_seems_to_touch_for_a_moment_does_not_start_the_count_again(sim):
    play = begin(sim, aside(), Net(0.0, 0.0, 0.0))
    v = play.V[0][mg.BLUE]
    v["x"][ME], v["y"][ME], v["tx"][ME], v["ty"][ME] = 3.65, 0.95, 7.0, 0.95
    v["vx"][ME], v["vy"][ME], v["w"][ME], v["yaw"][ME] = 0.25, 0.0, 0.0, 0.0
    jam, sent, backs = np.zeros(8), np.array([1.5, 0.0, 0.0]), []
    for touches in (False, False, True, True, False, False, False):
        gap = -0.05 if touches else 0.1
        v["track"][ME, 0, :2] = 3.65, 0.95 + OUR_HALF + steer.HALF_OTHER + gap
        got = steer.unjam(v, play.F, jam, sent, np.zeros(2), True, ME, False, STEP, *sent)
        backs.append(got[3])
    assert backs == [False] * 6 + [True]


@pytest.mark.parametrize("frees", [True, False])
@pytest.mark.parametrize("yaw", [-55.0, 125.0])
def test_it_leaves_the_gap_behind_the_tower(sim, frees, yaw):
    poses = aside()
    poses[4:, :2] = (3.0, 1.0), (3.0, 6.0)
    poses[ME] = 0.65, 3.87, np.radians(yaw)
    play = begin(sim, poses, Net(1.0, 0.0, 0.3), near=False, gaps=False, frees=frees)
    left = False
    for _ in range(60):
        play.step()
        left |= abs(sim.state.pose[0, ME, 1] - 3.745) > 0.9
    assert left == frees


@pytest.mark.parametrize("y, way", [(3.3, -1.0), (3.65, -1.0), (3.85, 1.0), (4.2, 1.0)])
@pytest.mark.parametrize("goal", [(3.0, 2.0), (0.64, 5.4)])
def test_it_backs_out_of_the_gap_by_the_end_its_route_takes(sim, y, way, goal):
    play = begin(sim, aside(), Net(0.0, 0.0, 0.0))
    v, F, jam = play.V[0][mg.BLUE], play.F, np.zeros(8)
    x = steer._pocket(F, 0.5, y)[0]
    assert np.sign(sk.way_to(F, x, y, *goal)[1][1] - y) == way
    v["x"][ME], v["y"][ME], v["yaw"][ME] = x, y, 0.6
    v["vx"][ME] = v["vy"][ME] = v["w"][ME] = 0.0
    sent = np.array((1.0, 0.0, 0.0))
    out = [steer.unjam(v, F, jam, sent, sent[:2], True, ME, True, STEP, *sent) for _ in range(30)]
    ways = [uy for _, uy, _, backs in out if backs]
    assert len(ways) > 10 and set(ways) == {way * steer.BACK_SPEED}


def test_the_slow_way_to_a_wall_never_cuts_backing_out(sim):
    play = begin(sim, aside(), Net(0.0, 0.0, 0.0))
    v, F, rng = play.V[0][mg.BLUE], play.F, np.random.default_rng(0)
    slowed = 0
    for _ in range(4000):
        v["x"][ME], v["y"][ME] = rng.uniform((0.45, 0.45), (F.length - 0.45, F.width - 0.45))
        v["yaw"][ME] = rng.uniform(-np.pi, np.pi)
        v["vx"][ME], v["vy"][ME] = rng.uniform(-1.0, 1.0, 2)
        way = rng.uniform(-np.pi, np.pi)
        ux, uy = np.cos(way), np.sin(way)
        back, fast = steer.BACK_SPEED, 3.0
        assert steer.wall_share(v, F, ME, True, back * ux, back * uy) == 1.0
        slowed += steer.wall_share(v, F, ME, True, fast * ux, fast * uy) < 1.0
    assert slowed > 50


@pytest.mark.parametrize("frees", [True, False])
def test_it_gets_past_the_post_it_was_caught_on(sim, frees):
    poses = aside()
    poses[ME] = 3.55, 1.0, np.radians(90.0)
    play = begin(sim, poses, Net(0.8, 0.0, 0.0), near=False, shield=False, frees=frees)
    for _ in range(65):
        play.step()
    assert (sim.state.pose[0, ME, 0] > 5.0) == frees


def test_backing_out_from_behind_a_tower_goes_to_the_end_the_route_does(sim):
    play = begin(sim, aside(), Net(0.0, 0.0, 0.0))
    v, F = play.V[0][mg.BLUE], play.F
    for g in F.gap:
        x, middle = 0.5 * (g[0] + g[2]), 0.5 * (g[1] + g[3])
        for y in (middle - 0.2, middle - 1e-6, middle, middle + 1e-6, middle + 0.2):
            v["x"][ME], v["y"][ME] = x, y
            jam = np.zeros(8)
            jam[1], jam[6] = 1.0, steer.LEAVES_POCKET
            back = steer._backs_out(v, F, jam, ME, 0.08)[1]
            out = sk.way_to(F, x, y, 0.5 * F.length, 0.5 * F.width)[1]
            assert abs(out[1] - y) > 0.3 and back * (out[1] - y) > 0.0
