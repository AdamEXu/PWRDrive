"""The interface between the strategist and the learned driver."""

import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
from strategist_parity import compare

from pwrdrive.config.models import OthersConfig
from pwrdrive.fsd.goals import Goal, Kind
from pwrdrive.learned_driving import arena_kernel as ak
from pwrdrive.sim2d import match_game as mg
from pwrdrive.sim2d.match import MatchSim
from pwrdrive.sim2d.simref import Sim2d
from pwrdrive.simref.behaviours.matches import match
from pwrdrive.simref.drivers import as_state, config_of
from pwrdrive.strategist import kernel as sk
from pwrdrive.strategist.interface import Interface
from pwrdrive.strategist.setup import FIELD, SHOTS_PER_S, config_for
from pwrdrive.strategist.teacher import Teacher
from scripts.strategist_experiment import field_map

SCENE = replace(match("fsd", 160), rules="manual", ours=(0, 1, 3, 4))
POSES = np.array([r.pose for r in SCENE.robots])
LEARNERS = np.isin(np.arange(6), SCENE.ours)
ME = 1


@pytest.fixture(scope="module")
def config():
    return config_of(SCENE)


@pytest.fixture(scope="module")
def play(config):
    sim = MatchSim(config, 3, threads=1)
    return Interface(sim, LEARNERS, seed=1)


def start(play, seed):
    play.sim.reset(POSES, seed)
    play.sim.start()
    play.reset()


@pytest.mark.parametrize("red", [False, True])
@pytest.mark.parametrize("sweeps,sensed", [(False, False), (True, True)])
def test_the_driver_sees_in_a_match_what_it_saw_in_training(sweeps, sensed, red):
    worst, _, seen, _ = compare(8, 40, sweeps=sweeps, sensed=sensed, red=red)
    assert seen > 200 and worst.max() < 2e-6


def test_its_estimate_of_itself_is_the_one_it_was_trained_with():
    worst, _, seen, _ = compare(6, 40, estimate=True)
    assert seen > 100 and worst.max() < 2e-6


def test_no_choice_makes_an_illegal_hub_shot(play):
    start(play, 5)
    rng = np.random.default_rng(0)
    r = (3, 6)
    for _ in range(1100):
        play.brain.held[..., :2] = rng.uniform(-3.5, 3.5, (*r, 2))
        play.brain.held[..., 2] = rng.uniform(-6.0, 6.0, r)
        every = np.ones(r, bool)
        play.choose(every, rng.integers(0, sk.CELLS, r), rng.choice((sk.HUB, 3, 6), r), 3.0)
        play.play(int(rng.integers(1, 20)))
    fired = play.stats.hub[:, LEARNERS].sum() + play.stats.passed[:, LEARNERS].sum()
    assert fired > 50
    assert play.stats.illegal[:, LEARNERS].sum() == 0


def test_the_hub_is_never_the_aim_unless_every_bumper_is_home(play):
    rng = np.random.default_rng(1)
    half, line = play.R.half, play.R.line
    for _ in range(20000):
        x, y, yaw = rng.uniform(0.4, 9.0), rng.uniform(0.4, 7.6), rng.uniform(-np.pi, np.pi)
        fuel = int(rng.integers(0, sk.FUELS))
        hub, *_ = sk.launch_to(play.R, x, y, yaw, float(rng.uniform(-3, 3)), fuel)
        if hub:
            assert fuel == sk.HUB
            assert x + half * (abs(np.cos(yaw)) + abs(np.sin(yaw))) < line - 0.0999


def test_a_goal_to_drive_through_is_far_enough_ahead(play):
    rng, stops, R, F = np.random.default_rng(2), 0, play.R, play.F
    free = np.flatnonzero(R.ok & np.isnan(R.spots[:, 2]))
    for _ in range(4000):
        x, y = R.spots[rng.choice(free), :2] + rng.uniform(-0.3, 0.3, 2)
        gx, gy = R.spots[rng.choice(free), :2]
        px, py, stop = sk.place(F, R, x, y, gx, gy, bool(rng.integers(2)), sk.HERE)
        stops += stop
        assert stop or np.hypot(px - x, py - y) >= 1.39
        if stop:
            assert (px, py) == (gx, gy)
        assert sk.keepout_gap(F, px, py, 0.0, R.half) >= 0.0999
    assert stops


def test_a_cell_along_a_wall_has_a_place_to_take_fuel_off_the_wall(play):
    R, F = play.R, play.F
    centres = np.array([sk.centre(F, c) for c in range(sk.CELLS)])
    edge = np.flatnonzero(R.ok & (centres[:, 0] < 0.5))
    assert len(edge) >= 8
    x, y, face = R.spots[edge[len(edge) // 2]]
    assert abs(abs(face) - np.pi) < 1e-9 and 0.69 < x < 0.72
    was, _ = sk.cell_spots(F, R.half, True, False)
    for c in np.flatnonzero(R.ok):
        assert sk.cell_of(F, *was[c, :2]) == c
        face, back = R.spots[c, 2], was[c, :2] - R.spots[c, :2]
        if np.isnan(face):
            assert not back.any()
            continue
        room = sk._room_ahead(F, *was[c])
        want = max(sk.CLEAR_ROOM - room, 0.0)
        assert room >= sk.GOAL_ROOM - 1e-9 and want <= sk.CLEAR_ROOM - sk.GOAL_ROOM + 1e-9
        np.testing.assert_allclose(back, (want * np.cos(face), want * np.sin(face)), atol=1e-9)


def test_a_robot_goes_for_the_fuel_in_its_cell_and_asks_again_when_it_is_gone(play):
    start(play, 12)
    play.play(1)
    F, yellow = play.F, play.heat.amount[0, 3]
    yellow[:] = 0.0
    me = play.V[0, mg.BLUE]["x"][3], play.V[0, mg.BLUE]["y"][3]
    cell = next(c for c in range(sk.CELLS // 2) if play.R.ok[c] and np.isnan(play.R.spots[c, 2])
                and np.hypot(*(np.array(sk.centre(F, c)) - me)) > 2.0
                and sk.keepout_gap(F, *sk.centre(F, c), 0.0, 0.8) > 0.0)  # fmt: skip
    col, row = (np.array(sk.centre(F, cell)) / 0.25).astype(int)
    x, y = (col + 0.5) * 0.25, (row + 0.5) * 0.25
    yellow[row, col] = 1.0
    play.choose(np.ones((3, 6), bool), cell, sk.CLOSED)
    assert np.allclose(play.brain.goal[0, 3], sk.centre(F, cell))
    play.choose(np.ones((3, 6), bool), cell, sk.LOB)
    assert np.allclose(play.brain.goal[0, 3], (x, y)) and not play.due[0, 3]
    yellow[row, col] = 0.0
    play.play(1)
    assert play.due[0, 3]


def test_the_intake_goes_up_to_a_wall_only_for_fuel_that_rests_there(play):
    start(play, 12)
    play.play(1)
    F, R, yellow = play.F, play.R, play.heat.amount[0, 3]
    cell = 12 * sk.CELLS_Y
    for row, room in ((0, sk.INTAKE_ROOM), (2, sk.CLEAR_ROOM)):
        yellow[:] = 0.0
        yellow[row, int(sk.centre(F, cell)[0] / 0.25)] = 1.0
        play.choose(np.ones((3, 6), bool), cell, sk.LOB)
        assert play.brain.ball[0, 3] >= 0
        assert play.brain.goal[0, 3, 1] == pytest.approx(R.half + room)
    play.choose(np.ones((3, 6), bool), cell, sk.CLOSED)
    assert play.brain.goal[0, 3, 1] == pytest.approx(R.half + sk.CLEAR_ROOM)


def test_masks(play):
    start(play, 6)
    cells, fuels = play.masks()
    assert not cells[:, ~LEARNERS].any()
    for i in np.flatnonzero(LEARNERS):
        far = [sk.centre(play.F, c)[0] for c in np.flatnonzero(cells[0, i])]
        assert max(far) < play.F.length / 2 and len(far) > 40
    assert (cells[0, 0] <= play.R.ok).all()
    assert fuels[:, LEARNERS].any() and fuels[:, LEARNERS][..., sk.CLOSED].all()


def test_scripted_robots_shoot_where_a_trigger_is_needed(play):
    start(play, 11)
    play.play(1000)
    assert play.stats.scored[:, ~LEARNERS].sum() > 0


def test_closed_takes_nothing_in_and_empties_the_robot(play):
    start(play, 7)
    G = play.sim.game
    every = np.ones((3, 6), bool)
    play.play(1200)
    play.sim.load(0, 0, [400, 401])
    G.path_state[0, 0, :2] = mg.MOVING
    play.stats.had[0, 0] = 2
    play.brain.idle[0, 0] = 0
    before = play.stats.taken[:, LEARNERS].copy()
    play.choose(every, 0, sk.CLOSED)
    play.play(200)
    assert (play.stats.taken[:, LEARNERS] == before).all()
    assert G.path_n[0, 0] == 0


def test_a_broken_intake_takes_nothing_in(play):
    start(play, 7)
    G = play.sim.game
    G.damage[:, 0] = 1.0
    play.choose(np.ones((3, 6), bool), 0, sk.HUB)
    for _ in range(300):
        play.play(4)
        assert not play.sim.command.intake[:, 0].any()
    assert (play.stats.taken[:, 0] == 0).all() and (play.stats.broke[:, 0] == 1).all()
    G.damage[:, 0] = 0.0


def test_a_touch_of_the_wall_is_counted(play):
    poses = np.array(POSES, float)
    poses[..., 0, :] = 6.5, 7.0, 0.0
    play.sim.reset(poses, 7)
    play.sim.start()
    play.reset()
    play.play(1200)
    assert (play.stats.scraped[:, 0] == 0).all()
    play.brain.drives[:, 0] = True
    play.brain.held[:, 0] = 0.0, 1.5, 0.0
    play.play(160)
    play.brain.drives[:, 0], play.brain.held[:, 0] = False, 0.0
    Z = play.stats
    assert (Z.scraped[:, 0] == 1).all() and (Z.scrapes[:, 0] == 1).all()
    assert (Z.crashes == Z.crashed)[:, 0].all() and (Z.leans[:, 0] > 0).all()


@pytest.mark.parametrize(("speed", "hard"), [(0.8, 0), (2.0, 1)])
def test_a_hard_hit_on_the_intake_is_counted_by_its_speed(play, speed, hard):
    poses = np.array(POSES, float)
    poses[..., 0, :] = 6.5, 6.0, 0.5 * np.pi
    play.sim.reset(poses, 7)
    play.sim.start()
    play.reset()
    play.sim.command.arm[:, 0] = sk.DOWN
    play.brain.drives[:], play.brain.held[:] = True, 0.0
    play.play(1200)
    play.brain.held[:, 0] = 0.0, speed, 0.0
    play.play(150)
    play.brain.drives[:], play.brain.held[:] = False, 0.0
    Z = play.stats
    assert (Z.scraped[:, 0] >= 1).all()
    assert (Z.struck[:, 0] == hard).all() and (Z.strikes[:, 0] == hard).all()
    fast = 1e-3 * Z.struck_mms[:, 0]
    assert np.allclose(fast, hard * speed, atol=0.35)
    assert np.allclose(1e-3 * Z.strike_cost[:, 0], (fast / sk.INTAKE_HARD) ** 2, atol=0.01)


def test_a_robot_that_is_pushed_into_the_wall_did_not_touch_it_by_itself(play):
    poses = np.array(POSES, float)
    poses[..., 0, :], poses[..., 1, :] = (6.5, 7.0, 0.0), (6.5, 5.9, 0.0)
    play.sim.reset(poses, 7)
    play.sim.start()
    play.reset()
    play.brain.drives[:], play.brain.held[:] = True, 0.0
    play.play(1200)
    play.brain.held[:, 1] = 0.0, 1.5, 0.0
    play.play(160)
    play.brain.drives[:], play.brain.held[:] = False, 0.0
    Z = play.stats
    assert (Z.scraped[:, 0] == 1).all() and (Z.leant[:, 0] > 0).all()
    assert not Z.scrapes[:, 0].any() and not Z.crashes[:, 0].any() and not Z.leans[:, 0].any()
    assert (Z.bumps[:, 1] >= 1).all() and not Z.bumps[:, 0].any()


def test_both_alliances_see_themselves_at_home(play):
    start(play, 8)
    x = np.array([play.V[0, G]["x"][i] for G, i in ((mg.RED, 0), (mg.BLUE, 3))])
    assert np.allclose(x, 2.4, atol=0.05)
    assert play.obs.shape[-1] == ak.ARENA_OBS_SIZE


def test_the_strategist_is_asked_again_every_half_second(play):
    start(play, 9)
    play.choose(np.ones((3, 6), bool), 150, sk.CLOSED)
    assert not play.due.any()
    play.play(sk.PERIOD - 1)
    assert not play.due[:, 0].any()
    play.play(1)
    assert play.due[:, LEARNERS].all()


@pytest.mark.parametrize("stop", [False, True])
def test_the_strategist_is_asked_again_once_when_the_goal_is_reached(play, stop):
    start(play, 13)
    cell = next(c for c in np.flatnonzero(play.R.ok) if np.isnan(play.R.spots[c, 2]) != stop)
    play.choose(np.ones((3, 6), bool), cell, sk.CLOSED)
    assert (play.brain.stop[0, 3] == stop) and not play.due[0, 3]
    play.play(1)
    assert not play.due[0, 3]
    play.brain.goal[0, 3] = play.V[0, mg.BLUE]["x"][3], play.V[0, mg.BLUE]["y"][3]
    play.play(1)
    assert play.due[0, 3]
    play.brain.due[:] = False
    play.play(1)
    assert not play.due[0, 3]


def test_the_other_robots_keep_moving():
    scene = replace(SCENE, robots=[replace(r, drive="script") for r in SCENE.robots], ours=(0,))
    config = config_of(scene).model_copy(update={"others": OthersConfig(strength=0.5)})
    sim = MatchSim(config, 2, threads=1)
    sim.driven[:, 0] = False
    play = Interface(sim, np.arange(6) == 0)
    sim.reset(POSES, np.array([3, 4]))
    sim.start()
    play.reset()
    play.brain.drives[:] = False
    play.play(1100)
    moving = np.zeros((2, 6))
    for _ in range(1500):
        play.play(1)
        moving += np.hypot(*np.moveaxis(sim.state.vel[..., :2], -1, 0)) > 0.15
    assert (moving[:, 1:] / 1500 > 0.7).all()


def test_a_new_cap_does_not_change_what_was_sent(play):
    start(play, 14)
    A, i = play.brain, 0
    A.sent[0, i] = [(2.0 - k, 0.5, 0.0) for k in range(4)]
    o = np.zeros(ak.ARENA_OBS_SIZE)
    for cap in sk.CAPS:
        o[sk.OBS_LIMITS] = cap / sk.VEL_SCALE
        sk._true_history(o, A, 0, i)
        assert np.allclose(o[sk.OBS_PREV : sk.OBS_PREV + 2] * cap, (2.0, 0.5))
        assert np.allclose(o[ak.OBS_PAST + 3 : ak.OBS_PAST + 5] * cap, (1.0, 0.5))


def test_the_cap_is_that_of_the_way_the_driver_takes():
    pilot = Teacher(config_for((0,))[0], field_map(0), 0)
    pilot.goal = pilot.beyond = Goal(Kind.POINT, 9.0, 4.0)
    state = SimpleNamespace(robot_pose=np.zeros((1, 3)), tick=0)
    open_way = np.array([(6.5, 4.0), (10.0, 4.0)])
    assert pilot.pace(open_way, state) == sk.CAPS[2]
    pilot.goal = Goal(Kind.PICKUP, 7.6, 4.0, ball=(7.6, 4.0))
    assert pilot.pace(open_way, state) == sk.CAPS[1]
    pilot.goal = Goal(Kind.POINT, 9.0, 4.0)
    assert pilot.pace(np.array([(1.0, 1.2), (1.0, 0.55)]), state) == sk.CAPS[0]


def shooter(play, inside, open_, ticks=60, idle=0):
    """The wheels' and the turret's targets of robot 0 with so many balls truly in it."""
    start(play, 15)
    play.play(1200)
    G, A, C = play.sim.game, play.brain, play.sim.command
    A.fuels[:, 0] = A.drives[:, 0] = False
    G.damage[:, 0] = 1.0
    if inside:
        play.sim.load(0, 0, list(range(400, 400 + inside)))
        G.path_state[0, 0, :inside] = mg.STUCK_IN
    A.idle[:, 0] = idle
    out = []
    for _ in range(ticks):
        C.intake[:, 0] = open_
        play.play(1)
        out.append((G.rpm_set[0, 0], G.turret_to[0, 0]))
    A.fuels[:, 0] = A.drives[:, 0] = True
    return np.array(out)


@pytest.mark.parametrize("open_", [True, False])
def test_the_shooter_is_readied_by_the_commands_and_not_by_a_ball(play, open_):
    """There is no sensor in the robot that could tell it of a ball."""
    idle = 0 if open_ else 10**6
    empty, full = (shooter(play, n, open_, idle=idle) for n in (0, 2))
    np.testing.assert_allclose(empty[:20], full[:20], atol=1e-9)
    assert (empty[:, 0] > play.sim.rules.shooter.base_rpm).all() == open_


def test_the_shooter_stays_ready_until_the_last_ball_must_be_out(play):
    rpm = shooter(play, 0, False, ticks=200)[:, 0]
    ready = rpm > play.sim.rules.shooter.base_rpm
    assert ready[: int(play.R.way / mg.TICK)].all() and not ready[-10:].any()


def test_a_hit_is_counted_once_however_long_it_lasts(play):
    start(play, 16)
    S, G, Z = play.sim.state, play.sim.game, play.stats
    G.episodes[:] = 0.0
    q = G.episodes[0, 0, 0]
    q[0], q[1], q[6], q[mg.STRUCK] = 1.0, 2.0, 3.0, -1.0
    for _ in range(3):
        sk.struck(S, G, Z, 0, np.zeros((6, 3)))
        G.tick[0] += 1000
    assert q[mg.COUNTED] == 1.0 and q[6] == 3.0
    assert Z.struck[0, 0] == 1 and Z.struck_mms[0, 0] == 2000
    G.episodes[:] = 0.0


def test_the_hand_written_strategy_is_told_only_of_its_own_broken_intake():
    config, poses = config_for((ME,))
    kit = Sim2d()
    kit.n, kit.pool, kit.sim = 6, config.fuel.pool_size, MatchSim(config, 1)
    play = Interface(kit.sim, np.arange(6) == ME, sensing="real")
    kit.sim.reset(poses, 1)
    kit.sim.start()
    play.reset()
    kit.sim.game.damage[0, [ME, 4]] = 1.0
    state = as_state(kit._frame(), 0, np.zeros(6, bool))
    assert state.robot_intake_destroyed[[ME, 4]].all()
    known = play.informed(state, ME)
    for told in (known, known.now):
        assert told.robot_intake_destroyed.tolist() == [i == ME for i in range(6)]


@pytest.mark.parametrize("seats", [(1,), (0, 4)])
def test_the_config_of_a_match_is_that_of_the_robots_we_have(seats):
    config, poses = config_for(seats)
    sim = MatchSim(config, 1, threads=1)
    ours = np.isin(np.arange(6), seats)
    np.testing.assert_array_equal(sim.game.ours[0].astype(bool), ours)
    np.testing.assert_array_equal(sim.driven[0], ~ours)
    assert poses.shape == (6, 3) and sim.others is not None
    assert config.field_file.stem == f"rebuilt_{FIELD}"
    assert config.our_intake.turret_feed == pytest.approx(SHOTS_PER_S * config.fuel.diameter)


@pytest.mark.parametrize("fuel", ["map", "list"])
def test_a_match_that_starts_again_changes_nothing_in_the_others(config, fuel):
    sim = MatchSim(config, 2, threads=1)
    play = Interface(sim, LEARNERS, sensing="real", fuel=fuel)
    start(play, np.array([1, 2]))
    play.play(sk.DECISION)
    play.sense()
    play.look()
    knows = [a for a in (*play.heat, *play.sight, *play.tracks, *play.brain, play.V)
             if isinstance(a, np.ndarray) and a.shape[:1] == (2,)]  # fmt: skip
    before = [a[1].tobytes() for a in knows]
    first = np.array([True, False])
    sim.reset(POSES, np.array([3]), first)
    sim.start(first)
    play.reset(first)
    assert [a[1].tobytes() for a in knows] == before
