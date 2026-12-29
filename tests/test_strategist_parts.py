"""The strategist's senses and its steering by themselves, without the interface that joins them."""

import math
from collections import namedtuple
from dataclasses import replace

import numpy as np
import pytest

from pwrdrive.fuel_map import fast
from pwrdrive.learned_driving import arena_kernel as ak
from pwrdrive.learned_driving import pose_error as pe
from pwrdrive.learned_driving.arena_config import BRAIN_ROLES, ArenaConfig, arena_kernel_config
from pwrdrive.learned_driving.field import OUR_HALF, load_field
from pwrdrive.learned_driving.human_config import game
from pwrdrive.sim2d import match_game as mg
from pwrdrive.sim2d import match_physics as mp
from pwrdrive.sim2d.match import MatchSim
from pwrdrive.simref.behaviours.matches import match
from pwrdrive.simref.drivers import config_of
from pwrdrive.strategist import heat, sight, steer, tracks

ME, FOE, STEP = 3, 0, 0.08  # blue: its own frame is the field's
SCENE = replace(match("fsd", 160), rules="manual")
OPEN = (8.27, 4.03, 0.0)
CLEAN = np.array([fast.CLEAN[k][0] for k in fast.NAMES])
AWAY = (14.0, 1.0), (15.0, 1.0), (16.0, 1.0), None, (1.0, 7.2), (2.2, 7.2)
BEHIND_HUB = (6.6, 6.0), (15.0, 1.0), (16.0, 1.0), None, (1.0, 7.2), (2.2, 4.1)
Aboard = namedtuple("Aboard", "open felt")


class Rig:
    def __init__(self):
        config = config_of(SCENE)
        self.sim = s = MatchSim(config, 1, threads=1)
        season = config.field_file.stem.removeprefix("rebuilt_")
        arena = ArenaConfig(field_path=game(season).field_path, human_game=season, pose_error=True)
        self.F = load_field(arena.field_path, **arena.field_options).arrays
        self.K = arena_kernel_config(arena, dict.fromkeys(BRAIN_ROLES, (1.0,)))
        height, balls = config.robot_params.robot_height, s.balls.state.shape[1]
        eyes = sight.sight(True, 1, 6, balls, s.body.half, height, 0, field=config.field_file)
        self.heat = heat.heat(True, 1, 6, balls, s.body.half, height, eyes.static,
                              sight.CAMERAS[0], config.field_file)  # fmt: skip
        self.tracks = tracks.tracks(True, config, 1, 6, s.body.half, eyes.static, eyes.core)
        self.aboard = Aboard(np.zeros((1, 6), bool), np.zeros((1, 6), np.int64))

    def place(self, at, others=AWAY, balls=()):
        sim, rng = self.sim, np.random.default_rng(1)
        poses = np.array([at if o is None else (*o, 0.0) for o in others], float)
        sim.reset(poses, 1)
        sim.start()
        sim.balls.state[:] = mp.WAITING
        for k, xyz in enumerate(balls):
            sim.balls.pos[0, k], sim.balls.vel[0, k], sim.balls.state[0, k] = xyz, 0.0, mp.FIELD
        self.V = np.zeros((1, 2), ak.WORLD)
        v = self.V[0, mg.BLUE]
        v["rng"], v["n"], v["half"], v["max_speed"] = 7, 6, OUR_HALF, 3.0
        v["team"][:6] = np.arange(6) < 3
        v["x"][:6], v["y"][:6], v["yaw"][:6] = poses.T
        v["track"][:, :, :2] = tracks.FAR
        heat.forget(self.heat, np.arange(1), rng)
        self.heat.strength[:], self.heat.tilt[:] = CLEAN, 0.0
        tracks.forget(self.tracks, np.arange(1), rng)
        self.aboard.open[:], self.aboard.felt[:] = False, 0
        return self.V[0][mg.BLUE]

    def look(self, times):
        s, who = self.sim, np.arange(6)[None] == ME
        for _ in range(times):
            s.game.tick[:] += 4
            s._each(heat.look_part, s.state, s.bots, s.body, s.balls, s.game, self.heat,
                    self.tracks, self.V, self.F, self.aboard, False, STEP, who)  # fmt: skip

    def around(self, x, y):
        return heat.around(self.heat, 0, ME, x, y)

    def follow(self, times):
        v = self.V[0][mg.BLUE]
        for k in range(times):
            tracks.look(self.tracks, v, self.K, 0, ME, k == 0)
            tracks.follow(self.tracks, self.sim.state, v, 0, ME, STEP)


@pytest.fixture(scope="module")
def rig():
    return Rig()


def test_the_map_has_a_ball_about_where_it_lies_until_it_is_seen_to_be_gone(rig):
    rig.place(OPEN, balls=[(10.3, 6.0, 0.075)])
    rig.look(6)
    m, x, y = rig.around(10.3, 6.0)
    assert m == pytest.approx(1.0, abs=0.35) and math.hypot(x - 10.3, y - 6.0) < 0.2
    rig.sim.balls.state[:] = mp.WAITING
    rig.look(8)
    assert rig.around(10.3, 6.0)[0] < 0.1


def test_the_map_has_nothing_from_behind_a_hub(rig):
    rig.place((6.4, 4.03, 0.75 * np.pi), balls=[(3.6, 4.03, 0.075), (6.7, 6.5, 0.075)])
    rig.look(6)
    assert rig.around(3.6, 4.03)[0] < 0.1 < 0.5 < rig.around(6.7, 6.5)[0]


@pytest.mark.parametrize("idle", (True, False))
def test_a_preload_that_sits_auto_out_stays_in_the_guess(rig, idle):
    rig.place(OPEN)
    G, H = rig.sim.game, rig.heat
    G.auto_idle[0, ME], G.readied[0, ME], H.load[0, ME] = idle, mg.READIED, 3.0
    G.clock[:] = 10
    assert mg.state_of(G, 0) == mg.AUTO
    rig.aboard.felt[0, ME] = 1
    rig.look(12)
    assert H.fired[0, ME] == 1
    assert H.load[0, ME] == 3.0 if idle else H.load[0, ME] < 2.0
    G.auto_idle[0, ME] = False


@pytest.mark.parametrize("me, side", ((ME, 1.0), (0, -1.0)))
def test_the_shooter_goes_by_readings_as_old_as_their_messages(rig, me, side):
    rig.place(OPEN)
    G, v = rig.sim.game, rig.V[0][mg.BLUE if me == ME else mg.RED]
    was, now = np.array([4.0, 2.0, 0.1, 1.0, -0.5, 0.3]), np.array([4.1, 1.9, 0.2, 2.0, 0.5, 0.8])
    v["tick"] = 5
    v["e_out"][me, 5 % pe.RING], v["e_out"][me, 4 % pe.RING] = now, was
    v["e_err"][me, :3] = 0.05, -0.04, 0.02
    heat.aim_by(v, G, 0, me)
    old = now + heat.WHEELS_AGE * (was - now)
    assert heat.WHEELS_AGE == 0.7 and G.gauged[0, me]
    np.testing.assert_allclose(
        G.gauge[0, me], (heat.REST_Z, side * old[3], side * old[4], old[5]), atol=1e-12
    )
    late = np.array((side * -0.07, side * 0.07, -0.05))
    np.testing.assert_allclose(G.perr[0, me], (side * 0.05, side * -0.04, 0.02) + late, atol=1e-12)


def test_a_robot_in_sight_has_a_track_as_sure_as_the_distance_it_measured(rig):
    v = rig.place((6.6, 4.03, 0.0), BEHIND_HUB)
    T = rig.tracks
    T.rough[:] = 3.0
    rig.follow(12)
    assert T.known[0, ME, FOE] and not T.known[0, ME, 5]
    for _ in range(20):
        tracks.follow(T, rig.sim.state, v, 0, ME, STEP)
        if T.age[0, ME, FOE] == 0.0:
            break
    T.rough[:] = 1.0
    (x, y), (px, py) = (v["sx"][ME, FOE], v["sy"][ME, FOE]), v["e_seen"][ME, :2]
    measured = math.hypot(x - px, y - py)
    assert T.sigma[0, ME, FOE] == tracks._strays(measured) != tracks._strays(1.97)


def test_a_robot_without_a_track_is_told_to_nobody(rig):
    v = rig.place((6.6, 4.03, 0.0), BEHIND_HUB)
    rig.follow(12)
    for user in range(tracks.OWN):
        tracks.tell(rig.tracks, v, 0, ME, user)
        assert tracks.lost(v, ME, 5) and not tracks.lost(v, ME, FOE)


def test_the_lowered_intake_comes_slowly_to_a_wall_and_goes_fast_along_it(rig):
    v = rig.place((1.0, 2.0, np.pi))
    for left, down, most in ((0.2, True, steer.WALL_SPEED), (0.8, True, 1.8), (0.25, False, 1.3)):
        v["x"][ME] = steer._reach(-1.0, 0.0, np.pi, down) + left
        ux, uy, _ = steer.keep_off(v, rig.F, ME, True, True, down, True, -1.8, 1.8, 0.0)
        assert uy == 1.8 and -ux <= most
        assert left != 0.2 or ux == pytest.approx(-steer.WALL_SPEED)
    v["x"][ME] = steer._reach(-1.0, 0.0, np.pi, True) + 0.2
    share = steer.wall_share(v, rig.F, ME, True, -3.0, 0.5)
    assert share == pytest.approx(steer.WALL_SPEED / 3.0)
    ux, uy = steer.past_walls(v, rig.F, ME, True, -3.0, 0.5)
    assert ux == pytest.approx(-steer.WALL_SPEED) and uy == 0.5


def test_no_command_closes_on_a_tracked_robot_that_is_near(rig):
    v = rig.place((6.6, 4.0, 0.0))
    far = steer._reach(1.0, 0.0, 0.0, True) + steer.OTHER + steer.ROOM + 0.1
    v["track"][ME, FOE] = 6.6 + far, 4.0, 0.0, 0.0
    ux, uy = steer.give_room(v, ME, True, 2.0, 1.0)
    assert ux == pytest.approx(steer.ROOM_GAIN * 0.1) and uy == pytest.approx(1.0)
    assert steer.give_room(v, ME, True, -1.0, 1.0) == (-1.0, 1.0)
    v["sage"][ME, FOE] = steer.FRESH_S + 0.1
    assert steer.give_room(v, ME, True, 2.0, 1.0) == (2.0, 1.0)


@pytest.mark.parametrize("moving", (0.0, 0.5))
def test_a_robot_that_stands_stops_turning_and_then_backs_out(rig, moving):
    v = rig.place((6.3, 3.0, 0.0))
    v["vx"][ME] = moving
    sent, jam, out = np.array((1.2, -0.9, 4.0)), np.zeros(8), []
    last = sent
    for _ in range(round(1.4 / STEP)):
        out.append(steer.unjam(v, rig.F, jam, last, np.zeros(2), True, ME, True, STEP, *sent))
        last = np.array(out[-1][:3])
    t = STEP * np.arange(1, len(out) + 1)
    spin, backs = np.array([o[2] for o in out]), np.array([o[3] for o in out])
    if moving:
        assert not backs.any() and (spin == 4.0).all()
        return
    assert (spin[t < steer.NO_SPIN_S - 0.01] == 4.0).all()
    assert (spin[(t > steer.NO_SPIN_S + STEP) & (t < steer.BACK_S)] == 0.0).all()
    first = np.flatnonzero(backs)[0]
    assert t[first] >= steer.BACK_S - STEP
    np.testing.assert_allclose(out[first][:2], (-0.64, 0.48))


def test_it_leaves_a_trench_while_a_partner_closes_the_other(rig):
    gates = [steer._gate(rig.F, k) for k in range(len(rig.F.lane))]
    near = [k for k, g in enumerate(gates) if g[0] < 0.5 * rig.F.length]
    mine, other = ((0.5 * (g[0] + g[2]), 0.5 * (g[1] + g[3])) for g in (gates[k] for k in near))
    for there in (True, False):
        v = rig.place((*mine, 0.0))
        v["track"][ME, 4] = *(other if there else (8.0, 4.0)), 0.0, 0.0
        for j in (0, 1, 2, 5):
            v["track"][ME, j, :2] = 15.0, 1.0 + j
        out, ago = np.zeros(5), np.full(len(rig.F.lane) + len(rig.F.bump_box), steer.PARTNER_S)
        for _ in range(4):
            got = steer.open_gate(v, rig.F, out, ago, ME, STEP, 0.0, 0.0, 1.0)
        assert (abs(got[0]) == steer.OUT_SPEED) == there
