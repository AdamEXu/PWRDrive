"""The drivers of `pwrdrive.others` in the fast simulator: the ones MuJoCo's robots have."""

import math
from types import SimpleNamespace

import numpy as np
import pytest

from pwrdrive.config import load_config
from pwrdrive.config.models import OthersConfig
from pwrdrive.fsd.rig import CONFIG, Rig
from pwrdrive.others.crew import Crew
from pwrdrive.others.mind import ANY, DEFENDER, FEEDER, HABITS, SCORER, SPREAD, deal, mind
from pwrdrive.sim2d import match_game as mg
from pwrdrive.sim2d.match import MatchSim

START = [(2.4, 4.0345), (2.4, 1.3), (2.4, 6.769), (14.141, 1.3), (14.141, 4.0345), (14.141, 6.769)]
POSES = np.array([(x, y, 0.0 if x < 8.0 else math.pi) for x, y in START])


def config(strength: float = 0.5):
    return load_config(CONFIG).model_copy(update={"others": OthersConfig(strength=strength)})


def started(worlds, seeds, setup=None, strength=0.5, threads=2):
    sim = MatchSim(config(strength), worlds, threads=threads)
    if setup:
        setup(sim)
    sim.reset(POSES, np.asarray(seeds, np.uint64))
    sim.start()
    return sim


def play(sim, ticks, who=None):
    for _ in range(ticks):
        sim.scripted(who)
        sim.step()


def show(sim, state):
    """What MuJoCo's robots and balls do, in the arrays of the fast simulator."""
    S, B, F, G, m = sim.state, sim.bots, sim.balls, sim.game, state.match
    S.pose[0], S.vel[0], B.pos[0, :, 2] = (
        state.robot_pose, state.robot_vel[:, [0, 1, 5]], state.robot_z,
    )  # fmt: skip
    G.path_n[0], F.pos[0], F.state[0] = state.robot_hopper, state.fuel_pos, state.fuel_state
    G.tick[0], G.leader[0] = state.tick, m.game_data
    G.clock[0] = round(m.elapsed / mg.TICK) if m.match_state else -1
    G.paused[0] = m.match_state == mg.AUTO and m.elapsed >= mg.AUTO_S


def state_of(sim, w=0):
    S, B, F, G = sim.state, sim.bots, sim.balls, sim.game
    return SimpleNamespace(
        tick=int(G.tick[w]), robot_pose=S.pose[w], robot_z=B.pos[w, :, 2],
        robot_vel=np.insert(S.vel[w], [2, 2, 2], 0.0, axis=1), robot_hopper=G.path_n[w],
        fuel_pos=F.pos[w], fuel_state=F.state[w],
        match=SimpleNamespace(match_state=mg.state_of(G, w), game_data=G.leader[w],
                              elapsed=max(G.clock[w], 0) * mg.TICK),
    )  # fmt: skip


def same(crew, sim, w=0):
    np.testing.assert_array_equal(crew.who[0], sim.driven[w])
    for k in ("chassis", "intake", "extake", "shoot", "arm", "aim"):
        a, b = getattr(crew.command, k)[0], getattr(sim.command, k)[w]
        np.testing.assert_array_equal(a[crew.who[0]], b[sim.driven[w]], err_msg=k)


def test_mujocos_states_get_the_same_commands_here():
    rig = Rig(4, config())
    crew, sim, drove = rig.sources[1].crew, started(1, [4]), 0
    for _ in range(2500):
        before = rig.state
        rig.step()
        show(sim, before)
        sim.scripted()
        same(crew, sim)
        drove += np.abs(crew.command.chassis).max() > 0.5
    for a, b in zip(crew.mind, sim.others.mind, strict=True):
        np.testing.assert_array_equal(a, b)
    assert drove > 2000


def test_these_states_get_the_same_commands_from_mujocos_crew():
    seeds = [7, 8]
    sim = started(2, seeds)
    crews = [Crew(sim.config, seed) for seed in seeds]
    for _ in range(1500):
        sim.scripted()
        for w, crew in enumerate(crews):
            crew.observe(state_of(sim, w))
            same(crew, sim, w)
        sim.step()
    assert sim.game.fuel_auto.sum() > 5


def test_a_world_does_not_depend_on_the_others_or_on_the_threads():
    many, alone = started(3, [11, 12, 13], threads=3), started(1, [12])
    play(many, 400)
    play(alone, 400)
    np.testing.assert_array_equal(many.balls.pos[1], alone.balls.pos[0])
    np.testing.assert_array_equal(many.bots.pos[1], alone.bots.pos[0])


def test_a_reset_deals_new_drivers_to_that_world_only():
    sim = started(2, [1, 2])
    play(sim, 100)
    was = [a.copy() for a in sim.others.mind]
    sim.reset(POSES, np.array([9], np.uint64), which=[False, True])
    sim.start([False, True])
    fresh = started(1, [9])
    for old, new, own in zip(was, sim.others.mind, fresh.others.mind, strict=True):
        np.testing.assert_array_equal(new[0], old[0])
        np.testing.assert_array_equal(new[1], own[0])
    play(sim, 200)
    play(fresh, 200)
    np.testing.assert_array_equal(sim.bots.pos[1], fresh.bots.pos[0])


def test_strengths_and_roles_are_set_by_world_and_robot():
    want = np.full((4, 6), ANY)
    want[1] = SCORER, FEEDER, DEFENDER, DEFENDER, SCORER, FEEDER
    want[2, 0], want[3, 4] = DEFENDER, FEEDER

    def setup(sim):
        sim.others.strength[:] = np.linspace(0.1, 0.9, 6)
        sim.others.strength[3] = 0.3
        sim.others.role[:] = want

    sim = started(4, [5] * 4, setup)
    m = sim.others.mind
    np.testing.assert_array_equal(np.where(want == ANY, ANY, m.role), want)
    assert ((m.role >= SCORER) & (m.role <= DEFENDER)).all()
    for side in (0, 1):
        assert (m.role[:, sim.game.alliance[0] == side] == DEFENDER).sum(1).max() <= 1
    assert m.top[0, 5] > m.top[0, 0] + 0.5
    np.testing.assert_allclose(np.diff(m.skill[1] - m.skill[0]), 0.0, atol=1e-12)
    assert abs(m.skill[3] - 0.3).max() < 4 * SPREAD


def test_a_robot_left_to_a_learned_driver_is_not_touched():
    def setup(sim):
        sim.driven[0, 0] = sim.driven[1, 4] = False

    sim = started(2, [3, 3], setup)
    sim.driven[:, 1:4] = True
    sim.command.chassis[0, 0] = sim.command.chassis[1, 4] = 0.3, -0.2, 0.1
    sim.command.intake[0, 0] = sim.command.intake[1, 4] = True
    for _ in range(300):
        sim.scripted()
        for w, i in ((0, 0), (1, 4)):
            np.testing.assert_array_equal(sim.command.chassis[w, i], (0.3, -0.2, 0.1))
            assert sim.command.intake[w, i]
        sim.step()
    assert sim.others.mind.role[0, 0] == SCORER == sim.others.mind.role[1, 4]
    assert np.abs(sim.command.chassis[:, 5]).max() > 0.5


def test_parked_robots_get_a_driver_here_when_they_do_in_mujoco():
    c = load_config("configs/battleroom-boxes.toml")
    crew, sim = Crew(c, 6), MatchSim(c, 1, threads=1)
    np.testing.assert_array_equal(sim.driven, crew.who)
    sim.reset([r.start_pose for r in c.robots], np.array([6], np.uint64))
    np.testing.assert_array_equal(sim.others.mind.role, crew.mind.role)
    parked = c.model_copy(update={"others": OthersConfig(strength=0.0)})
    assert MatchSim(parked, 1, threads=1).driven[0].tolist() == [0, 1, 0, 1, 1, 0]


def test_without_a_strength_the_simple_drivers_play():
    sim = started(1, [1], strength=0.0)
    assert sim.others is None
    play(sim, 100)
    assert np.abs(sim.command.chassis[0, 1:]).max() > 0.5


def dealt_one_by_one(strength, seed, alliance, driven):
    """`deal` as MuJoCo's recorded matches had it."""
    rng, n = np.random.default_rng([seed, 2026]), len(alliance)
    ups = [((0, 1, 2), 0.5), ((0, 0, 2), 0.2), ((0, 0, 1), 0.2), ((0, 1, 1), 0.1)]
    role, out = np.zeros(n, int), {}
    for side in (0, 1):
        members = [i for i in range(n) if alliance[i] == side]
        p = np.array([share for _, share in ups])
        roles = list(ups[rng.choice(4, p=p / p.sum())][0])
        for _ in [i for i in members if not driven[i]]:
            roles.remove(0) if 0 in roles else roles.pop()
        rng.shuffle(roles)
        for i, r in zip([i for i in members if driven[i]], roles, strict=False):
            role[i] = r
    out["role"], out["way"], out["err"] = role, np.zeros(n), np.zeros((n, 2))
    out |= {k: np.zeros(n) for k in ("rng", "skill", *HABITS)}
    out["rng"] = out["rng"].astype(np.uint64)
    for i in range(n):
        out["rng"][i], out["way"][i] = rng.integers(1, 2**63), rng.random() < 0.3
        s = out["skill"][i] = np.clip(strength + SPREAD * rng.normal(), 0.02, 1.0)
        for k, (low, high) in HABITS.items():
            out[k][i] = low + (high - low) * np.clip(s + 0.1 * rng.normal(), 0.0, 1.0)
        out["top"][i] = min(out["top"][i], 3.0)
        out["err"][i] = rng.normal(size=2)
    return out


@pytest.mark.parametrize("strength", [0.0, 0.5, 1.0])
def test_the_seed_still_deals_the_drivers_it_did(strength):
    side = [1, 1, 1, 0, 0, 0]
    for seed in range(20):
        driven = [seed % 2 == 0, True, True, True, seed % 3 > 0, True]
        m = mind(1, 6)
        deal(m, 0, side, driven, strength, seed, 3.0)
        for k, v in dealt_one_by_one(strength, seed, side, driven).items():
            np.testing.assert_array_equal(getattr(m, k)[0], v, err_msg=k)
