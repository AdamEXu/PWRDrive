"""The learned defense skill: its network as the kernels run it, what it sees, the rules its shield
keeps, and its place in paired matches and spells."""

from __future__ import annotations

import math

import mlx.core as mx
import numpy as np
import pytest

from pwrdrive.learned_driving import arena_kernel as ak
from pwrdrive.learned_driving import defense
from pwrdrive.learned_driving import defense_eval as de
from pwrdrive.learned_driving import defense_skill as ds
from pwrdrive.learned_driving import defense_spells as sp
from pwrdrive.learned_driving import defense_train as dt
from pwrdrive.learned_driving import human_kernel as hk
from pwrdrive.learned_driving.arena_config import MAX_ROBOTS
from pwrdrive.learned_driving.geometry import njit
from tests.test_defense import world


def random_model(seed=0, closing=0.0):
    rng = np.random.default_rng(seed)
    params = {
        "pi": dt.init_mlp(rng, ds.OBS_SIZE, 16, ds.N_ACT, 1.0),
        "vf": dt.init_mlp(rng, ds.OBS_SIZE + ds.PRIV_SIZE, 8, 1, 1.0),
        "log_std": np.zeros(ds.N_ACT, np.float32),
    }
    params["pi"]["b3"][2] = closing
    n, c = ds.OBS_SIZE, ds.OBS_SIZE + ds.PRIV_SIZE
    norm = {
        "mean": rng.normal(0, 0.1, n).astype(np.float32),
        "std": rng.uniform(0.5, 2.0, n).astype(np.float32),
        "cmean": np.zeros(c, np.float32),
        "cstd": np.ones(c, np.float32),
    }
    return dt.Model(params, norm)


@njit
def _mlp(theta, o):
    out = np.empty(ds.N_ACT)
    ds.mlp(theta, o, out)
    return out


def test_the_kernels_run_the_network_the_trainer_trains():
    model = random_model()
    o = np.random.default_rng(1).normal(0, 1, ds.OBS_SIZE)
    x = dt.normed(mx.array(o[None], mx.float32), model.norm["mean"], model.norm["std"])
    want = np.array(dt.forward(model.params["pi"], x))[0]
    np.testing.assert_allclose(_mlp(model.theta(), o), want, atol=1e-4)


def test_a_saved_skill_loads_as_the_same_network(tmp_path):
    model = random_model()
    model.save(tmp_path / "skill.npz", {"iteration": 3})
    np.testing.assert_allclose(ds.load(tmp_path / "skill.npz"), model.theta())
    again, meta = dt.Model.load(tmp_path / "skill.npz")
    assert meta["iteration"] == 3
    np.testing.assert_allclose(again.theta(), model.theta())


@njit
def _observe(S, F, K, m, P):
    w = S[0]
    st, seen = np.empty(defense.STATE), np.empty((MAX_ROBOTS, defense.SEEN))
    defense.reset(st, seen)
    sk = np.empty(ds.K_SIZE)
    ds.reset_memory(sk)
    o = np.empty(ds.OBS_SIZE)
    ds.prepare(w, F, K, 0, P, st, seen, sk, m, o)
    return o


def test_what_it_sees_is_finite_and_the_same_from_either_alliance():
    S, F, K = world("2026")
    w = S[0]
    w["x"][0], w["y"][0], w["x"][3], w["y"][3] = 10.0, 3.0, 8.0, 2.5
    w["vx"][3] = 1.0
    o = _observe(S, F, K, 3, defense.settings())
    assert o.shape == (ds.OBS_SIZE,) and np.isfinite(o).all()
    T, _, _ = world("2026")
    t = T[0]
    for i in range(MAX_ROBOTS):
        t["x"][i] = F.length - w["x"][i]
        t["y"][i] = w["y"][i] if K.human_mirrored else F.width - w["y"][i]
        t["vx"][i] = -w["vx"][i]
        t["team"][i] = 1 - w["team"][i]
    m = _observe(T, F, K, 3, defense.settings())
    same = [*range(27), 30]
    np.testing.assert_allclose(m[same], o[same], atol=1e-9)


@njit
def _toward(S, F, K, P, m, a):
    w = S[0]
    st, seen = np.empty(defense.STATE), np.empty((MAX_ROBOTS, defense.SEEN))
    defense.reset(st, seen)
    sk = np.empty(ds.K_SIZE)
    ds.reset_memory(sk)
    vx, vy, _ = ds.command(w, F, K, 0, P, st, seen, np.zeros((0, 5)), m, a, sk)
    ux, uy, _ = ak._unit(w.x[m] - w.x[0], w.y[m] - w.y[0])
    return vx * ux + vy * uy


def test_whatever_it_asks_it_closes_on_its_mark_no_faster_than_the_rules_allow():
    S, F, K = world("2026")
    w = S[0]
    w["x"][0], w["y"][0], w["x"][3], w["y"][3] = 9.0, 4.0, 8.0, 4.0
    w["speed"][0] = w["max_speed"][0] = 4.5
    P = defense.settings()
    for closing in (-1.0, 0.0, 1.0):
        toward = _toward(S, F, K, P, 3, np.array([0.0, 0.0, closing, -1.0]))
        assert toward <= 0.5 * (closing + 1.0) * ds.CLOSING + 1e-9


def test_it_keeps_its_hands_off_a_mark_in_a_zone_that_protects_it():
    S, F, K = world("2026", left=20.0)
    zone = next(z for z in range(K.human_zones.shape[0]) if K.human_zones[z, 0] == hk.TARGET)
    owner = 0
    xs = np.linspace(0.5, F.length - 0.5, 60)
    ys = np.linspace(0.5, F.width - 0.5, 30)
    inside = [(x, y) for x in xs for y in ys if _depth(K, F, zone, owner, x, y) > 0.3]
    assert inside
    x, y = inside[len(inside) // 2]
    w = S[0]
    w["x"][3], w["y"][3] = x, y
    w["x"][0], w["y"][0] = x + 1.2, y
    w["speed"][0] = w["max_speed"][0] = 4.5
    toward = _toward(S, F, K, defense.settings(), 3, np.array([-1.0, 0.0, 1.0, 1.0]))
    assert toward <= 0.0


@njit
def _depth_kernel(F, K, z, owner, x, y):
    d, _, _ = hk._depth(F, K, z, owner, x, y)
    return d


def _depth(K, F, z, owner, x, y):
    return _depth_kernel(F, K, z, owner, x, y)


@pytest.fixture(scope="module")
def skill():
    return random_model(2, closing=1.0).theta()


def test_the_skill_arms_play_the_same_matches_on_the_same_seeds(skill):
    one = de.play_arm("2026", "skill", 12, 5, threads=2, skill=skill)
    two = de.play_arm("2026", "skill", 12, 5, threads=1, skill=skill)
    np.testing.assert_array_equal(one, two)
    assert one[:, de.O_DEFENDING].mean() > 100
    with pytest.raises(ValueError):
        de.play_arm("2026", "skill", 2, 5)


def test_a_strategist_with_the_skill_defends_only_while_it_may(skill):
    out = de.play_arm("2026", "strategist skill", 12, 5, threads=2, skill=skill, offense=-100)
    assert out[:, de.O_DEFENDING].mean() > 30
    assert out[:, de.O_OVER_CAP].sum() == 0.0


def test_paired_spells_differ_only_in_what_our_robot_does(skill):
    c = sp.cases(24, 9)
    none = sp.play("none", c, threads=2)
    again = sp.play("none", c, threads=1)
    np.testing.assert_array_equal(none, again)
    shadow = sp.play("shadow", c, threads=2)
    ours = sp.play("skill", c, skill, threads=2)
    valid = none[:, sp.V_VALID] == 1
    assert valid.mean() > 0.8
    for o in (shadow, ours):
        np.testing.assert_array_equal(o[:, sp.V_VALID], none[:, sp.V_VALID])
        np.testing.assert_allclose(o[valid, sp.V_SPELL_S], none[valid, sp.V_SPELL_S])
        assert (o[valid, sp.V_DEFENDED_S] > 0).all()
    assert (none[:, sp.V_DEFENDED_S] == 0).all()


def test_training_worlds_give_samples_rewards_and_episodes():
    w = dt.Worlds(8, 200, threads=2, seed=3)
    model = random_model(4)
    noise = np.random.default_rng(0).standard_normal((8, 200, ds.N_ACT))
    w.run(model.theta(), model.std(), noise, teacher=False)
    assert np.isfinite(w.obs).all() and np.isfinite(w.rew).all()
    assert (w.open == 1).all() and w.done.sum() > 0
    np.testing.assert_allclose(w.act, w.mean + noise * model.std(), atol=1e-9)
    assert w.stat[..., dt.X_TWIN].sum() > 0
    assert math.isfinite(dt._summary(w)["reward per s"])


def test_the_reward_is_the_marks_points_and_the_costs():
    w = dt.Worlds(8, 200, threads=2, seed=5)
    w.run(np.zeros(1), np.zeros(ds.N_ACT), np.zeros((8, 200, ds.N_ACT)), teacher=True)
    assert w.stat[..., dt.X_TWIN].sum() == 0.0
    acc = w.stat[..., dt.X_ACC :].reshape(-1, sp.N_ACC)
    minor, major = (float(v) for v in de.game("2026").scoring.fouls)
    cost = sum(sp.penalty_of(a, minor, major) for a in acc)
    points = w.stat[..., dt.X_SPELL].sum() + w.stat[..., dt.X_TAIL].sum()
    assert w.rew.sum() == pytest.approx(-points - cost)


def test_paired_branches_without_a_nudge_play_the_same_world():
    v = dt.Vines(8, 2, threads=2, seed=3)
    v.grow(random_model(4).theta(), 0.0, np.zeros((8, 2, ds.N_ACT)), 0.3, 6, 2.0)
    np.testing.assert_array_equal(v.gain[..., 0], v.gain[..., 1])
    v.grow(random_model(4).theta(), 0.3, np.ones((8, 2, ds.N_ACT)), 0.3, 6, 2.0)
    assert (v.gain[..., 0] != v.gain[..., 1]).any()
