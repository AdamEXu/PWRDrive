"""What a brain sees under `ArenaConfig.pose_error`, and that the truth is not in it."""

import numba as nb
import numpy as np
import pytest

from pwrdrive.learned_driving import arena_kernel as ak
from pwrdrive.learned_driving import pose_error as pe
from pwrdrive.learned_driving.arena import ArenaEnv
from pwrdrive.learned_driving.arena_config import ArenaConfig, Lineup
from pwrdrive.learned_driving.human_config import game
from pwrdrive.sim2d.outlines import ground_truth

FIELD = game("2026").field_path
TRUTH = ("x", "y", "yaw", "vx", "vy", "w")


def brains_of(s):
    return (s["behaviour"] == ak.BRAIN) & (np.arange(6) < s["n"][:, None])


def env(worlds=24, detector=None, **kw):
    kw = {"physics": "mujoco", "pose_error": True} | kw
    return ArenaEnv(worlds, ArenaConfig(field_path=FIELD, **kw), threads=1, detector=detector)


def drive(e, steps, seed=0):
    rng = np.random.default_rng(seed)
    e.reset(3, lineups=Lineup.MATCH)
    for k in range(steps):
        if k % 10 == 0:
            a = rng.uniform(-1, 1, (e.num_worlds, 6, 3)).astype(np.float32)
        out = e.step(a)
    return out


@nb.njit(error_model="numpy")
def write(S, F, K, obs):
    for i in range(S.shape[0]):
        ak._write_world(S[i], F, K, obs[i])


@pytest.fixture(scope="module")
def driven():
    e = env()
    drive(e, 60)
    return e


def test_observation_does_not_depend_on_the_true_pose(driven):
    F, K = driven.field.arrays, driven._k
    a, b = driven.state.copy(), driven.state.copy()
    rng = np.random.default_rng(1)
    for i in range(6):
        for k in TRUTH:
            b[k][:, i] += rng.uniform(-0.5, 0.5, len(b))
        for k in ("path", "wx", "wy", "path0"):
            b[k][:, i] += rng.uniform(-1.0, 1.0, len(b))
        b["e_err"][:, i] = b["e_errs"][:, i, 0] = 7.0
        b["e_prev"][:, i] = 7.0
    oa, ob = np.zeros_like(driven._obs), np.zeros_like(driven._obs)
    write(a, F, K, oa)
    write(b, F, K, ob)
    brains = brains_of(driven.state)
    np.testing.assert_array_equal(oa[brains], ob[brains])
    moved = driven.state.copy()
    moved["e_seen"][:, :, 0] += 0.3
    write(moved, F, K, ob)
    assert (np.abs(oa[brains] - ob[brains]).max(1) > 1e-3).all()


def test_writing_an_observation_leaves_the_truth_alone(driven):
    s = driven.state.copy()
    write(s, driven.field.arrays, driven._k, np.zeros_like(driven._obs))
    for k in (*TRUTH, "path", "wx", "wy"):
        np.testing.assert_array_equal(s[k], driven.state[k])


def test_physics_and_rewards_are_the_same_with_and_without_it():
    """Same actions, no noise drawn from the world's stream by sensors: only the view differs."""
    a, b = env(8), env(8, pose_error=False)
    for e in (a, b):
        e.reset(0, lineups=Lineup.EMPTY)
    b.state[:] = a.state
    act = np.full((8, 6, 3), 0.4, np.float32)
    act[..., 2] = 0.1
    for _ in range(12):
        ra, rb = a.step(act), b.step(act)
        live = (a.state["tick"] > 0) & (a.state["seed"] == b.state["seed"])
        for k in TRUTH:
            np.testing.assert_array_equal(a.state[k][live, 0], b.state[k][live, 0])
        if ra[4]["done"].any():
            break
        np.testing.assert_array_equal(ra[1], rb[1])
        assert not np.array_equal(ra[0], rb[0])


def test_error_is_of_the_size_the_logs_show(driven):
    """MEASURED: published pose 1 to 4 ticks late. The rest is a bound: a driver must meet errors
    of centimetres always, of tens of centimetres sometimes."""
    s = driven.state
    brains = brains_of(s) & (s["tick"][:, None] > 50)
    off = np.hypot(s["e_seen"][..., 0] - s["x"], s["e_seen"][..., 1] - s["y"])[brains]
    assert 0.01 < np.median(off) < 0.35
    assert off.max() < 5.0
    lag = s["e_par"][..., pe.LAG][brains_of(s)]
    assert set(np.unique(lag)) <= {1, 2, 3, 4} and len(np.unique(lag)) > 1


def test_no_tag_in_view_means_no_correction_and_a_harder_pull_later():
    @nb.njit
    def run(S, tags, n, ticks):
        w = S[0]
        for _ in range(ticks):
            w.x[0] += w.vx[0] * 0.02
            w.tick += 1
            pe.follow(w, 0, tags, n, False)

    e = env(1)
    e.reset(0, lineups=Lineup.EMPTY)
    s = e.state
    p = s["e_par"][0, 0]
    p[:] = 0.0
    p[[pe.SCALE, pe.V_PERIOD]] = 1.0, 1.0
    s["vx"][0, 0], s["vy"][0, 0], s["yaw"][0, 0], s["e_prev"][0, 0] = 0, 0, 0, 0
    s["x"][0, 0], s["y"][0, 0] = 5.0, 4.0
    s["e_prev"][0, 0, :2], s["e_err"][0, 0] = (5.0, 4.0), (0.3, 0.0, 0.0)
    far, near = np.array([[40.0, 4.0, np.pi]]), np.array([[7.0, 6.0, -0.75 * np.pi]])
    run(s, far, 1, 100)
    assert s["e_err"][0, 0, 0] == pytest.approx(0.3)
    before = s["e_err"][0, 0, 0]
    run(s, near, 1, 1)
    first = before - s["e_err"][0, 0, 0]
    for _ in range(3):
        run(s, near, 1, 50)
    assert first > 0.04
    assert abs(s["e_err"][0, 0, 0]) < 0.05


def test_2026_uses_the_real_tags():
    t = pe.tags(str(FIELD))
    assert t.shape == (32, 3)


def test_detector_and_fuel_hooks():
    calls = []

    def blind(seen):
        d = ground_truth(seen)
        calls.append(seen.pose.shape)
        d.valid[:] = False
        return d

    e = env(8, detector=blind)
    drive(e, 5)
    s = e.state
    assert calls[0] == (8, 6, 3)
    brain = s["behaviour"][:, 0] == ak.BRAIN
    late = brain & (s["tick"] >= 16) & (s["n"] > 1)
    assert late.any() and (s["sage"][late, 0, 1] > 0.2).all()

    e = ArenaEnv(4, ArenaConfig(field_path=FIELD), threads=1, fuel=lambda v: np.ones((4, 6, 9)))
    e.reset(0)
    assert e.fuel.shape == (4, 6, 9)
    assert ArenaEnv(2, threads=1).fuel is None
