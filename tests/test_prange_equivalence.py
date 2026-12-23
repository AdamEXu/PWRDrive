"""Every parallel kernel gives, bit for bit, what the same code gives compiled without numba's
parallel rewriting, on every thread count. Numba's parfor pass drops `X[i] = v` (i the prange
index) when it cannot see that X outlives the loop, as with `X, Y = pair` of a tuple argument,
and turns later reads of `X[i]` into `v`; see `scripts/numba_prange_tuple_store_repro.py`."""

from __future__ import annotations

import ast
import inspect
from pathlib import Path

import numba as nb
import numpy as np
import pytest

import pwrdrive
from pwrdrive.learned_driving import DriveEnv, kernel, seeds_for
from pwrdrive.learned_driving import arena as arena_mod
from pwrdrive.learned_driving import arena_kernel as ak
from pwrdrive.learned_driving import baseline as bl
from pwrdrive.learned_driving import defense_eval as de
from pwrdrive.learned_driving import defense_skill as ds
from pwrdrive.learned_driving import defense_spells as sp
from pwrdrive.learned_driving import defense_train as dt
from pwrdrive.learned_driving import human_sim as hs
from pwrdrive.learned_driving import shield as sh
from pwrdrive.learned_driving.arena import ArenaEnv, LegacyObserver
from pwrdrive.learned_driving.arena_config import ArenaConfig, Lineup
from pwrdrive.learned_driving.human_config import game
from tests.test_defense_skill import random_model

THREADS = (1, 2, 3)
_SERIAL: dict = {}


def serial(fn):
    if fn not in _SERIAL:
        _SERIAL[fn] = nb.njit(error_model="numpy")(fn.py_func)
    return _SERIAL[fn]


def same(a, b, where="") -> None:
    if isinstance(a, dict):
        assert a.keys() == b.keys()
        for k in a:
            same(a[k], b[k], f"{where}.{k}")
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b), where
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            same(x, y, f"{where}[{i}]")
    else:
        a, b = np.asarray(a), np.asarray(b)
        assert a.dtype == b.dtype and a.shape == b.shape, where
        assert a.tobytes() == b.tobytes(), f"{where} differs"


def against_serial(run, swaps):
    """`run(threads)` on the parallel kernels for each thread count, then once with every
    (module, name) in `swaps` compiled without parallel rewriting."""
    results = [run(t) for t in THREADS]
    with pytest.MonkeyPatch.context() as mp:
        for module, name in swaps:
            mp.setattr(module, name, serial(getattr(module, name)))
        reference = run(1)
    for t, r in zip(THREADS, results, strict=True):
        same(r, reference, f"threads={t}")


def _snapshot(*arrays):
    return [np.array(a, copy=True) for a in arrays]


@pytest.mark.parametrize("seed", [0, 11])
def test_drive_env_kernels(seed):
    def run(threads):
        env = DriveEnv(7, threads=threads)
        out = [_snapshot(env.reset(seed))]
        rng = np.random.default_rng(seed)
        for _ in range(260):
            a = rng.uniform(-1, 1, (7, 3)).astype(np.float32)
            obs, rew, term, _, info = env.step(a)
            out.append(_snapshot(obs, rew, term, info["final_obs"], info["episodes"], env.state))
        assert sum(int(o[2].sum()) for o in out[1:]) > 0, "no episode ended, so no autoreset ran"
        return out

    against_serial(
        run, [(kernel, "reset_batch"), (kernel, "step_batch"), (kernel, "autoreset_batch")]
    )


@pytest.mark.parametrize("seed", [0, 5])
def test_arena_env_kernels_and_the_legacy_mirror(seed):
    def run(threads):
        env = ArenaEnv(6, ArenaConfig(), threads=threads)
        out = [_snapshot(env.reset(seed))]
        rng = np.random.default_rng(seed)
        for _ in range(220):
            a = rng.uniform(-1, 1, (6, ak.MAX_ROBOTS, 3)).astype(np.float32)
            obs, rew, term, trunc, info = env.step(a)
            out.append(
                _snapshot(
                    obs,
                    rew,
                    term,
                    trunc,
                    info["done"],
                    info["final_obs"],
                    info["final_privileged"],
                    info["episodes"],
                    env.state,
                    env.privileged(),
                )
            )
        out.append(_snapshot(env.records()))
        assert sum(int(o[4].sum()) for o in out[1:-1]) > 0, "no world ended, so no autoreset ran"
        drive = DriveEnv(5, threads=threads)
        drive.reset(seed)
        mirror = LegacyObserver(drive)
        for _ in range(60):
            out.append(_snapshot(mirror(), mirror.mirror))
            drive.step(rng.uniform(-1, 1, (5, 3)).astype(np.float32))
        return out

    against_serial(
        run,
        [
            (ak, "reset_batch"),
            (ak, "step_batch"),
            (ak, "autoreset_batch"),
            (ak, "record_batch"),
            (ak, "privileged_batch"),
            (arena_mod, "_mirror"),
        ],
    )


@pytest.mark.parametrize("seed", [0, 3])
def test_baseline_driving(seed):
    def run(threads):
        env = DriveEnv(6, threads=threads)
        policy = bl.Baseline(env.spec, threads=threads)
        obs = env.reset(seed)
        out = []
        for _ in range(150):
            a = policy.act(obs)
            out.append(_snapshot(a, policy._tracks))
            obs, *_ = env.step(a)
        return out

    against_serial(run, [(bl, "_act_batch")])


@pytest.mark.parametrize("barrier", [False, True])
def test_shield_filter(barrier):
    g = game("2026")
    config = ArenaConfig(field_path=g.field_path)
    seeds = seeds_for("validation", Lineup.MIXED, 8)

    def run(threads):
        env = ArenaEnv(8, config, split="validation", autoreset=False, threads=threads)
        obs = env.reset(seeds=seeds, lineups=Lineup.MIXED)
        shield = sh.Shield(env.field.arrays, rules=g.rules, mirrored=g.mirrored, barrier=barrier)
        rng = np.random.default_rng(1)
        out = []
        for _ in range(80):
            actions = rng.uniform(-1, 1, (8, ak.MAX_ROBOTS, 3)).astype(np.float32)
            planner = np.where(rng.random((8, 1)) < 0.5, 0.3, np.nan) * np.ones((8, 3))
            active = env.state["outcome"] == 0
            safe, kinds = shield.filter(obs[:, 0], actions[:, 0], active, planner)
            out.append(_snapshot(safe, kinds, shield.states))
            actions[:, 0] = safe
            obs, *_ = env.step(actions)
        return out

    against_serial(run, [(sh, "_shield_batch")])


def test_human_matches():
    def run(threads):
        return hs.play("2026", 4, 21, threads=threads, scored=True)

    against_serial(run, [(hs, "_play")])


@pytest.mark.parametrize("arm", ["none", "shadow", "strategist", "skill", "strategist skill"])
def test_defense_matches(arm):
    skill = random_model(2, closing=1.0).theta() if "skill" in arm else None

    def run(threads):
        return de.play_arm("2026", arm, 4, 9, threads=threads, skill=skill)

    against_serial(run, [(de, "_matches")])


@pytest.mark.parametrize("arm", ["none", "shadow", "skill"])
def test_defense_spells(arm):
    c = sp.cases(6, 4)
    theta = random_model(3).theta() if arm == "skill" else None

    def run(threads):
        return sp.play(arm, c, theta, threads=threads)

    against_serial(run, [(sp, "_spells")])


@pytest.mark.parametrize("teacher", [False, True])
def test_defense_training_rollouts(teacher):
    model = random_model(4)
    noise = np.random.default_rng(0).standard_normal((6, 120, ds.N_ACT))

    def run(threads):
        w = dt.Worlds(6, 120, threads=threads, seed=3)
        out = []
        for _ in range(2):
            w.run(model.theta(), model.std(), noise, teacher=teacher)
            out.append(
                _snapshot(
                    w.obs,
                    w.priv,
                    w.act,
                    w.mean,
                    w.rew,
                    w.done,
                    w.stat,
                    w.last_obs,
                    w.last_priv,
                    w.open,
                    w.S,
                    w.E,
                    *w.twins,
                )
            )
        return out

    against_serial(run, [(dt, "_rollout")])


def test_defense_paired_branches():
    model = random_model(4)
    noise = np.random.default_rng(2).standard_normal((6, 2, ds.N_ACT))

    def run(threads):
        v = dt.Vines(6, 2, threads=threads, seed=3)
        v.grow(model.theta(), 0.3, noise, 0.3, 6, 2.0)
        return _snapshot(v.vobs, v.eps, v.gain, v.S, *v.branches)

    against_serial(run, [(dt, "_vines")])


def _parallel_kernels():
    root = Path(pwrdrive.__file__).parent
    for path in sorted(root.rglob("*.py")):
        tree = ast.parse(path.read_text())
        for fn in ast.walk(tree):
            if isinstance(fn, ast.FunctionDef) and any(
                isinstance(d, ast.Call)
                and any(
                    k.arg == "parallel" and getattr(k.value, "value", False) for k in d.keywords
                )
                for d in fn.decorator_list
            ):
                yield path, fn


def _prange_loops(fn):
    for node in ast.walk(fn):
        if (
            isinstance(node, ast.For)
            and isinstance(node.iter, ast.Call)
            and getattr(node.iter.func, "attr", getattr(node.iter.func, "id", "")) == "prange"
            and isinstance(node.target, ast.Name)
        ):
            yield node


def test_no_parallel_loop_stores_at_its_index_into_an_array_it_was_not_passed():
    found, bad = 0, []
    for path, fn in _parallel_kernels():
        params = {a.arg for a in fn.args.args}
        for loop in _prange_loops(fn):
            found += 1
            index = {loop.target.id}
            for node in ast.walk(loop):
                if isinstance(node, ast.Assign) and getattr(node.value, "id", None) in index:
                    index |= {t.id for t in node.targets if isinstance(t, ast.Name)}
            for node in ast.walk(loop):
                targets = (
                    node.targets
                    if isinstance(node, ast.Assign)
                    else ([node.target] if isinstance(node, ast.AugAssign) else [])
                )
                flat = []
                for t in targets:
                    flat += t.elts if isinstance(t, (ast.Tuple, ast.List)) else [t]
                for t in flat:
                    if (
                        isinstance(t, ast.Subscript)
                        and getattr(t.slice, "id", None) in index
                        and not (isinstance(t.value, ast.Name) and t.value.id in params)
                    ):
                        bad.append(f"{path.name}:{node.lineno} {fn.name}: {ast.unparse(t)}")
    assert found >= 15
    assert not bad, bad


def test_serial_twins_are_not_parallel():
    for module, name in [(kernel, "step_batch"), (dt, "_vines")]:
        fn = getattr(module, name)
        assert fn.targetoptions.get("parallel") and not serial(fn).targetoptions.get("parallel")
        assert "prange" in inspect.getsource(fn.py_func)
