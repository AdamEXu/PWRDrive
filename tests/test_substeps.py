"""The compiled substep loop does what the reference in Python does: to the last bit on a Mac, where
it copies how numpy's library fuses its sums, and to rounding elsewhere."""

from __future__ import annotations

import platform

import mujoco
import numpy as np
import pytest

from pwrdrive.config import load_config
from pwrdrive.core.sim import Controls, Sim

MAC = platform.machine() == "arm64"
CONFIG = "configs/battleroom-boxes.toml"


def two(ours, **robot):
    config = load_config(CONFIG)
    robot = config.robot_params.model_copy(update=robot)
    parts = {k: getattr(config, k).model_copy(update={"robot": ours})
             for k in ("our_intake", "our_shooter")}  # fmt: skip
    config = config.model_copy(update=parts | {"robot_params": robot})
    return Sim(config), Sim(config)


@pytest.fixture(scope="module")
def pair():
    return two(0)


def start(pair, seed):
    reference, compiled = pair
    for s in pair:
        s.reset(seed)
        s.start_match()
    assert compiled._fast is not None
    reference._fast = None


def commands(seed, ticks):
    rng, c = np.random.default_rng(seed), Controls.zeros(6)
    for k in range(ticks):
        if k % 20 == 0:
            c.chassis[:] = rng.uniform(-3.5, 3.5, (6, 3))
            c.intake_active[:], c.extake[:] = rng.random(6) < 0.8, rng.random(6) < 0.1
            c.shoot[:] = rng.random(6) < 0.5
        yield c


def same(a, b, what):
    if MAC:
        assert np.array_equal(a, b), what
    else:
        np.testing.assert_allclose(a, b, rtol=1e-6, atol=1e-6, err_msg=str(what))


@pytest.mark.parametrize("seed", [0, 1])
def test_a_match_goes_the_same_way(pair, seed):
    compare(pair, seed)


def test_a_match_with_four_of_ours_goes_the_same_way():
    several = two((0, 1, 3, 4))
    compare(several, 0)
    assert len(several[1]._fast.ours) == 4


def compare(pair, seed):
    start(pair, seed)
    a, b = pair
    struck = 0
    for k, c in enumerate(commands(seed, 300)):
        a.step(c)
        b.step(c)
        struck += len(hits := list(a._tick_hits()))
        for one, other in zip(hits, b._tick_hits(), strict=True):
            assert one[:2] == other[:2], k
            for x, y in zip(one[2:], other[2:], strict=True):
                same(x, y, (k, "hit"))
        same(a._data.qpos, b._data.qpos, k)
        same(a._data.qvel, b._data.qvel, k)
        for name in ("_f_cap_m", "_frame_share", "_frame_drag", "_wheel_nz", "_cmd_vel"):
            same(getattr(a._drivetrain, name), getattr(b._drivetrain, name), (k, name))
        for name in ("force_body", "slip", "wheel_speed", "stator_current", "bus_voltage"):
            same(getattr(a._drivetrain._out, name), getattr(b._drivetrain._out, name), (k, name))
        if not MAC:
            for name in ("qpos", "qvel", "qacc_warmstart"):
                getattr(b._data, name)[:] = getattr(a._data, name)
    assert struck > 20, "no arm was hit"


def test_bellies_on_a_crest_go_the_same_way():
    pair = two(0, belly_drag_at_contact=True)
    start(pair, 3)
    a, b = pair
    for s in pair:
        for i, (x, y) in enumerate((x, y) for x in (4.6256, 11.9154) for y in (2.2, 5.0, 6.0)):
            q, half = s._qpos_adr[i], i * 0.2
            s._data.qpos[q : q + 7] = x, y, 0.36, np.cos(half), 0.0, 0.0, np.sin(half)
        s._data.qvel[:] = 0.0
        mujoco.mj_forward(s.model, s._data)
    braked = 0
    for k, c in enumerate(commands(3, 150)):
        a.step(c)
        b.step(c)
        same(a._data.qpos, b._data.qpos, k)
        same(a._drivetrain._frame_drag_at, b._drivetrain._frame_drag_at, k)
        braked += (a._drivetrain._frame_drag > 0.0).sum()
        if not MAC:
            for name in ("qpos", "qvel", "qacc_warmstart"):
                getattr(b._data, name)[:] = getattr(a._data, name)
    assert braked > 100


def test_one_that_watches_each_physics_step_sees_them_all(pair, monkeypatch):
    start(pair, 2)
    a, b = pair
    real, steps = mujoco.mj_step, []
    for c in commands(2, 10):
        a.step(c)
        monkeypatch.setattr(mujoco, "mj_step", lambda m, d: (steps.append(d), real(m, d)))
        b.step(c)
        monkeypatch.undo()
        same(a._data.qpos, b._data.qpos, "qpos")
    assert len(steps) == 10 * b._substeps


def test_one_that_hooks_the_drivetrain_is_called(pair, monkeypatch):
    start(pair, 3)
    b = pair[1]
    calls, real = [], b._drivetrain.apply_substep
    hook = lambda *a, **k: (calls.append(1), real(*a, **k))  # noqa: E731
    monkeypatch.setattr(b._drivetrain, "apply_substep", hook)
    for c in commands(3, 3):
        b.step(c)
    assert len(calls) == 3 * b._substeps


def test_one_that_watches_the_rays_under_the_wheels_sees_them_all(pair, monkeypatch):
    start(pair, 4)
    b = pair[1]
    calls, real = [], mujoco.mj_ray
    monkeypatch.setattr(mujoco, "mj_ray", lambda *a: (calls.append(1), real(*a))[1])
    for c in commands(4, 3):
        b.step(c)
    assert len(calls) == 3 * 4 * 6
