"""A ball that touches nothing but the carpet moves as MuJoCo's own solver moves it."""

from __future__ import annotations

import copy

import mujoco
import numpy as np
import pytest

from pwrdrive.config import load_config
from pwrdrive.config.models import Alliance, Config, FuelConfig, RobotEntry
from pwrdrive.core import carpet
from pwrdrive.core.fuel import FuelState
from pwrdrive.core.sim import Controls, Sim


@pytest.fixture(scope="module")
def sim():
    s = Sim(load_config("configs/battleroom-boxes.toml"))
    s.reset(0)
    s.start_match()
    return s


def balls(sim, data):
    f = sim._fuel
    q = data.qpos[f._qpos0 :].reshape(f.pool_size, 7)
    return q, data.qvel[f._dof0 :].reshape(f.pool_size, 6)


def touching(sim, data):
    """Balls in a contact with anything but the carpet."""
    f, floor, out = sim._fuel, sim._model.geom("carpet").id, np.zeros(sim._fuel.pool_size, bool)
    for a, b in data.contact.geom[: data.ncon]:
        for g, other in ((a, b), (b, a)):
            if g in f._ball_of_geom and other != floor:
                out[f._ball_of_geom[g]] = True
    return out


def step_both_ways(sim):
    """One physics step from the simulator's state: by MuJoCo alone, and by `Carpet`."""
    data = copy.copy(sim._data)
    mujoco.mj_step(sim._model, data)
    sim._carpet.before()
    alone = sim._carpet.alone.copy()
    mujoco.mj_step(sim._model, sim._data)
    sim._carpet.after()
    return data, alone


def test_a_match_steps_as_mujoco_steps_it(sim):
    rng, c, seen = np.random.default_rng(3), Controls.zeros(6), 0
    for k in range(500):
        if k % 20 == 0:
            c.chassis[:] = rng.uniform(-3.5, 3.5, (6, 3))
            c.intake_active[:], c.shoot[:] = rng.random(6) < 0.8, rng.random(6) < 0.5
        sim.step(c)
        if k % 10:
            continue
        expected, alone = step_both_ways(sim)
        assert not (alone & touching(sim, expected)).any(), k
        assert not alone[sim._fuel.state != FuelState.IN_PLAY].any(), k
        np.testing.assert_allclose(sim._data.qpos, expected.qpos, rtol=0, atol=1e-9)
        np.testing.assert_allclose(sim._data.qvel, expected.qvel, rtol=0, atol=1e-7)
        seen += alone.sum()
    assert seen > 50 * 100


def test_fast_spinning_and_falling_balls(sim):
    sim.reset(1)
    rng, f = np.random.default_rng(4), sim._fuel
    spots = [(x, y) for x in np.arange(6.0, 10.5, 0.3) for y in np.arange(1.0, 7.0, 0.3)]
    free = np.flatnonzero(f.state == FuelState.IN_PLAY)[: len(spots)]
    for b in np.flatnonzero(f.state == FuelState.IN_PLAY):
        f._park_ball(sim._data, int(b))
    keep = f.state.copy()
    f.state[:] = FuelState.CHUTE_QUEUED
    f.state[free] = FuelState.IN_PLAY
    q, v = balls(sim, sim._data)
    for b, (x, y) in zip(free, spots, strict=False):
        f._activate_ball(sim._data, int(b), np.array([x, y, rng.uniform(0.06, 0.09)]))
        q[b, 3:] = rng.normal(size=4)
        q[b, 3:] /= np.linalg.norm(q[b, 3:])
        v[b] = np.r_[rng.uniform(-6, 6, 3), rng.uniform(-80, 80, 3)]
    for _ in range(40):
        expected, alone = step_both_ways(sim)
        assert alone.sum() > 0.8 * len(free)
        (qa, va), (qb, vb) = balls(sim, sim._data), balls(sim, expected)
        np.testing.assert_allclose(qa[alone], qb[alone], rtol=0, atol=1e-10)
        np.testing.assert_allclose(va[alone], vb[alone], rtol=0, atol=1e-8)
    f.state[:] = keep


def test_the_step_leaves_no_trace(sim):
    sim.reset(2)
    sim.step(Controls.zeros(6))
    assert sim._carpet.alone.any()
    assert not sim._data.qfrc_applied.any()
    for mask in (sim._model.geom_contype, sim._model.geom_conaffinity):
        in_play = sim._fuel.state == FuelState.IN_PLAY
        np.testing.assert_array_equal(mask[sim._fuel._geom_ids], in_play)


@pytest.mark.parametrize("condim", [4, 6])
def test_a_contact_it_does_not_know_stays_with_mujoco(sim, condim):
    model = copy.copy(sim._model)
    model.geom_condim[sim._fuel._geom_ids] = condim
    assert carpet.why_not(model, sim._fuel, sim._body_ids) == "the balls' contact"


@pytest.mark.parametrize(
    "iterations, why", [(0, "solver settings"), (9, "solver settings"), (10, "")]
)
def test_a_solver_that_stops_early_keeps_its_balls(sim, iterations, why):
    model = copy.copy(sim._model)
    model.opt.iterations = iterations
    assert carpet.why_not(model, sim._fuel, sim._body_ids) == why


def test_the_fewest_iterations_it_accepts_are_enough_for_mujoco():
    s, rng = lone_robot(), np.random.default_rng(5)
    s._model.opt.iterations = 10
    for b in range(20):
        s._fuel._activate_ball(s._data, b, np.array([9.0 + 0.4 * (b % 5), 2.0 + b // 5, 0.074]))
        balls(s, s._data)[1][b] = np.r_[rng.uniform(-2, 2, 3), rng.uniform(-40, 40, 3)]
    for _ in range(30):
        expected, alone = step_both_ways(s)
        assert alone.any()
        np.testing.assert_allclose(s._data.qvel, expected.qvel, rtol=0, atol=1e-7)


def lone_robot(**fuel):
    robot = RobotEntry(name="r", alliance=Alliance.BLUE, start_pose=(2.0, 7.0, 0.0))
    fuel = {"pool_size": 20, "depot_count": 0, "chute_count": 0, "preload": 0} | fuel
    s = Sim(Config(seed=0, robots=(robot,), fuel=FuelConfig(**fuel)))
    s.reset(0)
    return s


@pytest.mark.parametrize(
    "fuel",
    [
        {"sliding_friction": 0.0},
        {"sliding_friction": -0.5},
        {"sliding_friction": 1e-9},
        {"solimp": (0.0, 0.0, 0.001)},
        {"solimp": (0.0, 0.95, 0.001)},
        {"solimp": (0.9, 1.0, 0.001)},
        {"solimp": (0.9, 0.95, 0.0)},
        {"solimp": (0.9, 0.95, -0.001)},
    ],
    ids=str,
)
def test_a_value_it_cannot_divide_by_stays_with_mujoco(fuel):
    s = lone_robot(**fuel)
    s._fuel._activate_ball(s._data, 0, np.array([10.0, 5.0, 0.0749]), np.array([1.0, 0.0, 0.0]))
    for _ in range(20):
        s.step(Controls.zeros(1))
    assert s._data.warning[mujoco.mjtWarning.mjWARN_BADQACC].number == 0
    assert carpet.why_not(s._model, s._fuel, s._body_ids) == "the balls' contact"
    assert s._carpet is None


@pytest.mark.parametrize(
    "fuel",
    [
        {"sliding_friction": 0.001},
        {"torsional_friction": 0.0, "rolling_friction": 0.0},
        {"restitution": 0.0},
        {"linear_damping": 0.0},
        {"solimp": (0.0001, 0.9999, 0.001)},
    ],
    ids=str,
)
def test_extreme_values_it_accepts_step_as_mujoco_steps_them(fuel):
    s, rng, seen = lone_robot(**fuel), np.random.default_rng(5), 0
    for b in range(20):
        s._fuel._activate_ball(s._data, b, np.array([9.0 + 0.4 * (b % 5), 2.0 + b // 5, 0.074]))
        balls(s, s._data)[1][b] = np.r_[rng.uniform(-2, 2, 3), rng.uniform(-40, 40, 3)]
    for _ in range(30):
        expected, alone = step_both_ways(s)
        np.testing.assert_allclose(s._data.qpos, expected.qpos, rtol=0, atol=1e-9)
        np.testing.assert_allclose(s._data.qvel, expected.qvel, rtol=0, atol=1e-7)
        seen += alone.sum()
    assert seen > 30 * 15
