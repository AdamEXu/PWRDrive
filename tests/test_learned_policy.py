"""The learned controller's memory and network, and that training can stop and resume."""

from __future__ import annotations

import numpy as np
import pytest

from pwrdrive.learned_driving import DriveEnv, Scenario, seeds_for
from pwrdrive.learned_driving import policy as pol
from pwrdrive.learned_driving.kernel import OBS_TIME, OBS_VEL


def net():
    return pol.init_net(np.random.default_rng(0), pol.EGO_SIZE, pol.OTHER_SIZE, 3, 1.0)


def inputs(steps=12, n=32):
    env = DriveEnv(n)
    obs = env.reset(0, scenarios=Scenario.MIXED)
    memory = pol.Memory(n)
    for _ in range(steps):
        ego, others = memory(obs)
        obs, *_ = env.step(np.full((n, 3), 0.3, np.float32))
    return ego, others


def test_memory_recalls_this_episode_only():
    obs = np.zeros((2, pol.OBS_SIZE), np.float32)
    memory = pol.Memory(2)
    for t in range(3):
        obs[:, OBS_TIME] = 1.0 - 0.1 * t
        obs[:, OBS_VEL] = t + 1
        ego, _ = memory(obs)
    np.testing.assert_array_equal(ego[0, pol.OBS_OTHERS :: 6], [2, 1, 0])
    obs[1, OBS_TIME] = 1.0
    ego, _ = memory(obs)
    np.testing.assert_array_equal(ego[:, pol.OBS_OTHERS :: 6], [[3, 2, 1], [0, 0, 0]])


def test_order_of_other_robots_does_not_matter():
    ego, others = inputs()
    p = net()
    a = pol.forward(np, p, ego, others)
    b = pol.forward(np, p, ego, others[:, ::-1])
    np.testing.assert_allclose(a, b, atol=1e-5)


def test_encounter_finds_the_closest_approach():
    x = pol.encounter(np.array([2.0]), np.array([0.5]), np.array([-2.0]), np.array([0.0]))[0]
    assert x[7] == pytest.approx(1.0, abs=0.06)
    assert x[8] == pytest.approx(0.5, abs=0.02)


def test_training_network_matches_the_numpy_one():
    mx = pytest.importorskip("mlx.core")
    ego, others = inputs()
    p = net()
    trained = pol.forward(
        mx, {k: mx.array(v) for k, v in p.items()}, mx.array(ego), mx.array(others)
    )
    np.testing.assert_allclose(np.array(trained), pol.forward(np, p, ego, others), atol=1e-4)


def test_training_resumes_and_selects_off_the_reported_seeds(tmp_path, monkeypatch):
    pytest.importorskip("mlx.core")
    from pwrdrive.learned_driving import train

    assert seeds_for("validation", Scenario.EMPTY, 2000).max() < (
        seeds_for("validation", Scenario.EMPTY, 1)[0] + train.SELECTION_OFFSET
    )
    monkeypatch.setattr(train, "RUNS", tmp_path)
    argv = "train --run t --minutes 0 --envs 64 --horizon 8 --minibatches 2 --eval-episodes 2"
    monkeypatch.setattr("sys.argv", argv.split())
    train.main()
    with np.load(tmp_path / "t" / "last.npz") as f:
        first = {k: f[k] for k in f.files}
    args = train.parse_args()
    again = train.Trainer(args)
    assert again.meta["steps"] == 64 * 8
    np.testing.assert_array_equal(np.array(again.params["pi"]["outw"]), first["pi/outw"])
    np.testing.assert_array_equal(np.array(again.v["vf"]["t0w"]), first["v/vf/t0w"])
    again.run()
    assert again.meta["steps"] == 2 * 64 * 8
