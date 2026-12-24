"""The evaluation tools: paired statistics and the MuJoCo driver."""

from __future__ import annotations

import numpy as np
import pytest

from pwrdrive.learned_driving import DriveEnv, Scenario, seeds_for
from pwrdrive.learned_driving import mujoco_check as mj
from pwrdrive.learned_driving.baseline import PathFollower
from pwrdrive.learned_driving.compare import paired, wilson


def test_intervals_match_known_values():
    assert wilson(0.5, 100) == pytest.approx((0.4038, 0.5962), abs=1e-4)
    assert wilson(0.0, 20) == pytest.approx((0.0, 0.1611), abs=1e-4)
    d = paired(np.array([1, 1, 0, 1]), np.array([0, 1, 0, 0]))
    assert d["diff"] == 0.5
    assert d["hi"] - d["diff"] == pytest.approx(1.96 * np.sqrt(1 / 3) / 2)


@pytest.fixture
def path_follower(monkeypatch):
    monkeypatch.setitem(mj.CONTROLLERS, "policy", PathFollower)


@pytest.mark.parametrize("scenario", [Scenario.CROSSING, Scenario.MIXED])
def test_external_driver_reproduces_the_training_kernel(path_follower, scenario):
    """With the kernel's own drivetrain plugged in, so that only the robot differs in MuJoCo."""
    cfg = mj.nominal_plant()
    for seed in seeds_for("held_out", scenario, 5):
        got, _ = mj.run_one("policy", int(seed), scenario, None, cfg)
        env = DriveEnv(1, cfg, split="held_out", threads=1)
        obs = env.reset(seeds=np.array([seed]), scenarios=scenario)
        env.state["az"] = 0.0
        controller = PathFollower(env.spec)
        while env.state["outcome"][0] == 0:
            obs, *_ = env.step(controller.act(obs))
        want = env.state[0]
        for name in want.dtype.names:
            if name != "ret":
                np.testing.assert_allclose(got[name], want[name], atol=1e-9, err_msg=name)


@pytest.mark.filterwarnings("ignore:.*ALLIANCE ZONE.*")
def test_mujoco_robot_starts_where_told_and_obeys_field_relative_commands():
    robot = mj.MujocoRobot(17.5, 8.05)
    robot.reset(4.0, 3.0, 2.0)
    for _ in range(50):
        x, y, yaw, vx, vy, w = robot.step(0.0, 2.0, 0.0)
    assert (x, yaw) == pytest.approx((4.0, 2.0), abs=0.2)
    assert y > 4.0
    assert (vx, vy, w) == pytest.approx((0.0, 2.0, 0.0), abs=0.15)
    robot.reset(9.0, 5.0, -1.0)
    assert robot.step(0.0, 0.0, 0.0)[:3] == pytest.approx((9.0, 5.0, -1.0), abs=0.01)
