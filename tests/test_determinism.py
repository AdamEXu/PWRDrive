"""Determinism contract (DESIGN §3.1): same seed + config + binaries -> bit-exact
state trajectories. Two Sims, 500 ticks of identical scripted controls, qpos/qvel
compared for bit equality (not tolerance)."""

from __future__ import annotations

import numpy as np

from pwrdrive.config.models import Config, RobotEntry
from pwrdrive.core.sim import Controls, Sim

TICKS = 500


def _scripted(t: int, n: int) -> Controls:
    """Deterministic, non-trivial control schedule exercising translate + rotate."""
    c = Controls.zeros(n)
    for i in range(n):
        c.chassis[i, 0] = 2.5 * np.sin(0.05 * t + i)
        c.chassis[i, 1] = 1.5 * np.cos(0.03 * t + i)
        c.chassis[i, 2] = 1.0 * np.sin(0.02 * t)
    return c


def test_bit_identical_resimulation():
    cfg = Config(
        seed=7,
        robots=(
            RobotEntry(name="a", start_pose=(6.0, 4.0, 0.0)),
            RobotEntry(name="b", start_pose=(10.0, 4.0, 3.14159)),
        ),
    )
    sims = [Sim(cfg), Sim(cfg)]
    for sim in sims:
        sim.reset(7)

    checkpoints: list[list[bytes]] = [[], []]
    for t in range(TICKS):
        for k, sim in enumerate(sims):
            sim.step(_scripted(t, cfg.num_robots))
            if t % 100 == 99:
                checkpoints[k].append(
                    sim._data.qpos.tobytes() + sim._data.qvel.tobytes()
                )

    # Bit-exact at every checkpoint, not just the end.
    assert checkpoints[0] == checkpoints[1]

    # And the final public State matches bit-for-bit.
    s0, s1 = sims[0].state(), sims[1].state()
    assert s0.robot_pose.tobytes() == s1.robot_pose.tobytes()
    assert s0.robot_quat.tobytes() == s1.robot_quat.tobytes()
    assert s0.robot_vel.tobytes() == s1.robot_vel.tobytes()
    assert s0.tick == s1.tick == TICKS
