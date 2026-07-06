"""Perf smoke test (DESIGN §8 step 2 gate, relaxed for CI variance): full scene —
504 fuel all physical + 6 robots plowing — must run >= 1.2x realtime single-threaded
(the interactive gate is 1.5x; scripts/perf_check.py measures that one)."""

from __future__ import annotations

import time

import numpy as np

from pwrdrive.config.models import Alliance, Config, FuelConfig, RobotEntry
from pwrdrive.core.sim import Controls, Sim

TICK_DT = 0.02


def _scripted(t: int, n: int) -> Controls:
    c = Controls.zeros(n)
    for i in range(n):
        c.chassis[i, 0] = 3.0 * np.sin(0.03 * t + i * 1.1)
        c.chassis[i, 1] = 2.0 * np.cos(0.02 * t + i * 0.7)
        c.chassis[i, 2] = 0.8 * np.sin(0.01 * t + i)
        c.intake_active[i] = True
    return c


def test_full_scene_steps_faster_than_1_2x_realtime():
    robots = tuple(
        RobotEntry(name=f"robot{i}", alliance=Alliance.BLUE if i < 3 else Alliance.RED)
        for i in range(6)
    )
    cfg = Config(robots=robots, fuel=FuelConfig(chute_count=0, preload=0))
    sim = Sim(cfg)
    sim.reset(0)
    for t in range(25):  # warmup
        sim.step(_scripted(t, 6))

    ticks = 250
    t0 = time.perf_counter()
    for t in range(ticks):
        sim.step(_scripted(t + 25, 6))
    wall = time.perf_counter() - t0

    factor = ticks * TICK_DT / wall
    assert factor >= 1.2, f"full scene at {factor:.2f}x realtime (< 1.2x smoke gate)"
