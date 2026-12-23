"""Steps per second, beside MuJoCo's on the same machine at the same time."""

from __future__ import annotations

import os
import time

import numpy as np

from pwrdrive.sim2d.bumpers import BumperSim

TICKS_PER_DECISION = 4


def bumper_sim(worlds: int, robots: int, threads: int, seconds: float = 3.0) -> float:
    """Robot-ticks (20 ms of one robot) per second, all robots driving about the 2026 field."""
    sim = BumperSim(worlds, robots, threads=threads)
    rng = np.random.default_rng(0)
    start = np.stack((rng.uniform(1, 15.5, (worlds, robots)), rng.uniform(1, 7, (worlds, robots)),
                      rng.uniform(-3, 3, (worlds, robots))), -1)  # fmt: skip
    sim.reset(start, np.arange(worlds))
    cmd = rng.uniform(-1, 1, (8, worlds, robots, 3)) * (3.5, 3.5, 4.0)
    for t in range(20):
        sim.step(cmd[0])
    n, begin = 0, time.perf_counter()
    while time.perf_counter() - begin < seconds:
        sim.step(cmd[n // 50 % 8])
        n += 1
    return n * worlds * robots / (time.perf_counter() - begin)


def mujoco(robots: int, seconds: float = 5.0) -> float:
    from pwrdrive.core.sim import Controls, Sim

    from .mujoco_ref import make_config

    starts = [(2.0 + 2.2 * i, 2.2 + 3.4 * (i % 2), 0.0) for i in range(robots)]
    starts = [(x if abs(x - 4.6) > 1.3 and abs(x - 11.9) > 1.3 else x + 2.0, y, a) for x, y, a in starts]
    sim = Sim(make_config(starts))
    sim.reset(0)
    ctl, rng, n = Controls.zeros(robots), np.random.default_rng(0), 0
    begin = time.perf_counter()
    while time.perf_counter() - begin < seconds:
        if n % 50 == 0:
            ctl.chassis[:] = rng.uniform(-1, 1, (robots, 3)) * (3.5, 3.5, 4.0)
        sim.step(ctl)
        n += 1
    return n * robots / (time.perf_counter() - begin)


def main() -> None:
    print(f"load average {os.getloadavg()[0]:.0f} on {os.cpu_count()} cores; robot-ticks/s, "
          f"{TICKS_PER_DECISION} ticks to a trainer's step")  # fmt: skip
    for robots in (1, 6):
        print(f"MuJoCo, {robots} robots, no balls, one core: {mujoco(robots):,.0f}", flush=True)
    for worlds, robots, threads in ((1, 1, 1), (1, 6, 1), (2560, 6, 1), (2560, 6, 6)):
        rate = bumper_sim(worlds, robots, threads)
        print(f"2D, {worlds} worlds x {robots} robots, {threads} threads: {rate:,.0f}", flush=True)


if __name__ == "__main__":
    main()
