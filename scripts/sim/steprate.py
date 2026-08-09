"""Step-rate benchmark for drivetrain work: 1 robot / 0 balls, 1 robot / 504, 6 robots / 504.

    uv run python scripts/sim/steprate.py [--dr]

``--dr`` runs the same scenes with domain randomization and the sensor model live, which is
the configuration an RL run actually pays for.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from pwrdrive.config.models import (  # noqa: E402
    Alliance,
    Config,
    DomainRandomization,
    FuelConfig,
    ObservationConfig,
    RobotEntry,
)
from pwrdrive.core.sim import Controls, Sim  # noqa: E402

TICK_DT = 0.02


def _scripted(t: int, n: int) -> Controls:
    c = Controls.zeros(n)
    for i in range(n):
        c.chassis[i, 0] = 3.0 * np.sin(0.03 * t + i * 1.1)
        c.chassis[i, 1] = 2.0 * np.cos(0.02 * t + i * 0.7)
        c.chassis[i, 2] = 0.8 * np.sin(0.01 * t + i)
        c.intake_active[i] = True
    return c


# The sensor model an RL policy would train against: every channel live, sized from the
# measured ranges (see DomainRandomization).
DR_OBS = ObservationConfig(
    gyro_bias=0.005,
    gyro_drift=3.0e-4,
    gyro_noise=0.008,
    gyro_hold_hz=10.0,
    vel_noise=0.01,
    pose_noise=0.02,
    pose_scale=0.95,
    obs_latency_ticks=1,
)


def bench(n_robots: int, pool: int, ticks: int, dr: bool = False) -> float:
    robots = tuple(
        RobotEntry(name=f"robot{i}", alliance=Alliance.BLUE if i < 3 else Alliance.RED)
        for i in range(n_robots)
    )
    fuel = (
        FuelConfig(pool_size=pool, chute_count=0, preload=0)
        if pool
        else FuelConfig(pool_size=0, chute_count=0, preload=0, depot_count=0)
    )
    cfg = Config(
        robots=robots,
        fuel=fuel,
        dr=DomainRandomization(enabled=dr),
        observation=DR_OBS if dr else ObservationConfig(),
    )
    sim = Sim(cfg)
    sim.reset(0)
    for t in range(25):
        sim.step(_scripted(t, n_robots))
    t0 = time.perf_counter()
    for t in range(ticks):
        sim.step(_scripted(t + 25, n_robots))
    return ticks / (time.perf_counter() - t0)


def main(argv: list[str] | None = None) -> int:
    dr = "--dr" in (argv if argv is not None else sys.argv[1:])
    for n, pool, ticks in ((1, 0, 3000), (1, 504, 400), (6, 504, 250)):
        r = bench(n, pool, ticks, dr=dr)
        tag = " [DR]" if dr else "    "
        print(
            f"{n} robot(s) / {pool:3d} balls{tag}: {r:8.1f} ticks/s  "
            f"({r * TICK_DT:5.2f}x realtime)"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
