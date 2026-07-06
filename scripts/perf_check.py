"""Performance gate check (DESIGN §8 step 2): full worst-case scene — 504 fuel all
IN_PLAY (no chute/preload parking) + 6 robots driving through the piles — must step
at >= 1.5x realtime single-threaded with the pinned solver settings (Newton/20, 4 ms,
implicitfast, threads=1).

Run:  uv run scripts/perf_check.py [--ticks N]
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from pwrdrive.config.models import Alliance, Config, FuelConfig, RobotEntry
from pwrdrive.core.sim import Controls, Sim

TICK_DT = 0.02  # 50 Hz control tick


def build_config() -> Config:
    robots = tuple(
        RobotEntry(
            name=f"robot{i}",
            alliance=Alliance.BLUE if i < 3 else Alliance.RED,
        )
        for i in range(6)
    )
    # Everything physical: no chute reservoir, no preloads -> 504 balls IN_PLAY
    # (48 depot + 456 neutral zone).
    return Config(
        robots=robots,
        fuel=FuelConfig(chute_count=0, preload=0),
    )


def scripted(t: int, n: int) -> Controls:
    """All six robots weave through the neutral zone at speed — contact worst case."""
    c = Controls.zeros(n)
    for i in range(n):
        c.chassis[i, 0] = 3.0 * np.sin(0.03 * t + i * 1.1)
        c.chassis[i, 1] = 2.0 * np.cos(0.02 * t + i * 0.7)
        c.chassis[i, 2] = 0.8 * np.sin(0.01 * t + i)
        c.intake_active[i] = True  # exercise the capture path too
    return c


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ticks", type=int, default=500, help="control ticks to time (50/s)")
    args = parser.parse_args()

    cfg = build_config()
    sim = Sim(cfg)
    sim.reset(cfg.seed)

    # Warmup (JIT-free, but warms caches/warmstart).
    for t in range(25):
        sim.step(scripted(t, 6))

    t0 = time.perf_counter()
    for t in range(args.ticks):
        sim.step(scripted(t + 25, 6))
    wall = time.perf_counter() - t0

    sim_seconds = args.ticks * TICK_DT
    factor = sim_seconds / wall
    steps_per_s = args.ticks * cfg.solver.substeps / wall
    print("scene: 504 fuel (all physical) + 6 robots driving, Newton/20 implicitfast 4ms")
    print(f"{args.ticks} ticks ({sim_seconds:.1f} sim-s) in {wall:.2f} wall-s")
    print(f"physics steps/s: {steps_per_s:.0f}")
    print(f"realtime factor: {factor:.2f}x  (gate: >= 1.5x)")
    return 0 if factor >= 1.5 else 1


if __name__ == "__main__":
    raise SystemExit(main())
