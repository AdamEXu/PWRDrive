"""Cost of the abstracted observation path, for comparison against rendered cameras.

    uv run python scripts/perception/belief_rate.py

Pair with scripts/perception/render_rate.py: that measures physics + 4 offscreen camera
renders, this measures physics-free belief.step + encode on the same world size.
"""

from __future__ import annotations

import time

import numpy as np

from pwrdrive.belief.encode import EgoState, MatchObs
from pwrdrive.belief.pipeline import BeliefPipeline

FIELD_L, FIELD_W, DT = 16.54, 8.02, 0.02
N_ROBOTS, N_FUEL = 6, 504
WARMUP, TICKS = 200, 1500


def main() -> None:
    rng = np.random.default_rng(0)
    pipe = BeliefPipeline(ego=0, field_length=FIELD_L, field_width=FIELD_W)
    pipe.reset(0.0)

    pose = np.zeros((N_ROBOTS, 3))
    pose[:, 0] = np.linspace(2.0, FIELD_L - 2.0, N_ROBOTS)
    pose[:, 1] = np.linspace(1.5, FIELD_W - 1.5, N_ROBOTS)
    vel = np.zeros((N_ROBOTS, 3))
    z = np.full(N_ROBOTS, 0.25)
    fuel = np.column_stack(
        [
            rng.uniform(0.5, FIELD_L - 0.5, N_FUEL),
            rng.uniform(0.5, FIELD_W - 0.5, N_FUEL),
            np.full(N_FUEL, 0.075),
        ]
    )
    in_play = np.ones(N_FUEL, dtype=bool)
    match = MatchObs(
        clock=100.0,
        match_state=1,
        shift=0,
        own_hub_status=1,
        opp_hub_status=1,
        own_points=0,
        opp_points=0,
    )

    ms, t = [], 0.0
    for _ in range(TICKS):
        for i in range(N_ROBOTS):
            w = 0.25 + 0.07 * i
            vel[i, 0] = 2.0 * np.cos(w * t + i)
            vel[i, 1] = 1.6 * np.sin(0.8 * w * t + 2 * i)
            pose[i, 0] = np.clip(pose[i, 0] + vel[i, 0] * DT, 0.6, FIELD_L - 0.6)
            pose[i, 1] = np.clip(pose[i, 1] + vel[i, 1] * DT, 0.6, FIELD_W - 0.6)
            pose[i, 2] = np.arctan2(vel[i, 1], vel[i, 0])

        t0 = time.perf_counter()
        snap = pipe.step(t, DT, pose, z, fuel, in_play, rng)
        ego = EgoState(
            pose=pose[0].copy(), vel=vel[0].copy(), path_count=0, path_capacity=5, intake_down=True
        )
        obs = pipe.encode(snap, ego, match, np.zeros(1), False)
        ms.append((time.perf_counter() - t0) * 1e3)
        t += DT

    a = np.array(ms[WARMUP:])
    print(f"world {N_ROBOTS} robots, {N_FUEL} fuel; obs dim {obs.size}")
    print(
        f"belief.step + encode   p50 {np.median(a):.3f} ms  p90 {np.percentile(a, 90):.3f} ms"
        f"  ({1000.0 / np.median(a):.0f} ticks/s, {DT * 1000.0 / np.median(a):.1f}x realtime"
        " excluding physics)"
    )


if __name__ == "__main__":
    main()
