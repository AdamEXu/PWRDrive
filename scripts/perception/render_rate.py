"""Offscreen camera-render throughput for the full 6-robot / 504-fuel scene.

Answers: can a policy be trained on rendered images? Reports per-render cost and the
resulting sim-seconds-per-wall-second at 4 cameras x 50 Hz.

    uv run python scripts/perception/render_rate.py [--ticks N] [--res WxH]
"""

from __future__ import annotations

import argparse
import statistics
import time

import numpy as np

from pwrdrive.assets.scene import build_visual_assets
from pwrdrive.config.models import Alliance, Config, FuelConfig, RenderConfig, RobotEntry
from pwrdrive.core.sim import Controls, Sim

TICK_DT = 0.02


def build(n_robots: int = 6) -> Config:
    robots = tuple(
        RobotEntry(name=f"robot{i}", alliance=Alliance.BLUE if i < 3 else Alliance.RED)
        for i in range(n_robots)
    )
    return Config(
        robots=robots,
        fuel=FuelConfig(chute_count=0, preload=0),
        render=RenderConfig(meshes=True),
    )


def controls(t: int, n: int) -> Controls:
    c = Controls.zeros(n)
    for i in range(n):
        c.chassis[i, 0] = 2.0 * np.sin(0.03 * t + i * 1.1)
        c.chassis[i, 1] = 1.5 * np.cos(0.02 * t + i * 0.7)
        c.chassis[i, 2] = 0.6 * np.sin(0.01 * t + i)
    return c


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ticks", type=int, default=120)
    ap.add_argument("--res", type=str, default="")
    args = ap.parse_args()

    from pwrdrive.render import cameras as camera_mod

    if args.res:
        w, h = (int(v) for v in args.res.lower().split("x"))
        camera_mod.CAMERA_RES = (w, h)

    visual = build_visual_assets()
    sim = Sim(build(), visual=visual)
    sim.reset(0)
    n = len(sim.config.robots)

    feeds = camera_mod.FeedRenderer(sim, 0)
    cams = list(camera_mod.CAMERA_ORDER)
    print(f"resolution {feeds.resolution}, cameras {len(cams)}, robots {n}, "
          f"fuel {sim.state().fuel_pos.shape[0]}")

    for t in range(10):
        sim.step(controls(t, n))
        for cam in cams:
            feeds.render(cam)

    phys, rend = [], []
    for t in range(args.ticks):
        t0 = time.perf_counter()
        sim.step(controls(t + 10, n))
        t1 = time.perf_counter()
        for cam in cams:
            feeds.render(cam)
        t2 = time.perf_counter()
        phys.append(t1 - t0)
        rend.append((t2 - t1) / len(cams))

    p_ms = statistics.median(phys) * 1e3
    r_ms = statistics.median(rend) * 1e3
    per_tick = p_ms + r_ms * len(cams)
    print(f"physics tick     median {p_ms:8.3f} ms  ({TICK_DT / (p_ms / 1e3):6.2f}x realtime)")
    print(f"render per cam   median {r_ms:8.3f} ms  ({1e3 / r_ms:7.1f} renders/s serial)")
    print(f"tick + {len(cams)} cams   median {per_tick:8.3f} ms  "
          f"({TICK_DT / (per_tick / 1e3):6.3f}x realtime)")
    print(f"1 M image-steps at {len(cams)} cams: "
          f"{1e6 * per_tick / 1e3 / 3600:.1f} GPU-hours-equivalent (single context)")


if __name__ == "__main__":
    main()
