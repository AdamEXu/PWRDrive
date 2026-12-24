"""Throughput probe for sim2d, and the 3D reference on the same machine.

    uv run python scripts/sim2d_bench.py [--3d]
"""

from __future__ import annotations

import sys
import time

import numpy as np

from pwrdrive.sim2d import Sim2D
from pwrdrive.sim2d import dynamics as dyn
from pwrdrive.sim2d.params import default_params

DT = 0.02


def _timed(fn, ticks: int, warmup: int = 20) -> float:
    for _ in range(warmup):
        fn()
    t0 = time.perf_counter()
    for _ in range(ticks):
        fn()
    return time.perf_counter() - t0


def bench_sim2d(worlds: int, robots: int, ticks: int, *, collisions: bool = True) -> dict:
    from pwrdrive.sim2d.params import Sim2DParams

    sim = Sim2D(
        worlds=worlds, robots=robots, seed=0, sim_params=Sim2DParams(collisions=collisions)
    )
    cmd = np.zeros((worlds, robots, 3), np.float32)
    cmd[..., 0] = 2.5
    cmd[..., 2] = 1.0
    el = _timed(lambda: sim.step(cmd), ticks)
    steps = ticks * worlds * robots
    return {
        "worlds": worlds,
        "robots": robots,
        "ticks_per_s": ticks / el,
        "robot_steps_per_s": steps / el,
        "ms_per_tick": el / ticks * 1e3,
        "x_realtime": ticks / el * DT * worlds * robots,
        "s_per_1e6": 1e6 / (steps / el),
    }


def bench_dynamics_only(worlds: int, robots: int, ticks: int) -> dict:
    p = default_params()
    st = dyn.ModuleBankState.zeros((worlds, robots), p)
    out = dyn.ModuleBankOutput.zeros((worlds, robots), p)
    yaw = np.zeros((worlds, robots), np.float32)
    vel = np.zeros((worlds, robots, 3), np.float32)
    cmd = np.zeros((worlds, robots, 3), np.float32)
    cmd[..., 0] = 2.5
    n = np.full((worlds, robots, 4), 139.8, np.float32)
    el = _timed(
        lambda: dyn.step_modules(
            st, yaw=yaw, vel_body=vel, cmd_field=cmd, normal_force=n, p=p, dt=DT,
            new_tick=True, out=out,
        ),
        ticks,
    )
    steps = ticks * worlds * robots
    return {"worlds": worlds, "robot_steps_per_s": steps / el, "ms_per_tick": el / ticks * 1e3}


def bench_3d(pool: int, nrobots: int, ticks: int = 200) -> dict:
    import warnings

    from pwrdrive.config import load_config
    from pwrdrive.core.sim import Controls, Sim

    base = load_config(None)
    proto = base.robots[0].model_copy(
        update={"control": "idle", "auton": "idle", "cameras": False}
    )
    robots = tuple(
        proto.model_copy(update={"name": f"r{i}", "start_pose": (3.0 + 1.5 * i, 4.0, 0.0)})
        for i in range(nrobots)
    )
    cfg = base.model_copy(
        update={
            "robots": robots,
            "fuel": base.fuel.model_copy(
                update={
                    "pool_size": pool,
                    "depot_count": min(24, pool // 4),
                    "chute_count": min(24, pool // 4),
                    "preload": 0,
                }
            ),
        }
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sim = Sim(cfg)
        sim.reset(cfg.seed)
    c = Controls.zeros(nrobots)
    c.chassis[:, 0] = 2.0
    c.chassis[:, 2] = 1.0
    el = _timed(lambda: sim.step(c), ticks)
    steps = ticks * nrobots
    return {
        "robots": nrobots,
        "fuel": pool,
        "ticks_per_s": ticks / el,
        "robot_steps_per_s": steps / el,
        "ms_per_tick": el / ticks * 1e3,
        "x_realtime": ticks / el * DT,
        "s_per_1e6": 1e6 / (steps / el),
    }


def _row(d: dict) -> str:
    return (
        f"{d.get('worlds', 1):>6} {d.get('robots', 1):>3} "
        f"{d['robot_steps_per_s']:>14,.0f} {d['ms_per_tick']:>10.3f} "
        f"{d['x_realtime']:>12,.0f} {d['s_per_1e6']:>12,.1f}"
    )


if __name__ == "__main__":
    hdr = (
        f"{'worlds':>6} {'R':>3} {'robot-steps/s':>14} {'ms/tick':>10} "
        f"{'x realtime':>12} {'s/1e6 steps':>12}"
    )
    if "--3d" in sys.argv:
        print("MuJoCo 3D sim")
        print(hdr)
        for pool, nr in ((0, 1), (0, 6), (504, 6)):
            print(_row(bench_3d(pool, nr)))
    else:
        print("sim2d, full step (dynamics + intake + integration + collisions)")
        print(hdr)
        for w in (1, 64, 512, 4096):
            print(_row(bench_sim2d(w, 1, 2000 if w <= 512 else 400)))
        print()
        print("sim2d, R=6 robots per world")
        print(hdr)
        for w in (1, 64, 512, 4096):
            print(_row(bench_sim2d(w, 6, 1000 if w <= 512 else 200)))
        print()
        print("sim2d, collisions off")
        print(hdr)
        for w in (512, 4096):
            print(_row(bench_sim2d(w, 1, 1000, collisions=False)))
        print()
        print("dynamics.step_modules alone")
        for w in (512, 4096):
            d = bench_dynamics_only(w, 1, 1000)
            print(f"{w:>6}     {d['robot_steps_per_s']:>14,.0f} {d['ms_per_tick']:>10.3f}")
