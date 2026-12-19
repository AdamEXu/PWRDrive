"""Environment throughput under the training scenario mix, autoreset included.

uv run python -m pwrdrive.learned_driving.bench
"""

from __future__ import annotations

import argparse
import os
import time

import numpy as np

from .env import DEFAULT_THREADS, DriveEnv


def steps_per_second(num_envs: int, threads: int, seconds: float = 2.0) -> float:
    env = DriveEnv(num_envs, threads=threads)
    env.reset(0)
    rng = np.random.default_rng(0)
    # Fresh actions every step, drawn up front so their cost stays out of the figure.
    actions = rng.uniform(-1.0, 1.0, (16, num_envs, 3)).astype(np.float32)
    for a in actions:
        env.step(a)
    start, n = time.perf_counter(), 0
    while time.perf_counter() - start < seconds:
        env.step(actions[n % len(actions)])
        n += 1
    return n * num_envs / (time.perf_counter() - start)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--envs", type=int, nargs="+", default=[1, 64, 256, 1024, 4096, 16384])
    p.add_argument("--threads", type=int, nargs="+", default=[1, DEFAULT_THREADS])
    args = p.parse_args()
    print(f"load average {os.getloadavg()[0]:.1f} on {os.cpu_count()} cores")
    print(f"{'envs':>8s}" + "".join(f"{f'{t} threads':>14s}" for t in args.threads))
    for n in args.envs:
        rates = [steps_per_second(n, t) for t in args.threads]
        print(f"{n:8d}" + "".join(f"{r:14,.0f}" for r in rates), flush=True)


if __name__ == "__main__":
    main()
