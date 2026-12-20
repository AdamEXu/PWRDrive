"""Environment throughput under the training scenario mix, autoreset included.

uv run python -m pwrdrive.learned_driving.bench
uv run python -m pwrdrive.learned_driving.bench --arena

For the arena a step is one decision of one robot driven by a brain. Scripted robots are
simulated just the same but not counted.
"""

from __future__ import annotations

import argparse
import os
import time

import numpy as np

from .arena import ArenaEnv
from .arena_config import MAX_ROBOTS, ArenaConfig, Lineup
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


def arena_steps_per_second(
    num_worlds: int,
    threads: int,
    seconds: float = 2.0,
    lineup: Lineup | None = None,
    humans: bool = False,
) -> tuple[float, float]:
    """(brain steps, world steps) per second, the critic's inputs included. With `humans` the
    other five robots are human-like."""
    weights = ArenaConfig().lineup_weights
    if lineup is not None:
        weights = tuple(float(k == lineup) for k in Lineup)
    config = ArenaConfig(lineup_weights=weights)
    if humans:
        config = ArenaConfig(human_game="2025", human_share=1.0)
    env = ArenaEnv(num_worlds, config, threads=threads)
    env.reset(0)
    rng = np.random.default_rng(0)
    actions = rng.uniform(-0.5, 0.5, (16, num_worlds, MAX_ROBOTS, 3)).astype(np.float32)
    # Robots need a few seconds to meet before the cost of contact shows.
    for k in range(48):
        env.step(actions[k % 16])
        env.privileged()
    start, n, brains = time.perf_counter(), 0, 0
    while time.perf_counter() - start < seconds:
        brains += int((env.brain >= 0).sum())
        env.step(actions[n % 16])
        env.privileged()
        n += 1
    spent = time.perf_counter() - start
    return brains / spent, n * num_worlds / spent


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--arena", action="store_true")
    p.add_argument("--envs", type=int, nargs="+")
    p.add_argument("--threads", type=int, nargs="+", default=[1, DEFAULT_THREADS])
    args = p.parse_args()
    print(f"load average {os.getloadavg()[0]:.1f} on {os.cpu_count()} cores")
    print(f"{'envs':>8s}" + "".join(f"{f'{t} threads':>14s}" for t in args.threads))
    for n in args.envs or ([256, 1024, 4096] if args.arena else [1, 64, 256, 1024, 4096, 16384]):
        rate = (lambda n, t: arena_steps_per_second(n, t)[0]) if args.arena else steps_per_second
        rates = [rate(n, t) for t in args.threads]
        print(f"{n:8d}" + "".join(f"{r:14,.0f}" for r in rates), flush=True)
    if args.arena:
        print(f"\nby line-up, {args.threads[-1]} threads, 2048 worlds: brain steps, world steps")
        for k in Lineup:
            if k != Lineup.UNSEEN:
                b, w = arena_steps_per_second(2048, args.threads[-1], 1.0, k)
                print(f"{k.name.lower():10s}{b:12,.0f}{w:12,.0f}", flush=True)
        b, w = arena_steps_per_second(2048, args.threads[-1], 1.0, humans=True)
        print(f"{'humans':10s}{b:12,.0f}{w:12,.0f}", flush=True)


if __name__ == "__main__":
    main()
