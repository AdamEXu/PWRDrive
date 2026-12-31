"""Throughput of the belief layer, scalar vs batched, in robot-steps/s.

    uv run python scripts/belief_diag/throughput.py
    uv run python scripts/belief_diag/throughput.py --profile 512

A robot-step is one agent advanced one tick. The batched layer advances W*R of them per
call, so its rate is W*R/wall, and the scalar layer's is 1/wall — the comparison sim2d is
measured against (docs/sim2d.md:684).
"""

from __future__ import annotations

import argparse
import cProfile
import pstats
import sys
import time
from pathlib import Path

import numpy as np

from pwrdrive.workers import WorkerPool, add_memory_options

sys.path.insert(0, str(Path(__file__).resolve().parent))

FIELD_L, FIELD_W = 16.54, 8.07
DT = 1.0 / 50.0


def scene(rng, worlds, robots_per_world, n_fuel):
    pose = np.zeros((worlds, robots_per_world, 3))
    pose[..., 0] = rng.uniform(1.0, FIELD_L - 1.0, (worlds, robots_per_world))
    pose[..., 1] = rng.uniform(1.0, FIELD_W - 1.0, (worlds, robots_per_world))
    pose[..., 2] = rng.uniform(-np.pi, np.pi, (worlds, robots_per_world))
    z = np.full((worlds, robots_per_world), 0.10)
    fuel = np.stack(
        [
            rng.uniform(0.5, FIELD_L - 0.5, (worlds, n_fuel)),
            rng.uniform(0.5, FIELD_W - 0.5, (worlds, n_fuel)),
            np.full((worlds, n_fuel), 0.075),
        ],
        axis=-1,
    )
    return pose, z, fuel, np.ones((worlds, n_fuel), bool)


def wander(pose, t):
    p = pose.copy()
    p[..., 0] += 0.6 * np.sin(0.7 * t + p[..., 2])
    p[..., 1] += 0.4 * np.cos(0.5 * t + p[..., 2])
    p[..., 2] += 0.3 * t
    return p


_IMPL: str | None = None


def _pipeline_cls():
    """`--module PATH` benchmarks another copy of batched.py — an older revision, say —
    against the identical scene, which is what makes a before/after table honest."""
    if _IMPL is None:
        from pwrdrive.belief.batched import BatchedBeliefPipeline

        return BatchedBeliefPipeline
    import importlib.util

    spec = importlib.util.spec_from_file_location("_batched_alt", _IMPL)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_batched_alt"] = mod
    spec.loader.exec_module(mod)
    return mod.BatchedBeliefPipeline


def bench_batched(worlds, n_robots, n_ego, n_fuel, ticks, warmup):
    """`n_robots` is the scene's robot count (kept at 6 so the occluder and robot-detection
    work is the same in every row); `n_ego` is how many of them this batch tracks FROM."""
    BatchedBeliefPipeline = _pipeline_cls()

    rng = np.random.default_rng(7)
    pose0, z, fuel, vis = scene(rng, worlds, n_robots, n_fuel)
    ego = np.broadcast_to(np.arange(n_ego), (worlds, n_ego)).copy()
    pipe = BatchedBeliefPipeline(worlds, n_ego, ego, FIELD_L, FIELD_W)
    pipe.reset(0.0)

    def run(n, t0):
        t = t0
        for _ in range(n):
            pipe.step(t, DT, wander(pose0, t), z, fuel, vis, rng)
            t += DT
        return t

    t = run(warmup, 0.0)
    w0 = time.perf_counter()
    run(ticks, t)
    wall = time.perf_counter() - w0
    return worlds * n_ego * ticks / wall, wall / ticks


def bench_scalar(n_robots, n_fuel, ticks, warmup):
    from pwrdrive.belief.pipeline import BeliefPipeline

    rng = np.random.default_rng(7)
    pose0, z, fuel, vis = scene(rng, 1, n_robots, n_fuel)
    pose0, z, fuel, vis = pose0[0], z[0], fuel[0], vis[0]
    pipe = BeliefPipeline(0, FIELD_L, FIELD_W)
    pipe.reset(0.0)

    def run(n, t0):
        t = t0
        for _ in range(n):
            pipe.step(t, DT, wander(pose0, t), z, fuel, vis, rng)
            t += DT
        return t

    t = run(warmup, 0.0)
    w0 = time.perf_counter()
    run(ticks, t)
    wall = time.perf_counter() - w0
    return ticks / wall, wall / ticks


def _shard(args):
    # `spawn` re-imports this module in the child, so the implementation override has to
    # travel in the job rather than in the parent's global.
    global _IMPL
    worlds, n_robots, n_ego, n_fuel, ticks, warmup, _IMPL = args
    return bench_batched(worlds, n_robots, n_ego, n_fuel, ticks, warmup)[0]


def bench_procs(procs, worlds, n_robots, n_ego, n_fuel, ticks, warmup):
    """Aggregate rate with the batch sharded over `procs` worker processes.

    numpy runs this layer single-threaded, and worlds are independent, so a vec-env shards
    them. The interesting number is not procs x single-process rate — it is what memory
    bandwidth actually allows once every core is streaming its own 228-slot state.
    """
    per = max(1, worlds // procs)
    job = (per, n_robots, n_ego, n_fuel, ticks, warmup, _IMPL)
    with WorkerPool(procs, "spawn") as pool:
        rates = pool.map(_shard, [job] * procs)
    return sum(rates), per * procs * n_ego


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fuel", type=int, default=504)
    ap.add_argument("--robots", type=int, default=6)
    ap.add_argument("--ticks", type=int, default=60)
    ap.add_argument("--warmup", type=int, default=15)
    ap.add_argument("--profile", type=int, default=0, help="profile batched at this N")
    ap.add_argument("--sizes", type=str, default="1,64,512,4096")
    ap.add_argument("--module", help="path to an alternative batched.py to benchmark")
    ap.add_argument("--ego", type=int, default=0, help="ego agents per world (0 = both 1 and R)")
    ap.add_argument("--procs", type=str, default="", help="comma-separated worker counts")
    add_memory_options(ap)
    args = ap.parse_args()
    global _IMPL
    _IMPL = args.module

    if args.profile:
        n = args.profile
        pr = cProfile.Profile()
        pr.enable()
        bench_batched(max(1, n // args.robots), args.robots, args.robots,
                      args.fuel, args.ticks, args.warmup)
        pr.disable()
        pstats.Stats(pr).sort_stats("tottime").print_stats(28)
        return

    print(f"fuel={args.fuel} robots in scene={args.robots} ticks={args.ticks} "
          f"impl={args.module or 'current'}")
    if args.procs:
        ego = args.ego or args.robots
        for p in (int(s) for s in args.procs.split(",")):
            total = 512 * p
            rate, n = bench_procs(p, max(p, total // ego), args.robots, ego,
                                  args.fuel, args.ticks, max(4, args.warmup // 2))
            print(f"{f'{p} procs, N={n}':>26}  {rate:10.0f} steps/s aggregate")
        return
    if not args.module:
        rate, ms = bench_scalar(args.robots, args.fuel, args.ticks, args.warmup)
        print(f"{'scalar, 1 agent':>26}  {rate:10.0f} steps/s   {ms*1e3:9.3f} ms/tick")
    for ego in ([args.ego] if args.ego else (1, args.robots)):
        for n in (int(s) for s in args.sizes.split(",")):
            w = max(1, round(n / ego))
            n = w * ego
            ticks = max(8, args.ticks if n <= 1024 else max(8, args.ticks // 6))
            rate, ms = bench_batched(w, args.robots, ego, args.fuel, ticks,
                                     max(4, args.warmup // 2))
            tag = f"batched N={n} (W={w},R={ego})"
            print(f"{tag:>26}  {rate:10.0f} steps/s   {ms*1e3:9.3f} ms/tick")


if __name__ == "__main__":
    main()
