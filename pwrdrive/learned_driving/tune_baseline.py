"""Search the baseline's constants on training seeds. Appends every trial to a JSONL file and
continues from it, so it can run in short chunks.

    uv run python -m pwrdrive.learned_driving.tune_baseline --minutes 8
    uv run python -m pwrdrive.learned_driving.tune_baseline --arena --minutes 8

`--arena` tunes for the arena's contact rules and delays, against the training behaviours only.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, replace
from functools import partial
from pathlib import Path

import numpy as np

from .arena_config import Lineup
from .arena_eval import NEEDS_OPPONENTS, run_worlds
from .baseline import ARENA_BASELINE, Baseline, BaselineConfig
from .config import Outcome, Scenario
from .env import DEFAULT_THREADS
from .evaluate import run_episodes
from .field import REPO_ROOT

SPACE: dict[str, tuple[float, float]] = {
    "horizon_s": (1.0, 2.4),
    "lag_s": (0.0, 0.10),
    "brake": (2.5, 8.0),
    "pos_gain": (1.5, 6.0),
    "lead_s": (0.0, 0.30),
    "yaw_gain": (1.5, 7.0),
    "yaw_accel": (5.0, 20.0),
    "max_turn": (2.5, 7.0),
    "other_radius": (0.48, 0.70),
    "robot_margin": (0.05, 0.50),
    "margin_growth": (0.0, 0.40),
    "structure_margin": (0.03, 0.20),
    "hit_cost": (5.0, 100.0),
    "margin_cost": (0.05, 3.0),
    "discount_s": (0.5, 4.0),
    "switch_cost": (0.0, 0.5),
    "yaw_cost": (0.1, 1.5),
    "end_cost": (0.2, 4.0),
    "detour_speed": (0.2, 1.5),
    "detour_radius": (0.95, 1.60),
    "stale_growth": (0.0, 2.5),
    "wheel_trust": (0.0, 1.0),
    "track_accel": (1.0, 10.0),
    "track_pos_sigma": (0.01, 0.15),
    "track_vel_sigma": (0.05, 0.50),
}


ARENA_SPACE = {
    **SPACE,
    "lag_s": (0.04, 0.25),
    "brake": (0.5, 8.0),
    "pos_gain": (0.6, 6.0),
    "yaw_gain": (0.6, 7.0),
    "max_turn": (1.2, 7.0),
    "other_radius": (0.48, 0.80),
    "yaw_cost": (0.0, 1.5),
    "end_cost": (0.0, 4.0),
    "impact_cost": (0.2, 30.0),
}
ARENA_LINEUPS = [k for k in Lineup if k not in (*NEEDS_OPPONENTS, Lineup.UNSEEN)]
# What one unit of hit cost takes off an arrival worth at most 1: 3 m/s head-on costs 0.11.
HIT_WEIGHT = 0.03


def arena_score(config: BaselineConfig, episodes: int, threads: int) -> dict[str, float]:
    """As `score`, less the price of the impacts, with scripted defence counted twice."""
    out = {}
    for k in ARENA_LINEUPS:
        seeds = np.arange(episodes, dtype=np.uint64) + np.uint64(int(k) * 1_000_000)
        e = run_worlds(
            partial(Baseline, config=config, threads=threads),
            k, seeds, split="train", threads=threads,
        )  # fmt: skip
        good = e["outcome"] == Outcome.ARRIVED
        worth = good * (1.0 - e["tick"] * 0.02 / 30.0) - HIT_WEIGHT * e["hit_cost"][:, 0]
        out[k.name.lower()] = float(np.mean(worth))
    out["mean"] = float(np.mean([*out.values(), out["defended"]]))
    return out


def score(config: BaselineConfig, episodes: int, threads: int) -> dict[str, float]:
    """Mean over episodes of 1 - t/30 for an arrival at t seconds and 0 for anything else."""
    out = {}
    for sc in Scenario:
        seeds = np.arange(episodes, dtype=np.uint64) + np.uint64(int(sc) * 1_000_000)
        s = run_episodes(
            partial(Baseline, config=config, threads=threads),
            sc, seeds, split="train", threads=threads,
        )  # fmt: skip
        good = s["outcome"] == Outcome.ARRIVED
        out[sc.name.lower()] = float(np.mean(good * (1.0 - s["tick"] * 0.02 / 30.0)))
    out["mean"] = float(np.mean(list(out.values())))
    return out


def propose(
    best: BaselineConfig, trial: int, rng: np.random.Generator, space: dict = SPACE
) -> BaselineConfig:
    """Perturb a few constants of the best trial so far, in smaller steps as trials go on."""
    width = 0.35 * 0.985**trial
    names = rng.choice(list(space), size=rng.integers(2, 6), replace=False)
    change = {}
    for n in names:
        lo, hi = space[n]
        change[n] = float(np.clip(getattr(best, n) + rng.normal(0.0, width) * (hi - lo), lo, hi))
    return replace(best, **change)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--minutes", type=float, default=8.0)
    p.add_argument("--episodes", type=int, default=150, help="per scenario")
    p.add_argument("--threads", type=int, default=DEFAULT_THREADS)
    p.add_argument("--arena", action="store_true")
    p.add_argument("--log", type=Path)
    args = p.parse_args()
    start, space, rate = BaselineConfig(), SPACE, score
    name = "tune_baseline"
    if args.arena:
        start, space, rate, name = ARENA_BASELINE, ARENA_SPACE, arena_score, "tune_arena_baseline"
    args.log = args.log or REPO_ROOT / f"runs/learned_driving/{name}.jsonl"
    args.log.parent.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(x) for x in args.log.read_text().splitlines()] if args.log.exists() else []
    deadline = time.monotonic() + 60.0 * args.minutes
    while time.monotonic() < deadline:
        trial = len(rows)
        if rows:
            top = max(rows, key=lambda r: r["score"]["mean"])
            best = BaselineConfig(**top["config"])
            config = propose(best, trial, np.random.default_rng(trial), space)
        else:
            config = start
        row = {
            "trial": trial,
            "score": rate(config, args.episodes, args.threads),
            "config": asdict(config),
        }
        rows.append(row)
        with args.log.open("a") as fh:
            fh.write(json.dumps(row) + "\n")
        best = max(r["score"]["mean"] for r in rows)
        print(f"{trial:4d}  {row['score']['mean']:.4f}  best {best:.4f}", flush=True)


if __name__ == "__main__":
    main()
