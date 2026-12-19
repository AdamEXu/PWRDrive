"""Run the learned policy and the baseline on the same held-out episodes, under the training
distribution and under conditions outside it.

    uv run python -m pwrdrive.learned_driving.compare main --episodes 2000
    uv run python -m pwrdrive.learned_driving.compare delay_140ms blockers_ramming

Each condition is written to runs/learned_driving/eval/final/<condition>.json, with the
per-episode outcomes beside it as .npz. Intervals are 95%: Wilson for a rate, normal on the
per-episode difference for policy minus baseline.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from .config import EnvConfig, Scenario, seeds_for
from .env import DEFAULT_THREADS
from .evaluate import run_episodes, summarize
from .field import REPO_ROOT
from .policy import learned

OUT = REPO_ROOT / "runs" / "learned_driving" / "eval" / "final"
CONTROLLERS = {"policy": learned, "baseline": "baseline"}
BLOCKED = (Scenario.BLOCKING, Scenario.MIXED)
ALL = tuple(Scenario)


def _rand(**ranges) -> EnvConfig:
    cfg = EnvConfig()
    return replace(cfg, randomization=replace(cfg.randomization, **ranges))


# Training draws a delay of 1-4 ticks of 20 ms, a launch acceleration of 6-9 m/s^2 (which the
# controllers observe), a wheel friction of 0.85-1.35 (which they do not), a position error of
# 0-0.10 m, a velocity error of 0-0.30 m/s, and dropouts of 0.1-0.8 s starting in 0-10% of
# decisions.
CONDITIONS: dict[str, tuple[EnvConfig, tuple[Scenario, ...]]] = {
    "main": (EnvConfig(), ALL),
    "nominal": (EnvConfig().nominal(), ALL),
    "delay_100ms": (_rand(command_delay=(5, 5)), ALL),
    "delay_140ms": (_rand(command_delay=(7, 7)), ALL),
    "accel_4.5": (_rand(accel_a0=(4.5, 4.5)), ALL),
    "accel_3": (_rand(accel_a0=(3.0, 3.0)), ALL),
    "slippery_unseen": (_rand(wheel_cof=(0.35, 0.45)), ALL),
    "noise_20cm": (_rand(other_pos_sigma=(0.2, 0.2), other_vel_sigma=(0.6, 0.6)), ALL),
    "noise_30cm_dropouts": (
        _rand(
            other_pos_sigma=(0.3, 0.3),
            other_vel_sigma=(0.9, 0.9),
            dropout_start=(0.25, 0.25),
            dropout_seconds=(0.5, 1.5),
        ),
        ALL,
    ),
    "combined": (
        _rand(
            command_delay=(5, 6),
            accel_a0=(4.0, 5.0),
            other_pos_sigma=(0.2, 0.2),
            other_vel_sigma=(0.6, 0.6),
        ),
        ALL,
    ),
    "blockers_fast": (replace(EnvConfig(), blocker_speed=(1.0, 1.3)), BLOCKED),
    "blockers_close": (
        replace(EnvConfig(), blocker_standoff=1.15, blocker_lead=1.3),
        BLOCKED,
    ),
    "blockers_fast_close": (
        replace(EnvConfig(), blocker_speed=(1.0, 1.3), blocker_standoff=1.15, blocker_lead=1.3),
        BLOCKED,
    ),
    "blockers_ramming": (
        replace(EnvConfig(), blocker_speed=(1.0, 1.3), blocker_standoff=0.0, blocker_lead=0.0),
        BLOCKED,
    ),
}


def wilson(p: float, n: int, z: float = 1.96) -> tuple[float, float]:
    mid = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return mid - half, mid + half


def paired(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    d = a.astype(float) - b.astype(float)
    half = 1.96 * float(d.std(ddof=1)) / math.sqrt(len(d))
    mean = float(d.mean())
    return {"diff": mean, "lo": mean - half, "hi": mean + half}


def compare(
    config: EnvConfig, scenarios: tuple[Scenario, ...], episodes: int, threads: int
) -> tuple[dict, dict[str, np.ndarray]]:
    seeds = {s: seeds_for("held_out", s, episodes) for s in scenarios}
    finals = {
        who: {
            s.name.lower(): run_episodes(
                make, s, seeds[s], split="held_out", config=config, threads=threads
            )
            for s in scenarios
        }
        for who, make in CONTROLLERS.items()
    }
    for runs in finals.values():
        runs["all"] = np.concatenate(list(runs.values()))
    table = {}
    for name in finals["policy"]:
        row = {}
        for who, runs in finals.items():
            stats = summarize(runs[name])
            for key in ("arrived", "hit_structure", "hit_robot", "timed_out"):
                stats[f"{key}_ci"] = wilson(stats[key], stats["episodes"])
            row[who] = stats
        a, b = finals["policy"][name], finals["baseline"][name]
        won_a, won_b = a["outcome"] == 1, b["outcome"] == 1
        row["policy_minus_baseline"] = paired(won_a, won_b)
        both = won_a & won_b
        row["extra_seconds_when_both_arrive"] = (
            paired(a["tick"][both] * 0.02, b["tick"][both] * 0.02) if both.sum() > 1 else None
        )
        table[name] = row
    keep = ["seed", "scenario", "outcome", "tick", "path0", "min_gap", "hit_speed", "hit_closing"]
    return table, {who: runs["all"][keep] for who, runs in finals.items()}


def format_comparison(table: dict) -> str:
    lines = [
        f"{'scenario':10s}{'n':>6s}  {'policy arrive% [95%]':>24s}{'baseline arrive% [95%]':>26s}"
        f"{'difference [95%]':>24s}{'struct%':>14s}{'robot%':>14s}{'timeout%':>14s}{'mean s':>12s}"
    ]
    for name, row in table.items():
        p, b, d = row["policy"], row["baseline"], row["policy_minus_baseline"]
        pair = lambda k, m=100, p=p, b=b: f"{p[k] * m:.1f}/{b[k] * m:.1f}"  # noqa: E731
        rate = lambda r: (  # noqa: E731
            f"{r['arrived'] * 100:.1f} [{r['arrived_ci'][0] * 100:.1f}, "
            f"{r['arrived_ci'][1] * 100:.1f}]"
        )
        gap = f"{d['diff'] * 100:+.1f} [{d['lo'] * 100:+.1f}, {d['hi'] * 100:+.1f}]"
        lines.append(
            f"{name:10s}{p['episodes']:6d}  {rate(p):>24s}{rate(b):>26s}{gap:>24s}"
            f"{pair('hit_structure'):>14s}{pair('hit_robot'):>14s}{pair('timed_out'):>14s}"
            f"{pair('time_mean', 1):>12s}"
        )
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("conditions", nargs="*", help=f"from {', '.join(CONDITIONS)}; default all")
    p.add_argument("--episodes", type=int, default=1000, help="per scenario")
    p.add_argument("--threads", type=int, default=DEFAULT_THREADS)
    p.add_argument("--out", type=Path, default=OUT)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for name in args.conditions or CONDITIONS:
        config, scenarios = CONDITIONS[name]
        start = time.perf_counter()
        table, finals = compare(config, scenarios, args.episodes, args.threads)
        print(
            f"\n{name}  ({time.perf_counter() - start:.0f} s)\n{format_comparison(table)}",
            flush=True,
        )
        record = {"condition": name, "split": "held_out", "episodes": args.episodes}
        (args.out / f"{name}.json").write_text(
            json.dumps({**record, "results": table}, indent=2) + "\n"
        )
        np.savez_compressed(args.out / f"{name}.npz", **finals)


if __name__ == "__main__":
    main()
