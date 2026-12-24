"""Run a controller on fixed seeds and report how it did, split by scenario type.

    uv run python -m pwrdrive.learned_driving.evaluate baseline
    uv run python -m pwrdrive.learned_driving.evaluate mypackage.module:factory --split held_out

A controller is any object with `act(obs, active) -> (N, 3) actions`, where `active` marks
the episodes still running and the other rows are ignored. A factory is called with the
environment's `EnvSpec` and returns a fresh controller for every scenario. Tune against
`validation` and report `held_out`.
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Protocol

import numpy as np

from . import gpu_lock
from .baseline import Baseline, PathFollower
from .config import EnvConfig, Outcome, Scenario, seeds_for
from .env import DEFAULT_THREADS, DriveEnv, EnvSpec


class Controller(Protocol):
    def act(self, obs: np.ndarray, active: np.ndarray) -> np.ndarray: ...


BUILT_IN = {"baseline": Baseline, "path_follower": PathFollower}


class LockBeforeMlx:
    """An import finder. A controller named at run time can bring MLX in, even as late as its first
    `act`. The process is a GPU job from then on, so it takes the GPU lock first or exits 6."""

    @staticmethod
    def find_spec(name: str, path=None, target=None) -> None:
        if name == "mlx":
            gpu_lock.require()


def load_controller(name: str, spec: EnvSpec) -> Controller:
    if name in BUILT_IN:
        return BUILT_IN[name](spec)
    module, _, attr = name.partition(":")
    if not attr:
        raise SystemExit(f"controller must be one of {sorted(BUILT_IN)} or module:factory")
    if LockBeforeMlx not in sys.meta_path:
        sys.meta_path.insert(0, LockBeforeMlx)
    return getattr(importlib.import_module(module), attr)(spec)


def run_episodes(
    make_controller: str | Callable[[EnvSpec], Controller],
    scenario: Scenario,
    seeds: np.ndarray,
    *,
    split: str = "validation",
    config: EnvConfig | None = None,
    threads: int = DEFAULT_THREADS,
) -> np.ndarray:
    """Final STATE records of one episode per seed, in seed order."""
    env = DriveEnv(len(seeds), config, split=split, autoreset=False, threads=threads)
    if isinstance(make_controller, str):
        controller = load_controller(make_controller, env.spec)
    else:
        controller = make_controller(env.spec)
    obs = env.reset(seeds=seeds, scenarios=scenario)
    active = np.ones(len(seeds), bool)
    while active.any():
        obs, _, terminated, truncated, _ = env.step(controller.act(obs, active))
        active = ~(terminated | truncated)
    return env.state.copy()


def summarize(s: np.ndarray) -> dict[str, float]:
    """Rates are fractions of all episodes. `slowdown` is time to arrive over the time the
    path would take at the robot's top speed, over arrivals only."""
    out = s["outcome"]
    arrived = out == Outcome.ARRIVED
    hit_robot = (out == Outcome.HIT_ROBOT) | (out == Outcome.HIT_BOTH)
    seconds = s["tick"] * 0.02
    n = len(s)
    rate = float(arrived.mean())
    t = seconds[arrived]
    ideal = s["path0"][arrived] / s["max_speed"][arrived]
    stats = {
        "episodes": n,
        "arrived": rate,
        "arrived_se": math.sqrt(rate * (1.0 - rate) / n),
        "hit_structure": float(((out == Outcome.HIT_STRUCTURE) | (out == Outcome.HIT_BOTH)).mean()),
        "hit_robot": float(hit_robot.mean()),
        # The other robot drove into a robot that was standing nearly still.
        "hit_robot_while_stopped": float((hit_robot & (s["hit_speed"] < 0.3)).mean()),
        "timed_out": float((out == Outcome.TIMED_OUT).mean()),
        "time_mean": float(t.mean()) if len(t) else math.nan,
        "time_median": float(np.median(t)) if len(t) else math.nan,
        "time_p90": float(np.percentile(t, 90)) if len(t) else math.nan,
        "slowdown": float(np.mean(t / ideal)) if len(t) else math.nan,
        "return_mean": float(s["ret"].mean()),
    }
    return stats


COLUMNS = (
    ("arrived", "arrive%", 100),
    ("arrived_se", "+-se", 100),
    ("hit_structure", "struct%", 100),
    ("hit_robot", "robot%", 100),
    ("hit_robot_while_stopped", "(still)%", 100),
    ("timed_out", "timeout%", 100),
    ("time_mean", "t mean", 1),
    ("time_median", "t med", 1),
    ("time_p90", "t p90", 1),
    ("slowdown", "xideal", 1),
    ("return_mean", "return", 1),
)


def format_table(results: dict[str, dict[str, float]]) -> str:
    lines = [f"{'scenario':10s}{'n':>7s}" + "".join(f"{h:>10s}" for _, h, _ in COLUMNS)]
    for name, r in results.items():
        cells = "".join(f"{r[k] * m:10.2f}" for k, _, m in COLUMNS)
        lines.append(f"{name:10s}{r['episodes']:7d}{cells}")
    return "\n".join(lines)


def evaluate(
    controller: str | Callable[[EnvSpec], Controller],
    *,
    split: str = "validation",
    episodes: int = 1000,
    config: EnvConfig | None = None,
    scenarios: tuple[Scenario, ...] = tuple(Scenario),
    threads: int = DEFAULT_THREADS,
) -> dict[str, dict[str, float]]:
    runs = {
        sc.name.lower(): run_episodes(
            controller,
            sc,
            seeds_for(split, sc, episodes),
            split=split,
            config=config,
            threads=threads,
        )
        for sc in scenarios
    }
    results = {k: summarize(v) for k, v in runs.items()}
    results["all"] = summarize(np.concatenate(list(runs.values())))
    return results


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("controller", help=f"{', '.join(BUILT_IN)} or module:factory")
    p.add_argument("--split", choices=("validation", "held_out"), default="validation")
    p.add_argument("--episodes", type=int, default=1000, help="per scenario")
    p.add_argument(
        "--dynamics",
        choices=("randomized", "nominal"),
        default="randomized",
        help="nominal pins the plant to its point estimates and removes sensor error",
    )
    p.add_argument("--threads", type=int, default=DEFAULT_THREADS)
    p.add_argument("--json", type=Path, help="also write the results here")
    args = p.parse_args()

    config = EnvConfig()
    if args.dynamics == "nominal":
        config = config.nominal()
    start = time.perf_counter()
    results = evaluate(
        args.controller,
        split=args.split,
        episodes=args.episodes,
        config=config,
        threads=args.threads,
    )
    print(f"{args.controller}  split={args.split}  dynamics={args.dynamics}")
    print(format_table(results))
    print(f"{time.perf_counter() - start:.1f} s")
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        meta = {k: getattr(args, k) for k in ("controller", "split", "episodes", "dynamics")}
        args.json.write_text(json.dumps({**meta, "results": results}, indent=2) + "\n")


if __name__ == "__main__":
    main()
