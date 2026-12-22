"""Per-call latency of the safety filter for one robot, as on the robot: plays a driver behind
the filter on whole trips, then feeds each trip's observations and the driver's commands, in
order, to a filter of one row and times every call.

    uv run python -m pwrdrive.learned_driving.shield_latency --episodes 300
    uv run python -m pwrdrive.learned_driving.shield_latency --set planner_stall_s=1.5

The replay takes the same decisions as the closed loop, since the filter's state follows only
from what it is given.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace

import numpy as np

from .arena import ArenaEnv
from .arena_config import HUMAN_MATCH, MAX_ROBOTS
from .config import seeds_for
from .eval_v5 import config as eval_config
from .handoff_audit import PRESETS, overrides
from .human_config import game
from .shield import Shield, ShieldConfig
from .shield_eval import make

FIRST_SEED = 900_000


def record(driver: str, game_name: str, seeds, shield: ShieldConfig, threads: int):
    cfg = eval_config(game_name)
    env = ArenaEnv(len(seeds), cfg, split="validation", autoreset=False, threads=threads)
    c = make(f"{driver}+shield", shield, game_name)(env.spec)
    inner = c.inner
    seen: dict[str, np.ndarray] = {}

    class Capture:
        def act(self, obs, active):
            seen["raw"] = inner.act(obs, active)
            return seen["raw"]

    c.inner = Capture()
    obs = env.reset(seeds=seeds, lineups=HUMAN_MATCH)
    n = len(seeds)
    actions = np.zeros((n, MAX_ROBOTS, 3), np.float32)
    active = np.ones(n, bool)
    trips: list[list[tuple[np.ndarray, np.ndarray]]] = [[] for _ in range(n)]
    while active.any():
        o = obs[:, 0].copy()
        actions[:, 0] = c.act(o, active)
        for i in np.flatnonzero(active):
            trips[i].append((o[i], seen["raw"][i].copy()))
        obs, *_ = env.step(actions)
        active = env.state["outcome"] == 0
    return env, trips


def replay(env, trips, shield: ShieldConfig, game_name: str) -> np.ndarray:
    g = game(game_name)
    s = Shield(env.field.arrays, shield, period=env.spec.decision_dt,
               max_omega=env.spec.max_omega, rules=g.rules, mirrored=g.mirrored)  # fmt: skip
    s.reset(1)
    warm = trips[0][0]
    s.filter(warm[0][None], warm[1][None])
    out = []
    for trip in trips:
        s.reset(1)
        for o, a in trip:
            ob, ac = o[None], a[None]
            t0 = time.perf_counter_ns()
            s.filter(ob, ac)
            out.append(time.perf_counter_ns() - t0)
    return np.array(out) / 1e6


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--game", default="2026")
    p.add_argument("--driver", default="v5")
    p.add_argument("--episodes", type=int, default=300)
    p.add_argument("--first-seed", type=int, default=FIRST_SEED)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--config", choices=tuple(PRESETS), default="default")
    p.add_argument("--set", nargs="*", default=[], help="ShieldConfig field=value")
    args = p.parse_args()
    shield = replace(PRESETS[args.config], **overrides(args.set))
    seeds = seeds_for("validation", HUMAN_MATCH, args.first_seed + args.episodes)[args.first_seed :]
    env, trips = record(args.driver, args.game, seeds, shield, args.threads)
    ms = replay(env, trips, shield, args.game)
    q = np.percentile(ms, [50, 90, 99, 99.9])
    keys = ("median_ms", "p90_ms", "p99_ms", "p999_ms")
    out = {
        "config": args.config,
        "set": args.set,
        "calls": len(ms),
        **dict(zip(keys, q.tolist(), strict=True)),
    }
    print(json.dumps(out | {"max_ms": float(ms.max())}))


if __name__ == "__main__":
    main()
