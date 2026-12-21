"""Where every trip ends, whose fault a missed target is, and how long trips take against the
fastest they could.

    uv run python -m pwrdrive.learned_driving.trip_audit --game 2026 \\
        --controllers v3 v3+legacy v3+shield --json runs/learned_driving/shield/audit_2026.json

Trips are those of `shield_eval` on the same seeds. A trip that does not arrive is the world's
doing when no route reaches the target, or when another robot covers the target pose for at
least half of the time from the fastest possible arrival to the end, or for all of the last
2 s; any other miss is ours, sorted by what the robot was doing. The fastest time drives the
empty-field route at full command through the plant's own limits (velocity lag, motor droop,
grip) and stops on the target, or turns to the target heading at top yaw rate if that takes
longer. Ratios over the trips every controller finishes avoid crediting one with skipping the
hard ones.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from .arena import ArenaEnv
from .arena_config import HUMAN_MATCH, MAX_ROBOTS
from .config import TICK, Outcome, seeds_for
from .geometry import robot_gap, wrap
from .kernel import GRAVITY
from .shield_eval import FIRST_SEED, arena, make

BLOCKED_SHARE = 0.5
BLOCKED_END_S = 2.0
NO_ROUTE = 1e8
WORLD = ("no route", "target covered")
OURS = ("at target, not arriving", "standing still", "still progressing", "wandering")


def fastest(path: float, vmax: float, plant: np.ndarray, turn: float, max_omega: float,
            dt: float = 0.002) -> float:  # fmt: skip
    """Seconds to drive `path` m from rest to rest and turn `turn` rad, at the plant's limits."""
    tau, gain, a0, droop, _, cof, _, _ = plant
    grip = cof * GRAVITY
    top = gain * vmax
    ds = max(path / 4000.0, 1e-4)
    n = max(int(path / ds), 1)
    up = np.zeros(n + 1)
    for k in range(n):
        v = up[k]
        a = max(min((top - v) / tau, a0 - droop * v, grip), 1e-3)
        up[k + 1] = min(math.sqrt(v * v + 2.0 * a * ds), top)
    down = np.zeros(n + 1)
    for k in range(n, 0, -1):
        v = down[k]
        a = min(max(v, 0.05) / tau, a0 + droop * v, grip)
        down[k - 1] = math.sqrt(v * v + 2.0 * a * ds)
    v = np.minimum(up, down)
    mid = 0.5 * (v[1:] + v[:-1])
    drive = float(np.sum(ds / np.maximum(mid, 1e-3)))
    return max(drive, abs(turn) / max_omega)


def trace(name: str, game_name: str, seeds: np.ndarray, delay_ms=None, threads: int = 3,
          config=None) -> dict:  # fmt: skip
    """Run one controller as `shield_eval` does, keeping where everyone was at every decision."""
    n = len(seeds)
    env = ArenaEnv(n, arena(game_name, delay_ms), split="validation", autoreset=False,
                   threads=threads)  # fmt: skip
    controller = make(name, config, game_name)(env.spec)
    obs = env.reset(seeds=seeds, lineups=HUMAN_MATCH)
    S = env.state
    first = {k: S[k][:, 0].copy() for k in ("x", "y", "yaw", "tx", "ty", "tyaw", "path0",
                                              "max_speed", "half")}  # fmt: skip
    first["plant"] = S["plant"][:, 0].copy()
    steps = int(math.ceil(env.config.timeout_s / env.spec.decision_dt)) + 2
    where = np.full((n, steps, MAX_ROBOTS, 3), np.nan, np.float32)
    halves, counts = S["half"].copy(), S["n"].copy()
    actions = np.zeros((n, MAX_ROBOTS, 3), np.float32)
    active = np.ones(n, bool)
    d = 0
    while active.any():
        rows = np.flatnonzero(active)
        where[rows, d, :, 0], where[rows, d, :, 1] = S["x"][rows], S["y"][rows]
        where[rows, d, :, 2] = S["yaw"][rows]
        actions[:, 0] = controller.act(obs[:, 0], active)
        obs, *_ = env.step(actions)
        active = env.state["outcome"] == 0
        d += 1
    e = env.records()
    return {"episodes": e, "where": where[:, :d], "halves": halves, "counts": counts,
            "first": first, "max_omega": env.spec.max_omega,
            "period": env.spec.decision_dt}  # fmt: skip


def fastest_times(t: dict) -> np.ndarray:
    f = t["first"]
    return np.array([
        fastest(min(f["path0"][i], 50.0), f["max_speed"][i], f["plant"][i],
                wrap(f["tyaw"][i] - f["yaw"][i]), t["max_omega"])
        for i in range(len(f["path0"]))
    ])  # fmt: skip


def covered(t: dict, i: int) -> np.ndarray:
    """Per decision, whether another robot overlaps the target pose."""
    f, w = t["first"], t["where"][i]
    out = np.zeros(len(w), bool)
    for d in range(len(w)):
        if np.isnan(w[d, 0, 0]):
            break
        for j in range(1, int(t["counts"][i])):
            if robot_gap(f["tx"][i], f["ty"][i], f["tyaw"][i], f["half"][i], w[d, j, 0],
                         w[d, j, 1], w[d, j, 2], t["halves"][i, j]) < 0.02:  # fmt: skip
                out[d] = True
                break
    return out


def blame(t: dict, best: np.ndarray) -> np.ndarray:
    """For each trip: '' if it arrived, 'crashed', or one of WORLD or OURS."""
    e, f, w = t["episodes"], t["first"], t["where"]
    out = np.full(len(e), "", object)
    tail = int(round(BLOCKED_END_S / t["period"]))
    for i in np.flatnonzero(e["outcome"] != Outcome.ARRIVED):
        if e["outcome"][i] == Outcome.HIT_STRUCTURE:
            out[i] = "crashed"
            continue
        d = int(np.sum(~np.isnan(w[i, :, 0, 0])))
        cover = covered(t, i)[:d]
        after = cover[min(int(best[i] / t["period"]), d - 1):]
        x, y = w[i, :d, 0, 0], w[i, :d, 0, 1]
        near = np.hypot(x - f["tx"][i], y - f["ty"][i])
        moved = np.hypot(np.diff(x[-tail:]), np.diff(y[-tail:])).sum()
        if f["path0"][i] >= NO_ROUTE:
            out[i] = WORLD[0]
        elif after.mean() >= BLOCKED_SHARE or cover[-tail:].all():
            out[i] = WORLD[1]
        elif near.min() < 0.3:
            out[i] = OURS[0]
        elif moved < 0.1:
            out[i] = OURS[1]
        elif near[-1] < near[max(d - 3 * tail, 0)] - 1.0:
            out[i] = OURS[2]
        else:
            out[i] = OURS[3]
    return out


def spread(x: np.ndarray) -> list[float]:
    return [float(np.median(x)), float(np.percentile(x, 90))] if len(x) else [math.nan] * 2


def summary(t: dict, best: np.ndarray, common: np.ndarray) -> dict:
    e = t["episodes"]
    n = len(e)
    arrived = e["outcome"] == Outcome.ARRIVED
    ratio = e["tick"] * TICK / best
    why = blame(t, best)
    r = {
        "arrived": float(arrived.mean()),
        "crashed": float((e["outcome"] == Outcome.HIT_STRUCTURE).mean()),
        "timed_out": float((e["outcome"] == Outcome.TIMED_OUT).mean()),
        "world": {k: float((why == k).mean()) for k in WORLD},
        "ours": {k: float((why == k).mean()) for k in OURS},
        "ratio_arrived": spread(ratio[arrived]),
        "ratio_common": spread(ratio[common]),
        "time_common": float((e["tick"][common] * TICK).mean()),
        "examples": {k: [int(i) for i in np.flatnonzero(why == k)[:5]] for k in (*WORLD, *OURS)},
    }  # fmt: skip
    reachable = n - int(np.isin(why, WORLD).sum())
    r["arrived_of_reachable"] = float(arrived.sum() / max(reachable, 1))
    return r


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--game", default="2026")
    p.add_argument("--episodes", type=int, default=2000)
    p.add_argument("--first-seed", type=int, default=FIRST_SEED)
    p.add_argument("--controllers", nargs="+", default=["v3", "v3+legacy", "v3+shield"])
    p.add_argument("--delay-ms", type=int)
    p.add_argument("--threads", type=int, default=3)
    p.add_argument("--json", type=Path)
    args = p.parse_args()
    seeds = seeds_for("validation", HUMAN_MATCH, args.first_seed + args.episodes)[args.first_seed:]
    traces = {c: trace(c, args.game, seeds, args.delay_ms, args.threads) for c in args.controllers}
    best = fastest_times(next(iter(traces.values())))
    common = np.logical_and.reduce(
        [t["episodes"]["outcome"] == Outcome.ARRIVED for t in traces.values()]
    )
    results = {c: summary(t, best, common) for c, t in traces.items()}
    print(f"game {args.game}, {len(seeds)} trips from seed {args.first_seed}; fastest possible "
          f"{np.median(best):.2f} s median, {best.max():.2f} s at most; "
          f"{common.sum()} trips every controller finishes")  # fmt: skip
    print(f"{'controller':18s} {'arrived':>8s} {'of reach':>8s} {'crashed':>8s} {'world':>6s} "
          f"{'ours':>6s}  {'ratio med/p90 (arrived)':>24s} {'(common)':>12s} {'t common':>8s}")
    for c, r in results.items():
        world, ours = sum(r["world"].values()), sum(r["ours"].values())
        print(f"{c:18s} {100 * r['arrived']:7.1f}% {100 * r['arrived_of_reachable']:7.1f}% "
              f"{100 * r['crashed']:7.1f}% {100 * world:5.1f}% {100 * ours:5.1f}%  "
              f"{r['ratio_arrived'][0]:11.2f} / {r['ratio_arrived'][1]:5.2f}  "
              f"{r['ratio_common'][0]:5.2f} / {r['ratio_common'][1]:4.2f} "
              f"{r['time_common']:7.2f}s")  # fmt: skip
        print("    world: " + ", ".join(f"{k} {100 * v:.1f}%" for k, v in r["world"].items())
              + "; ours: " + ", ".join(f"{k} {100 * v:.1f}%" for k, v in r["ours"].items()))
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps({"game": args.game, "seeds": [int(seeds[0]), len(seeds)],
                                         "results": results}, indent=2) + "\n")  # fmt: skip


if __name__ == "__main__":
    main()
