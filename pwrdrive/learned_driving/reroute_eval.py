"""Version 5 behind the light filter driving to the strategist's offense targets, with and without
its say in them (`targets`), on the same seeds.

    uv run python -m pwrdrive.learned_driving.reroute_eval --episodes 4000

Worlds are `eval_v5`'s 2026 ones (half the matches with a defender on our robot, a tenth of the
others broken down) on seeds of the "validation" block from FIRST_SEED on, which no other tool
uses. Our robot's target is not the arena's: a spot in a scoring or pickup place of our alliance,
a coin choosing the kind, drawn by the places' weights as the dashboard simulator's own play draws
them. `plain` drives to that spot, as the stage-2 strategist leaves it. `targets` lets
`targets.choose` replace it at the start, among N_SPOTS drawn the same way, and `targets.instead`
whenever it has been covered for `cover_s`. A trip arrives by the arena's rule at the target it
has then, within 15 s of its start.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numba as nb
import numpy as np

from . import arena_kernel as ak
from . import targets as tg
from .arena import ArenaEnv
from .arena_config import HUMAN_MATCH, MAX_ROBOTS
from .compare import paired
from .config import TICK, seeds_for
from .eval_v5 import config as eval_config
from .eval_v5 import flags, share
from .field import REPO_ROOT
from .geometry import route, route_table, wrap
from .human_config import KINDS, game
from .miss_audit import lane_occupied, references
from .route_eval import median_ci
from .shield_eval import make

OUT = REPO_ROOT / "runs" / "learned_driving" / "v5" / "reroute"
SPLIT = "validation"
FIRST_SEED = 800_000
N_SPOTS = 8
ARMS = ("plain", "targets")
SCORE, PICKUP = KINDS.index("score"), KINDS.index("pickup")


@nb.njit(cache=True)
def _retarget(w, F, x, y, yaw, first):
    w.tx[0], w.ty[0], w.tyaw[0] = x, y, wrap(yaw)
    route_table(F, x, y, w.table[0])
    w.path[0], w.wx[0], w.wy[0] = route(F, w.table[0], w.x[0], w.y[0], x, y)
    if first:
        w.path0[0] = w.path[0]


@nb.njit(cache=True)
def _start(S, F, K, D, T, places, mirrored, kinds, rngs, on, cand, cost, waits, obs, why):
    for q in range(S.shape[0]):
        w = S[q]
        n = tg.spots(F, T, places, kinds[q], False, 0, mirrored, w, rngs[q], cand[q], N_SPOTS,
                     K.min_travel)  # fmt: skip
        if n == 0:
            continue
        at = 0
        if on:
            at, reason = tg.choose(F, D, T, w, cand[q], n, waits, cost)
            if reason != tg.KEPT:
                why[q, reason] += 1
        c = cand[q, at]
        _retarget(w, F, c[0], c[1], c[2], True)
        ak._write_world(w, F, K, obs[q])


@nb.njit(cache=True)
def _watch(S, F, K, D, T, places, mirrored, kinds, rngs, active, cand, cost, waits, tst, obs,
           why):  # fmt: skip
    for q in range(S.shape[0]):
        if not active[q]:
            continue
        w = S[q]
        x, y = w.tx[0], w.ty[0]
        if not tg.cover_timer(T, tst[q], w.tick * TICK, w, x, y):
            continue
        c = cand[q]
        c[0, 0], c[0, 1], c[0, 2] = x, y, w.tyaw[0]
        c[0, 3] = tg.place_value(F, places, kinds[q], False, 0, mirrored, x, y)
        n = 1 + tg.spots(F, T, places, kinds[q], False, 0, mirrored, w, rngs[q], c[1:],
                         N_SPOTS - 1, 1.0)  # fmt: skip
        at, reason = tg.instead(F, D, T, w, c, n, waits, cost)
        tst[q, tg.S_SINCE] = -1.0
        if at < 0:
            continue
        why[q, reason] += 1
        _retarget(w, F, c[at, 0], c[at, 1], c[at, 2], False)
        tst[q, tg.S_X], tst[q, tg.S_Y] = w.tx[0], w.ty[0]
        ak._write_world(w, F, K, obs[q])


def play(arm: str, seeds: np.ndarray, threads: int, T: np.ndarray):
    cfg = eval_config("2026")
    g = game("2026")
    env = ArenaEnv(len(seeds), cfg, split=SPLIT, autoreset=False, threads=threads)
    c = make("v5+shield", None, "2026")(env.spec)
    obs = env.reset(seeds=seeds, lineups=HUMAN_MATCH)
    F, K, S = env.field.arrays, env._k, env.state
    n = len(seeds)
    D = tg.lane_tables(F)
    on = arm == "targets"
    kinds = np.where(np.random.default_rng([int(seeds[0]), n]).random(n) < 0.5, SCORE, PICKUP)
    rngs = (seeds.astype(np.uint64) * np.uint64(0x9E3779B97F4A7C15) | np.uint64(1)).reshape(n, 1)
    cand = np.zeros((n, N_SPOTS, 4))
    cost, waits = np.zeros(N_SPOTS), np.zeros(F.lane.shape[0])
    why = np.zeros((n, len(tg.REASONS)), np.int64)
    _start(S, F, K, D, T, g.places, g.mirrored, kinds, rngs, on, cand, cost, waits, obs, why)
    tst = np.empty((n, tg.STATE))
    for st in tst:
        tg.reset(st)
    steps = int(math.ceil(cfg.timeout_s / cfg.decision_dt)) + 2
    xy = np.full((n, steps, MAX_ROBOTS, 2), np.nan, np.float32)
    actions = np.zeros((n, MAX_ROBOTS, 3), np.float32)
    active = np.ones(n, bool)
    t = 0
    while active.any():
        xy[active, t, :, 0], xy[active, t, :, 1] = S["x"][active], S["y"][active]
        actions[:, 0] = c.act(obs[:, 0], active)
        obs, *_ = env.step(actions)
        t += 1
        active = S["outcome"] == 0
        if on:
            _watch(S, F, K, D, T, g.places, g.mirrored, kinds, rngs, active, cand, cost, waits,
                   tst, obs, why)  # fmt: skip
    r = np.arange(n)
    xy[r, min(t, steps - 1), :, 0], xy[r, min(t, steps - 1), :, 1] = S["x"], S["y"]
    world = {"delay": S["delay"][:, 0].copy()}
    return env.records(), xy, why, kinds, F, world


def lanes(e, xy, F, world) -> tuple[np.ndarray, np.ndarray]:
    """Each trip's route length and the share of it with a robot in a lane its route runs
    through, as `miss_audit` measures them."""
    ref = references(F, e, world)
    steps = np.sum(np.isfinite(xy[:, :, 0, 0]), 1)
    return ref["route_m"], lane_occupied(F, xy, ref["lanes"], steps)


def row(e, why, route_m, busy, mask) -> dict:
    f = flags(e)
    t = e["tick"] * TICK
    done = f["arrived"] & mask
    return {
        "trips": int(mask.sum()),
        "arrived": share(f["arrived"][mask]),
        "crashed": share(f["crashed"][mask]),
        "timed_out": share(f["timed_out"][mask]),
        "time_median": median_ci(t[done]),
        "route_m_median": float(np.median(route_m[mask])),
        "lane_busy_half": share((busy > 0.5)[mask]),
        "changed": {
            tg.REASONS[k]: int(why[mask, k].sum())
            for k in range(1, len(tg.REASONS))
            if why[mask, k].any()
        },  # fmt: skip
    }


def compare_arms(runs: dict, mask: np.ndarray) -> dict:
    a, b = flags(runs["targets"][0]), flags(runs["plain"][0])
    ta, tb = runs["targets"][0]["tick"] * TICK, runs["plain"][0]["tick"] * TICK
    both = a["arrived"] & b["arrived"] & mask
    capped_a = np.where(a["arrived"], ta, 15.0)
    capped_b = np.where(b["arrived"], tb, 15.0)
    return {
        "arrived": paired(a["arrived"][mask], b["arrived"][mask]),
        "crashed": paired(a["crashed"][mask], b["crashed"][mask]),
        "time_both_arrived": paired(ta[both], tb[both]),
        "time_misses_at_15": paired(capped_a[mask], capped_b[mask]),
        "both_arrived": int(both.sum()),
    }


def report(result: dict) -> str:
    def pct(v):
        return f"{100 * v[0]:.2f} [{100 * v[1]:.2f}, {100 * v[2]:.2f}]"

    def diff(d, scale=100.0, unit=""):
        return f"{scale * d['diff']:+.2f}{unit} [{scale * d['lo']:+.2f}, {scale * d['hi']:+.2f}]"

    lines = ["| trips | arm | n | arrived % | crashed % | median s | lane busy >50% | targets "
             "changed |", "|" + "---|" * 8]  # fmt: skip
    for subset, by in result["rows"].items():
        for arm, r in by.items():
            changed = ", ".join(f"{k} {v}" for k, v in r["changed"].items()) or "-"
            m = r["time_median"]
            lines.append(f"| {subset} | {arm} | {r['trips']} | {pct(r['arrived'])} | "
                         f"{pct(r['crashed'])} | {m[0]:.2f} [{m[1]:.2f}, {m[2]:.2f}] | "
                         f"{pct(r['lane_busy_half'])} | {changed} |")  # fmt: skip
    lines += ["", "| trips | arrived, points | crashed, points | s on trips both arrived | "
              "s, misses at 15 s |", "|" + "---|" * 5]  # fmt: skip
    for subset, d in result["paired"].items():
        lines.append(f"| {subset} | {diff(d['arrived'])} | {diff(d['crashed'])} | "
                     f"{diff(d['time_both_arrived'], 1.0, ' s')} | "
                     f"{diff(d['time_misses_at_15'], 1.0, ' s')} |")  # fmt: skip
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--episodes", type=int, default=4000)
    p.add_argument("--first-seed", type=int, default=FIRST_SEED)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--out", type=Path, default=OUT)
    args = p.parse_args()
    seeds = seeds_for(SPLIT, HUMAN_MATCH, args.first_seed + args.episodes)[args.first_seed :]
    T = tg.params()
    runs = {}
    started = time.perf_counter()
    measured = {}
    for arm in ARMS:
        runs[arm] = play(arm, seeds, args.threads, T)
        e, xy, _, _, F, world = runs[arm]
        measured[arm] = lanes(e, xy, F, world)
        print(f"{arm}: {time.perf_counter() - started:.0f} s", flush=True)
    e0 = runs["plain"][0]
    why = runs["targets"][2]
    subsets = {
        "all": np.ones(len(seeds), bool),
        "targets changed": why.sum(1) > 0,
        "changed at the start: trench": why[:, tg.TRENCH] > 0,
        "changed later: covered": why[:, tg.OTHER] + why[:, tg.BESIDE] > 0,
        "score": runs["plain"][3] == SCORE,
        "pickup": runs["plain"][3] == PICKUP,
    }
    reach = e0["path0"][:, 0] < 1e8
    result = {"episodes": len(seeds), "first_seed": args.first_seed, "rows": {}, "paired": {},
              "reachable": int(reach.sum())}  # fmt: skip
    for name, mask in subsets.items():
        result["rows"][name] = {arm: row(r[0], r[2], *measured[arm], mask)
                                for arm, r in runs.items()}  # fmt: skip
        result["paired"][name] = compare_arms(runs, mask)
    args.out.mkdir(parents=True, exist_ok=True)
    tag = f"2026_v5+shield_{args.first_seed}_{args.episodes}"
    (args.out / f"{tag}.json").write_text(json.dumps(result, indent=1) + "\n")
    text = report(result)
    (args.out / f"{tag}.md").write_text(text + "\n")
    print(text)
    print(f"done in {time.perf_counter() - started:.0f} s")


if __name__ == "__main__":
    main()
