"""Trips across the field and how they are routed: arrivals, time against the best possible
time, safety interventions, and which way our robot went, among human-like robots.

    uv run python -m pwrdrive.learned_driving.route_eval --game 2026 --episodes 2000 \\
        --variants after after+crossable --controllers planner+shield v3+shield

A variant is how our robot routes (`VARIANTS`): "after" is the default, with lanes through the
passages its footprint fits and bumps closed to it; "+crossable" lets it cross bumps at
`RobotParams.bump_max_mps`; "before" routes as before the lanes existed, with a 0.70 m circle
everywhere. Matches are those of `shield_eval`, on seeds from `--first-seed` of the "validation"
block, past those the filter was tuned and measured on.

The best possible time of a trip is that of our robot alone on the field, driving the route of
its variant's routing (bumps closed unless it may cross them) at its top speed and acceleration,
slowing for corners as `CORNER_TOLERANCE` allows and over bumps to their speed, from rest to rest.
The best time with traffic adds what the other robots' recorded paths cost the fastest way
through them: a search in space and time on a GRID_M grid, one step per decision at top speed,
square to the field, keeping our bumpers off them, the structures and the closed bumps, less
the same search on the empty field.

Each decision of a trip is put in one bucket, the first that holds: within DOCK_M of the target
(docking and the final heading), the filter's planner driving, the filter slowing or turning or
stopping the driver, within NEAR_M of a structure, and driving.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from .arena import ArenaEnv
from .arena_config import HUMAN_MATCH, MAX_ROBOTS, ArenaConfig
from .compare import wilson
from .config import TICK, Outcome, seeds_for
from .field import NAV_MAX, FieldArrays, load_field
from .geometry import in_zone, keepout_gap, njit, route, route_table
from .kernel import OBS_POS, OBS_TARGET, TARGET_SCALE
from .shield import Intervention
from .shield_eval import arena, make

FIRST_SEED = 400_000
CORNER_TOLERANCE = 0.15  # m a corner may be cut by, which bounds the speed it is taken at
VIA_PASSAGE, VIA_BUMP = 1, 2
GRID_M = 0.2
GRID_EVERY = 2  # decisions a step of the search with traffic
DOCK_M = 0.3
NEAR_M = 0.3
BUCKETS = ("docking", "hand-off", "safety", "near structures", "driving")
VARIANTS = {
    "before": {"passages": False, "bump_crossable": False},
    "before+crossable": {"passages": False, "bump_crossable": True},
    "before+nozones": {"passages": False, "field_zones": False},
    "after": {"passages": True, "bump_crossable": False},
    "after+crossable": {"passages": True, "bump_crossable": True},
}
REFERENCE = {"before": "after", "before+crossable": "after+crossable",
             "before+nozones": "after+crossable"}  # fmt: skip


def config_for(game_name: str, variant: str) -> ArenaConfig:
    return replace(arena(game_name, None), **VARIANTS[variant])


def polyline(F: FieldArrays, start: tuple[float, float], goal: tuple[float, float]) -> np.ndarray:
    table = np.empty(NAV_MAX)
    route_table(F, goal[0], goal[1], table)
    pts, (x, y) = [start], start
    for _ in range(NAV_MAX):
        _, wx, wy = route(F, table, x, y, goal[0], goal[1])
        pts.append((wx, wy))
        if (wx, wy) == goal or math.hypot(wx - x, wy - y) < 1e-9:
            break
        x, y = wx, wy
    return np.array(pts)


def best_time(F: FieldArrays, pts: np.ndarray, vmax: float, accel: float, bump_mps: float) -> float:
    """Rest-to-rest time along `pts` under the limits in the module docstring."""
    ds = 0.02
    seg = np.diff(pts, axis=0)
    lengths = np.hypot(seg[:, 0], seg[:, 1])
    keep = lengths > 1e-9
    pts, seg, lengths = np.vstack((pts[:1], pts[1:][keep])), seg[keep], lengths[keep]
    if len(lengths) == 0:
        return 0.0
    s_at = np.concatenate(([0.0], np.cumsum(lengths)))
    n = max(int(math.ceil(s_at[-1] / ds)), 1)
    s = np.linspace(0.0, s_at[-1], n + 1)
    k = np.minimum(np.searchsorted(s_at, s, side="right") - 1, len(lengths) - 1)
    f = (s - s_at[k]) / lengths[k]
    xy = pts[k] + seg[k] * f[:, None]
    cap = np.full(n + 1, vmax)
    if bump_mps > 0.0:
        for z in range(F.zone_n.shape[0]):
            inside = np.array([in_zone(F, z, x, y) for x, y in xy])
            cap[inside] = np.minimum(cap[inside], bump_mps)
    for v in range(1, len(lengths)):
        u0, u1 = seg[v - 1] / lengths[v - 1], seg[v] / lengths[v]
        turn = math.acos(float(np.clip(u0 @ u1, -1.0, 1.0)))
        if turn > 1e-6:
            radius = CORNER_TOLERANCE / (1.0 / math.cos(0.5 * turn) - 1.0) if turn < math.pi else 0
            at = int(round(s_at[v] / s[-1] * n))
            cap[at] = min(cap[at], math.sqrt(accel * radius))
    v = np.minimum(cap, np.inf)
    v[0] = v[-1] = 0.0
    step = s[1] - s[0]
    for i in range(1, n + 1):
        v[i] = min(v[i], math.sqrt(v[i - 1] ** 2 + 2.0 * accel * step))
    for i in range(n - 1, -1, -1):
        v[i] = min(v[i], math.sqrt(v[i + 1] ** 2 + 2.0 * accel * step))
    mid = 0.5 * (v[1:] + v[:-1])
    return float(np.sum(step / np.maximum(mid, 1e-3)))


def crossings(F: FieldArrays, e: np.ndarray) -> np.ndarray:
    """Trips whose start and target lie on either side of a passage along x."""
    out = np.zeros(len(e), bool)
    for b in F.lane:
        if b[2] - b[0] >= b[3] - b[1]:
            mid = 0.5 * (b[0] + b[2])
            out |= (e["x0"][:, 0] < mid) != (e["tx"][:, 0] < mid)
    return out


def references(F: FieldArrays, e: np.ndarray) -> np.ndarray:
    out = np.empty(len(e))
    for i, r in enumerate(e):
        pts = polyline(F, (float(r["x0"][0]), float(r["y0"][0])),
                       (float(r["tx"][0]), float(r["ty"][0])))  # fmt: skip
        out[i] = best_time(F, pts, float(r["max_speed"][0]), float(r["plant"][0, 2]), F.bump_mps)
    return out


def share(mask: np.ndarray) -> list[float]:
    n = len(mask)
    p = float(mask.mean()) if n else math.nan
    return [p, *wilson(p, n)] if n else [math.nan] * 3


def mean_ci(x: np.ndarray) -> list[float]:
    if len(x) < 2:
        return [math.nan] * 3
    m, half = float(x.mean()), 1.96 * float(x.std(ddof=1)) / math.sqrt(len(x))
    return [m, m - half, m + half]


def median_ci(x: np.ndarray) -> list[float]:
    """Median with the order statistics that bound it at 95%."""
    n = len(x)
    if n < 10:
        return [math.nan] * 3
    x = np.sort(x)
    half = 1.96 * math.sqrt(n) / 2.0
    lo, hi = max(int(math.floor(n / 2 - half)), 0), min(int(math.ceil(n / 2 + half)), n - 1)
    return [float(np.median(x)), float(x[lo]), float(x[hi])]


def p90(x: np.ndarray) -> float:
    return float(np.quantile(x, 0.9)) if len(x) else math.nan


def report(e: np.ndarray, c, F: FieldArrays, best: np.ndarray, delay: np.ndarray,
           buckets: np.ndarray) -> dict:  # fmt: skip
    out = e["outcome"]
    arrived = out == Outcome.ARRIVED
    t = e["tick"] * TICK
    busy = best + np.nan_to_num(delay, nan=0.0)
    ratio = t[arrived] / np.maximum(best[arrived], 1e-3)
    ratio_busy = t[arrived] / np.maximum(busy[arrived], 1e-3)
    via = e["via"][:, 0]
    trench = (via & VIA_PASSAGE) > 0
    bump = ((via & VIA_BUMP) > 0) & ~trench
    cross = crossings(F, e)
    r = {
        "episodes": len(e),
        "crashed": share(out == Outcome.HIT_STRUCTURE),
        "fouls": share((e["fouls"][:, 0] > 0) | (e["protected"][:, 0] > 0)),
        "arrived": share(arrived),
        "timed_out": share(out == Outcome.TIMED_OUT),
        "time_mean": mean_ci(t[arrived]),
        "time_median": median_ci(t[arrived]),
        "ratio_mean": mean_ci(ratio),
        "ratio_median": median_ci(ratio),
        "ratio_p90": p90(ratio),
        "ratio_traffic_median": median_ci(ratio_busy),
        "ratio_traffic_p90": p90(ratio_busy),
        "best_mean": float(best.mean()),
        "traffic_delay_median": float(np.nanmedian(delay[arrived])) if arrived.any() else math.nan,
        "traffic_unreachable": float(np.isnan(delay).mean()),
        "seconds_in": {k: float(buckets[arrived, i].mean()) if arrived.any() else math.nan
                       for i, k in enumerate(BUCKETS)},  # fmt: skip
        "crossing": share(cross),
        "mix": {
            "trench": share(trench),
            "bump": share(bump),
            "around": share(~trench & ~bump & ~cross),
            "crossing_failed": share(~trench & ~bump & cross),
        },
        "crossing_timed_out": share(out[cross] == Outcome.TIMED_OUT),
        "crossing_arrived": share(out[cross] == Outcome.ARRIVED),
        "trench_lane_hit": share(e["lane_hits"][trench, 0] > 0),
        "trench_lane_shoved": share(e["lane_shoved"][trench, 0] > 0),
        "trench_crashed": share(out[trench] == Outcome.HIT_STRUCTURE),
        "bump_stuck": share(e["stuck"][:, 0] > 0),
    }
    if getattr(c, "counts", None) is not None:
        total = c.counts.sum()
        stepped = c.counts[:, 1:].sum(1)
        r["intervened"] = float(stepped.sum() / max(total, 1))
        r["trips_intervened"] = float((stepped > 0).mean())
        r["kinds"] = {k.name: float(c.counts[:, k].sum() / max(total, 1)) for k in Intervention}
        r["gave_up"] = float(c.gave_up.mean())
    return r


def run(controller: str, game_name: str, variant: str, seeds: np.ndarray, threads: int):
    """Trips as `arena_eval.run_worlds` plays them: EPISODE records, the controller, every
    robot's position at each decision (N, T, R, 2), half sizes (N, R), and each trip's seconds
    in each of BUCKETS."""
    config = config_for(game_name, variant)
    env = ArenaEnv(len(seeds), config, split="validation", autoreset=False, threads=threads)
    c = make(controller, None, game_name)(env.spec)
    obs = env.reset(seeds=seeds, lineups=HUMAN_MATCH)
    n = len(seeds)
    actions = np.zeros((n, MAX_ROBOTS, 3), np.float32)
    active = np.ones(n, bool)
    track = [np.stack((env.state["x"], env.state["y"]), -1).copy()]
    buckets = np.zeros((n, len(BUCKETS)))
    F = env.field.arrays
    while active.any():
        o = obs[:, 0]
        actions[:, 0] = c.act(o, active)
        rows = np.flatnonzero(active)
        _bucket(F, c, o, rows, buckets, config.decision_dt)
        obs, *_ = env.step(actions)
        track.append(np.stack((env.state["x"], env.state["y"]), -1).copy())
        active = env.state["outcome"] == 0
    return env.records(), c, np.stack(track, 1), env.state["half"].copy(), buckets


def _bucket(F, c, o, rows, buckets, dt):
    near_target = np.hypot(o[rows, OBS_TARGET], o[rows, OBS_TARGET + 1]) * TARGET_SCALE < DOCK_M
    states = getattr(getattr(c, "shield", None), "states", None)
    if states is not None and len(states) == len(o):
        kind = states["kind"][rows]
        gap = states["gap"][rows]
    else:
        kind = np.zeros(len(rows), np.int64)
        x, y = o[rows, OBS_POS] * F.length, o[rows, OBS_POS + 1] * F.width
        gap = np.array([keepout_gap(F, a, b, 0.0, 0.4572) for a, b in zip(x, y, strict=True)])
    which = np.full(len(rows), 4)
    which[gap < NEAR_M] = 3
    which[(kind != Intervention.NONE) & (kind != Intervention.FALLBACK_PLANNER)] = 2
    which[kind == Intervention.FALLBACK_PLANNER] = 1
    which[near_target] = 0
    np.add.at(buckets, (rows, which), dt)


@njit
def _grid_time(free, x0, y0, gx, gy, others, radius, step, vmax, dt, ticks_cap):
    """Seconds of the fastest way from (x0, y0) to within one cell of (gx, gy) on the grid
    `free` (cells of GRID_M), moving at most vmax*dt a decision and keeping `radius[j]` from
    robot j at others[t, j]; nan if there is none within ticks_cap decisions."""
    nx, ny = free.shape
    reach = max(int(vmax * dt / step + 0.5), 1)
    cx0, cy0 = int(x0 / step), int(y0 / step)
    cgx, cgy = int(gx / step), int(gy / step)
    now = np.zeros((nx, ny), np.bool_)
    now[min(max(cx0, 0), nx - 1), min(max(cy0, 0), ny - 1)] = True
    T = others.shape[0]
    for t in range(1, ticks_cap):
        nxt = np.zeros((nx, ny), np.bool_)
        ot = others[min(t, T - 1)]
        for i in range(nx):
            for j in range(ny):
                if not now[i, j]:
                    continue
                for di in range(-reach, reach + 1):
                    for dj in range(-reach, reach + 1):
                        if di * di + dj * dj > reach * reach:
                            continue
                        a, b = i + di, j + dj
                        if a < 0 or b < 0 or a >= nx or b >= ny or nxt[a, b] or not free[a, b]:
                            continue
                        px, py = (a + 0.5) * step, (b + 0.5) * step
                        ok = True
                        for k in range(ot.shape[0]):
                            if (px - ot[k, 0]) ** 2 + (py - ot[k, 1]) ** 2 < radius[k] ** 2:
                                ok = False
                                break
                        if ok:
                            nxt[a, b] = True
        if abs(min(max(cgx, 0), nx - 1) - cgx) + abs(cgy - min(max(cgy, 0), ny - 1)) > 0:
            return math.nan
        for a in range(max(cgx - 1, 0), min(cgx + 2, nx)):
            for b in range(max(cgy - 1, 0), min(cgy + 2, ny)):
                if nxt[a, b]:
                    return t * dt
        now = nxt
    return math.nan


def free_grid(F: FieldArrays, half: float) -> np.ndarray:
    xs = (np.arange(int(F.length / GRID_M)) + 0.5) * GRID_M
    ys = (np.arange(int(F.width / GRID_M)) + 0.5) * GRID_M
    return np.array([[keepout_gap(F, x, y, 0.0, half) >= 0.0 for y in ys] for x in xs])


def traffic_delay(F: FieldArrays, e: np.ndarray, track: np.ndarray, halves: np.ndarray,
                  dt: float) -> np.ndarray:  # fmt: skip
    """Seconds the other robots' recorded paths cost the fastest way to the target."""
    half = float(halves[0, 0])
    free = free_grid(F, half)
    out = np.full(len(e), math.nan)
    step_s = dt * GRID_EVERY
    cap = int(round(15.0 / step_s)) + 1
    for i, r in enumerate(e):
        n = int(r["n"])
        others = np.ascontiguousarray(track[i, ::GRID_EVERY, 1:n])
        radius = halves[i, 1:n] + half
        args = (float(r["x0"][0]), float(r["y0"][0]), float(r["tx"][0]), float(r["ty"][0]))
        vmax = float(r["max_speed"][0])
        empty = _grid_time(free, *args, others[:1] * 0.0 - 99.0, radius, GRID_M, vmax, step_s,
                           cap)  # fmt: skip
        busy = _grid_time(free, *args, others, radius, GRID_M, vmax, step_s, cap)
        out[i] = busy - empty
    return out


def pct(v) -> str:
    return f"{100 * v[0]:5.1f} [{100 * v[1]:4.1f}, {100 * v[2]:4.1f}]"


def num(v) -> str:
    return f"{v[0]:5.2f} [{v[1]:4.2f}, {v[2]:4.2f}]"


def table(results: dict[str, dict]) -> str:
    rows = [f"{'variant / controller':34s} {'arrived %':>18s} {'timed out %':>18s} "
            f"{'crashed %':>18s} {'fouls %':>16s} {'time mean s':>18s} {'median s':>18s} "
            f"{'ratio median':>18s} {'steps in %':>10s}"]  # fmt: skip
    for name, r in results.items():
        rows.append(
            f"{name:34s} {pct(r['arrived']):>18s} {pct(r['timed_out']):>18s} "
            f"{pct(r['crashed']):>18s} {pct(r['fouls']):>16s} {num(r['time_mean']):>18s} "
            f"{num(r['time_median']):>18s} {num(r['ratio_median']):>18s} "
            f"{100 * r.get('intervened', 0.0):10.1f}"
        )
    rows.append("")
    rows.append(f"{'variant / controller':34s} {'best s':>7s} {'traffic s':>9s} "
                f"{'ratio med':>9s} {'ratio p90':>9s} {'w/ traffic med':>14s} {'p90':>6s}  "
                + "  ".join(f"{k:>15s}" for k in BUCKETS))  # fmt: skip
    for name, r in results.items():
        rows.append(
            f"{name:34s} {r['best_mean']:7.2f} {r['traffic_delay_median']:9.2f} "
            f"{r['ratio_median'][0]:9.2f} {r['ratio_p90']:9.2f} "
            f"{r['ratio_traffic_median'][0]:14.2f} {r['ratio_traffic_p90']:6.2f}  "
            + "  ".join(f"{r['seconds_in'][k]:15.2f}" for k in BUCKETS)
        )
    rows.append("")
    rows.append(f"{'variant / controller':34s} {'trench %':>18s} {'bump %':>18s} "
                f"{'around %':>18s} {'crossing failed %':>18s} {'crossing t/o %':>18s} "
                f"{'trench lane hit %':>18s} {'bump stuck %':>18s}")  # fmt: skip
    for name, r in results.items():
        m = r["mix"]
        rows.append(
            f"{name:34s} {pct(m['trench']):>18s} {pct(m['bump']):>18s} {pct(m['around']):>18s} "
            f"{pct(m['crossing_failed']):>18s} {pct(r['crossing_timed_out']):>18s} "
            f"{pct(r['trench_lane_hit']):>18s} {pct(r['bump_stuck']):>18s}"
        )
    return "\n".join(rows)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--game", default="2026")
    p.add_argument("--episodes", type=int, default=2000)
    p.add_argument("--first-seed", type=int, default=FIRST_SEED)
    p.add_argument("--variants", nargs="+", default=["before", "after"], choices=list(VARIANTS))
    p.add_argument("--controllers", nargs="+", default=["planner+shield", "v3+shield"])
    p.add_argument("--threads", type=int, default=3)
    p.add_argument("--json", type=Path)
    args = p.parse_args()
    seeds = seeds_for("validation", HUMAN_MATCH, args.first_seed + args.episodes)[args.first_seed:]
    results, fields = {}, {}
    for variant in args.variants:
        ref_variant = REFERENCE.get(variant, variant)
        if ref_variant not in fields:
            fields[ref_variant] = load_field(
                config_for(args.game, ref_variant).field_path,
                **config_for(args.game, ref_variant).field_options,
            ).arrays
        F = fields[ref_variant]
        best = None
        for controller in args.controllers:
            start = time.perf_counter()
            e, c, track, halves, buckets = run(controller, args.game, variant, seeds, args.threads)
            if best is None:
                best = references(F, e)
            delay = traffic_delay(F, e, track, halves, TICK * 4)
            name = f"{variant} / {controller}"
            results[name] = report(e, c, F, best, delay, buckets)
            results[name]["seconds"] = time.perf_counter() - start
            print(f"{name}: {results[name]['seconds']:.0f} s", flush=True)
    print(f"\ngame {args.game}, {len(seeds)} trips from seed {args.first_seed}")
    print(table(results))
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps({"game": args.game, "seeds": [int(seeds[0]), len(seeds)],
                                         "results": results}, indent=2) + "\n")  # fmt: skip


if __name__ == "__main__":
    main()
