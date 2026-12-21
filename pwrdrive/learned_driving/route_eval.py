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
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from .arena_config import HUMAN_MATCH, ArenaConfig
from .compare import wilson
from .config import TICK, Outcome, seeds_for
from .field import NAV_MAX, FieldArrays, load_field
from .geometry import in_zone, route, route_table
from .shield import Intervention
from .shield_eval import arena, make

FIRST_SEED = 400_000
CORNER_TOLERANCE = 0.15  # m a corner may be cut by, which bounds the speed it is taken at
VIA_PASSAGE, VIA_BUMP = 1, 2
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


def report(e: np.ndarray, c, F: FieldArrays, best: np.ndarray) -> dict:
    out = e["outcome"]
    arrived = out == Outcome.ARRIVED
    t = e["tick"] * TICK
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
        "ratio_mean": mean_ci(t[arrived] / np.maximum(best[arrived], 1e-3)),
        "ratio_median": median_ci(t[arrived] / np.maximum(best[arrived], 1e-3)),
        "best_mean": float(best.mean()),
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
    from .arena_eval import run_worlds

    holder = {}
    build = make(controller, None, game_name)

    def keep(spec):
        holder["c"] = build(spec)
        return holder["c"]

    config = config_for(game_name, variant)
    e = run_worlds(keep, HUMAN_MATCH, seeds, config=config, threads=threads)
    return e, holder["c"]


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
            e, c = run(controller, args.game, variant, seeds, args.threads)
            if best is None:
                best = references(F, e)
            name = f"{variant} / {controller}"
            results[name] = report(e, c, F, best)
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
