"""Version 5 against version 4, version 3 and the planner, each with and without the safety
filter, on seeds that no training or choice has seen.

    uv run python -m pwrdrive.learned_driving.eval_v5 --out runs/learned_driving/v5/eval
    uv run python -m pwrdrive.learned_driving.eval_v5 --drivers v5 --skip-dash --at 100000 \
        --guards "" +shield +before --out runs/learned_driving/shield_handoff/eval_fresh

The plan, fixed before version 5 was trained:

- Seeds: the "held_out_v5" block for arena worlds (opened by nothing else, logged in the ledger),
  and dash-sim seeds from `DASH_FIRST_SEED` on, which nothing has played.
- World: the 2026 field with the bumps closed to our robot and its trench lanes open (the
  default routing), among human-like robots as `shield_eval` plays them (half the matches with
  a defender on our robot, a tenth of the others broken down), with training's sensing noise
  and command delays. Also 2025 and 2022-2024 likewise; on 2026 targets all in or past a trench,
  hand-overs under way, and fixed command delays of 0, 100 and 200 ms (also on 2025); and 2026
  as version 4 was trained on it (bumps free, no lanes).
- Controllers: version 5, version 4, version 3 and the planner, each alone and behind the
  filter (`+shield`), on the same seeds; the planner only where its time is worth it.
- Per trip of our robot: arrival at a reachable target (its route is finite), timeout,
  structure crash (driving into a structure or the wall at 1 m/s or more, not pushed), a touch
  of a trench leg or wall on a trip through a trench, a likely foul (a pin held too long, or
  starting contact with an opponent where the game's zones forbid it), hard partner contact
  (a teammate it ran into, bringing at least half of a closing speed above 1.0 m/s along the
  line between the centres; any such contact, whoever brought the speed, is reported apart),
  and on arrival the time over the best possible: alone on its route at top speed and
  acceleration (`route_eval.best_time`), and that plus what the other robots' recorded paths
  cost the fastest way through them (`route_eval.traffic_delay`, on the main conditions).
  With the filter: the paired change in time on trips both arrived, timeouts it adds and
  removes, and where an arrived trip's seconds went (`route_eval.BUCKETS`).
- Crash, the primary safety measure, is a structure crash, a likely foul or hard partner
  contact. Rates carry 95% Wilson intervals, medians 95% order-statistic intervals.
- Dash simulator, engaged from our human-like driver (as `eval_2026`), versions 5 and 4 with and
  without the filter, on 2026 and 2025.
- MuJoCo: `mujoco_check` on its own held-out episodes, version 5 against version 4.
- Pass, in the 2026 world above: version 5 behind the filter arrives at at least 97% of
  reachable targets, crashes into structures on at most 0.5% of trips, touches trench legs or
  walls on clearly fewer trench trips than version 3 behind the filter (disjoint intervals; it
  was 16%), the filter adds at most 0.1 s to its median trip and no timeouts net of those it
  removes, and its median time ratio is below version 3's behind the filter with disjoint
  intervals; and on 2025 version 5 neither arrives more than 3 points less often nor crashes
  more than 3 points more often than version 4, alone or behind the filter.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import partial
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from .arena import ArenaEnv
from .arena_config import HUMAN_MATCH, MAX_ROBOTS, ArenaConfig, ArenaRandomization
from .compare import paired, wilson
from .config import TICK, Outcome, seeds_for
from .field import REPO_ROOT, load_field
from .human_config import game
from .route_eval import (
    BUCKETS,
    VIA_PASSAGE,
    _bucket,
    median_ci,
    p90,
    references,
    traffic_delay,
)
from .shield_eval import make

SPLIT = "held_out_v5"
V5 = REPO_ROOT / "runs" / "learned_driving" / "v5"
DRIVERS = ("v5", "v4", "v3", "planner")
DELAYS_MS = (0, 100, 200)
PARTNER_HARD_MPS = 1.0
DASH_FIRST_SEED = 5_000_000
DASH_GAMES = ("2026", "2025")
TOLERANCE = 0.03
LAYER_S = 0.1
V4_WORLD = {"passages": False, "field_zones": False}


def config(name: str, *, delay_ms: int | None = None, **kw) -> ArenaConfig:
    rand = ArenaRandomization()
    if delay_ms is not None:
        ticks = round(delay_ms / 1000 / TICK)
        rand = replace(rand, command_delay=(ticks, ticks), command_jitter=(0, 0))
    g = game(name)
    return ArenaConfig(field_path=g.field_path, human_game=name, human_defended=0.5,
                       human_parked=0.1, randomization=rand, **kw)  # fmt: skip


def conditions(n: int) -> dict[str, dict]:
    """name: game, config, trips, seed offset, drivers, and whether traffic times are worked out."""
    every = [*DRIVERS]
    learned = [d for d in DRIVERS if d != "planner"]
    out = {
        "2026_human": dict(game="2026", config=config("2026"), n=2 * n, at=0, drivers=every,
                           traffic=True),
        "2026_trench": dict(game="2026", config=config("2026", trench_targets=1.0), n=n,
                            at=2 * n, drivers=every),
        "2026_moving": dict(game="2026", config=config("2026", moving_start=1.0), n=n,
                            at=3 * n, drivers=learned),
        "2025_human": dict(game="2025", config=config("2025"), n=2 * n, at=0, drivers=every,
                           traffic=True),
    }  # fmt: skip
    for g in ("2024", "2023", "2022"):
        out[f"{g}_human"] = dict(game=g, config=config(g), n=n, at=0, drivers=learned)
    for g in ("2026", "2025"):
        for ms in DELAYS_MS:
            out[f"{g}_delay{ms}"] = dict(game=g, config=config(g, delay_ms=ms), n=n // 2,
                                         at=4 * n, drivers=learned)  # fmt: skip
    out["2026_v4world"] = dict(game="2026", config=config("2026", **V4_WORLD), n=n, at=5 * n,
                               drivers=["v5", "v4"])  # fmt: skip
    return out


def play(controller: str, game_name: str, cfg: ArenaConfig, seeds: np.ndarray, threads: int):
    """Trips as `arena_eval.run_worlds` plays them, with every robot's position at each decision
    and each trip's seconds in `BUCKETS`."""
    env = ArenaEnv(len(seeds), cfg, split=SPLIT, autoreset=False, threads=threads)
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
        _bucket(F, c, o, np.flatnonzero(active), buckets, cfg.decision_dt)
        obs, *_ = env.step(actions)
        track.append(np.stack((env.state["x"], env.state["y"]), -1).copy())
        active = env.state["outcome"] == 0
    return env.records(), c, np.stack(track, 1), env.state["half"].copy(), buckets


def _delay_chunk(args):
    F, e, track, halves, dt = args
    return traffic_delay(F, e, track, halves, dt)


def traffic(F, e, track, halves, workers: int) -> np.ndarray:
    chunks = np.array_split(np.arange(len(e)), workers * 4)
    tasks = [(F, e[c], track[c], halves[c], TICK * 4) for c in chunks if len(c)]
    with ProcessPoolExecutor(workers, get_context("spawn")) as pool:
        return np.concatenate(list(pool.map(_delay_chunk, tasks)))


def share(mask: np.ndarray) -> list[float]:
    n = len(mask)
    p = float(mask.mean()) if n else math.nan
    return [p, *wilson(p, n)] if n else [math.nan] * 3


def flags(e: np.ndarray) -> dict[str, np.ndarray]:
    out = e["outcome"]
    foul = (e["fouls"][:, 0] > 0) | (e["protected"][:, 0] > 0)
    partner = e["partner_own"][:, 0] > PARTNER_HARD_MPS
    structure = out == Outcome.HIT_STRUCTURE
    return {
        "reachable": e["path0"][:, 0] < 1e8,
        "arrived": out == Outcome.ARRIVED,
        "timed_out": out == Outcome.TIMED_OUT,
        "structure": structure,
        "foul": foul,
        "partner_hard": partner,
        "partner_any": e["partner_peak"][:, 0] > PARTNER_HARD_MPS,
        "crashed": structure | foul | partner,
        "trench": (e["via"][:, 0] & VIA_PASSAGE) > 0,
        "lane_touch": e["lane_hits"][:, 0] > 0,
        "touched": e["touches"][:, 0] > 0,
    }


def stats(e, c, best, delay, buckets) -> dict:
    f = flags(e)
    reach = f["reachable"]
    t = e["tick"] * TICK
    done = f["arrived"] & reach
    ratio = t[done] / np.maximum(best[done], 1e-3)
    r = {
        "episodes": len(e),
        "reachable": share(reach),
        "arrived": share(f["arrived"][reach]),
        **{k: share(f[k]) for k in ("timed_out", "structure", "foul", "partner_hard",
                                    "partner_any", "crashed", "touched", "trench")},
        "trench_touch": share(f["lane_touch"][f["trench"]]),
        "time_median": median_ci(t[done]),
        "best_median": float(np.median(best[done])) if done.any() else math.nan,
        "ratio_median": median_ci(ratio),
        "ratio_p90": p90(ratio),
        "seconds_in": {k: float(buckets[done, i].mean()) if done.any() else math.nan
                       for i, k in enumerate(BUCKETS)},
    }  # fmt: skip
    if delay is not None:
        busy = best + np.nan_to_num(delay, nan=0.0)
        rt = t[done] / np.maximum(busy[done], 1e-3)
        r["ratio_traffic_median"] = median_ci(rt)
        r["ratio_traffic_p90"] = p90(rt)
    if getattr(c, "counts", None) is not None:
        total = c.counts.sum()
        stepped = c.counts[:, 1:].sum(1)
        r["intervened"] = float(stepped.sum() / max(total, 1))
        r["gave_up"] = float(c.gave_up.mean())
    return r


def layer_effect(plain: np.ndarray, shielded: np.ndarray) -> dict:
    """What the filter changes on the same seeds: time on trips both arrived (median and mean
    of the paired difference), and timeouts it adds and removes."""
    a, b = flags(plain), flags(shielded)
    both = a["arrived"] & b["arrived"]
    d = (shielded["tick"][both] - plain["tick"][both]) * TICK
    out = {
        "both_arrived": int(both.sum()),
        "time_added_median": median_ci(d),
        "time_added_mean": paired(shielded["tick"][both] * TICK, plain["tick"][both] * TICK),
        "timeouts_added": int((b["timed_out"] & ~a["timed_out"]).sum()),
        "timeouts_removed": int((a["timed_out"] & ~b["timed_out"]).sum()),
    }
    for k in ("arrived", "structure", "crashed"):
        out[k] = paired(b[k], a[k])
    return out


def run_arena(
    drivers: list[str], n: int, threads: int, workers: int, results: dict, *,
    at: int = 0, guards: tuple[str, ...] = ("", "+shield"),
) -> None:  # fmt: skip
    """`at` moves every condition's seeds that far into the block, for seeds no run has seen."""
    for name, cond in conditions(n).items():
        g, cfg = cond["game"], cond["config"]
        F = load_field(cfg.field_path, **cfg.field_options).arrays
        first = at + cond["at"]
        seeds = seeds_for(SPLIT, HUMAN_MATCH, first + cond["n"])[first:]
        best, records = None, {}
        results.setdefault(name, {})
        for who in (d for d in cond["drivers"] if d in drivers):
            for guard in guards:
                key = who + guard
                started = time.perf_counter()
                e, c, track, halves, buckets = play(key, g, cfg, seeds, threads)
                if best is None:
                    best = references(F, e)
                delay = traffic(F, e, track, halves, workers) if cond.get("traffic") else None
                results[name][key] = stats(e, c, best, delay, buckets)
                records[key] = e
                s = results[name][key]
                print(f"{name:14s} {key:15s} arrived {100 * s['arrived'][0]:5.1f} structure "
                      f"{100 * s['structure'][0]:4.1f} crashed {100 * s['crashed'][0]:4.1f} "
                      f"timeout {100 * s['timed_out'][0]:4.1f} trench touch "
                      f"{100 * s['trench_touch'][0]:4.1f} ratio {s['ratio_median'][0]:.2f} "
                      f"({time.perf_counter() - started:.0f} s)", flush=True)  # fmt: skip
            for guard in guards:
                if guard and who in records and who + guard in records:
                    results[name][who + guard]["layer"] = layer_effect(
                        records[who], records[who + guard]
                    )
        yield name


def run_dash(drivers: list[str], trips: int, workers: int, results: dict) -> None:
    from .eval_2026 import engage
    from .shield_eval import DRIVERS as PATHS

    for g in DASH_GAMES:
        name = f"dash_{g}"
        results.setdefault(name, {})
        for who in (d for d in drivers if d in ("v5", "v4")):
            for shield in (False, True):
                key = who + ("+shield" if shield else "")
                started = time.perf_counter()
                tasks = [(g, PATHS[who], DASH_FIRST_SEED + k, False, shield)
                         for k in range(trips)]  # fmt: skip
                with ProcessPoolExecutor(workers, get_context("spawn")) as pool:
                    out = list(pool.map(engage, tasks, chunksize=4))
                v = np.array([t["verdict"] for t in out])
                fouled = np.array([t["fouled"] for t in out])
                hard = np.array([t["partner_own"] for t in out]) > PARTNER_HARD_MPS
                row = {"episodes": len(v)}
                for k, hit in (("arrived", v == 1), ("structure", v == 2), ("timed_out", v == 5),
                               ("foul", fouled), ("partner_hard", hard),
                               ("crashed", (v == 2) | fouled | hard)):  # fmt: skip
                    row[k] = share(hit)
                results[name][key] = row
                print(f"{name} {key}: arrived {100 * row['arrived'][0]:.1f}% structure "
                      f"{100 * row['structure'][0]:.1f}% crashed {100 * row['crashed'][0]:.1f}% "
                      f"({time.perf_counter() - started:.0f} s)", flush=True)  # fmt: skip
        yield name


def verdict(results: dict) -> dict:
    """The pass rule of the plan above."""
    failures = []
    main = results.get("2026_human", {})
    v5, v3 = main.get("v5+shield"), main.get("v3+shield")
    if v5 is None or v3 is None:
        return {"pass": None, "failures": ["2026_human not measured"]}
    if v5["arrived"][0] < 0.97:
        failures.append(f"2026: arrived {100 * v5['arrived'][0]:.1f}% of reachable targets")
    if v5["structure"][0] > 0.005:
        failures.append(f"2026: structure crashes {100 * v5['structure'][0]:.2f}%")
    if not v5["trench_touch"][2] < v3["trench_touch"][1]:
        failures.append("2026: trench touches not clearly below version 3 behind the filter")
    layer = v5.get("layer", {})
    if layer and layer["time_added_median"][0] > LAYER_S:
        failures.append(f"2026: the filter adds {layer['time_added_median'][0]:.2f} s median")
    if layer and layer["timeouts_added"] > layer["timeouts_removed"]:
        failures.append(f"2026: the filter adds {layer['timeouts_added']} timeouts, removes "
                        f"{layer['timeouts_removed']}")  # fmt: skip
    if not v5["ratio_median"][2] < v3["ratio_median"][1]:
        failures.append("2026: time ratio not clearly below version 3 behind the filter")
    old = results.get("2025_human", {})
    for guard in ("", "+shield"):
        a, b = old.get(f"v5{guard}"), old.get(f"v4{guard}")
        if a is None or b is None:
            continue
        if a["arrived"][0] < b["arrived"][0] - TOLERANCE:
            failures.append(f"2025 v5{guard}: arrivals "
                            f"{100 * (a['arrived'][0] - b['arrived'][0]):+.1f} points")  # fmt: skip
        if a["crashed"][0] > b["crashed"][0] + TOLERANCE:
            failures.append(f"2025 v5{guard}: crashes "
                            f"{100 * (a['crashed'][0] - b['crashed'][0]):+.1f} points")  # fmt: skip
    return {"pass": not failures, "failures": failures}


def table(results: dict) -> str:
    def cell(v):
        return f"{100 * v[0]:.1f} [{100 * v[1]:.1f}, {100 * v[2]:.1f}]"

    def med(v):
        return f"{v[0]:.2f} [{v[1]:.2f}, {v[2]:.2f}]"

    rows = ["| condition | controller | n | arrived % (reachable) | timed out % | structure % | "
            "crashed % | likely foul % | partner hard by us / any % | trench touch % | "
            "median s | ratio median | ratio p90 | ratio w/ traffic | layer adds s (median) | "
            "layer timeouts +/- |",
            "|" + "---|" * 16]  # fmt: skip
    for cond, by in results.items():
        for who, s in by.items():
            if "reachable" not in s:
                continue
            layer = s.get("layer")
            traffic_cell = (f"{s['ratio_traffic_median'][0]:.2f}"
                            if "ratio_traffic_median" in s else "-")  # fmt: skip
            rows.append(
                f"| {cond} | {who} | {s['episodes']} | {cell(s['arrived'])} | "
                f"{cell(s['timed_out'])} | {cell(s['structure'])} | {cell(s['crashed'])} | "
                f"{100 * s['foul'][0]:.1f} | {100 * s['partner_hard'][0]:.1f} / "
                f"{100 * s['partner_any'][0]:.1f} | {cell(s['trench_touch'])} | "
                f"{med(s['time_median'])} | {med(s['ratio_median'])} | {s['ratio_p90']:.2f} | "
                f"{traffic_cell} | "
                + (f"{med(layer['time_added_median'])} | +{layer['timeouts_added']} / "
                   f"-{layer['timeouts_removed']} |" if layer else "- | - |")
            )  # fmt: skip
    dash = [(c, w, s) for c, by in results.items() for w, s in by.items() if c.startswith("dash")]
    if dash:
        rows += ["", "| dash sim | controller | n | arrived % | structure % | crashed % | "
                 "timed out % |", "|" + "---|" * 7]  # fmt: skip
        for c, w, s in dash:
            rows.append(f"| {c} | {w} | {s['episodes']} | {cell(s['arrived'])} | "
                        f"{cell(s['structure'])} | {cell(s['crashed'])} | "
                        f"{cell(s['timed_out'])} |")  # fmt: skip
    rows += ["", "Seconds of arrived trips by what was driving (2026_human):"]
    for who, s in results.get("2026_human", {}).items():
        rows.append(f"- {who}: " + ", ".join(f"{k} {v:.2f}" for k, v in s["seconds_in"].items())
                    + f"; best possible {s['best_median']:.2f} s median")  # fmt: skip
    return "\n".join(rows)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", type=Path, default=V5 / "eval")
    p.add_argument("--episodes", type=int, default=1000, help="base count per condition")
    p.add_argument("--trips", type=int, default=400, help="dash-sim trips per field and driver")
    p.add_argument("--threads", type=int, default=6)
    p.add_argument("--skip-arena", action="store_true")
    p.add_argument("--skip-dash", action="store_true")
    p.add_argument("--drivers", nargs="+", default=list(DRIVERS), choices=DRIVERS)
    p.add_argument("--at", type=int, default=0, help="seed offset into each condition's block")
    p.add_argument("--guards", nargs="+", default=["", "+shield"],
                   help="'' for the driver alone, '+shield', '+before' (the default filter)")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "results.json"
    results = json.loads(path.read_text()) if path.exists() else {}
    runs = []
    if not args.skip_arena:
        runs.append(partial(run_arena, args.drivers, args.episodes, args.threads, args.threads,
                            at=args.at, guards=tuple(args.guards)))  # fmt: skip
    if not args.skip_dash:
        runs.append(partial(run_dash, args.drivers, args.trips, args.threads))
    for run in runs:
        for _ in run(results=results):
            path.write_text(json.dumps(results, indent=1) + "\n")
    report = verdict(results)
    (args.out / "results.md").write_text(table(results) + f"\n\n{json.dumps(report)}\n")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
