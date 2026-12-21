"""Version 4 against version 3 and the planner, on seeds that no training or choice has seen.

    uv run python -m pwrdrive.learned_driving.eval_2026 --out runs/learned_driving/v4/eval

The plan, fixed before version 4 was trained:

- Seeds: the "held_out_v4" block for arena worlds (opened by nothing else, logged in the ledger),
  and dash-sim seeds from `DASH_FIRST_SEED` on, which nothing has played.
- Drivers: version 4, version 3 and the planner ("baseline"), on the same episodes.
- Arena conditions, among human-like robots as `dash_sim.measure` plays them (half the matches
  with a defender on the driver, a tenth of the others broken down): the 2026, 2025, 2024, 2023
  and 2022 fields with the simulator's noise-free sensing, 2026 and 2025 with training's sensor
  noise, 2026 and 2025 handed over under way (`ArenaConfig.moving_start`), version 2's scripted
  line-ups on 2025, and fixed command delays from 0 to 260 ms on 2026 and 2025.
- Crash, the primary measure: the robot hit a structure or the wall (the episode's verdict),
  drew a likely foul under the season's rules (a pin held too long, camping on a target,
  touching a robot in its protected zone), or touched an alliance partner at a closing speed
  above `PARTNER_HARD_MPS`. Other contact with opponents, defenders and partners is normal in
  FRC and is no crash; light (at most that speed) and hard partner contact are reported apart,
  and hard contact that our robot brought most of the speed to on its own.
  `structure` is the structure-or-wall part alone, which is what version 3 was measured by
  before.
- Per condition: crash, structure, arrival and timeout rates with 95% Wilson intervals, mean time
  to the target with a 95% interval, and needless contact (running into a parked robot or a
  teammate, or an opponent that was not defending; reported, never counted as a crash).
- Dash simulator, engaged from our human-like driver: a `SimWorld` driven by that driver for a
  seeded 8-40 s, then FSD to its first target until the first verdict, on 2026 and 2025. Crash,
  arrival and timeout rates, seconds from takeover to a crash, and consecutive-plan disagreement:
  the 3 s predicted path every 100 ms, two consecutive paths compared over their shared future,
  each made relative to where it puts the robot at the start of that future (own motion
  removed), RMS over that span; reported as the median and 90th percentile over FSD.
- MuJoCo: `mujoco_check` on its own held-out episodes, version 4 against version 3.
- Pass: on 2026 (noise-free, human-like robots) version 4 crashes at most half as often as
  version 3 with disjoint 95% intervals, and so in the dash-sim 2026 engagement; and in no other
  condition does version 4 arrive more than 3 points less often or crash more than 3 points more
  often than version 3 (command delays up to 200 ms; 260 ms is reported, not judged).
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

from .arena_config import HUMAN_MATCH, ArenaConfig, ArenaRandomization, Lineup
from .arena_eval import run_worlds, summarize
from .compare import wilson
from .config import TICK, Outcome, seeds_for
from .field import REPO_ROOT
from .human_config import game

SPLIT = "held_out_v4"
V4 = REPO_ROOT / "runs" / "learned_driving" / "v4"
DRIVERS = {
    "v4": str(V4 / "driver.npz"),
    "v3": str(REPO_ROOT / "runs" / "learned_driving" / "v3" / "driver.npz"),
    "planner": "baseline",
}
FIELDS = ("2026", "2025", "2024", "2023", "2022")
NOISY = ("2026", "2025")
DELAYS_MS = (0, 60, 120, 200, 260)
JUDGED_DELAY_MS = 200
SCRIPTED = (Lineup.EMPTY, Lineup.PARKED, Lineup.WANDER, Lineup.CROSSING, Lineup.BLOCKING,
            Lineup.MIXED, Lineup.DEFENDED)  # fmt: skip
DASH_FIRST_SEED = 4_000_000
DASH_GAMES = ("2026", "2025")
HUMAN_S = (8.0, 40.0)
PATH_TICKS = 5
TOLERANCE = 0.03
PARTNER_HARD_MPS = 1.0


def quiet(rand: ArenaRandomization) -> ArenaRandomization:
    return replace(rand, other_pos_sigma=(0.0, 0.0), other_vel_sigma=(0.0, 0.0),
                   dropout_start=(0.0, 0.0), command_jitter=(0, 0))  # fmt: skip


def match_config(name: str, *, noisy: bool = False, delay_ms: int | None = None, **kw):
    rand = ArenaRandomization() if noisy else quiet(ArenaRandomization())
    if delay_ms is not None:
        ticks = round(delay_ms / 1000 / TICK)
        rand = replace(rand, command_delay=(ticks, ticks), command_jitter=(0, 0))
    g = game(name)
    return ArenaConfig(field_path=g.field_path, human_game=name, human_defended=0.5,
                       human_parked=0.1, randomization=rand, **kw)  # fmt: skip


def stats(e: np.ndarray) -> dict:
    s = summarize(e)
    n = len(e)
    s["structure"] = s["crashed"]
    foul = (e["fouls"][:, 0] > 0) | (e["protected"][:, 0] > 0)
    partner = e["partner_peak"][:, 0]
    hard = partner > PARTNER_HARD_MPS
    s["crashed"] = float(((e["outcome"] == Outcome.HIT_STRUCTURE) | foul | hard).mean())
    s["partner_light"] = float(((partner > 0) & ~hard).mean())
    s["partner_hard"] = float(hard.mean())
    s["partner_hard_own"] = float((e["partner_own"][:, 0] > PARTNER_HARD_MPS).mean())
    keys = ("arrived", "crashed", "structure", "timed_out", "needless", "partner_light",
            "partner_hard", "partner_hard_own")  # fmt: skip
    out = {"episodes": n, **{k: s[k] for k in keys}}
    for k in keys:
        out[f"{k}_ci"] = wilson(s[k], n)
    t = e["tick"][e["outcome"] == Outcome.ARRIVED] * TICK
    out["time"] = float(t.mean()) if len(t) else math.nan
    half = 1.96 * float(t.std(ddof=1)) / math.sqrt(len(t)) if len(t) > 1 else math.nan
    out["time_ci"] = (out["time"] - half, out["time"] + half)
    return out


def arena_conditions(episodes: int) -> dict[str, tuple]:
    """name: (lineup, seed block offset, count, config)."""
    out = {}
    for name in FIELDS:
        n = 2 * episodes if name in ("2026", "2025") else episodes
        out[f"{name}_human"] = (HUMAN_MATCH, 0, n, match_config(name))
    for name in NOISY:
        out[f"{name}_noisy"] = (HUMAN_MATCH, 3 * episodes, episodes, match_config(name, noisy=True))
        out[f"{name}_moving"] = (HUMAN_MATCH, 5 * episodes, episodes,
                                 match_config(name, moving_start=1.0))  # fmt: skip
        for ms in DELAYS_MS:
            out[f"{name}_delay{ms}"] = (HUMAN_MATCH, 7 * episodes, episodes // 2,
                                        match_config(name, delay_ms=ms))  # fmt: skip
    for k in SCRIPTED:
        out[f"2025_{k.name.lower()}"] = (k, 0, episodes // 2, None)
    return out


def run_arena(drivers: dict[str, str], episodes: int, threads: int) -> dict:
    results: dict = {}
    for cond, (lineup, at, n, config) in arena_conditions(episodes).items():
        seeds = seeds_for(SPLIT, lineup, at + n)[at:]
        results[cond] = {}
        for who, path in drivers.items():
            started = time.perf_counter()
            e = run_worlds(path, lineup, seeds, split=SPLIT, config=config, threads=threads)
            results[cond][who] = stats(e)
            s = results[cond][who]
            print(f"{cond:18s} {who:8s} arrive {100 * s['arrived']:5.1f} crash "
                  f"{100 * s['crashed']:5.1f} timeout {100 * s['timed_out']:4.1f} "
                  f"({time.perf_counter() - started:.0f} s)", flush=True)  # fmt: skip
    return results


def rms_disagreement(old: np.ndarray, new: np.ndarray, shift_s: float, step_s: float) -> float:
    """RMS distance (m) between two consecutive predicted paths over their shared future, each
    taken relative to where it puts the robot `shift_s` after the older one began."""
    t_old = np.arange(len(old)) * step_s
    t_new = shift_s + np.arange(len(new)) * step_s
    shared = t_new <= t_old[-1] + 1e-9
    a = np.stack([np.interp(t_new[shared], t_old, old[:, k]) for k in (0, 1)], 1)
    a -= a[0]
    b = new[shared] - new[shared][0]
    return float(np.sqrt(np.mean(np.sum((a - b) ** 2, 1))))


def engage(task: tuple) -> dict:
    """One dash-sim trip: our human-like driver, then FSD from wherever it was until a verdict;
    `task` may end with whether the safety filter is on (the default)."""
    import numba

    from pwrdrive.dash_sim.world import Mode, SimWorld, Verdict

    numba.set_num_threads(1)

    game_name, driver, seed, plans, *shield = task
    rng = np.random.default_rng(seed)
    takeover = round(rng.uniform(*HUMAN_S) / TICK) * TICK
    world = SimWorld(game_name, driver, seed=seed, shield=bool(shield[0]) if shield else True)
    step_s = world.every * TICK
    out = {"seed": seed, "verdict": 0, "after_s": math.nan, "disagree": [], "fouled": False}
    fouls_before = 0
    last = None
    while True:
        if world.mode == Mode.HUMAN and world.now >= takeover - 1e-9:
            world.set_mode(Mode.FSD)
            fouls_before = int(world.w["fouls"][0] + world.w["protected"][0])
            world.state["partner_peak"][0, 0] = world.state["partner_own"][0, 0] = 0.0
        if plans and world.mode == Mode.FSD and int(world.w["tick"]) % PATH_TICKS == 0:
            xy = world.predict()
            if last is not None:
                out["disagree"].append(rms_disagreement(last, xy, PATH_TICKS * TICK, step_s))
            last = xy
        event = world.step()
        if event is not None and world.mode == Mode.FSD:
            names = {"crashed": Verdict.CRASHED, "arrived": Verdict.ARRIVED}
            out["verdict"] = int(names.get(event.kind, Verdict.TIMED_OUT))
            out["after_s"] = world.now - takeover
            out["fouled"] = int(world.w["fouls"][0] + world.w["protected"][0]) > fouls_before
            out["partner"] = float(world.w["partner_peak"][0])
            out["partner_own"] = float(world.w["partner_own"][0])
            return out


def run_dash(drivers: dict[str, str], trips: int, plan_trips: int, workers: int) -> dict:
    results: dict = {}
    for g in DASH_GAMES:
        results[f"dash_{g}"] = {}
        for who, path in drivers.items():
            if path == "baseline":
                continue
            started = time.perf_counter()
            tasks = [(g, path, DASH_FIRST_SEED + k, k < plan_trips) for k in range(trips)]
            with ProcessPoolExecutor(workers, get_context("spawn")) as pool:
                trips_out = list(pool.map(engage, tasks, chunksize=4))
            v = np.array([t["verdict"] for t in trips_out])
            fouled = np.array([t["fouled"] for t in trips_out])
            partner = np.array([t["partner"] for t in trips_out])
            hard = partner > PARTNER_HARD_MPS
            own = np.array([t["partner_own"] for t in trips_out]) > PARTNER_HARD_MPS
            n = len(v)
            row = {"episodes": n}
            flags = {"arrived": v == 1, "crashed": (v == 2) | fouled | hard, "structure": v == 2,
                     "timed_out": v == 5, "partner_light": (partner > 0) & ~hard,
                     "partner_hard": hard, "partner_hard_own": own}  # fmt: skip
            for name, hit in flags.items():
                p = float(hit.mean())
                row[name], row[f"{name}_ci"] = p, wilson(p, n)
            after = [t["after_s"] for t in trips_out if t["verdict"] == 2]
            row["crash_after_s"] = float(np.median(after)) if after else math.nan
            d = np.concatenate([np.asarray(t["disagree"]) for t in trips_out[:plan_trips]])
            row["disagree_median"] = float(np.median(d)) if len(d) else math.nan
            row["disagree_p90"] = float(np.percentile(d, 90)) if len(d) else math.nan
            row["disagree_n"] = len(d)
            results[f"dash_{g}"][who] = row
            print(f"dash {g} {who}: crash {100 * row['crashed']:.1f}% arrive "
                  f"{100 * row['arrived']:.1f}% disagreement median {row['disagree_median']:.3f} "
                  f"m p90 {row['disagree_p90']:.3f} m ({time.perf_counter() - started:.0f} s)",
                  flush=True)  # fmt: skip
    return results


def verdict(results: dict) -> dict:
    """The pass rule of the plan above."""
    failures = []
    a, b = results["2026_human"]["v4"], results["2026_human"]["v3"]
    big = a["crashed"] <= 0.5 * b["crashed"] and a["crashed_ci"][1] < b["crashed_ci"][0]
    if not big:
        failures.append("2026: crash rate not halved with disjoint intervals")
    if "dash_2026" in results:
        a, b = results["dash_2026"]["v4"], results["dash_2026"]["v3"]
        if not (a["crashed"] <= 0.5 * b["crashed"] and a["crashed_ci"][1] < b["crashed_ci"][0]):
            failures.append("dash-sim 2026: crash rate not halved with disjoint intervals")
    for cond, row in results.items():
        if cond in ("2026_human", "dash_2026") or "v4" not in row or "v3" not in row:
            continue
        if cond.startswith("mujoco"):
            continue
        if "delay" in cond and int(cond.split("delay")[1]) > JUDGED_DELAY_MS:
            continue
        a, b = row["v4"], row["v3"]
        if a["arrived"] < b["arrived"] - TOLERANCE:
            failures.append(f"{cond}: arrivals {100 * (a['arrived'] - b['arrived']):+.1f} points")
        if a["crashed"] > b["crashed"] + TOLERANCE:
            failures.append(f"{cond}: crashes {100 * (a['crashed'] - b['crashed']):+.1f} points")
    return {"pass": not failures, "failures": failures}


def table(results: dict) -> str:
    def cell(s, k):
        lo, hi = s[f"{k}_ci"]
        return f"{100 * s[k]:.1f} [{100 * lo:.1f}, {100 * hi:.1f}]"

    rows = ["| condition | driver | n | crashed % | structure % | arrived % | timed out % | time s "
            "| needless % | partner light / hard / hard by us % "
            "| plan disagreement m (median / p90) |",
            "|" + "---|" * 11]  # fmt: skip
    for cond, by in results.items():
        for who, s in by.items():
            if "crashed_ci" not in s:
                continue
            time_s = f"{s['time']:.2f}" if "time" in s else "-"
            needless = f"{100 * s['needless']:.1f}" if "needless" in s else "-"
            plans = (f"{s['disagree_median']:.3f} / {s['disagree_p90']:.3f}"
                     if "disagree_median" in s else "-")  # fmt: skip
            rows.append(f"| {cond} | {who} | {s['episodes']} | {cell(s, 'crashed')} | "
                        f"{cell(s, 'structure')} | {cell(s, 'arrived')} | "
                        f"{cell(s, 'timed_out')} | {time_s} | {needless} | "
                        f"{100 * s['partner_light']:.1f} / {100 * s['partner_hard']:.1f} / "
                        f"{100 * s['partner_hard_own']:.1f} "
                        f"| {plans} |")  # fmt: skip
    return "\n".join(rows)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", type=Path, default=V4 / "eval")
    p.add_argument("--episodes", type=int, default=1000, help="base count per arena condition")
    p.add_argument("--trips", type=int, default=400, help="dash-sim trips per field and driver")
    p.add_argument("--plan-trips", type=int, default=100, help="of them, with predicted paths")
    p.add_argument("--threads", type=int, default=6)
    p.add_argument("--skip-arena", action="store_true")
    p.add_argument("--skip-dash", action="store_true")
    p.add_argument("--drivers", nargs="+", default=tuple(DRIVERS), choices=tuple(DRIVERS))
    args = p.parse_args()
    drivers = {k: DRIVERS[k] for k in args.drivers}
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "results.json"
    results = json.loads(path.read_text()) if path.exists() else {}
    runs = []
    if not args.skip_arena:
        runs.append(partial(run_arena, drivers, args.episodes, args.threads))
    if not args.skip_dash:
        runs.append(partial(run_dash, drivers, args.trips, args.plan_trips, args.threads))
    for run in runs:
        for cond, by in run().items():
            results.setdefault(cond, {}).update(by)
        path.write_text(json.dumps(results, indent=1) + "\n")
    judged = "v4" in results.get("2026_human", {}) and "v3" in results.get("2026_human", {})
    report = verdict(results) if judged else {"pass": None, "failures": []}
    (args.out / "results.md").write_text(table(results) + f"\n\n{json.dumps(report)}\n")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
