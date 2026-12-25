"""Version 6 against version 5, both behind the light filter, on seeds that no training or choice
has seen.

    uv run python -m pwrdrive.learned_driving.eval_v6 --out runs/learned_driving/v6/eval

The plan, fixed before version 6 was trained:

- Seeds: the "held_out_v6" block (opened by nothing else, logged in the ledger). Every
  controller plays the same seeds in a condition, so every comparison is paired.
- World: as `eval_v5`: the 2026 field with the bumps closed to our robot and its trench lanes
  open, among human-like robots as `shield_eval` plays them (half the matches with a defender on
  our robot, a tenth of the others broken down), with training's sensing noise and command
  delays. Conditions: 2026 (4000 trips, the main one), 2026 with a robot standing in or at the
  mouth of the passage on the route wherever there is one (`lane_loiter`), 2026 with targets all
  in or past a trench, 2026 handed over under way, 2026 and 2025 with a fixed command delay of
  200 ms, 2025 (2000 trips) and 2022-2024.
- Controllers: version 6 and version 5 behind the light filter (`+shield`, `shield.LIGHT` for
  both), and on 2026 and 2025 each alone too, for what the filter changes.
- Per trip as `eval_v5`: arrival at a reachable target, timeout, structure crash, trench-leg or
  wall touch on a trip through a trench, likely foul, hard partner contact (ours), and on arrival
  the time over the best possible alone on the route (`route_eval.best_time`).
- Paired against version 5 behind the filter: the difference in arrival over reachable trips
  (mean of per-trip differences, normal 95% interval), the counts of structure crashes and hard
  partner contacts on the same seeds, and the difference of the median time ratios over each
  one's arrived trips, with a 95% interval from 2000 bootstrap resamples of the seeds.
- Pass, on 2026 behind the filter: version 6 arrives at at least 97.5% of reachable targets and
  more often than version 5 (the paired interval above 0); structure crashes on at most 0.1% of
  trips and no more of them than version 5; the filter adds no timeouts net of those it removes
  and less than 0.1 s to the median trip; the median time ratio is below version 5's (the
  bootstrap interval of the difference below 0; the target is 1.7 or less, reported); trench-leg
  touches on at most 1.2% of trench trips; no more hard partner contacts than version 5; and on
  2025 behind the filter, arrival no more than 0.3 points below version 5's. Arrival with 200 ms
  of delay is reported, not judged.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from .arena import ArenaEnv
from .arena_config import HUMAN_MATCH, MAX_ROBOTS
from .compare import paired
from .config import TICK, seeds_for
from .eval_v5 import config, flags, layer_effect, stats
from .field import REPO_ROOT, load_field
from .route_eval import BUCKETS, _bucket, references
from .shield_eval import make

SPLIT = "held_out_v6"
V6 = REPO_ROOT / "runs" / "learned_driving" / "v6"
ARRIVAL_MIN = 0.975
STRUCTURE_MAX = 0.001
LAYER_S = 0.1
RATIO_TARGET = 1.7
TRENCH_TOUCH_MAX = 0.012
OLD_FIELD_TOLERANCE = 0.003
BOOTSTRAP = 2000
GUARDED = ("v6+shield", "v5+shield")
EVERY = ("v6", "v6+shield", "v5", "v5+shield")


def conditions(n: int) -> dict[str, dict]:
    """name: game, config, trips, seed offset, controllers."""
    out = {
        "2026_human": dict(game="2026", config=config("2026"), n=4 * n, at=0, who=EVERY),
        "2026_held": dict(game="2026", config=config("2026", lane_loiter=1.0), n=n, at=4 * n,
                          who=GUARDED),
        "2026_trench": dict(game="2026", config=config("2026", trench_targets=1.0), n=n,
                            at=5 * n, who=GUARDED),
        "2026_moving": dict(game="2026", config=config("2026", moving_start=1.0), n=n, at=6 * n,
                            who=GUARDED),
        "2026_delay200": dict(game="2026", config=config("2026", delay_ms=200), n=n, at=7 * n,
                              who=GUARDED),
        "2025_human": dict(game="2025", config=config("2025"), n=2 * n, at=0, who=EVERY),
        "2025_delay200": dict(game="2025", config=config("2025", delay_ms=200), n=n, at=2 * n,
                              who=GUARDED),
    }  # fmt: skip
    for g in ("2024", "2023", "2022"):
        out[f"{g}_human"] = dict(game=g, config=config(g), n=n // 2, at=0, who=GUARDED)
    return out


def play(controller: str, game_name: str, cfg, seeds: np.ndarray, threads: int):
    env = ArenaEnv(len(seeds), cfg, split=SPLIT, autoreset=False, threads=threads)
    c = make(controller, None, game_name)(env.spec)
    obs = env.reset(seeds=seeds, lineups=HUMAN_MATCH)
    n = len(seeds)
    actions = np.zeros((n, MAX_ROBOTS, 3), np.float32)
    active = np.ones(n, bool)
    buckets = np.zeros((n, len(BUCKETS)))
    F = env.field.arrays
    while active.any():
        o = obs[:, 0]
        actions[:, 0] = c.act(o, active)
        _bucket(F, c, o, np.flatnonzero(active), buckets, cfg.decision_dt)
        obs, *_ = env.step(actions)
        active = env.state["outcome"] == 0
    return env.records(), c, buckets


def ratios(e: np.ndarray, best: np.ndarray) -> np.ndarray:
    """Time over the best possible per trip, NaN where it did not arrive at a reachable target."""
    f = flags(e)
    done = f["arrived"] & f["reachable"]
    return np.where(done, e["tick"] * TICK / np.maximum(best, 1e-3), np.nan)


def versus(new: np.ndarray, old: np.ndarray, best: np.ndarray, seed: int = 0) -> dict:
    """Version 6 against version 5 on the same seeds."""
    a, b = flags(new), flags(old)
    reach = a["reachable"]
    out = {"arrived": paired(a["arrived"][reach], b["arrived"][reach])}
    for k in ("structure", "partner_hard", "crashed", "timed_out"):
        out[k] = {"new": int(a[k].sum()), "old": int(b[k].sum()), **paired(a[k], b[k])}
    ra, rb = ratios(new, best), ratios(old, best)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(ra), (BOOTSTRAP, len(ra)))
    diff = np.nanmedian(ra[draws], 1) - np.nanmedian(rb[draws], 1)
    out["ratio_median"] = {
        "new": float(np.nanmedian(ra)), "old": float(np.nanmedian(rb)),
        "diff": float(np.nanmedian(ra) - np.nanmedian(rb)),
        "lo": float(np.quantile(diff, 0.025)), "hi": float(np.quantile(diff, 0.975)),
    }  # fmt: skip
    both = np.isfinite(ra) & np.isfinite(rb)
    out["time_both_arrived"] = paired(new["tick"][both] * TICK, old["tick"][both] * TICK)
    return out


def run(n: int, threads: int, results: dict, only: set[str] | None):
    for name, cond in conditions(n).items():
        if only and name not in only:
            continue
        g, cfg = cond["game"], cond["config"]
        F = load_field(cfg.field_path, **cfg.field_options).arrays
        seeds = seeds_for(SPLIT, HUMAN_MATCH, cond["at"] + cond["n"])[cond["at"] :]
        best, records = None, {}
        results[name] = {}
        for who in cond["who"]:
            started = time.perf_counter()
            e, c, buckets = play(who, g, cfg, seeds, threads)
            if best is None:
                best = references(F, e)
            results[name][who] = s = stats(e, c, best, None, buckets)
            records[who] = e
            print(f"{name:14s} {who:10s} arrived {100 * s['arrived'][0]:5.2f} structure "
                  f"{100 * s['structure'][0]:4.2f} crashed {100 * s['crashed'][0]:4.2f} timeout "
                  f"{100 * s['timed_out'][0]:4.2f} trench touch {100 * s['trench_touch'][0]:4.2f} "
                  f"ratio {s['ratio_median'][0]:.3f} "
                  f"({time.perf_counter() - started:.0f} s)", flush=True)  # fmt: skip
        for who in ("v6", "v5"):
            if who in records and who + "+shield" in records:
                results[name][who + "+shield"]["layer"] = layer_effect(
                    records[who], records[who + "+shield"]
                )
        if all(k in records for k in GUARDED):
            results[name]["versus"] = versus(records[GUARDED[0]], records[GUARDED[1]], best)
        yield name


def verdict(results: dict) -> dict:
    """The pass rule of the plan above."""
    failures, notes = [], []
    main = results.get("2026_human", {})
    new, vs = main.get("v6+shield"), main.get("versus")
    if new is None or vs is None:
        return {"pass": None, "failures": ["2026_human not measured"], "notes": []}
    if new["arrived"][0] < ARRIVAL_MIN:
        failures.append(f"2026: arrived {100 * new['arrived'][0]:.2f}% of reachable targets")
    if not vs["arrived"]["lo"] > 0.0:
        a = vs["arrived"]
        failures.append(
            f"2026: arrival {100 * a['diff']:+.2f} points against version 5 "
            f"[{100 * a['lo']:+.2f}, {100 * a['hi']:+.2f}], not clearly above"
        )
    if new["structure"][0] > STRUCTURE_MAX:
        failures.append(f"2026: structure crashes {100 * new['structure'][0]:.2f}%")
    if vs["structure"]["new"] > vs["structure"]["old"]:
        failures.append(f"2026: {vs['structure']['new']} structure crashes against version 5's "
                        f"{vs['structure']['old']}")  # fmt: skip
    layer = new.get("layer")
    if layer is None:
        failures.append("2026: the filter's effect not measured")
    else:
        if layer["timeouts_added"] > layer["timeouts_removed"]:
            failures.append(f"2026: the filter adds {layer['timeouts_added']} timeouts, removes "
                            f"{layer['timeouts_removed']}")  # fmt: skip
        if not layer["time_added_median"][0] < LAYER_S:
            failures.append(f"2026: the filter adds {layer['time_added_median'][0]:.2f} s median")
    r = vs["ratio_median"]
    if not r["hi"] < 0.0:
        failures.append(f"2026: median time ratio {r['new']:.3f} against version 5's "
                        f"{r['old']:.3f}, difference [{r['lo']:+.3f}, {r['hi']:+.3f}] not clearly "
                        "below")  # fmt: skip
    notes.append(f"2026 median time ratio {r['new']:.3f}: target {RATIO_TARGET} "
                 + ("met" if r["new"] <= RATIO_TARGET else "not met"))  # fmt: skip
    if new["trench_touch"][0] > TRENCH_TOUCH_MAX:
        failures.append(f"2026: trench-leg touches on {100 * new['trench_touch'][0]:.2f}% of "
                        "trench trips")  # fmt: skip
    if vs["partner_hard"]["new"] > vs["partner_hard"]["old"]:
        failures.append(f"2026: {vs['partner_hard']['new']} hard partner contacts against version "
                        f"5's {vs['partner_hard']['old']}")  # fmt: skip
    old = results.get("2025_human", {})
    a, b = old.get("v6+shield"), old.get("v5+shield")
    if a is None or b is None:
        failures.append("2025_human not measured")
    elif a["arrived"][0] < b["arrived"][0] - OLD_FIELD_TOLERANCE:
        failures.append(f"2025: arrival {100 * (a['arrived'][0] - b['arrived'][0]):+.2f} points "
                        "against version 5")  # fmt: skip
    for cond in ("2026_delay200", "2025_delay200"):
        by = results.get(cond, {})
        if all(k in by for k in GUARDED):
            notes.append(f"{cond}: arrived {100 * by['v6+shield']['arrived'][0]:.2f}% against "
                         f"version 5's {100 * by['v5+shield']['arrived'][0]:.2f}%")  # fmt: skip
    return {"pass": not failures, "failures": failures, "notes": notes}


def table(results: dict) -> str:
    def cell(v):
        return f"{100 * v[0]:.2f} [{100 * v[1]:.2f}, {100 * v[2]:.2f}]"

    def med(v):
        return f"{v[0]:.3f} [{v[1]:.3f}, {v[2]:.3f}]"

    rows = ["| condition | controller | n | arrived % (reachable) | timed out % | structure % | "
            "crashed % | likely foul % | partner hard by us % | trench touch % | median s | "
            "ratio median | ratio p90 | layer adds s (median) | layer timeouts +/- |",
            "|" + "---|" * 15]  # fmt: skip
    for cond, by in results.items():
        for who, s in by.items():
            if "reachable" not in s:
                continue
            layer = s.get("layer")
            rows.append(
                f"| {cond} | {who} | {s['episodes']} | {cell(s['arrived'])} | "
                f"{cell(s['timed_out'])} | {cell(s['structure'])} | {cell(s['crashed'])} | "
                f"{100 * s['foul'][0]:.2f} | {100 * s['partner_hard'][0]:.2f} | "
                f"{cell(s['trench_touch'])} | {med(s['time_median'])} | "
                f"{med(s['ratio_median'])} | {s['ratio_p90']:.2f} | "
                + (f"{med(layer['time_added_median'])} | +{layer['timeouts_added']} / "
                   f"-{layer['timeouts_removed']} |" if layer else "- | - |")
            )  # fmt: skip
    rows += ["", "| condition | arrival, v6 - v5 (points) | structure crashes v6 / v5 | "
             "hard partner v6 / v5 | median ratio v6 / v5, difference | time on trips both "
             "arrived, v6 - v5 s |", "|" + "---|" * 6]  # fmt: skip
    for cond, by in results.items():
        v = by.get("versus")
        if v is None:
            continue
        a, r, t = v["arrived"], v["ratio_median"], v["time_both_arrived"]
        rows.append(
            f"| {cond} | {100 * a['diff']:+.2f} [{100 * a['lo']:+.2f}, {100 * a['hi']:+.2f}] | "
            f"{v['structure']['new']} / {v['structure']['old']} | "
            f"{v['partner_hard']['new']} / {v['partner_hard']['old']} | "
            f"{r['new']:.3f} / {r['old']:.3f}, {r['diff']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}] | "
            f"{t['diff']:+.2f} [{t['lo']:+.2f}, {t['hi']:+.2f}] |"
        )  # fmt: skip
    rows += ["", "Seconds of arrived trips by what was driving (2026_human):"]
    for who, s in results.get("2026_human", {}).items():
        if "seconds_in" in s:
            rows.append(f"- {who}: " + ", ".join(f"{k} {v:.2f}" for k, v in s["seconds_in"].items())
                        + f"; best possible {s['best_median']:.2f} s median")  # fmt: skip
    return "\n".join(rows)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", type=Path, default=V6 / "eval")
    p.add_argument("--episodes", type=int, default=1000, help="base count per condition")
    p.add_argument("--threads", type=int, default=6)
    p.add_argument("--only", nargs="*", help="conditions to (re)measure; the rest are kept")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "results.json"
    results = json.loads(path.read_text()) if path.exists() else {}
    for _ in run(args.episodes, args.threads, results, set(args.only or ())):
        path.write_text(json.dumps(results, indent=1) + "\n")
    report = verdict(results)
    (args.out / "results.md").write_text(table(results) + f"\n\n{json.dumps(report, indent=1)}\n")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
