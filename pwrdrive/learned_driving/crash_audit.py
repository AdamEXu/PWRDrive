"""Structure crashes of a driver behind its safety filter: plays the driver alone and behind the
filter on the same seeds, counts what the filter costs against the driver alone, and replays
every crash to find why the filter let it through.

    uv run python -m pwrdrive.learned_driving.crash_audit --game 2026 --episodes 8000
    uv run python -m pwrdrive.learned_driving.crash_audit --game 2025 --episodes 6000
    uv run python -m pwrdrive.learned_driving.crash_audit --base light --set latency_s=0.2

Matches and seeds are `miss_audit`'s: `eval_v5`'s world on the "validation" block from
`--first-seed` on. A trip is played alone again to replay it, which takes the same decisions.

Why a crash got through: at the last decision before the crash at which the filter passed a
command as safe, its check is redone with one thing of the robot's at a time as it truly was
(`TRUTHS`): its command delay (the longest any command of it could take), its drive time
constant, steering rate, tire grip, the rest of its plant, and its wheel angles, which the
filter only estimates. Those that alone turn the check into a failure are the cause; when none
does but all together do, the cause is the combination.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import fields, replace
from pathlib import Path

import numpy as np

from .arena import ArenaEnv
from .arena_config import HUMAN_MATCH, MAX_ROBOTS
from .baseline import _square_to_disc
from .compare import wilson
from .config import TICK, EnvConfig, Outcome, seeds_for
from .eval_v5 import config as eval_config
from .eval_v5 import flags, layer_effect
from .field import REPO_ROOT
from .geometry import njit
from .human_config import game
from .kernel import OBS_VEL, VEL_SCALE
from .miss_audit import FIRST_SEED, SPLIT
from .shield import (
    HISTORY,
    LEAD_AZ,
    LEAD_SIZE,
    LIGHT,
    MAX_NEAR,
    N_GUESSES,
    N_LEADS,
    NONE,
    ShieldConfig,
    _body,
    _gap,
    _lead,
    _near,
    _params,
    _sent,
    _slack_at,
    _turns_square,
    _update_wheels,
)
from .shield_eval import make

OUT = REPO_ROOT / "runs" / "learned_driving" / "v5" / "crashes"
LIGHT_BEFORE = replace(LIGHT, latency_s=0.2, substeps=1, track_wheels=False,
                       short_latency_s=0.0)  # fmt: skip
PRESETS = {"default": ShieldConfig(), "light": LIGHT, "light_before": LIGHT_BEFORE}
TRUTHS = ("delay", "drive tau", "steering", "grip", "rest of plant", "wheel angles")
LOOK_BACK_S = 1.5
REPLAY_ROWS = 4  # fewer rows take the filter's serial loop, whose rounding can differ from the
# parallel one the trips were played with


def overrides(items: list[str]) -> dict:
    out = {}
    types = {f.name: f.type for f in fields(ShieldConfig)}
    for item in items:
        k, _, v = item.partition("=")
        if k not in types:
            raise SystemExit(f"no ShieldConfig field {k!r}")
        if types[k] in (bool, "bool"):
            out[k] = v.lower() in ("1", "true", "yes")
        else:
            out[k] = int(v) if types[k] in (int, "int") else float(v)
    return out


def play(controller: str, game_name: str, seeds, threads: int, shield: ShieldConfig | None,
         trace: bool = False, crash_speed: float | None = None):  # fmt: skip
    """Records of every trip; with `trace`, also each trip's decisions: what the filter was
    shown and did, and the robot's true wheel angles, plant and delays."""
    cfg = eval_config(game_name)
    if crash_speed is not None:
        cfg = replace(cfg, crash_speed=crash_speed)
    env = ArenaEnv(len(seeds), cfg, split=SPLIT, autoreset=False, threads=threads)
    c = make(controller, shield, game_name)(env.spec)
    obs = env.reset(seeds=seeds, lineups=HUMAN_MATCH)
    S = env.state
    n = len(seeds)
    actions = np.zeros((n, MAX_ROBOTS, 3), np.float32)
    active = np.ones(n, bool)
    steps = [[] for _ in range(n)] if trace else None
    stepped = np.zeros(n, np.int64)
    while active.any():
        o = obs[:, 0].copy()
        before = c.shield.states.copy() if trace and len(c.shield.states) == n else None
        actions[:, 0] = c.act(obs[:, 0], active)
        rows = np.flatnonzero(active)
        if hasattr(c, "shield"):
            stepped[rows] += c.shield.states["kind"][rows] != NONE
        if trace:
            for i in rows:
                steps[i].append({"o": o[i], "out": actions[i, 0].copy(),
                                 "before": None if before is None else before[i].copy(),
                                 "after": c.shield.states[i].copy(), "az": S["az"][i, 0].copy(),
                                 "tick": int(S["tick"][i] - S["t0"][i, 0])})  # fmt: skip
        obs, *_ = env.step(actions)
        active = S["outcome"] == 0
    world = {"plant": S["plant"][:, 0].copy(), "delay": S["delay"][:, 0].copy(),
             "jitter": S["jitter"][:, 0].copy(), "stepped": stepped}  # fmt: skip
    return env.records(), world, steps, env.field.arrays


def plain(game_name: str, first: int, seeds, threads: int, out: Path) -> np.ndarray:
    path = out / f"plain_{game_name}_{first}_{len(seeds)}.npy"
    if path.exists():
        return np.load(path)
    e, *_ = play("v5", game_name, seeds, threads, None)
    out.mkdir(parents=True, exist_ok=True)
    np.save(path, e)
    return e


def share(mask: np.ndarray) -> list[float]:
    n = len(mask)
    p = float(mask.mean()) if n else math.nan
    return [p, *wilson(p, n)] if n else [math.nan] * 3


def summary(e: np.ndarray, base: np.ndarray, stepped: np.ndarray) -> dict:
    f = flags(e)
    reach = f["reachable"]
    layer = layer_effect(base, e)
    return {
        "trips": len(e),
        "arrived": share(f["arrived"][reach]),
        "structure": share(f["structure"]),
        "structure_n": int(f["structure"].sum()),
        "timed_out": share(f["timed_out"]),
        "trench_touch": share(f["lane_touch"][f["trench"]]),
        "time_added_median": layer["time_added_median"],
        "time_added_mean": layer["time_added_mean"],
        "timeouts_added": layer["timeouts_added"],
        "timeouts_removed": layer["timeouts_removed"],
        "plain_arrived": share(flags(base)["arrived"][flags(base)["reachable"]]),
        "plain_structure_n": int(flags(base)["structure"].sum()),
        "decisions_stepped_in": float(stepped.sum() / max((e["tick"] / 4).sum(), 1)),
    }


@njit
def _slacks(F, P, o, st, cmd, true_az, out):
    """The filter's check of normalized command `cmd` as `shield_one` makes it for structures
    alone, from filter state `st` before the decision: the least room under each delay and
    wheel guess into `out` (N_LEADS,), NaN where not tried. With `true_az` finite, the wheel angles
    are those and known."""
    b = _body(F, o)
    hist = np.empty((HISTORY, 3))
    _sent(P, o, b, hist)
    others = np.empty((MAX_ROBOTS, 6))
    gaps0 = np.zeros(MAX_ROBOTS)
    near = np.empty(MAX_NEAR, np.int64)
    n_near = _near(F, P, b, near)
    work = np.empty((5, 4))
    guesses = np.empty((N_GUESSES, 4))
    _update_wheels(P, b, hist, st, work, guesses, True)
    c = np.empty(3)
    c[0], c[1], c[2] = cmd[0] * b.vmax, cmd[1] * b.vmax, cmd[2] * P.max_omega
    use = np.arange(st.guesses)
    if P.track_wheels and _turns_square(P, b, hist, c, guesses[0]):
        use = np.concatenate((use, np.arange(N_GUESSES - 2, N_GUESSES)))
    if np.isfinite(true_az[0]):
        guesses[0] = true_az
        use = np.zeros(1, np.int64)
    gap0 = _gap(F, b.x, b.y, b.yaw, b.half, near, n_near, others, 0, b.x, b.y)
    out[:] = np.nan
    for li in range(2):
        latency = P.latency_min_s if li == 0 else P.latency_s
        for k in range(len(use)):
            row = np.full(LEAD_SIZE, -1.0)
            row[LEAD_AZ:LEAD_AZ + 4] = guesses[use[k]]
            _lead(P, b, hist, work, latency, row)
            out[N_GUESSES * li + k] = _slack_at(F, P, b, c, row, near, n_near, others, 0, gaps0, gap0,
                                        work, -1e9, latency)  # fmt: skip
    return gap0


def _check(F, P, step, true_az=None) -> float:
    st = np.array([step["before"]])[0]
    out = np.empty(N_LEADS)
    az = np.full(4, np.nan) if true_az is None else np.asarray(true_az, float)
    _slacks(F, P, step["o"].astype(np.float64), st, step["out"].astype(np.float64), az, out)
    return float(np.nanmin(out))


def why(F, P, steps: list, plant: np.ndarray, delay: int, jitter: int, crash_tick: int,
        dt: float) -> dict:  # fmt: skip
    """Why the filter let the crash of one traced trip through: the check of the last command it
    passed that could reach the robot before the crash."""
    n = len(steps)
    end = crash_tick * TICK
    speeds = [math.hypot(s["o"][OBS_VEL], s["o"][OBS_VEL + 1]) * VEL_SCALE for s in steps]
    first = next((k for k in range(n) if steps[k]["after"]["kind"] != NONE
                  and steps[k]["tick"] * TICK >= end - LOOK_BACK_S), None)  # fmt: skip
    passed = [k for k in range(n) if steps[k]["before"] is not None
              and steps[k]["after"]["unsafe"] == 0
              and steps[k]["tick"] + delay < crash_tick]  # fmt: skip
    row = {"decisions": n, "speed_end": speeds[-1],
           "delay_ms": 1000 * TICK * delay, "jitter_ms": 1000 * TICK * jitter,
           "first_step_in_s": None if first is None else end - steps[first]["tick"] * TICK}
    if not passed:
        row["cause"] = "nothing passed"
        return row
    k = passed[-1]
    row["decisive_s"] = end - steps[k]["tick"] * TICK
    row["gap_at_decisive"] = float(steps[k]["after"]["gap"])
    row["speed_at_decisive"] = speeds[k]
    row["unsafe_after"] = int(sum(s["after"]["unsafe"] for s in steps[k + 1:]))
    row["kind_at_decisive"] = int(steps[k]["after"]["kind"])
    row["planner_driving"] = bool(steps[k]["after"]["escalated"] > 0.0)
    lat = P._replace(latency_s=max(TICK * (delay + jitter), P.latency_s),
                     latency_min_s=min(TICK * delay, P.latency_min_s))  # fmt: skip
    true = {
        "delay": lat,
        "drive tau": P._replace(plant=np.r_[plant[0], P.plant[1:]]),
        "steering": P._replace(plant=np.r_[P.plant[:4], plant[4], P.plant[5:]]),
        "grip": P._replace(plant=np.r_[P.plant[:5], plant[5], P.plant[6:]]),
        "rest of plant": P._replace(plant=np.r_[P.plant[0], plant[1], P.plant[2], plant[3],
                                                P.plant[4:6], plant[6:]]),  # fmt: skip
    }
    row["slack"] = _check(F, P, steps[k])
    row["slack_true"] = {name: _check(F, Q, steps[k]) for name, Q in true.items()}
    row["slack_true"]["wheel angles"] = _check(F, P, steps[k], steps[k]["az"])
    every = lat._replace(plant=np.asarray(plant, float))
    row["slack_all_true"] = _check(F, every, steps[k], steps[k]["az"])
    flips = [t for t in TRUTHS if row["slack_true"][t] < 0.0]
    if flips:
        row["cause"] = ", ".join(flips)
    elif row["slack_all_true"] < 0.0:
        row["cause"] = "combination"
    else:
        row["cause"] = "none of these: the check passes with the truth"
    return row


def crash_causes(game_name: str, seeds, idx, shield: ShieldConfig,
                 crash_speed: float | None = None) -> list[dict]:  # fmt: skip
    rest = np.setdiff1d(np.arange(len(seeds)), idx)[: max(REPLAY_ROWS - len(idx), 0)]
    e, world, steps, F = play("v5+shield", game_name, seeds[np.concatenate((idx, rest))], 2,
                              shield, trace=True, crash_speed=crash_speed)  # fmt: skip
    g = game(game_name)
    cfg = eval_config(game_name)
    P = _params(shield, cfg.decision_dt, EnvConfig().max_omega, g.rules, g.mirrored, 0, F)
    rows = []
    for j, i in enumerate(idx):
        r = {"trip": int(i), "seed": int(seeds[i]), "outcome": int(e["outcome"][j])}
        if e["outcome"][j] == Outcome.HIT_STRUCTURE:
            r |= why(F, P, steps[j], world["plant"][j], int(world["delay"][j]),
                     int(world["jitter"][j]), int(e["tick"][j]), cfg.decision_dt)  # fmt: skip
        rows.append(r)
    return rows


def cell(v) -> str:
    return f"{100 * v[0]:.2f} [{100 * v[1]:.2f}, {100 * v[2]:.2f}]"


def report(name: str, s: dict) -> str:
    m = s["time_added_median"]
    return (f"| {name} | {s['trips']} | {cell(s['arrived'])} | {s['structure_n']} "
            f"({cell(s['structure'])}) | {cell(s['timed_out'])} | +{s['timeouts_added']} / "
            f"-{s['timeouts_removed']} | {cell(s['trench_touch'])} | {m[0]:.2f} [{m[1]:.2f}, "
            f"{m[2]:.2f}] |")  # fmt: skip


HEADER = ("| run | trips | arrived % of reachable | structure crashes (%) | timed out % | "
          "layer timeouts +/- | trench touch % of trench trips | layer adds s, median |\n"
          "|---|---|---|---|---|---|---|---|")  # fmt: skip


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--game", default="2026")
    p.add_argument("--episodes", type=int, default=8000)
    p.add_argument("--first-seed", type=int, default=FIRST_SEED)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--base", choices=tuple(PRESETS), default="light")
    p.add_argument("--set", nargs="*", default=[], help="ShieldConfig field=value")
    p.add_argument("--tag", default="")
    p.add_argument("--no-causes", action="store_true")
    p.add_argument("--crash-speed", type=float, default=None,
                   help="m/s; a lower one counts harder touches as crashes, for a measure of "
                   "safety with more events, and skips the driver alone")
    p.add_argument("--out", type=Path, default=OUT)
    args = p.parse_args()
    shield = replace(PRESETS[args.base], **overrides(args.set))
    seeds = seeds_for(SPLIT, HUMAN_MATCH, args.first_seed + args.episodes)[args.first_seed :]
    started = time.perf_counter()
    if args.crash_speed is not None:
        e, *_ = play("v5+shield", args.game, seeds, args.threads, shield,
                     crash_speed=args.crash_speed)  # fmt: skip
        n = int((e["outcome"] == Outcome.HIT_STRUCTURE).sum())
        print(f"{args.game} {' '.join(args.set)}: {n} hits at {args.crash_speed} m/s or more "
              f"in {len(e)} trips ({cell(share(e['outcome'] == Outcome.HIT_STRUCTURE))}%)")
        if n and not args.no_causes:
            hit = np.flatnonzero(e["outcome"] == Outcome.HIT_STRUCTURE)
            for r in crash_causes(args.game, seeds, hit, shield, args.crash_speed):
                print(json.dumps(r, default=float))
        return
    base = plain(args.game, args.first_seed, seeds, args.threads, args.out)
    e, world, _, _ = play("v5+shield", args.game, seeds, args.threads, shield)
    s = summary(e, base, world["stepped"])
    crashed = np.flatnonzero(e["outcome"] == Outcome.HIT_STRUCTURE)
    s["crash_trips"] = crashed.tolist()
    if len(crashed) and not args.no_causes:
        s["causes"] = crash_causes(args.game, seeds, crashed, shield)
    name = f"{args.game} {args.first_seed}+{args.episodes} {args.base} {' '.join(args.set)}".strip()
    s["run"], s["shield"] = name, {f.name: getattr(shield, f.name) for f in fields(shield)}
    args.out.mkdir(parents=True, exist_ok=True)
    tag = f"{args.game}_{args.first_seed}_{args.episodes}_{args.tag or args.base}"
    (args.out / f"{tag}.json").write_text(json.dumps(s, indent=1, default=float) + "\n")
    print(HEADER)
    print(report(name, s))
    for r in s.get("causes", []):
        print(json.dumps(r, default=float))
    print(f"done in {time.perf_counter() - started:.0f} s")


if __name__ == "__main__":
    main()
