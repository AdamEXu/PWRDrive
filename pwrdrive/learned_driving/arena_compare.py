"""Version 2, version 1 and the hand-written baseline on the same held-out episodes.

    uv run python -m pwrdrive.learned_driving.arena_compare run            # resumable
    uv run python -m pwrdrive.learned_driving.arena_compare report

`run` writes one file per condition and controller and skips those that exist, so several
processes may share the list by naming conditions. Conditions marked "old" are version 1's world,
where any contact ends the episode; the rest follow `arena_config`. Intervals are 95%: Wilson for
a rate, normal on the per-episode difference between controllers.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from .arena import ArenaEnv, OpponentPool
from .arena_config import HELD_OUT_BEHAVIOURS, MAX_ROBOTS, ArenaConfig, Bump, Lineup, Role
from .arena_eval import factory, fixed_delay, run_legacy
from .arena_policy import CHECKPOINTS
from .baseline import Baseline
from .compare import CONDITIONS as V1_CONDITIONS
from .compare import paired, wilson
from .config import EnvConfig, Outcome, Scenario, seeds_for
from .evaluate import run_episodes
from .human_config import HumanArrays

OUT = CHECKPOINTS / "eval" / "held_out"
LEARNED_V1 = "pwrdrive.learned_driving.policy:learned"
CONTROLLERS = {"v2": str(CHECKPOINTS / "driver.npz"), "v1": LEARNED_V1, "baseline": "baseline"}
DEFENDERS = {
    "strong": str(CHECKPOINTS / "defender.npz"),
    "lawful": str(CHECKPOINTS / "defender_lawful.npz"),
}
SCRIPTED = tuple(Lineup)[: Lineup.DEFENDED + 1]
DELAYS_MS = tuple(range(0, 261, 20))
DELAY_EPISODES = 200  # per line-up and delay
TRACED = 150  # worlds whose motion is kept for the video


@dataclass(frozen=True)
class Condition:
    kind: Lineup | Scenario
    episodes: int = 1000
    skip: int = 0
    defender: str | None = None
    config: ArenaConfig | EnvConfig | None = None
    old_rules: bool = False
    humans: Callable[[], HumanArrays] | None = None  # others than the game file has
    traced: int = TRACED


def conditions() -> dict[str, Condition]:
    ramming = replace(ArenaConfig(), defender_weights=(0.0, 0.0, 1.0, 0.0))
    told = replace(ArenaConfig(), defender_knows_goal=1.0)
    out = {k.name.lower(): Condition(k) for k in SCRIPTED}
    out["unseen"] = Condition(Lineup.UNSEEN, 2000)
    out["ramming"] = Condition(Lineup.DEFENDED, skip=1000, config=ramming)
    for name in DEFENDERS:
        out[f"duel_{name}"] = Condition(Lineup.DUEL, defender=name)
        out[f"match_{name}"] = Condition(Lineup.MATCH, defender=name)
    out["duel_strong_told"] = Condition(Lineup.DUEL, defender="strong", config=told)
    out |= {f"old_{s.name.lower()}": Condition(s, old_rules=True) for s in Scenario}
    config, kinds = V1_CONDITIONS["blockers_ramming"]
    out |= {
        f"old_ramming_{s.name.lower()}": Condition(s, skip=1000, config=config, old_rules=True)
        for s in kinds
    }
    # Inside version 1's 20-80 ms, so what is left is the difference in dealing with robots.
    for name in ("defended", "unseen", "ramming", "duel_strong", "duel_lawful"):
        base = out[name].config or ArenaConfig()
        config = replace(base, randomization=fixed_delay(60).randomization)
        out[f"short_{name}"] = replace(out[name], episodes=1000, config=config)
    for ms in DELAYS_MS:
        out |= {
            f"delay{ms:03d}_{k.name.lower()}": Condition(k, DELAY_EPISODES, config=fixed_delay(ms))
            for k in SCRIPTED
        }
    return out


EXTRA = np.dtype(
    [("seed", "u8"), ("outcome", "i8"), ("tick", "i8"), ("behaviour", "i8", (MAX_ROBOTS,)),
     ("role", "i8", (MAX_ROBOTS,)), ("fouls", "i8", (MAX_ROBOTS,)), ("contact_s", "f8"),
     ("pinned_s", "f8"), ("structure_s", "f8"), ("hard_hits", "i8"), ("hard_taken", "i8"),
     ("peak_hit", "f8"), ("hit_cost", "f8"), ("pin_fouls", "i8"), ("camp_fouls", "i8"),
     ("bumps", "i8", (len(Bump),)), ("protected", "i8"), ("rub_s", "f8"), ("idle_s", "f8"),
     ("travel", "f8"), ("path0", "f8"), ("circling", "f8")]
)  # fmt: skip
CONSTANT = ("seed", "n", "half", "role", "team", "behaviour", "brain", "mark")
MOVING = ("tick", "outcome", "x", "y", "yaw", "role")
TRACE_PRIMARY = ("tx", "ty", "tyaw", "hard_hits", "hard_taken", "contact_s", "pinned_s", "bumps")


def run_arena(who: str, c: Condition, split: str, threads: int) -> dict[str, np.ndarray]:
    """`who` names one of CONTROLLERS or a checkpoint. In a match the other drivers are always
    version 2's, whoever is being tested."""
    seeds = seeds_for(split, c.kind, c.skip + c.episodes)[c.skip :]
    env = ArenaEnv(len(seeds), c.config, split=split, autoreset=False, threads=threads)
    if c.humans:
        env.set_humans(c.humans())
    others = []
    if c.defender:
        env.set_brains(driver=(0.0, 1.0), defender=(0.0, 0.0, 1.0))
        others = [factory(CONTROLLERS["v2"]), factory(DEFENDERS[c.defender])]
    pool = OpponentPool(env.spec, others)
    mine = factory(CONTROLLERS.get(who, who))(env.spec)
    obs = env.reset(seeds=seeds, lineups=c.kind)
    s = env.state
    extra = np.zeros(len(s), EXTRA)
    constant = {k: s[k][: c.traced].copy() for k in CONSTANT}
    trace = []
    turned, course = np.zeros((2, len(s), MAX_ROBOTS))

    def keep():
        row = {k: s[k][: c.traced].astype(np.float32) for k in MOVING}
        row |= {k: s[k][: c.traced, 0].astype(np.float32) for k in TRACE_PRIMARY}
        trace.append(row)

    keep()
    actions = np.zeros((len(s), MAX_ROBOTS, 3), np.float32)
    active = np.ones(len(s), bool)
    while active.any():
        if others:
            pool.act(obs, np.where(active[:, None], env.brain, -1), actions)
        actions[:, 0] = mine.act(obs[:, 0], active)
        pins, camps = s["pfouls"][:, :, 0].copy(), s["cfouls"][:, 0].copy()
        obs, *_ = env.step(actions)
        extra["pin_fouls"] += np.maximum(s["pfouls"][:, :, 0] - pins, 0).sum(1)
        extra["camp_fouls"] += np.maximum(s["cfouls"][:, 0] - camps, 0)
        extra["circling"] = np.maximum(extra["circling"], _circling(s, active, turned, course))
        active = s["outcome"] == 0
        keep()
    e = env.records()
    extra["bumps"] = e["bumps"][:, 0]
    for k in EXTRA.names:
        if k in e.dtype.names and k != "bumps":
            extra[k] = e[k] if e[k].ndim == 1 or extra[k].ndim == 2 else e[k][:, 0]
    moving = {f"trace/{k}": np.stack([row[k] for row in trace]) for k in trace[0]}
    return {"episodes": extra, **{f"world/{k}": v for k, v in constant.items()}, **moving}


def _circling(s: np.ndarray, active: np.ndarray, turned: np.ndarray, course: np.ndarray):
    """Full turns that the robot defending the primary has driven one way round, near it. Updates
    `turned` and `course`, (worlds, robots)."""
    now = np.arctan2(s["vy"], s["vx"])
    near = np.hypot(s["x"] - s["x"][:, :1], s["y"] - s["y"][:, :1]) < 2.5
    at_it = (s["role"] == Role.DEFENDER) & (s["mark"] == 0) & near
    at_it &= (np.hypot(s["vx"], s["vy"]) > 0.4) & active[:, None]
    turned += np.where(at_it, (now - course + np.pi) % (2 * np.pi) - np.pi, 0.0)
    turned[s["role"] != Role.DEFENDER] = 0.0
    course[:] = now
    return np.abs(turned).max(1) / (2 * np.pi)


def run_old(who: str, c: Condition, split: str, threads: int) -> dict[str, np.ndarray]:
    seeds = seeds_for(split, c.kind, c.skip + c.episodes)[c.skip :]
    common = {"split": split, "config": c.config, "threads": threads}
    if who == "v1":
        s = run_episodes(LEARNED_V1, c.kind, seeds, **common)
    elif who == "baseline_v1":
        s = run_episodes(Baseline, c.kind, seeds, **common)
    else:
        s = run_legacy(CONTROLLERS.get(who, who), c.kind, seeds, **common)
    return {"episodes": s[["seed", "outcome", "tick", "hit_speed", "hit_closing"]]}


def contestants(c: Condition) -> tuple[str, ...]:
    """Version 1's world also gets the baseline with the constants it was tuned to there."""
    return (*CONTROLLERS, "baseline_v1") if c.old_rules else tuple(CONTROLLERS)


def run(names: Sequence[str], out: Path, split: str, episodes: int | None, threads: int) -> None:
    out.mkdir(parents=True, exist_ok=True)
    table = conditions()
    for name in names:
        c = table[name]
        if episodes:
            c = replace(c, episodes=min(c.episodes, episodes))
        for who in contestants(c):
            path = out / f"{name}__{who}.npz"
            if path.exists():
                continue
            start = time.perf_counter()
            result = (run_old if c.old_rules else run_arena)(who, c, split, threads)
            np.savez_compressed(path, **result)
            rate = (result["episodes"]["outcome"] == Outcome.ARRIVED).mean()
            took = time.perf_counter() - start
            print(f"{name:22s}{who:12s}{100 * rate:6.1f}%  {took:5.1f} s", flush=True)


def load(out: Path, name: str, who: str) -> np.ndarray:
    with np.load(out / f"{name}__{who}.npz") as f:
        return f["episodes"]


def rate(x: np.ndarray) -> dict[str, float]:
    p = float(np.mean(x))
    lo, hi = wilson(p, len(x))
    return {"rate": p, "lo": lo, "hi": hi}


def mean(x: np.ndarray) -> dict[str, float]:
    m = float(np.mean(x)) if len(x) else math.nan
    half = 1.96 * float(np.std(x, ddof=1)) / math.sqrt(len(x)) if len(x) > 1 else math.nan
    return {"mean": m, "lo": m - half, "hi": m + half}


def describe(e: np.ndarray) -> dict:
    out = e["outcome"]
    won = out == Outcome.ARRIVED
    common = {
        "episodes": len(e),
        "arrived": rate(won),
        "seconds_to_arrive": mean(e["tick"][won] * 0.02),
        "timed_out": rate(out == Outcome.TIMED_OUT),
        "structure_crash": rate((out == Outcome.HIT_STRUCTURE) | (out == Outcome.HIT_BOTH)),
    }
    if "contact_s" not in e.dtype.names:
        return common | {
            "ended_by_robot_contact": rate((out == Outcome.HIT_ROBOT) | (out == Outcome.HIT_BOTH))
        }
    touched = e["contact_s"] > 0
    hard = (e["hard_hits"] > 0) | (e["hard_taken"] > 0)
    return common | {
        "arrived_untouched": rate(won & ~touched),
        "drove_into_robot_hard": rate(e["hard_hits"] > 0),
        "was_hit_hard": rate(e["hard_taken"] > 0),
        "light_contact_only": rate(touched & ~hard),
        "touched_structure": rate(e["structure_s"] > 0),
        "held_in_a_pin": rate(e["pinned_s"] >= ArenaConfig().pin_recognise_s),
        "pinned_seconds": mean(e["pinned_s"]),
        "pin_fouls_drawn": mean(e["pin_fouls"]),
        "camp_fouls_drawn": mean(e["camp_fouls"]),
        "own_fouls": mean(e["fouls"][:, 0]),
    }


def against(a: np.ndarray, b: np.ndarray) -> dict:
    if not np.array_equal(a["seed"], b["seed"]):
        raise RuntimeError("the controllers did not run the same episodes")
    won_a, won_b = a["outcome"] == Outcome.ARRIVED, b["outcome"] == Outcome.ARRIVED
    both = won_a & won_b
    out = {"arrived": paired(won_a, won_b)}
    if both.sum() > 1:
        out["seconds_when_both_arrive"] = paired(a["tick"][both] * 0.02, b["tick"][both] * 0.02)
    return out


def rows(out: Path) -> dict[str, tuple[str, dict[str, np.ndarray]]]:
    """Rules and episodes by table row. Pooled rows weigh every line-up the same."""
    table = conditions()
    main = [k for k in table if not k.startswith("delay")]
    data = {k: {w: load(out, k, w) for w in contestants(table[k])} for k in main}
    result = {k: ("old" if table[k].old_rules else "new", v) for k, v in data.items()}
    pools = {
        "all_scripted": ("new", [k.name.lower() for k in SCRIPTED]),
        "old_all": ("old", [f"old_{s.name.lower()}" for s in Scenario]),
    }
    for name, (rules, parts) in pools.items():
        whos = data[parts[0]]
        result[name] = (rules, {w: np.concatenate([data[p][w] for p in parts]) for w in whos})
    for b in HELD_OUT_BEHAVIOURS:
        # The line-up's robots are drawn from the seed, so the subset is the same for all.
        result[f"unseen_{b.name.lower()}"] = (
            "new",
            {
                w: e[~((e["role"] == 1) & (e["behaviour"] != b)).any(1)]
                for w, e in data["unseen"].items()
            },
        )
    return result


def delay_curve(out: Path) -> dict:
    curve: dict = {"ms": list(DELAYS_MS), "episodes_per_point": DELAY_EPISODES * len(SCRIPTED)}
    for who in CONTROLLERS:
        pooled = [
            np.concatenate([load(out, f"delay{ms:03d}_{k.name.lower()}", who) for k in SCRIPTED])
            for ms in DELAYS_MS
        ]
        curve[who] = [describe(e) for e in pooled]
    return curve


def report(out: Path) -> dict:
    result: dict = {"rows": {}, "delay": delay_curve(out)}
    print(f"{'':22s}{'rules':6s}{'who':12s}{'n':>5s}  {'arrive% [95%]':20s}{'v2 minus it':20s}"
          f"{'secs':>6s}{'out%':>6s}{'crash%':>7s}{'drove%':>7s}{'taken%':>7s}{'light%':>7s}"
          f"{'wall%':>7s}{'pin%':>6s}{'pinfl':>6s}{'campfl':>7s}")  # fmt: skip
    for name, (rules, runs) in rows(out).items():
        row = {w: describe(e) for w, e in runs.items()}
        gaps = {w: against(runs["v2"], e) for w, e in runs.items() if w != "v2"}
        result["rows"][name] = {"rules": rules, "controllers": row, "v2_minus": gaps}
        for who, d in row.items():
            a = d["arrived"]
            ci = f"{100 * a['rate']:.1f} [{100 * a['lo']:.1f}, {100 * a['hi']:.1f}]"
            g = gaps[who]["arrived"] if who in gaps else None
            gap = (
                f"{100 * g['diff']:+.1f} [{100 * g['lo']:+.1f}, {100 * g['hi']:+.1f}]" if g else ""
            )
            line = f"{name:22s}{rules:6s}{who:12s}{d['episodes']:5d}  {ci:20s}{gap:20s}"
            line += f"{d['seconds_to_arrive']['mean']:6.2f}{100 * d['timed_out']['rate']:6.1f}"
            line += f"{100 * d['structure_crash']['rate']:7.1f}"
            if rules == "new":
                keys = ("drove_into_robot_hard", "was_hit_hard", "light_contact_only",
                        "touched_structure", "held_in_a_pin")  # fmt: skip
                line += "".join(
                    f"{100 * d[k]['rate']:{w}.1f}"
                    for k, w in zip(keys, (7, 7, 7, 7, 6), strict=True)
                )  # noqa: E501
                line += f"{d['pin_fouls_drawn']['mean']:6.2f}{d['camp_fouls_drawn']['mean']:7.2f}"
            else:
                line += f"   robot contact {100 * d['ended_by_robot_contact']['rate']:.1f}%"
            print(line)
    print("\ndelay ms  " + "".join(f"{ms:6d}" for ms in DELAYS_MS))
    for who in CONTROLLERS:
        cells = "".join(f"{100 * d['arrived']['rate']:6.1f}" for d in result["delay"][who])
        print(f"{who:10s}{cells}")
    return result


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("command", choices=("run", "report"))
    p.add_argument("conditions", nargs="*", help="prefixes, such as duel or delay; default all")
    p.add_argument("--split", choices=("validation", "held_out_v2"), default="held_out_v2")
    p.add_argument("--episodes", type=int, help="at most this many per condition")
    p.add_argument("--threads", type=int, default=3)
    p.add_argument("--out", type=Path, default=OUT)
    args = p.parse_args()
    names = [k for k in conditions() if k.startswith(tuple(args.conditions) or "")]
    if args.command == "run":
        run(names, args.out, args.split, args.episodes, args.threads)
    else:
        result = report(args.out)
        (args.out / "report.json").write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
