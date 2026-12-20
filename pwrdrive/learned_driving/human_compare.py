"""Version 3 against version 2 and the hand-written planner.

    P=pwrdrive.learned_driving.human_compare
    uv run python -m $P run                        # resumable; one file per condition and driver
    uv run python -m $P run human duel --who v3 v2
    uv run python -m $P report

**The test was fixed before version 3 was trained**, and this file is its description.

Seeds are the "held_out_v3" block, which nothing else opens. Every condition of `arena_compare` is
played again on them. Beside those stand matches among human-like robots: the fitted robots, left
alone or with one that defends the driver from the start; eight populations that training did not
draw; four fast ones; matches with broken-down robots; each skill level; the 2022 to 2024 fields,
for information; and every command delay from 0 to 260 ms. All these robots are measured at events
whose matches training never used. All drivers play the same episodes; intervals are 95%.

A needless contact is one that the driver brought about itself, with a robot that was not defending
it. Version 3 is kept only if all of this holds against version 2 (`verdict`):

1. Gain. Over the four main human conditions, 2000 episodes each (`all_human`), it arrives at least
   1 point more often, or the share of episodes with a needless contact falls by at least a
   quarter. The interval of that difference excludes zero.
2. Arrivals there are not given up for it: the interval of the difference stays above -1 point.
3. In no condition of `KEPT` and at no delay do arrivals fall by more than 3 points. A larger fall
   whose interval includes zero is settled by playing `--more` episodes, once.
4. It has not learned to wait or stay away: in empty, scripted and human worlds it does not run out
   of time more than 1 point more often, take over 10% longer when both arrive, or stand idle for
   over 0.2 s more.

Not part of the rule but reported: hard impacts, contact in protected zones, and how often robots
defending the driver go round in circles, a flaw of theirs that it must not live off. The rule
cannot say why version 3 is better; only the control run, the same training without human-like
robots, can.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections.abc import Sequence
from dataclasses import replace
from functools import partial
from pathlib import Path

import numpy as np

from . import arena_compare as ac
from .arena_compare import DELAYS_MS, SCRIPTED, Condition, against, describe, mean, rate
from .arena_config import HUMAN_MATCH, ArenaConfig, Bump
from .arena_eval import NEEDLESS, fixed_delay
from .compare import paired
from .config import Outcome, Scenario
from .human_config import LEVELS, game
from .human_population import TEST, humans, population
from .human_train import V3

OUT = V3 / "eval" / "held_out_v3"
CONTROLLERS = {
    "v3": str(V3 / "driver.npz"),
    "v2": "v2",
    "baseline": "baseline",
    "control": str(V3 / "control.npz"),
}
SUMMARIES = ("all_human", "all_scripted", "old_all")  # pools whose parts have rows too
OTHER_GAMES = ("2022", "2023", "2024")
MAIN = {"human_fitted": 1, "human_defended": 1, "human_varied": 8, "human_fast": 4}
EPISODES = 2000
# Version 2's tests whose arrivals may not drop: its own world, then version 1's.
KEPT = (
    *(k.name.lower() for k in SCRIPTED), "unseen", "ramming", "duel_strong", "match_strong",
    "duel_lawful", "match_lawful", "duel_strong_told",
    *(f"short_{k}" for k in ("defended", "unseen", "ramming", "duel_strong", "duel_lawful")),
    *(f"old_{s.name.lower()}" for s in Scenario), "old_ramming_blocking", "old_ramming_mixed",
)  # fmt: skip


def _tested(name: str = "2025", index: int | None = None, fast: bool = False):
    habits = None if index is None else population(game(name).habits, TEST, index, fast=fast)
    return humans(name, habits, fast=fast, tested=True)


def conditions() -> dict[str, Condition]:
    out: dict[str, Condition] = {}
    used = 0

    def add(name: str, episodes: int, robots=_tested, game_name: str = "2025", **kw):
        nonlocal used
        config = ArenaConfig(human_game=game_name, field_path=game(game_name).field_path, **kw)
        out[name] = Condition(HUMAN_MATCH, episodes, used, config=config, humans=robots, traced=60)
        used += 2 * episodes  # room for `--more`

    mixed = {"human_defended": 0.5, "human_parked": 0.1}
    add("human_fitted", EPISODES)
    add("human_defended", EPISODES, human_defended=1.0)
    for name, fast in (("human_varied", False), ("human_fast", True)):
        for k in range(MAIN[name]):
            add(f"{name}_{k}", EPISODES // MAIN[name], partial(_tested, index=k, fast=fast), **mixed)  # noqa: E501 # fmt: skip
    add("human_parked", EPISODES, human_parked=0.3)
    for k, level in enumerate(LEVELS):
        add(f"human_{level}", EPISODES // 2, human_level=k, human_defended=1.0)
    for name in OTHER_GAMES:
        add(f"human_{name}", EPISODES // 2, partial(_tested, name), game_name=name, **mixed)
    for ms in DELAYS_MS:
        add(f"delay{ms:03d}_human", 400, **mixed, randomization=fixed_delay(ms).randomization)
    skip = 0
    for name, c in ac.conditions().items():
        if name.startswith("delay"):
            out[name] = replace(c, skip=10_000, traced=0)
        else:
            # Conditions of one kind share a block of seeds, so each takes its own part of it.
            out[name] = replace(c, episodes=EPISODES, skip=20_000 + skip)
            skip += 2 * EPISODES
    return out


def run(
    names: Sequence[str], whos: Sequence[str], out: Path, split: str, threads: int, more: int = 0
) -> None:
    """`more` plays that many further episodes after each condition's own, into other files."""
    out.mkdir(parents=True, exist_ok=True)
    table = conditions()
    for name in names:
        c, tail = table[name], ""
        if more:
            c, tail = replace(c, skip=c.skip + c.episodes, episodes=more), "__more"
        for who in whos:
            path = out / f"{name}__{who}{tail}.npz"
            if path.exists():
                continue
            start = time.perf_counter()
            play = ac.run_old if c.old_rules else ac.run_arena
            result = play(CONTROLLERS[who], c, split, threads)
            np.savez_compressed(path, **result)
            won = (result["episodes"]["outcome"] == Outcome.ARRIVED).mean()
            took = time.perf_counter() - start
            print(f"{name:24s}{who:10s}{100 * won:6.1f}%  {took:5.1f} s", flush=True)


def needless(e: np.ndarray) -> np.ndarray:
    return (e["bumps"][:, NEEDLESS] > 0).any(1)


def load(out: Path, name: str, who: str) -> np.ndarray:
    paths = [out / f"{name}__{who}{tail}.npz" for tail in ("", "__more")]
    found = []
    for path in paths:
        if path.exists():
            with np.load(path) as f:
                found.append(f["episodes"])
    return np.concatenate(found)


def rows(out: Path, whos: Sequence[str]) -> dict[str, dict[str, np.ndarray]]:
    table = conditions()
    data = {k: {w: load(out, k, w) for w in whos} for k in table}
    pools = {name: [f"{name}_{k}" for k in range(n)] for name, n in MAIN.items() if n > 1}
    pools["all_human"] = [k for k in data if k.startswith(tuple(MAIN))]
    pools["all_scripted"] = [k.name.lower() for k in SCRIPTED]
    pools["old_all"] = [f"old_{s.name.lower()}" for s in Scenario]
    for ms in DELAYS_MS:
        pools[f"delay{ms:03d}"] = [f"delay{ms:03d}_{k.name.lower()}" for k in SCRIPTED]
    for name, parts in pools.items():
        data[name] = {w: np.concatenate([data[p][w] for p in parts]) for w in whos}
    parts = {p for name, parts in pools.items() if name not in SUMMARIES for p in parts}
    return {k: v for k, v in data.items() if k not in parts}


def tell(e: np.ndarray) -> dict:
    out = describe(e)
    if "bumps" not in e.dtype.names:
        return out
    won = e["outcome"] == Outcome.ARRIVED
    defended = (e["role"][:, 1:] == 1).any(1)
    return out | {
        "needless_contact": rate(needless(e)),
        **{f"bumped_{k.name.lower()}": rate(e["bumps"][:, k] > 0) for k in Bump},
        "any_contact": rate(e["contact_s"] > 0),
        "bumped_in_protected_zone": rate(e["protected"] > 0),
        "rub_seconds": mean(e["rub_s"]),
        "idle_seconds": mean(e["idle_s"]),
        "way_over_shortest": mean(e["travel"][won] / np.maximum(e["path0"][won], 1.0)),
        "defender_drove_a_full_circle": rate(e["circling"][defended] >= 1.0)
        if defended.any()
        else None,
    }


def gap(a: np.ndarray, b: np.ndarray) -> dict:
    out = against(a, b)
    out["timed_out"] = paired(a["outcome"] == Outcome.TIMED_OUT, b["outcome"] == Outcome.TIMED_OUT)
    if "bumps" in a.dtype.names:
        out["needless_contact"] = paired(needless(a), needless(b))
        out["bumped_still"] = paired(a["bumps"][:, 0] > 0, b["bumps"][:, 0] > 0)
        out["drove_into_robot_hard"] = paired(a["hard_hits"] > 0, b["hard_hits"] > 0)
        out["idle_seconds"] = paired(a["idle_s"], b["idle_s"])
    return out


def verdict(data: dict[str, dict[str, np.ndarray]], new: str = "v3", old: str = "v2") -> dict:
    """The rule at the top of this file."""
    gaps = {k: gap(v[new], v[old]) for k, v in data.items()}
    people = gaps["all_human"]
    was = float(needless(data["all_human"][old]).mean())
    arrives, touches = people["arrived"], people["needless_contact"]
    more = arrives["diff"] >= 0.01 and arrives["lo"] > 0
    gentler = touches["diff"] <= -0.25 * was and touches["hi"] < 0
    watched = (*KEPT, *(f"delay{ms:03d}" for ms in DELAYS_MS))
    watched += tuple(f"delay{ms:03d}_human" for ms in DELAYS_MS)
    drops = {k: gaps[k]["arrived"] for k in watched if gaps[k]["arrived"]["diff"] < -0.03}
    frozen = []
    for k in ("empty", "all_scripted", "all_human"):
        before = data[k][old]
        pace = float(before["tick"][before["outcome"] == 1].mean() * 0.02)
        slower = gaps[k]["seconds_when_both_arrive"]["diff"] > 0.1 * pace
        if slower or gaps[k]["timed_out"]["diff"] > 0.01 or gaps[k]["idle_seconds"]["diff"] > 0.2:
            frozen.append(k)
    checks = {
        "gain": bool(more or gentler),
        "arrivals_held_among_people": arrives["lo"] > -0.01,
        "no_clear_drop_elsewhere": not any(g["hi"] < 0 for g in drops.values()),
        "does_not_freeze": not frozen,
    }
    return {
        "keep": all(checks.values()),
        "checks": checks,
        "drops_over_3_points": drops,
        "to_repeat_with_more_episodes": [k for k, g in drops.items() if g["hi"] >= 0],
        "frozen_in": frozen,
    }


def report(out: Path, whos: Sequence[str]) -> dict:
    data = rows(out, whos)
    result: dict = {"rows": {}, "verdicts": {}}
    minus = f"{whos[0]} minus it"
    head = f"{'':22s}{'who':9s}{'n':>6s}  {'arrive% [95%]':20s}{minus:20s}{'secs':>5s}"
    head += f"{'out%':>6s}{'crash%':>7s}{'needless% [95%]':>19s}  {minus:18s}{'still%':>7s}"
    print(
        head + f"{'team%':>6s}{'opp%':>6s}{'drove%':>7s}{'zone%':>6s}{'idle s':>7s}{'circle%':>8s}"
    )

    def ci(r, sign=""):
        middle = r["rate"] if "rate" in r else r["diff"]
        return f"{100 * middle:{sign}.1f} [{100 * r['lo']:{sign}.1f}, {100 * r['hi']:{sign}.1f}]"

    for name, runs in data.items():
        told = {w: tell(e) for w, e in runs.items()}
        gaps = {w: gap(runs[whos[0]], e) for w, e in runs.items() if w != whos[0]}
        result["rows"][name] = {"controllers": told, f"{whos[0]}_minus": gaps}
        for who, d in told.items():
            g = gaps.get(who)
            line = f"{name:22s}{who:9s}{d['episodes']:6d}  {ci(d['arrived']):20s}"
            line += f"{ci(g['arrived'], '+') if g else '':20s}{d['seconds_to_arrive']['mean']:5.2f}"
            line += f"{100 * d['timed_out']['rate']:6.1f}{100 * d['structure_crash']['rate']:7.1f}"
            if "needless_contact" in d:
                line += f"{ci(d['needless_contact']):>19s}  "
                line += f"{ci(g['needless_contact'], '+') if g else '':18s}"
                keys = ("bumped_still", "bumped_teammate", "bumped_opponent",
                        "drove_into_robot_hard", "bumped_in_protected_zone")  # fmt: skip
                widths = (7, 6, 6, 7, 6)
                cells = zip(keys, widths, strict=True)
                line += "".join(f"{100 * d[k]['rate']:{w}.1f}" for k, w in cells)
                line += f"{d['idle_seconds']['mean']:7.2f}"
                circle = d["defender_drove_a_full_circle"]
                line += f"{100 * circle['rate']:8.1f}" if circle else ""
            else:
                line += f"   robot contact {100 * d['ended_by_robot_contact']['rate']:.1f}%"
            print(line)
    for old in whos[1:]:
        result["verdicts"][f"{whos[0]} against {old}"] = v = verdict(data, whos[0], old)
        print(f"\n{whos[0]} against {old}: {json.dumps(v, indent=1)}")
    return result


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("command", choices=("run", "report"))
    p.add_argument("conditions", nargs="*", help="prefixes, such as human or delay; default all")
    p.add_argument("--who", nargs="+", choices=tuple(CONTROLLERS), default=("v3", "v2", "baseline"))
    p.add_argument("--more", type=int, default=0, help="further episodes of the named conditions")
    p.add_argument("--split", choices=("validation", "held_out_v3"), default="held_out_v3")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--out", type=Path, default=OUT)
    args = p.parse_args()
    names = [k for k in conditions() if k.startswith(tuple(args.conditions) or "")]
    if args.command == "run":
        run(names, args.who, args.out, args.split, args.threads, args.more)
        return
    result = report(args.out, args.who)
    clean = json.dumps(result, indent=1, default=lambda x: None if math.isnan(x) else float(x))
    (args.out / "report.json").write_text(clean + "\n")


if __name__ == "__main__":
    main()
