"""Run a controller as the primary robot of fixed arena episodes and report how it did.

    uv run python -m pwrdrive.learned_driving.arena_eval baseline
    uv run python -m pwrdrive.learned_driving.arena_eval pwrdrive.learned_driving.policy:learned
    uv run python -m pwrdrive.learned_driving.arena_eval baseline --lineups duel match \\
        --opponents baseline pwrdrive.learned_driving.policy:learned

Controllers are those of `evaluate`: version 1's run unchanged. A path ending in .npz is a
version 2 checkpoint. Opponents fill the slots that
line-ups leave to brains, in either role; as a defender, a version 1 controller simply drives at
its mark. Tune against `validation`. `held_out_v2` is for final numbers, adds the line-up with
the held-out behaviours, and logs that it was opened.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections.abc import Callable, Sequence
from dataclasses import replace
from functools import partial
from pathlib import Path

import numpy as np

from .arena import ArenaEnv, Controller, LegacyObserver, OpponentPool
from .arena_config import HELD_OUT_SPLITS, MAX_ROBOTS, ArenaConfig, Bump, Lineup
from .arena_policy import ArenaPolicy
from .baseline import ARENA_BASELINE, Baseline
from .config import TICK, EnvConfig, Outcome, Scenario, seeds_for
from .env import DEFAULT_THREADS, DriveEnv, EnvSpec
from .evaluate import load_controller
from .human_config import HumanArrays

Factory = str | Callable[[EnvSpec], Controller]
NEEDS_OPPONENTS = (Lineup.DUEL, Lineup.MATCH)
NEEDLESS = [int(Bump.STILL), int(Bump.TEAMMATE), int(Bump.OPPONENT)]
BUILT_IN = {
    "baseline": partial(Baseline, config=ARENA_BASELINE),
    "baseline_v1": Baseline,
}


def factory(name: Factory) -> Callable[[EnvSpec], Controller]:
    if not isinstance(name, str):
        return name
    if name.endswith(".npz"):
        return lambda spec: ArenaPolicy(name)
    return BUILT_IN.get(name) or partial(load_controller, name)


def run_worlds(
    controller: Factory,
    lineup: Lineup,
    seeds: np.ndarray,
    *,
    split: str = "validation",
    config: ArenaConfig | None = None,
    opponents: Sequence[Factory] = (),
    defenders: Sequence[Factory] = (),
    humans: HumanArrays | None = None,
    threads: int = DEFAULT_THREADS,
) -> np.ndarray:
    """EPISODE records of one world per seed, in seed order. Slot 0 is the controller. `opponents`
    take both roles, or with `defenders` only that of drivers."""
    if lineup in NEEDS_OPPONENTS and not (opponents or defenders):
        raise ValueError(f"{Lineup(lineup).name} needs opponents")
    env = ArenaEnv(len(seeds), config, split=split, autoreset=False, threads=threads)
    if humans is not None:
        env.set_humans(humans)
    opponents, defenders = list(opponents), list(defenders)
    if opponents or defenders:
        driving, defending = [1.0] * len(opponents), [1.0] * len(defenders)
        env.set_brains(
            driver=(0.0, *(driving or defending)),
            defender=(0.0, *([0.0] * len(opponents) if defenders else driving), *defending),
        )
    opponents += defenders
    pool = OpponentPool(env.spec, [factory(f) for f in opponents])
    mine = factory(controller)(env.spec)
    obs = env.reset(seeds=seeds, lineups=lineup)
    actions = np.zeros((len(seeds), MAX_ROBOTS, 3), np.float32)
    active = np.ones(len(seeds), bool)
    while active.any():
        if opponents:
            pool.act(obs, np.where(active[:, None], env.brain, -1), actions)
        actions[:, 0] = mine.act(obs[:, 0], active)
        obs, *_ = env.step(actions)
        active = env.state["outcome"] == 0
    return env.records()


def run_legacy(
    controller: Factory,
    scenario: Scenario,
    seeds: np.ndarray,
    *,
    split: str = "validation",
    config: EnvConfig | None = None,
    threads: int = DEFAULT_THREADS,
) -> np.ndarray:
    """Version 1's `run_episodes` for controllers that want the arena's observation: its world,
    its rule that any contact ends the episode, its STATE records (see `evaluate.summarize`)."""
    env = DriveEnv(len(seeds), config, split=split, autoreset=False, threads=threads)
    mine = factory(controller)(env.spec)
    env.reset(seeds=seeds, scenarios=scenario)
    see = LegacyObserver(env)
    active = np.ones(len(seeds), bool)
    while active.any():
        env.step(mine.act(see(), active))
        active = env.state["outcome"] == 0
    return env.state.copy()


def summarize(e: np.ndarray) -> dict[str, float]:
    """Statistics of the primary robot. Rates are fractions of all episodes; hard hits are
    impacts of 2 m/s or more and count for the robot that brought most of the speed. A needless
    contact is one it brought about itself with a robot that was not defending it."""
    out, n = e["outcome"], len(e)
    arrived = out == Outcome.ARRIVED
    rate = float(arrived.mean())
    t = e["tick"][arrived] * 0.02
    theirs = e["team"] != e["team"][:, :1]
    bumped = e["bumps"][:, 0] > 0
    return {
        "episodes": n,
        "arrived": rate,
        "arrived_se": math.sqrt(rate * (1.0 - rate) / n),
        "crashed": float((out == Outcome.HIT_STRUCTURE).mean()),
        "timed_out": float((out == Outcome.TIMED_OUT).mean()),
        "touched_robot": float((e["contact_s"][:, 0] > 0).mean()),
        "hard_hit": float((e["hard_hits"][:, 0] > 0).mean()),
        "was_hit_hard": float((e["hard_taken"][:, 0] > 0).mean()),
        "hit_cost": float(e["hit_cost"][:, 0].mean()),
        "contact_s": float(e["contact_s"][:, 0].mean()),
        "pinned_s": float(e["pinned_s"][:, 0].mean()),
        "fouls": float(e["fouls"][:, 0].mean()),
        "fouls_against": float((e["fouls"] * theirs).sum(1).mean()),
        "time_mean": float(t.mean()) if len(t) else math.nan,
        "return_mean": float(e["ret"][:, 0].mean()),
        "needless": float(bumped[:, NEEDLESS].any(1).mean()),
        **{f"bumped_{k.name.lower()}": float(bumped[:, k].mean()) for k in Bump},
        "protected": float((e["protected"][:, 0] > 0).mean()),
        "rub_s": float(e["rub_s"][:, 0].mean()),
        "idle_s": float(e["idle_s"][:, 0].mean()),
    }


META = ("controller", "split", "episodes", "opponents", "skip", "delay_ms")
COLUMNS = (
    ("arrived", "arrive%", 100),
    ("arrived_se", "+-se", 100),
    ("crashed", "crash%", 100),
    ("timed_out", "timeout%", 100),
    ("touched_robot", "touch%", 100),
    ("hard_hit", "hit>2%", 100),
    ("was_hit_hard", "taken%", 100),
    ("hit_cost", "hitcost", 1),
    ("contact_s", "touch s", 1),
    ("pinned_s", "pinned s", 1),
    ("fouls_against", "foul/ep", 1),
    ("time_mean", "t mean", 1),
    ("return_mean", "return", 1),
)


def format_table(results: dict[str, dict[str, float]]) -> str:
    lines = [f"{'line-up':10s}{'n':>6s}" + "".join(f"{h:>9s}" for _, h, _ in COLUMNS)]
    for name, r in results.items():
        cells = "".join(f"{r[k] * m:9.2f}" for k, _, m in COLUMNS)
        lines.append(f"{name:10s}{r['episodes']:6d}{cells}")
    return "\n".join(lines)


def default_lineups(split: str, opponents: Sequence) -> list[Lineup]:
    out = [k for k in Lineup if k != Lineup.UNSEEN and (opponents or k not in NEEDS_OPPONENTS)]
    return out + [Lineup.UNSEEN] if split in HELD_OUT_SPLITS else out


def evaluate(
    controller: Factory,
    *,
    split: str = "validation",
    episodes: int = 500,
    lineups: Sequence[Lineup] | None = None,
    config: ArenaConfig | None = None,
    opponents: Sequence[Factory] = (),
    threads: int = DEFAULT_THREADS,
    skip: int = 0,
) -> dict[str, dict[str, float]]:
    """`skip` leaves out the first seeds of every block, for choices that must not use the
    episodes a report is made on."""
    runs = {
        k.name.lower(): run_worlds(
            controller,
            k,
            seeds_for(split, k, skip + episodes)[skip:],
            split=split,
            config=config,
            opponents=opponents,
            threads=threads,
        )
        for k in lineups or default_lineups(split, opponents)
    }
    results = {k: summarize(v) for k, v in runs.items()}
    results["all"] = summarize(np.concatenate(list(runs.values())))
    return results


def fixed_delay(ms: int) -> ArenaConfig:
    """The arena with every command exactly this late."""
    ticks = round(ms / 1000 / TICK)
    rand = replace(ArenaConfig().randomization, command_delay=(ticks, ticks), command_jitter=(0, 0))
    return ArenaConfig(randomization=rand)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("controller", help=f"{', '.join(BUILT_IN)} or module:factory")
    p.add_argument("--split", choices=("validation", "held_out_v2"), default="validation")
    p.add_argument("--episodes", type=int, default=500, help="per line-up")
    p.add_argument("--lineups", nargs="+", choices=[k.name.lower() for k in Lineup])
    p.add_argument("--opponents", nargs="+", default=(), help="controllers for brain slots")
    p.add_argument("--threads", type=int, default=DEFAULT_THREADS)
    p.add_argument("--skip", type=int, default=0, help="seeds to pass over in every block")
    p.add_argument("--delay-ms", type=int, help="one command delay for all, instead of the mix")
    p.add_argument("--json", type=Path, help="also write the results here")
    args = p.parse_args()
    start = time.perf_counter()
    results = evaluate(
        args.controller,
        split=args.split,
        episodes=args.episodes,
        lineups=[Lineup[k.upper()] for k in args.lineups] if args.lineups else None,
        opponents=args.opponents,
        threads=args.threads,
        skip=args.skip,
        config=None if args.delay_ms is None else fixed_delay(args.delay_ms),
    )
    print(f"{args.controller}  split={args.split}  opponents={list(args.opponents)}")
    print(format_table(results))
    print(f"{time.perf_counter() - start:.1f} s")
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        meta = {k: getattr(args, k) for k in META}
        args.json.write_text(json.dumps({**meta, "results": results}, indent=2) + "\n")


if __name__ == "__main__":
    main()
