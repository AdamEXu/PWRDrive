"""The safety filter against the drivers it guards, among human-like robots.

    uv run python -m pwrdrive.learned_driving.shield_eval --game 2026 --episodes 2000
    uv run python -m pwrdrive.learned_driving.shield_eval --controllers v3 v3+legacy v3+shield
    uv run python -m pwrdrive.learned_driving.shield_eval --game 2025 --delay-ms 0 100 200 \\
        --controllers v3 v3+shield --json runs/learned_driving/shield/2025_delay.json

Matches are those of `dash_sim.measure` (half with a robot defending ours, a tenth of the others
broken down), with the sensing noise, dropouts and command delays of training unless a fixed
delay is asked for. Seeds start at `--first-seed` of the "validation" block, past the ones the
filter was tuned on. Every controller meets the same seeds, so differences are paired.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from .arena_config import HUMAN_MATCH, ArenaConfig, ArenaRandomization
from .arena_eval import factory, run_worlds, summarize
from .compare import paired, wilson
from .config import TICK, Outcome, seeds_for
from .env import EnvSpec
from .human_config import game
from .human_population import V3
from .shield import CAUSES, LEGACY, Intervention, Shield, ShieldConfig, config_for

TUNING_SEED = 200_000
FIRST_SEED = 300_000
DRIVERS = {"v3": str(V3 / "driver.npz"), "v4": str(V3.parent / "v4" / "driver.npz"),
           "v5": str(V3.parent / "v5" / "driver.npz"), "v6": str(V3.parent / "v6" / "driver.npz"),
           "planner": "baseline"}  # fmt: skip


class Shielded:
    """A controller behind the safety filter, counting per row what the filter did."""

    def __init__(
        self, spec: EnvSpec, inner, config: ShieldConfig | None = None, planner=None,
        lazy: bool = False, **kw
    ):  # fmt: skip
        """`lazy` runs the planner only where the filter has handed it the robot."""
        self.inner = inner
        self.planner = planner
        self.lazy = lazy
        self.planned = np.zeros(0, bool)
        self.shield = Shield(spec.field.arrays, config, period=spec.decision_dt,
                             max_omega=spec.max_omega, **kw)  # fmt: skip
        self.counts = np.zeros((0, len(Intervention)), np.int64)
        self.causes = np.zeros((0, len(CAUSES)), np.int64)
        self.unsafe = np.zeros(0, np.int64)
        self.gave_up = np.zeros(0, bool)
        self.change = np.zeros(0)
        self.last = np.zeros((0, 2))
        self.vmax = np.zeros(0)

    def act(self, obs: np.ndarray, active: np.ndarray) -> np.ndarray:
        n = len(obs)
        if len(self.counts) != n:
            self.counts = np.zeros((n, len(Intervention)), np.int64)
            self.causes = np.zeros((n, len(CAUSES)), np.int64)
            self.unsafe, self.gave_up = np.zeros(n, np.int64), np.zeros(n, bool)
            self.change, self.last = np.zeros(n), np.full((n, 2), np.nan)
        raw = self.inner.act(obs, active)
        plan = None
        if self.planner is not None and self.lazy:
            use = active & (self.shield.states["escalated"] > 0.0) if len(self.shield.states) == n \
                else np.zeros(n, bool)  # fmt: skip
            if len(self.planned) != n:
                self.planned = np.zeros(n, bool)
            self.planner.forget(np.flatnonzero(use & ~self.planned))
            self.planned = use
            plan = np.full((n, 3), np.nan, np.float32)
            if use.any():
                plan[use] = self.planner.act(obs, use)[use]
        elif self.planner is not None:
            plan = self.planner.act(obs, active)
        out, kinds = self.shield.filter(obs, raw, active, plan)
        rows = np.flatnonzero(active)
        np.add.at(self.counts, (rows, kinds[rows]), 1)
        stepped = rows[kinds[rows] != Intervention.NONE]
        np.add.at(self.causes, (stepped, self.shield.states["cause"][stepped]), 1)
        self.unsafe[rows] += self.shield.states["unsafe"][rows]
        self.gave_up[rows] |= self.shield.states["gave_up"][rows] > 0
        track_change(self, obs, out, rows)
        return out


class Plain:
    """A controller as it is, with the same command-change bookkeeping as `Shielded`."""

    def __init__(self, inner):
        self.inner = inner
        self.counts = None
        self.change = np.zeros(0)
        self.last = np.zeros((0, 2))

    def act(self, obs: np.ndarray, active: np.ndarray) -> np.ndarray:
        if len(self.change) != len(obs):
            self.change, self.last = np.zeros(len(obs)), np.full((len(obs), 2), np.nan)
        out = self.inner.act(obs, active)
        track_change(self, obs, out, np.flatnonzero(active))
        return out


def track_change(c, obs: np.ndarray, out: np.ndarray, rows: np.ndarray) -> None:
    """Sum of |change of the commanded velocity| in m/s between decisions."""
    vmax = obs[rows, 17] * 4.0
    v = out[rows, :2] * vmax[:, None]
    jump = np.linalg.norm(v - c.last[rows], axis=1)
    c.change[rows] += np.nan_to_num(jump)
    c.last[rows] = v


def make(name: str, config: ShieldConfig | None = None, game_name: str | None = None):
    """'v3', 'planner', or either with '+shield', '+legacy', '+before' or '+barrier'. '+shield'
    is the filter `config_for` the driver gives; '+before' the default filter whatever the
    driver; '+legacy' the filter as it was before it could turn the robot or hand it over until
    clear (`LEGACY`).
    '+shield+planner' hands over to the whole planner instead of its route-following layer;
    '+shield+parked' also keeps off robots that stand still. `game_name` gives the filter the
    game's protected zones."""
    base, *guards = name.split("+")
    inner = factory(DRIVERS.get(base, base))
    if not guards:
        return lambda spec: Plain(inner(spec))
    if guards[0] not in ("shield", "barrier", "legacy", "before") or guards[1:] not in (
        [], ["planner"], ["parked"]
    ):  # fmt: skip
        raise ValueError(f"unknown guard in {name!r}")
    if config is None:
        config = {"legacy": LEGACY, "before": ShieldConfig()}.get(guards[0]) or config_for(
            DRIVERS.get(base, base)
        )
    planner = factory(DRIVERS["planner"]) if guards[1:] == ["planner"] else None
    if guards[1:] == ["parked"]:
        config = replace(config, avoid_parked=True)
    g = None if game_name is None else game(game_name)
    rules = {} if g is None else {"rules": g.rules, "mirrored": g.mirrored}
    return lambda spec: Shielded(spec, inner(spec), config,
                                 planner=planner(spec) if planner else None,
                                 lazy=config.escalate, barrier=guards[0] == "barrier",
                                 **rules)  # fmt: skip


def arena(game_name: str, delay_ms: int | None) -> ArenaConfig:
    g = game(game_name)
    rand = ArenaRandomization()
    if delay_ms is not None:
        ticks = round(delay_ms / 1000 / TICK)
        rand = replace(rand, command_delay=(ticks, ticks), command_jitter=(0, 0))
    return ArenaConfig(field_path=g.field_path, human_game=game_name, human_defended=0.5,
                       human_parked=0.1, randomization=rand)  # fmt: skip


def run(name, game_name, seeds, delay_ms=None, threads=4, config=None):
    holder = {}
    build = make(name, config, game_name)

    def keep(spec):
        holder["c"] = build(spec)
        return holder["c"]

    e = run_worlds(keep, HUMAN_MATCH, seeds, config=arena(game_name, delay_ms), threads=threads)
    return e, holder["c"]


def interval(x: np.ndarray) -> tuple[float, float, float]:
    if len(x) < 2:
        return math.nan, math.nan, math.nan
    m, half = float(x.mean()), 1.96 * float(x.std(ddof=1)) / math.sqrt(len(x))
    return m, m - half, m + half


def report(e: np.ndarray, c) -> dict:
    n = len(e)
    out = e["outcome"]
    s = summarize(e)
    r = {"episodes": n}
    for key, code in (("crashed", Outcome.HIT_STRUCTURE), ("arrived", Outcome.ARRIVED),
                      ("timed_out", Outcome.TIMED_OUT)):  # fmt: skip
        p = float((out == code).mean())
        r[key] = [p, *wilson(p, n)]
    arrived = out == Outcome.ARRIVED
    r["time"] = list(interval(e["tick"][arrived] * TICK))
    r["time_median"] = float(np.median(e["tick"][arrived] * TICK)) if arrived.any() else math.nan
    r["bumped_parked"] = [s["bumped_still"], *wilson(s["bumped_still"], n)]
    decisions = np.maximum(np.ceil(e["tick"] / 4), 1)
    r["change"] = list(interval(c.change / decisions))
    if c.counts is not None:
        total = c.counts.sum()
        stepped = c.counts[:, 1:].sum(1)
        r["intervened"] = float(stepped.sum() / max(total, 1))
        r["trips_intervened"] = float((stepped > 0).mean())
        r["kinds"] = {k.name: float(c.counts[:, k].sum() / max(total, 1)) for k in Intervention}
        r["unsafe"] = float(c.unsafe.sum() / max(total, 1))
        r["causes"] = {k: float(c.causes[:, i].sum() / max(total, 1)) for i, k in
                       enumerate(CAUSES) if i}  # fmt: skip
        r["robot_caused"] = sum(r["causes"][k] for k in ("parked robot", "partner hard hit",
                                                          "likely foul"))  # fmt: skip
        r["gave_up"] = float(c.gave_up.mean())
    return r


def pct(v) -> str:
    return f"{100 * v[0]:5.1f} [{100 * v[1]:4.1f}, {100 * v[2]:4.1f}]"


def table(results: dict[str, dict]) -> str:
    head = (f"{"controller":26s} {'crashed %':>18s} {'arrived %':>18s} {'timed out %':>18s} "
            f"{'time s':>16s} {'median':>6s} {'steps in %':>10s} {'dv m/s':>7s} "
            f"{'parked %':>6s}")  # fmt: skip
    lines = [head]
    for name, r in results.items():
        t = r["time"]
        lines.append(
            f"{name:26s} {pct(r['crashed']):>18s} {pct(r['arrived']):>18s} "
            f"{pct(r['timed_out']):>18s} {t[0]:5.2f} [{t[1]:4.2f}, {t[2]:4.2f}] "
            f"{r['time_median']:6.2f} "
            f"{100 * r.get('intervened', 0.0):10.1f} {r['change'][0]:7.3f} "
            f"{100 * r['bumped_parked'][0]:6.1f}"
        )
    return "\n".join(lines)


def effect(base: np.ndarray, guarded: np.ndarray) -> dict:
    """Paired differences, guarded minus base, on the same seeds."""
    out = {}
    for key, code in (("crashed", Outcome.HIT_STRUCTURE), ("arrived", Outcome.ARRIVED),
                      ("timed_out", Outcome.TIMED_OUT)):  # fmt: skip
        out[key] = paired(guarded["outcome"] == code, base["outcome"] == code)
    both = (base["outcome"] == Outcome.ARRIVED) & (guarded["outcome"] == Outcome.ARRIVED)
    if both.sum() > 2:
        out["time_both_arrived"] = paired(guarded["tick"][both] * TICK, base["tick"][both] * TICK)
    return out


def describe(f: dict) -> str:
    line = ", ".join(
        f"{k} {100 * v['diff']:+.1f} [{100 * v['lo']:+.1f}, {100 * v['hi']:+.1f}] pts"
        for k, v in f.items() if k != "time_both_arrived"
    )  # fmt: skip
    if "time_both_arrived" in f:
        t = f["time_both_arrived"]
        line += f", time {t['diff']:+.2f} [{t['lo']:+.2f}, {t['hi']:+.2f}] s"
    return line


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--game", default="2026")
    p.add_argument("--episodes", type=int, default=2000)
    p.add_argument("--first-seed", type=int, default=FIRST_SEED)
    p.add_argument("--controllers", nargs="+",
                   default=["v3", "v3+legacy", "v3+shield", "planner", "planner+shield"])
    p.add_argument("--delay-ms", type=int, nargs="+", help="fixed delays instead of the mix")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--json", type=Path)
    p.add_argument("--against", help="also pair every other controller with this one")
    args = p.parse_args()
    seeds = seeds_for("validation", HUMAN_MATCH, args.first_seed + args.episodes)[args.first_seed:]
    everything = {}
    for delay in args.delay_ms or [None]:
        label = "training mix" if delay is None else f"{delay} ms"
        results, episodes = {}, {}
        for name in args.controllers:
            start = time.perf_counter()
            e, c = run(name, args.game, seeds, delay, args.threads)
            results[name], episodes[name] = report(e, c), e
            results[name]["seconds"] = time.perf_counter() - start
        for name in args.controllers:
            base = name.partition("+")[0]
            if name != base and base in episodes:
                results[name]["effect"] = effect(episodes[base], episodes[name])
            if args.against in episodes and name != args.against:
                results[name]["against"] = effect(episodes[args.against], episodes[name])
        print(f"\ngame {args.game}, {len(seeds)} trips, delay {label}")
        print(table(results))
        for name, r in results.items():
            if "effect" in r:
                f = r["effect"]
                print(f"  {name} vs {name.partition('+')[0]}: {describe(f)}")
                print(f"  {name} kinds: " + ", ".join(
                    f"{k} {100 * v:.1f}%" for k, v in r["kinds"].items() if k != "NONE"
                ) + f"; still unsafe {100 * r['unsafe']:.2f}% of decisions, "
                    f"gave up on {100 * r['gave_up']:.1f}% of trips")  # fmt: skip
                print(f"  {name} stepped in because of: " + ", ".join(
                    f"{k} {100 * v:.2f}%" for k, v in r["causes"].items()
                ) + " of decisions")  # fmt: skip
            if "against" in r:
                print(f"  {name} vs {args.against}: {describe(r['against'])}")
        everything[label] = results
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps({"game": args.game, "seeds": [int(seeds[0]), len(seeds)],
                                         "results": everything}, indent=2) + "\n")  # fmt: skip


if __name__ == "__main__":
    main()
