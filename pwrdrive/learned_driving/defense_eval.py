"""How many points defence denies: paired full matches with and without one of us defending.

    uv run python -m pwrdrive.learned_driving.defense_eval baseline --game 2026 --matches 600
    uv run python -m pwrdrive.learned_driving.defense_eval realism       # scoring against data

Six human-like robots play a full match by the game's [scoring]; red is ours, and slot 0 is the
robot that may defend. Arms, all on the same seeds and the same drawn robots:
  none     slot 0 scores like its teammates
  human    slot 0 defends all match as the defenders in the recordings do (`human_kernel`)
  shadow   slot 0 is the hand-written defender of `defense`
  gentle   the shadow that never pushes, only stands in the way
Denial is the opponents' points with nobody defending minus their points in the arm, matched by
seed. What pushing adds is shadow's denial over gentle's; the design trusts a result only while
that share stays under 30%.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numba as nb
import numpy as np

from . import arena_kernel as ak
from .arena_config import MAX_ROBOTS, ArenaConfig, arena_kernel_config
from .config import TICK
from .contact import CONTACT, MAX_CONTACTS
from .defense import SEEN, STATE, passage_table, reset, settings, shadow_decide
from .env import thread_limit
from .field import REPO_ROOT
from .human_config import game, human_arrays
from .human_kernel import (
    DEFEND,
    M_BANKED,
    M_MODE,
    M_SCORES,
    T_DEFEND,
    T_DIES_AT,
    T_FULL_TIME,
    go_climb,
    must_not_touch,
    start_defending,
)
from .human_sim import BRAINS, DT, SETTLE_TICKS, _start, human_decide
from .kernel import _mix

OUT = REPO_ROOT / "runs" / "learned_driving" / "defense"
NONE, HUMAN_DEFENDER, SHADOW = 0, 1, 2
ARMS = {"none": NONE, "human": HUMAN_DEFENDER, "shadow": SHADOW, "gentle": SHADOW}
# Per match: points and scores by robot, then the defender's fouls and contact.
O_POINTS, O_SCORES = 0, MAX_ROBOTS
O_MINOR, O_MAJOR, O_ZONE, O_CONTACT, O_BACK, O_DEFENDING = range(2 * MAX_ROBOTS, 2 * MAX_ROBOTS + 6)
O_SIZE = O_DEFENDING + 1
NEW_TOUCH_S = 0.5


@nb.njit(parallel=True, cache=True, error_model="numpy")
def _matches(S, F, K, seeds, levels, leave, arm, P, passages, samples, out):
    for q in nb.prange(S.shape[0]):
        w = S[q]
        S[q] = ak._BLANK[0]
        w.rng = _mix(np.uint64(seeds[q]) ^ np.uint64(0x9FB21C651E98DF25))
        w.seed = seeds[q]
        _start(w, F, K, levels[q], np.full(MAX_ROBOTS, -1))
        w.ht[0, T_DIES_AT] = 1e9
        if arm != NONE:
            w.plant[0, 2] *= P[1]
            w.plant[0, 5] *= P[1]
        if arm == HUMAN_DEFENDER:
            w.ht[0, T_DEFEND] = w.ht[0, T_FULL_TIME] = 1.0
        elif arm == SHADOW:
            w.behaviour[0], w.role[0] = ak.BRAIN, ak.DEFENDER
            w.hm[0, M_MODE] = DEFEND
        st, seen = np.empty(STATE), np.empty((MAX_ROBOTS, SEEN))
        reset(st, seen)
        cs = np.empty(MAX_CONTACTS, CONTACT)
        V, H = np.empty((MAX_ROBOTS, 4, 2)), np.empty((MAX_ROBOTS, 4, 3))
        work = np.empty((5, 4))
        total = samples * 5
        w.ends = total
        quits = np.empty(MAX_ROBOTS)
        for j in range(MAX_ROBOTS):
            quits[j] = total - leave[q, j]
        if arm != NONE:
            quits[0] = 1e18
        o = out[q]
        o[:] = 0.0
        pins, touched = np.zeros(MAX_ROBOTS), np.zeros(MAX_ROBOTS)
        for tick in range(total + 1):
            if tick % K.decision_ticks == 0:
                for j in range(MAX_ROBOTS):
                    cx = cy = cw = 0.0
                    if tick >= SETTLE_TICKS:
                        if j == 0 and arm == HUMAN_DEFENDER and tick == SETTLE_TICKS:
                            start_defending(w, F, K, 0)
                        if tick > quits[j]:
                            quits[j] = 1e18
                            go_climb(w, F, K, j)
                        if j == 0 and arm == SHADOW:
                            cx, cy, cw = shadow_decide(w, F, K, 0, P, st, seen, passages)
                            w.mark[0] = int(st[0])
                        else:
                            cx, cy, cw = human_decide(w, F, K, j)
                    ak._send(w, K, j, cx, cy, cw)
            for i in range(w.n):
                touched[i] = w.touch[0, i]
            ak.physics_tick(w, F, K, cs, V, H, work)
            if arm == NONE:
                continue
            defending = arm == SHADOW or w.hm[0, M_MODE] == DEFEND
            o[O_DEFENDING] += TICK if defending else 0.0
            for i in range(w.n):
                if w.team[i] == w.team[0]:
                    continue
                if w.pfouls[0, i] > pins[i]:
                    o[O_MINOR if w.pfouls[0, i] == 1 else O_MAJOR] += 1.0
                pins[i] = w.pfouls[0, i]
                if w.touch[0, i] == 0.0:
                    o[O_CONTACT] += TICK
                    if touched[i] > NEW_TOUCH_S and must_not_touch(w, F, K, 0, i, 0.0):
                        o[O_ZONE] += 1.0
                    ux, uy, _ = ak._unit(w.tx[i] - w.x[i], w.ty[i] - w.y[i])
                    o[O_BACK] += max(-(w.vx[i] * ux + w.vy[i] * uy), 0.0) * TICK
        for j in range(MAX_ROBOTS):
            o[O_POINTS + j] = w.hm[j, M_BANKED]
            o[O_SCORES + j] = w.hm[j, M_SCORES]


def play_arm(
    name: str, arm: str, matches: int, seed: int, threads: int = 4, **shadow
) -> np.ndarray:
    """(match, O_SIZE) for one arm. The same seed gives the same robots in every arm."""
    g = game(name)
    K = arena_kernel_config(
        ArenaConfig(
            field_path=g.field_path,
            pin_limit_s=float(g.rules.pin[0]),
            pin_distance=float(g.rules.pin[1]),
            pin_clear_s=float(g.rules.pin[2]),
        ),
        BRAINS,
        human_arrays(g, scored=True),
    )
    rng = np.random.default_rng([seed, 7])
    seeds = rng.integers(0, 2**63, matches, np.uint64)
    levels = rng.integers(0, 3, (matches, MAX_ROBOTS))
    leave = rng.uniform(8.0, 24.0, (matches, MAX_ROBOTS)) / TICK
    P = settings(push=0.0 if arm == "gentle" else 1.0, **shadow)
    samples = round((g.teleop[1] - g.teleop[0]) / DT) + SETTLE_TICKS // 5
    out = np.zeros((matches, O_SIZE))
    S = np.zeros(matches, ak.WORLD)
    with thread_limit(threads):
        _matches(S, g.field.arrays, K, seeds, levels, leave, ARMS[arm], P, passage_table(g),
                 samples, out)  # fmt: skip
    return out


@dataclass(frozen=True)
class Interval:
    mean: float
    low: float
    high: float

    def __str__(self) -> str:
        return f"{self.mean:7.2f} [{self.low:6.2f}, {self.high:6.2f}]"


def interval(values: np.ndarray) -> Interval:
    values = np.asarray(values, float)
    half = 1.96 * values.std(ddof=1) / np.sqrt(len(values))
    return Interval(float(values.mean()), float(values.mean() - half), float(values.mean() + half))


def ratio_interval(top: np.ndarray, bottom: np.ndarray, rng, draws: int = 4000) -> Interval:
    """top.mean() / bottom.mean(), resampling matches together."""
    n = len(top)
    picks = rng.integers(0, n, (draws, n))
    ratios = top[picks].mean(1) / bottom[picks].mean(1)
    return Interval(float(top.mean() / bottom.mean()), *np.percentile(ratios, (2.5, 97.5)))


def summary(name: str, arms: dict[str, np.ndarray]) -> dict:
    """Per arm against `none`: points denied, what defending costs our side, fouls, contact."""
    minor, major = game(name).scoring.fouls
    base = arms["none"]
    theirs = lambda o: o[:, O_POINTS + 3 : O_POINTS + 6].sum(1)  # noqa: E731
    ours = lambda o: o[:, O_POINTS : O_POINTS + 3].sum(1)  # noqa: E731
    out = {"none": {"theirs": interval(theirs(base)), "ours": interval(ours(base))}}
    for arm, o in arms.items():
        if arm == "none":
            continue
        fouls = o[:, O_MINOR] + o[:, O_MAJOR] + o[:, O_ZONE]
        foul_points = minor * o[:, O_MINOR] + major * (o[:, O_MAJOR] + o[:, O_ZONE])
        denied = theirs(base) - theirs(o)
        cost = ours(base) - ours(o)
        out[arm] = {
            "theirs": interval(theirs(o)),
            "denied": interval(denied),
            "ours": interval(ours(o)),
            "cost": interval(cost),
            "fouls": interval(fouls),
            "pin fouls": interval(o[:, O_MINOR] + o[:, O_MAJOR]),
            "zone fouls": interval(o[:, O_ZONE]),
            "foul points": interval(foul_points),
            "margin": interval(denied - cost - foul_points),
            "contact s": interval(o[:, O_CONTACT]),
            "pushed back m": interval(o[:, O_BACK]),
            "defending s": interval(o[:, O_DEFENDING]),
        }
    if "gentle" in arms and "shadow" in arms:
        rng = np.random.default_rng(5)
        push = theirs(arms["gentle"]) - theirs(arms["shadow"])
        out["push share"] = ratio_interval(push, theirs(base) - theirs(arms["shadow"]), rng)
    return out


def baseline(name: str, matches: int, seed: int, ratios: tuple[float, ...], threads: int) -> dict:
    """The four arms, then the shadow letting go of pins at 1 s instead of 2, then other push
    force ratios."""
    arms = {
        arm: play_arm(name, arm, matches, seed, threads)
        for arm in ("none", "human", "shadow", "gentle")
    }
    result = {"main": summary(name, arms), "ratio": {}}

    def pair(**given):
        return {"none": arms["none"]} | {
            arm: play_arm(name, arm, matches, seed, threads, **given)
            for arm in ("shadow", "gentle")
        }

    result["release 1 s"] = summary(name, pair(release=1.0))
    for r in ratios:
        result["ratio"][r] = summary(name, pair(ratio=r))
    return result


def show(name: str, result: dict) -> None:
    print(f"== {name}")
    for arm, rows in result["main"].items():
        if isinstance(rows, Interval):
            print(f"  {arm:14}{rows}")
            continue
        print(f"  {arm}")
        for k, v in rows.items():
            print(f"    {k:16}{v}")
    for label, some in (("release 1 s", result["release 1 s"]), *result["ratio"].items()):
        shadow = some["shadow"]
        print(f"  {label}: shadow denies {shadow['denied']}, gentle {some['gentle']['denied']}, "
              f"push share {some['push share']}, fouls {shadow['fouls']}, "
              f"foul points {shadow['foul points']}")  # fmt: skip


def _plain(x):
    if isinstance(x, Interval):
        return {"mean": x.mean, "low": x.low, "high": x.high}
    if isinstance(x, dict):
        return {str(k): _plain(v) for k, v in x.items()}
    return x


REALISM = ("cycle", "to_score", "at_score", "stop_score", "defended_delay", "defend_length")


def realism(matches: int, seed: int, jobs: int, habits: dict | None = None) -> dict:
    """2022-2024 with and without [scoring] against the development `check` events that nobody
    tuned on: medians, `human_fit` distances, and the mean distance over every measure."""
    from concurrent.futures import ProcessPoolExecutor
    from dataclasses import replace

    from .human_fit import SEASONS, distances, loss, real, simulate

    out = {}
    with ProcessPoolExecutor(jobs) as pool:
        for year in SEASONS:
            unseen = real(year, "check", jobs)
            row = {
                "real": {k: float(np.nanmedian(unseen["rows"][k].astype(float))) for k in REALISM}
            }
            for label, scored in (("before", False), ("scored", True)):
                kept = replace(game(str(year)).habits, **(habits or {})) if scored else None
                sim = simulate(year, matches, seed, pool, jobs, habits=kept, scored=scored)
                apart = distances(sim, unseen)
                row[label] = {
                    "median": {
                        k: float(np.nanmedian(sim["rows"][k].astype(float))) for k in REALISM
                    },
                    "distance": {k: apart.get(k, float("nan")) for k in REALISM},
                    "loss": loss(apart),
                }
            out[str(year)] = row
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("action", choices=("baseline", "realism"))
    p.add_argument("--game", action="append", help="2025, 2026, ...; repeatable")
    p.add_argument("--matches", type=int, default=600)
    p.add_argument("--seed", type=int, default=20261221)
    p.add_argument("--ratios", type=float, nargs="*", default=(0.6, 0.8, 1.3, 1.6))
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--out", type=Path, default=None, help="write the numbers here as JSON")
    p.add_argument("--jobs", type=int, default=3, help="processes measuring tracks, for realism")
    args = p.parse_args()
    if args.action == "realism":
        results = realism(args.matches, 77, args.jobs)
        print(json.dumps(results, indent=1))
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(results, indent=1))
        return
    results = {}
    for name in args.game or ("2026", "2025"):
        results[name] = baseline(name, args.matches, args.seed, tuple(args.ratios), args.threads)
        show(name, results[name])
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(_plain(results), indent=1))


if __name__ == "__main__":
    main()
