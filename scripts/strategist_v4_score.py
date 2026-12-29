"""The two arms of `scripts.strategist_v4_test` compared, and the nine marks of the v4.0 test.

    uv run python -m scripts.strategist_v4_score --first 1002100 --seeds 30 DIR [DIR ...]

The folders are those the matches were played into, on one machine or several. Nothing is compared
unless both arms have every seed and all rows are of one commit without changes, one simulator, one
shooting rate, one field, one stamp, one length and the same two files. A seed that crashed
twice is left out in both arms with `--drop`. Intervals are 95% paired bootstraps over seeds.
"""

from __future__ import annotations

import argparse
import json
import math
from math import comb
from pathlib import Path

import numpy as np

from pwrdrive.strategist.setup import FIELD, SHOTS_PER_S
from scripts.strategist_experiment import HAND, V4
from scripts.strategist_mujoco import WHERE

SAME = ("commit", "dirty", "sim", "shots", "field", "setup", "sensors", "start", "until")
FILES = ("policy_sha", "driver_sha")
KEYS = (
    "margin", "for", "against", "ours", "theirs", "scored", "passed", "taken", "missed",
    "wasted", "bumped", "bumps", "bumped_other", "scraped", "scrapes", "scraped_pushed", "hard",
    "rammed", "rams", "crashed", "crashes", "struck", "strikes", "damage", "stuck_s", "still_s",
    "stalled_s", "lean_s", "penalties", "given", "drew", "illegal", "tipped", "broke",
    "mean_speed", "pose_error", "steered",
)  # fmt: skip
MORE = 1.2  # times the hand-written strategy's contacts
PENALTIES = 2  # more than the hand-written strategy's, over all matches
DRAWS = 10_000


def problems(rows: list[dict], seeds: list[int], sim: str, shots: float, field: str) -> list[str]:
    """Why these rows cannot be compared."""
    bad = []
    for k in SAME:
        found = {json.dumps(r.get(k)) for r in rows}
        if len(found) > 1:
            bad.append(f"mixed {k}: {', '.join(sorted(found))}")
        if any(r.get(k) is None for r in rows):
            bad.append(f"rows without {k}")
    if any(r.get("dirty") for r in rows):
        bad.append("played with uncommitted code")
    for k, want in (("sim", sim), ("shots", shots), ("field", field)):
        if any(r.get(k) != want for r in rows):
            bad.append(f"{k} is not {want} in all rows")
    for k in FILES:
        found = {r.get(k) for r in rows if r.get("arm") == V4}
        if len(found) > 1 or None in found:
            bad.append(f"{V4}: not one {k}, but {sorted(map(str, found))}")
        if any(k not in r or r[k] is not None for r in rows if r.get("arm") == HAND):
            bad.append(f"{HAND} has a {k}, or does not say that it has none")
    seen: dict[tuple, dict] = {}
    for r in rows:
        key = r.get("arm"), r.get("seed")
        if key[0] not in (HAND, V4) or key[1] not in seeds:
            bad.append(f"{key} is not part of this test")
            continue
        if r.get("me") != key[1] % 6:
            bad.append(f"{key} was not played from place {key[1] % 6}")
        if key in seen and _played(seen[key]) != _played(r):
            bad.append(f"{key} was played twice, with different results")
        seen[key] = r
        full = _full(r)
        lacks = [k for k in KEYS if not math.isfinite(full[k])]
        if lacks:
            bad.append(f"{key} lacks {lacks}")
    missing = [(a, s) for s in seeds for a in (HAND, V4) if (a, s) not in seen]
    if missing:
        bad.append(f"missing {missing}")
    return bad


def _played(r: dict) -> dict:
    return {k: v for k, v in r.items() if k != "wall"}


def _full(r: dict) -> dict:
    r = {k: r.get(k) for k in r.keys() | {"for", "against", "stalled", "leant", *KEYS}}
    known = {k: v if isinstance(v, (int, float)) else math.nan for k, v in r.items()}
    get = known.__getitem__
    return known | dict(
        margin=get("for") - get("against"), hard=get("rammed") + get("crashed"),
        bumped_other=get("bumped") - get("bumps"), scraped_pushed=get("scraped") - get("scrapes"),
        stalled_s=0.02 * get("stalled"), lean_s=0.02 * get("leant"),
    )  # fmt: skip


def sign(d: np.ndarray) -> float:
    """The exact sign test, two-sided."""
    n, m = int((d != 0).sum()), int((d > 0).sum())
    k = max(m, n - m)
    return min(1.0, 2 * sum(comb(n, j) for j in range(k, n + 1)) / 2**n) if n else 1.0


class Pairs:
    def __init__(self, rows: list[dict], seeds: list[int]):
        by = {(r["arm"], r["seed"]): _full(r) for r in rows}
        self.of = {a: {k: np.array([float(by[a, s][k]) for s in seeds]) for k in KEYS}
                   for a in (V4, HAND)}  # fmt: skip
        n = len(seeds)
        self.seeds, self.pick = seeds, np.random.default_rng(0).integers(0, n, (DRAWS, n))

    def range(self, x) -> tuple[float, float, float]:
        return (x.mean(), *np.quantile(x[self.pick].mean(1), (0.025, 0.975)))

    def share(self, x, h) -> tuple[float, float, float]:
        a, b = x[self.pick].mean(1), h[self.pick].mean(1)
        some = b > 0.0
        ends = np.quantile(a[some] / b[some], (0.025, 0.975)) if some.any() else (np.nan, np.nan)
        return (x.mean() / h.mean() if h.any() else np.nan, *ends)


def marks(p: Pairs) -> list[tuple[str, bool, str]]:
    """(name, passed, what it goes by) of the nine."""
    a, b = p.of[V4], p.of[HAND]
    lead = p.range(a["margin"] - b["margin"])
    won = int((a["margin"] > b["margin"]).sum())
    out = [("lead", lead[1] > 0.0, f"{_ci(lead)}, {won} of {len(p.seeds)} pairs won")]
    for k in ("bumped", "scraped", "hard"):
        x, h = a[k], b[k]
        out.append((k, x.mean() <= MORE * h.mean(), f"x{_ci(p.share(x, h))} (limit x{MORE}), "
                    + _totals(x, h)))  # fmt: skip
    rare = lambda x, h: f"{_totals(x, h)}, sign test p {sign(x - h):.3f}"  # noqa: E731
    x, h = a["penalties"], b["penalties"]
    out.append(("penalties", x.sum() - h.sum() <= PENALTIES, f"{rare(x, h)} (limit +{PENALTIES})"))
    x, h = a["struck"], b["struck"]
    out.append(("struck", x.mean() <= h.mean(), f"{_ci(p.range(x - h))}, {_totals(x, h)}"))
    for k in ("illegal", "tipped", "broke"):
        out.append((k, a[k].sum() <= b[k].sum(), rare(a[k], b[k])))
    return out


def _totals(x, h) -> str:
    return f"totals {x.sum():.0f} and {h.sum():.0f}"


def _ci(v) -> str:
    return "{:.2f} [{:.2f}, {:.2f}]".format(*v)


def report(p: Pairs, about: dict) -> str:
    out = [f"{len(p.seeds)} pairs, seeds {p.seeds[0]} to {p.seeds[-1]}"]
    out += [f"{k:12s} {about[k]}" for k in (*SAME, *FILES)]
    out.append(f"\n{'mean a match':15s}{V4:26s}{HAND:26s}{V4} - {HAND}")
    for k in KEYS:
        x, h = p.of[V4][k], p.of[HAND][k]
        out.append(f"{k:15s}{_ci(p.range(x)):26s}{_ci(p.range(h)):26s}{_ci(p.range(x - h))}")
    out.append("")
    found = marks(p)
    for n, (name, passed, why) in enumerate(found, 1):
        out.append(f"{n} {name:10s} {'PASS' if passed else 'FAIL'}  {why}")
    for k in ("penalties", "illegal", "tipped", "broke"):
        for a in (V4, HAND):
            who = [s for s, v in zip(p.seeds, p.of[a][k], strict=True) if v]
            if who:
                out.append(f"  {k} of {a}: seeds {who}")
    failed = [name for name, passed, _ in found if not passed]
    out.append("PASS" if not failed else f"FAIL: {', '.join(failed)}")
    return "\n".join(out)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("folders", type=Path, nargs="+")
    p.add_argument("--first", type=int, required=True, help="the first seed")
    p.add_argument("--seeds", type=int, required=True)
    p.add_argument("--drop", type=int, nargs="*", default=[], help="seeds that crashed twice")
    p.add_argument("--where", choices=WHERE, default=WHERE[0])
    p.add_argument("--shots", type=float, default=SHOTS_PER_S)
    p.add_argument("--field", default=FIELD)
    a = p.parse_args(argv)
    every = range(a.first, a.first + a.seeds)
    if set(a.drop) - set(every):
        p.error("--drop names seeds that are not part of this test")
    seeds = [s for s in every if s not in a.drop]
    if not seeds:
        p.error("no seeds left")
    files = [d / "matches.jsonl" for d in a.folders]
    rows = [json.loads(x) for f in files for x in f.read_text().splitlines()]
    rows = [r for r in rows if r.get("seed") not in a.drop]
    bad = problems(rows, seeds, a.where, a.shots, a.field)
    if bad:
        raise SystemExit("these matches cannot be compared:\n  " + "\n  ".join(bad))
    if a.drop:
        print("left out in both arms:", sorted(a.drop))
    print(report(Pairs(rows, seeds), next(r for r in rows if r["arm"] == V4)))


if __name__ == "__main__":
    main()
