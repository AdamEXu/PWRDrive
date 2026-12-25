"""Is a simulator as close to MuJoCo as MuJoCo is to itself on other seeds?"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.stats import norm
from scipy.stats import t as student_t

from .behaviours import ALL
from .store import fingerprint

DRAWS = 400
QUANTILE, MARGIN = 0.99, 1.5
ENOUGH = 4  # runs, below which MuJoCo's own spread is not known
GRID = (np.arange(200) + 0.5) / 200
OFTEN = 0.1  # share of runs, below which nobody would miss a thing happening


@dataclass
class Result:
    behaviour: str
    condition: str
    metric: str
    unit: str
    reference: float
    spread: float  # sd of the reference's values
    candidate: float
    apart: float
    limit: float
    note: str = ""

    @property
    def ratio(self) -> float:
        return self.apart / self.limit if self.limit else math.inf

    @property
    def ok(self) -> bool:
        return not self.note and self.apart <= self.limit


def _quantiles(values: np.ndarray) -> np.ndarray:
    return np.sort(values)[np.minimum((GRID * len(values)).astype(int), len(values) - 1)]


def _apart(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Difference of the averages, and the mean distance between the distributions."""
    return np.array([abs(a.mean() - b.mean()), np.abs(_quantiles(a) - _quantiles(b)).mean()])


def _pick(runs, n, rng):
    return [runs[k] for k in rng.integers(0, len(runs), n)]


def limits(reference: list[list[float]], runs: int, floor: float, rng) -> np.ndarray:
    """How far apart two sets of the reference's own runs get, of the sizes compared."""
    full = [np.array(r) for r in reference if len(r)]
    if all(np.isin(r, (0.0, 1.0)).all() for r in full):
        full += [np.zeros(1), np.ones(1)]  # a thing never seen in n runs can still happen
    n = len(full)
    null = [
        _apart(np.concatenate(_pick(full, n, rng)), np.concatenate(_pick(full, runs, rng)))
        for _ in range(DRAWS)
    ]
    few = student_t.ppf(QUANTILE, n - 1) / norm.ppf(QUANTILE) if n > 1 else math.inf
    return np.maximum(MARGIN * few * np.quantile(null, QUANTILE, axis=0), floor)


def compare(name, condition, metric, reference, candidate, rng) -> Result:
    m = ALL[name].metrics[metric]
    a, b = [r for r in reference if len(r)], [r for r in candidate if len(r)]
    pa, pb = len(a) / len(reference), len(b) / len(candidate)
    x, y = (np.concatenate(r) if r else np.array([math.nan]) for r in (a, b))
    row = dict(
        behaviour=name,
        condition=condition,
        metric=metric,
        unit=m.unit,
        reference=float(x.mean()),
        spread=float(x.std()),
        candidate=float(y.mean()),
    )
    pooled = (len(a) + len(b)) / (len(reference) + len(candidate))
    noise = math.sqrt(pooled * (1 - pooled) * (1 / len(reference) + 1 / len(candidate)))
    often = max(OFTEN, 3.0 * noise + 1.0 / min(len(reference), len(candidate)))
    if abs(pa - pb) > often:
        return Result(
            **row,
            apart=abs(pa - pb),
            limit=often,
            note=f"happens in {pb:.0%} of the runs, not {pa:.0%}",
        )
    if not a or not b:
        return Result(**row, apart=0.0, limit=1.0)
    apart = _apart(x, y)
    if (apart <= m.floor).all():
        return Result(**row, apart=float(apart.max()), limit=m.floor)
    limit = limits(reference, len(b), m.floor, rng)
    worst = int(np.argmax(apart / limit))
    return Result(**row, apart=float(apart[worst]), limit=float(limit[worst]))


def check_scenarios(reference: dict[str, dict]) -> None:
    for name, want in reference.items():
        if name in ALL and want["scenarios"] != fingerprint(
            ALL[name].scenarios(want["split"], want["runs"])
        ):
            raise SystemExit(
                f"{name}: the scenarios have changed since the reference was made; record it"
            )


def score(reference: dict[str, dict], candidate: dict[str, dict]) -> list[Result]:
    check_scenarios({n: r for n, r in reference.items() if n in candidate})
    rng, out = np.random.default_rng(0), []
    for name, got in candidate.items():
        want = reference.get(name)
        if want is None:
            continue
        for c, metrics in want["conditions"].items():
            for metric, runs in metrics.items():
                other = got["conditions"].get(c, {}).get(metric)
                if metric not in ALL[name].metrics or not other or None in other:
                    continue
                out.append(compare(name, c, metric, runs, other, rng))
    return out


def judged(entry: dict) -> bool:
    return entry["runs"] >= ENOUGH


def failures(results: list[Result], reference: dict[str, dict]) -> list[Result]:
    return [r for r in results if not r.ok and judged(reference[r.behaviour])]


def table(results: list[Result], reference: dict[str, dict], every: bool = False) -> str:
    lines = [f"{'':4} {'behaviour':44} {'numbers ok':>10}  furthest off"]
    for name in dict.fromkeys(r.behaviour for r in results):
        rows = [r for r in results if r.behaviour == name]
        bad = sorted((r for r in rows if not r.ok), key=lambda r: -r.ratio)
        mark = "" if not reference[name]["provisional"] else " (*)"
        worst = bad[0] if bad else max(rows, key=lambda r: r.ratio)
        verdict = "FAIL" if bad else "ok"
        if not judged(reference[name]):
            verdict = "few"
        lines.append(
            f"{verdict:4} {name + mark:44} "
            f"{len(rows) - len(bad):>5}/{len(rows):<4}  {describe(worst)}"
        )
        lines += [f"{'':8}{describe(r)}" for r in (rows if every else bad[1:6])]
    for name in reference:
        if name not in {r.behaviour for r in results}:
            lines.append(f"{'--':4} {name:44} {'not run':>10}")
    if any(r["provisional"] for r in reference.values()):
        lines.append(
            f"(*) provisional, to be made again with `regenerate`; "
            f"few: under {ENOUGH} runs, not judged"
        )
    return "\n".join(lines)


def describe(r: Result) -> str:
    text = f"{r.condition}: {r.metric} {r.candidate:.3g} {r.unit}, MuJoCo {r.reference:.3g}"
    return (
        f"{text}; {r.note}"
        if r.note
        else f"{text} +- {r.spread:.2g}; off {r.apart:.2g} of {r.limit:.2g} allowed"
    )
