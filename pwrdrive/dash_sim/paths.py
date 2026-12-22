"""How the plan on /dash/path behaves in FSD, with and without the safety filter.

    uv run python -m pwrdrive.dash_sim.paths --game 2026 --worlds 8 --seconds 120

Runs this simulator headless, FSD only, and makes a plan every 100 ms as `/dash/path` does. It
reports how many plans predict contact with a structure, how far consecutive plans disagree
(each against the one 0.1 s older, at the times both cover), and what the learned driver did.
With the filter, the plan without it is made too, to show what the filter took out.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np

from pwrdrive.learned_driving.config import TICK

from . import contract as c
from .world import DEFAULT_DRIVER, GAMES, Mode, SimWorld

PATH_TICKS = round(c.PATH_LOOPS * c.LOOP_S / TICK)


def _gaps(older: np.ndarray, newer: np.ndarray, shift_s: float, step_s: float) -> np.ndarray:
    times = shift_s + step_s * np.arange(len(newer))
    keep = times <= step_s * (len(older) - 1) + 1e-9
    grid = step_s * np.arange(len(older))
    x = np.interp(times[keep], grid, older[:, 0])
    y = np.interp(times[keep], grid, older[:, 1])
    return np.hypot(newer[keep, 0] - x, newer[keep, 1] - y)


def disagreement(older: np.ndarray, newer: np.ndarray, shift_s: float, step_s: float) -> float:
    """Mean distance between two plans at the times both cover; `newer` began `shift_s` later."""
    return float(_gaps(older, newer, shift_s, step_s).mean())


def rms_disagreement(older: np.ndarray, newer: np.ndarray, shift_s: float, step_s: float) -> float:
    """`/dash/path/meta`'s disagree: the RMS distance between two plans at the same instants,
    so that the robot's own motion between them does not count."""
    gaps = _gaps(older, newer, shift_s, step_s)
    return float(np.sqrt(np.mean(gaps**2))) if len(gaps) else 0.0


def run(game: str, driver: str, seed: int, seconds: float, shield: bool) -> dict:
    w = SimWorld(game, driver, seed=seed, shield=shield)
    w.set_mode(Mode.FSD)
    shift = PATH_TICKS * TICK
    contacts, raw_contacts, gaps = [], [], []
    older = None
    for k in range(round(seconds / TICK)):
        w.step()
        if k % PATH_TICKS:
            continue
        plan = w.predict()
        contacts.append(w.predicted_contact)
        if shield:
            w.predict(filtered=False)
            raw_contacts.append(w.predicted_contact)
        if older is not None:
            gaps.append(disagreement(older, plan, shift, w.every * TICK))
        older = plan
    counts = Counter(e.kind for e in w.events)
    return {
        "contacts": contacts,
        "raw_contacts": raw_contacts,
        "gaps": gaps,
        "arrived": counts["arrived"],
        "crashed": counts["crashed"],
        "timed_out": counts["timed_out"],
        "decisions": sum(w.interventions.values()),
        "stepped_in": sum(v for k, v in w.interventions.items() if k.name != "NONE"),
        "gave_up": w.safety_gave_up,
    }


def summary(runs: list[dict]) -> dict:
    gaps = np.concatenate([r["gaps"] for r in runs])
    out = {
        "plans": int(sum(len(r["contacts"]) for r in runs)),
        "contact": float(np.mean(np.concatenate([r["contacts"] for r in runs]))),
        "gap_mean": float(gaps.mean()),
        "gap_p90": float(np.percentile(gaps, 90)),
    }
    for key in ("arrived", "crashed", "timed_out", "decisions", "stepped_in"):
        out[key] = int(sum(r[key] for r in runs))
    raw = np.concatenate([r["raw_contacts"] for r in runs])
    if raw.size:
        out["raw_contact"] = float(raw.mean())
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--game", choices=GAMES, default="2026")
    p.add_argument("--driver", default=str(DEFAULT_DRIVER))
    p.add_argument("--worlds", type=int, default=8)
    p.add_argument("--seconds", type=float, default=120.0, help="of FSD per world")
    p.add_argument("--first-seed", type=int, default=1000)
    p.add_argument("--json", type=Path)
    args = p.parse_args()
    results = {}
    for shield in (False, True):
        start = time.perf_counter()
        runs = [run(args.game, args.driver, args.first_seed + i, args.seconds, shield)
                for i in range(args.worlds)]  # fmt: skip
        s = results["v3+shield" if shield else "v3"] = summary(runs)
        trips = s["arrived"] + s["timed_out"]
        line = (
            f"{'v3+shield' if shield else 'v3':10s} {trips} trips: {s['arrived']} arrived, "
            f"{s['crashed']} crashes, {s['timed_out']} timed out; {s['plans']} plans, "
            f"{100 * s['contact']:.1f}% predict contact"
        )
        if shield:
            line += (
                f" ({100 * s['raw_contact']:.1f}% without the filter); filter stepped in at "
                f"{100 * s['stepped_in'] / max(s['decisions'], 1):.1f}% of decisions"
            )
        line += f"; disagreement {s['gap_mean']:.3f} m mean, {s['gap_p90']:.3f} m p90"
        print(f"{line} ({time.perf_counter() - start:.0f} s)", flush=True)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps({"game": args.game, **vars(args), "results": results},
                                        indent=2, default=str) + "\n")  # fmt: skip


if __name__ == "__main__":
    main()
