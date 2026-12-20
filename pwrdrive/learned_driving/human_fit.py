"""Hold simulated matches against real ones, and the measured robots the simulation draws from.

    uv run python -m pwrdrive.learned_driving.human_fit profiles     # human_play/profiles.json
    uv run python -m pwrdrive.learned_driving.human_fit compare      # both approaches, unseen events

Everything here reads development events only. They are split once more by event: `fit` events
give the profiles and were used for tuning, `check` events only for judging.

Both sides are measured by `human_data.stats`. The distance between two spreads is the mean
gap between their 5th to 95th percentiles over the real standard spread, so 0 is identical and 1
is one standard deviation off. Real `check` events against real `fit` events give the distance
that people have from each other.
"""

from __future__ import annotations

import json
import tempfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from .human_config import LEVELS, PROFILE_COLUMNS, PROFILES, HumanConfig
from .human_data.clean import MIN_ROBOTS, PROCESSED, load_tracks
from .human_data.segments import (
    ENDGAME,
    SHIFTS,
    Match,
    label,
    match_of,
)
from .human_data.split import load
from .human_data.stats import TOUCHING, approaches, closeness, measure
from .human_sim import play, write

SEASONS = (2022, 2023, 2024)
CHECK_EVENTS = {2022: 3, 2023: 2, 2024: 2}
SPLIT_SEED = 611
ROWS = 250  # profiles per season and level
QUANTILES = np.arange(5, 96, 5)
# Robots that were not part of the fit; how often each label occurs, per match of six robots.
COUNTS = (
    "stop",
    "trip",
    "cycle",
    "around_structure",
    "around_robot",
    "follow",
    "defend",
    "contest",
)
METRICS = (
    "moving_share", "speed_median", "speed_p95", "accel_p95", "brake_p95", "side_accel_p95",
    "turn_rate_median", "turn_rate_p90", "trip_winding", "trip_peak_speed", "stops_per_min",
    "touch_and_go_share", "stop_median", "stop_p90", "stop_score", "stop_pickup", "cycle",
    "to_score", "at_score", "to_pickup", "at_pickup", "pass_team", "pass_opponent",
    "structure_clearance", "bend_pass", "bend_sideways", "follow_gap", "follow_seconds",
    "defend_length", "defend_gap", "defend_goal_side", "defend_touching", "defended_headway",
    "defended_delay",
)  # fmt: skip


@cache
def split_events() -> dict[str, list[str]]:
    rng = np.random.default_rng(SPLIT_SEED)
    matches = defaultdict(set)
    for row in _real()["key"]:
        matches[row.split("_")[0]].add(row)
    check = []
    for year, count in CHECK_EVENTS.items():
        big = [e for e in load("development") if e.startswith(str(year)) and len(matches[e]) >= 25]
        check += sorted(rng.choice(big, count, replace=False).tolist())
    return {"fit": [e for e in load("development") if e not in check], "check": check}


@cache
def _real() -> dict[str, np.ndarray]:
    table = pq.read_table(PROCESSED / "development" / "stats" / "robot_matches.parquet")
    return {c: table[c].to_numpy(zero_copy_only=False) for c in table.column_names}


def real_rows(year: int, part: str) -> dict[str, np.ndarray]:
    """Metrics per robot-match of the `fit` or `check` events, or of `all`."""
    real = _real()
    events = load("development") if part == "all" else split_events()[part]
    pick = (real["season"] == year) & np.isin(real["event"], events)
    return {k: v[pick] for k, v in real.items()}


def build_profiles() -> None:
    rng = np.random.default_rng(SPLIT_SEED)
    out: dict = {"fit_events": split_events()["fit"], "columns": PROFILE_COLUMNS}
    for year in SEASONS:
        rows = real_rows(year, "fit")
        table = np.stack([rows[c].astype(float) for c in PROFILE_COLUMNS], -1)
        # A robot that hardly drove says nothing about how it drives.
        ok = np.isfinite(table).all(1) & (table[:, 0] > 0.8)
        out[str(year)] = {}
        for level in LEVELS:
            mine = table[ok & (rows["level"] == level)]
            mine = mine[rng.permutation(len(mine))[:ROWS]]
            out[str(year)][level] = mine.round(3).tolist()
    PROFILES.write_text(json.dumps(out) + "\n")


# --- measuring ------------------------------------------------------------------------


def chunk(args):
    """(rows, label counts, closeness, approaches) of some matches of one event."""
    event, split, root, indices, levels = args
    tracks = load_tracks(event, split, Path(root))
    rows, counts, near, course = [], defaultdict(float), {}, defaultdict(list)
    for i in indices:
        for shift in (0, *SHIFTS):
            m: Match = match_of(tracks, i, shift)
            window = slice(m.first, m.last - ENDGAME)
            near[shift > 0] = near.get(shift > 0, 0) + closeness(m, window)
            course[shift > 0] += approaches(m, window)
            if shift:
                continue
            found = label(m)
            for name, some in found.items():
                counts[name] += sum(r["end"] <= window.stop for r in some)
            for r, row in enumerate(measure(m, found)):
                if row:
                    team = str(tracks.teams[i, r])
                    rows.append({"key": str(tracks.keys[i]), "level": levels.get(team), **row})
    return rows, dict(counts), near, dict(course), len(indices)


def combine(parts) -> dict:
    rows = [r for p in parts for r in p[0]]
    matches = sum(p[4] for p in parts)
    real, chance = ([c for p in parts for c in p[3].get(s, [])] for s in (False, True))
    out = {
        "rows": {k: np.array([r[k] for r in rows]) for k in rows[0]},
        "per_match": {k: sum(p[1].get(k, 0) for p in parts) / matches for k in COUNTS},
        "matches": matches,
        "approaches": {False: real, True: chance},
    }
    near = {s: sum(p[2][s] for p in parts) for s in (False, True)}
    out["near"] = near[False] / np.maximum(near[True] / len(SHIFTS), 1.0)
    out["excess"], out["touching"] = {}, {}
    for same in (False, True):
        mine, other = ([c for c in group if c[0] == same] for group in (real, chance))
        curve = np.nanmean([c[1] for c in mine], 0) - np.nanmean([c[1] for c in other], 0)
        out["excess"][same] = curve
        out["touching"][same] = np.mean([c[2] < TOUCHING for c in mine]) / np.mean(
            [c[2] < TOUCHING for c in other]
        )
    return out


def measure_tracks(event: str, split: str, root: Path, levels: dict, pool, jobs: int) -> list:
    tracks = load_tracks(event, split, root)
    good = np.flatnonzero(tracks.usable.sum(1) >= MIN_ROBOTS)
    some = [good[k :: 2 * jobs] for k in range(2 * jobs) if len(good[k :: 2 * jobs])]
    return list(pool.map(chunk, [(event, split, str(root), s, levels) for s in some]))


def simulate(
    year: int, matches: int, seed: int, pool, jobs: int, *, habits: HumanConfig | None = None,
    itineraries=None,
) -> dict:  # fmt: skip
    extra = {} if itineraries is None else {"itineraries": itineraries}
    with tempfile.TemporaryDirectory() as folder:
        played = play(str(year), matches, seed, habits=habits, **extra)
        path = write(str(year), played, seed, Path(folder) / "sim")
        levels = json.loads(path.with_suffix(".levels.json").read_text())
        return combine(measure_tracks(f"{year}sim", "sim", Path(folder), levels, pool, jobs))


@cache
def _cached(year: int, part: str, jobs: int) -> dict:
    path = PROCESSED.parent.parent / "human_sim" / "cache" / f"{year}_{part}.npy"
    if not path.exists():
        with ProcessPoolExecutor(jobs) as pool:
            parts = []
            for event in split_events()[part]:
                if event.startswith(str(year)):
                    parts += measure_tracks(event, "development", PROCESSED, {}, pool, jobs)
        result = combine(parts)
        result["rows"] = {k: v for k, v in real_rows(year, part).items() if k not in ("team",)}
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, result, allow_pickle=True)
    return np.load(path, allow_pickle=True).item()


def real(year: int, part: str, jobs: int = 3) -> dict:
    """The real side in the shape of `simulate`, measured once and kept."""
    return _cached(year, part, jobs)


def spread(values) -> np.ndarray:
    values = np.asarray(values, float)
    values = values[np.isfinite(values)]
    return (
        np.percentile(values, QUANTILES) if len(values) >= 10 else np.full(len(QUANTILES), np.nan)
    )


def distances(a: dict, b: dict) -> dict[str, float]:
    """How far `a` is from the real `b`, by metric, skill level and habit toward others."""
    out = {}
    for k in METRICS:
        x, y = spread(a["rows"][k]), spread(b["rows"][k])
        if not np.isfinite(y).all():
            continue
        out[k] = (
            float(np.abs(x - y).mean() / ((y[-2] - y[1]) / 2.56)) if np.isfinite(x).all() else 2.0
        )
    for k in ("speed_p95", "accel_p95", "cycle"):
        for level in LEVELS:
            x, y = (spread(s["rows"][k][s["rows"]["level"] == level]) for s in (a, b))
            out[f"{k}, {level}"] = float(np.abs(x - y).mean() / ((y[-2] - y[1]) / 2.56))
    for k in COUNTS:
        ratio = (a["per_match"][k] + 0.02) / (b["per_match"][k] + 0.02)
        out[f"{k} per match"] = float(abs(np.log(ratio)))
    for same, who in ((False, "opponents"), (True, "teammates")):
        out[f"swerving, {who}"] = float(
            np.abs(a["excess"][same][:16] - b["excess"][same][:16]).mean() / 0.15
        )
        out[f"touching, {who}"] = float(abs(a["touching"][same] - b["touching"][same]) / 0.25)
        out[f"closeness, {who}"] = float(
            np.abs(a["near"][int(same)][4:25] - b["near"][int(same)][4:25]).mean() / 0.3
        )
    return out


def loss(d: dict[str, float]) -> float:
    return float(np.mean([min(v, 2.0) if np.isfinite(v) else 2.0 for v in d.values()]))
