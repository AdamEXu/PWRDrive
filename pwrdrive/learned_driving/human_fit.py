"""Hold simulated matches against real ones, and the measured robots the simulation draws from.

    uv run python -m pwrdrive.learned_driving.human_fit profiles     # human_play/profiles.json
    uv run python -m pwrdrive.learned_driving.human_fit tune         # hours; can be resumed
    uv run python -m pwrdrive.learned_driving.human_fit apply        # tuned habits -> human_play/
    uv run python -m pwrdrive.learned_driving.human_fit compare      # both approaches, check events
    uv run python -m pwrdrive.learned_driving.human_fit table        # matches written by human_sim

Everything here reads development events only. They are split once more by event: `fit` events
give the profiles and were used for tuning, `check` events only for judging.

Both sides are measured by `human_data.stats`. The distance between two spreads is the mean
gap between their 5th to 95th percentiles over the real standard spread, so 0 is identical and 1
is one standard deviation off. Real `check` events against real `fit` events give the distance
that people have from each other.
"""

from __future__ import annotations

import argparse
import json
import tempfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from .human_config import (
    LEVELS,
    PEOPLE,
    PLAY,
    PROFILE_COLUMNS,
    PROFILES,
    HumanConfig,
    game,
)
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
from .human_rules import close, count, forbidden
from .human_sim import OUT, play, write

SEASONS = (2022, 2023, 2024)
CHECK_EVENTS = {2022: 3, 2023: 2, 2024: 2}
SPLIT_SEED = 611
ROWS = 250  # profiles per season and level
QUANTILES = np.arange(5, 96, 5)
COUNTS = (
    "stop",
    "trip",
    "cycle",
    "around_structure",
    "around_robot",
    "follow",
    "defend",
    "contest",
    "close approach",
    "close approach in a protected place",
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
    for year, wanted in CHECK_EVENTS.items():
        big = [e for e in load("development") if e.startswith(str(year)) and len(matches[e]) >= 25]
        check += sorted(rng.choice(big, wanted, replace=False).tolist())
    return {"fit": [e for e in load("development") if e not in check], "check": check}


@cache
def _real() -> dict[str, np.ndarray]:
    table = pq.read_table(PROCESSED / "development" / "stats" / "robot_matches.parquet")
    return {c: table[c].to_numpy(zero_copy_only=False) for c in table.column_names}


def events_of(part: str) -> list[str]:
    """Development events: `fit`, `check`, or `all`."""
    return load("development") if part == "all" else split_events()[part]


def real_rows(year: int, part: str) -> dict[str, np.ndarray]:
    """Metrics per robot-match."""
    real = _real()
    pick = (real["season"] == year) & np.isin(real["event"], events_of(part))
    return {k: v[pick] for k, v in real.items()}


def profile_rows(year: int, part: str, rng: np.random.Generator) -> dict[str, list]:
    """Up to ROWS measured robot-matches per skill level."""
    rows = real_rows(year, part)
    rows["crosses"] = np.isfinite(rows["cycle"].astype(float))
    table = np.stack([rows[c].astype(float) for c in PROFILE_COLUMNS], -1)
    # A robot that hardly drove says nothing about how it drives.
    ok = np.isfinite(table).all(1) & (table[:, 0] > 0.8)
    out = {}
    for level in LEVELS:
        mine = table[ok & (rows["level"] == level)]
        out[level] = mine[rng.permutation(len(mine))[:ROWS]].round(3).tolist()
    return out


def build_profiles() -> None:
    rng = np.random.default_rng(SPLIT_SEED)
    out: dict = {"fit_events": split_events()["fit"], "columns": PROFILE_COLUMNS}
    for year in SEASONS:
        out[str(year)] = profile_rows(year, "fit", rng)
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
            near_by = close(m)
            counts["close approach"] += count(near_by)[0]
            barred, _ = forbidden(m, game(event[:4]))
            counts["close approach in a protected place"] += count(near_by & barred)[0]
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
    itineraries=None, scored: bool = False,
) -> dict:  # fmt: skip
    extra = {} if itineraries is None else {"itineraries": itineraries}
    with tempfile.TemporaryDirectory() as folder:
        played = play(str(year), matches, seed, habits=habits, scored=scored, **extra)
        path = write(str(year), played, seed, Path(folder) / "sim")
        levels = json.loads(path.with_suffix(".levels.json").read_text())
        return combine(measure_tracks(f"{year}sim", "sim", Path(folder), levels, pool, jobs))


@cache
def _cached(year: int, part: str, jobs: int) -> dict:
    path = OUT / "cache" / f"{year}_{part}.npy"
    if not path.exists():
        with ProcessPoolExecutor(jobs) as pool:
            parts = []
            for event in events_of(part):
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


# --- the other approach: real trips, driven again -------------------------------------

NODES = 70
OFF_LINE = 0.5  # m that a replayed way may stray from the real one


def _corners(path: np.ndarray) -> list[np.ndarray]:
    """The points a polyline needs to stay within `OFF_LINE` of `path`, ends left out."""
    if len(path) < 3:
        return []
    along = path[-1] - path[0]
    length = max(float(np.hypot(*along)), 1e-6)
    away = np.abs(along[0] * (path[:, 1] - path[0, 1]) - along[1] * (path[:, 0] - path[0, 0]))
    if length < OFF_LINE:
        away = np.hypot(*(path - path[0]).T) * length
    k = int(away.argmax())
    if away[k] / length <= OFF_LINE:
        return []
    return [*_corners(path[: k + 1]), path[k], *_corners(path[k:])]


def _itineraries_of(event: str) -> list[np.ndarray]:
    tracks = load_tracks(event)
    out = []
    for i in np.flatnonzero(tracks.usable.sum(1) >= MIN_ROBOTS):
        m = match_of(tracks, i)
        for r in range(6):
            if m.known[r, m.first : m.last].mean() < 0.98:
                continue
            nodes = []
            at = m.first
            for s in m.stops[r]:
                path = m.pos[r, at : s["start"]]
                nodes += [(*p, 0.0) for p in _corners(path[np.isfinite(path[:, 0])])]
                nodes.append((s["x"], s["y"], s["duration_s"]))
                at = s["end"]
            nodes = np.array(nodes[:NODES]).reshape(-1, 3)
            if r < 3:
                length, width = m.rules.size
                nodes[:, 0] = length - nodes[:, 0]
                if not m.rules.mirrored:
                    nodes[:, 1] = width - nodes[:, 1]
            if len(nodes) > 5:
                out.append(np.pad(nodes, [(0, NODES - len(nodes)), (0, 0)], constant_values=np.nan))
    return out


def itineraries(year: int, part: str = "fit") -> np.ndarray:
    """(robot-match, node, 3): where real robots went and for how long they stopped there."""
    path = OUT / "cache" / f"{year}_{part}_itineraries.npy"
    if not path.exists():
        events = [e for e in split_events()[part] if e.startswith(str(year))]
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, np.array([n for e in events for n in _itineraries_of(e)]))
    return np.load(path)


# --- tuning ---------------------------------------------------------------------------

# Habits of people, the same in every game, and habits that depend on the game: (low, high) limits.
SHARED = {
    "speed_gain": (0.9, 1.5), "accel_gain": (0.8, 2.2), "brake_gain": (0.8, 2.2),
    "side_gain": (0.8, 3.0), "effort": (0.2, 1.0), "flat_out": (2.0, 16.0),
    "wobble": (0.0, 0.5), "wobble_s": (0.3, 3.0),
    "late_brake": (0.3, 1.0), "berth": (0.0, 1.0), "room_team": (0.9, 2.6),
    "headway": (0.0, 1.0),
    "room_opponent": (0.6, 2.2), "notice_team": (0.3, 1.0), "notice_opponent": (0.1, 1.0),
    "care": (0.2, 6.0), "bend_cost": (0.2, 3.0), "wait_cost": (0.1, 2.0), "horizon": (0.6, 2.6),
    "push_on": (0.0, 1.0), "defend_s": (4.0, 16.0), "defend_spread": (0.3, 1.0),
    "defend_gap": (0.8, 1.5), "defend_angle": (0.0, 2.6), "creep": (0.2, 1.5),
}  # fmt: skip
BY_GAME = {
    "dwell_gain": (0.3, 1.5), "errand": (0.0, 1.0), "direct": (0.0, 1.0), "detours": (0.0, 4.0),
    "detour_spread": (0.2, 3.5), "hesitate": (0.0, 1.0), "short_stop": (0.1, 1.2),
    "pickup_stop": (0.3, 1.5), "again": (0.0, 0.8), "pass_through": (0.0, 0.5),
    "loyalty": (0.0, 1.0), "near": (1.5, 60.0), "lane": (0.0, 2.5), "defenders": (0.0, 0.6),
    "keen": (0.0, 1.0), "casual": (0.0, 0.05), "shuffle": (0.0, 1.0),
}  # fmt: skip
CANDIDATES = 12  # candidates per round
STEP = 0.05  # of a limit's width, at the start


def _pack(cfg: HumanConfig, space: dict) -> np.ndarray:
    parts = [(np.atleast_1d(getattr(cfg, k)) - lo) / (hi - lo) for k, (lo, hi) in space.items()]
    return np.concatenate(parts).astype(float)


def _unpack(x: np.ndarray, space: dict) -> dict:
    out, at = {}, 0
    for k, (lo, hi) in space.items():
        size = np.size(getattr(HumanConfig(), k))
        v = lo + (hi - lo) * np.clip(x[at : at + size], 0, 1)
        at += size
        if size == 2:
            v = np.sort(v)
        out[k] = round(float(v[0]), 3) if size == 1 else tuple(v.round(3).tolist())
    return out


def tune(rounds: int, matches: int, jobs: int, folder: Path) -> None:
    """A separable evolution strategy. Shared habits are ranked by their mean loss over the
    three games, a game's own habits by the loss in that game."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "state.json"
    if path.exists():
        state = json.loads(path.read_text())
    else:
        habits = {y: game(str(y)).habits for y in SEASONS}
        start = [_pack(habits[SEASONS[0]], SHARED)]
        start += [_pack(habits[y], BY_GAME) for y in SEASONS]
        state = {"round": 0, "mean": [m.tolist() for m in start],
                 "step": [[STEP] * len(m) for m in start], "history": []}  # fmt: skip
    weights = np.log(CANDIDATES / 2 + 0.5) - np.log(np.arange(1, CANDIDATES // 2 + 1))
    weights /= weights.sum()
    targets = {y: real(y, "fit", jobs) for y in SEASONS}
    with ProcessPoolExecutor(jobs) as pool:
        for k in range(state["round"], rounds):
            rng = np.random.default_rng([SPLIT_SEED, k])
            mean, step = ([np.array(v) for v in state[n]] for n in ("mean", "step"))
            # Mirrored pairs; every candidate of a round plays the same seeds.
            half = [rng.normal(size=(CANDIDATES // 2, len(m))) for m in mean]
            z = [np.concatenate((h, -h)) for h in half]
            x = [np.clip(m + s * e, 0, 1) for m, s, e in zip(mean, step, z, strict=True)]
            score = np.zeros((CANDIDATES, len(SEASONS)))
            for c in range(CANDIDATES):
                for q, year in enumerate(SEASONS):
                    habits = HumanConfig(
                        **_unpack(x[0][c], SHARED), **_unpack(x[q + 1][c], BY_GAME)
                    )
                    played = simulate(year, matches, 1000 + k, pool, jobs, habits=habits)
                    score[c, q] = loss(distances(played, targets[year]))
            for b in range(len(mean)):
                ranks = np.argsort(score.mean(1) if b == 0 else score[:, b - 1])[: CANDIDATES // 2]
                moved = (x[b][ranks] - mean[b]) / step[b]
                mean[b] = mean[b] + step[b] * (weights @ moved)
                rate = 0.15
                wide = weights @ moved**2 + 1e-9
                step[b] = np.clip(step[b] * np.exp(0.5 * rate * (wide - 1)), 0.01, 0.2)
            state["round"] = k + 1
            state["mean"], state["step"] = ([v.tolist() for v in vs] for vs in (mean, step))
            state["history"].append(score.mean(0).tolist())
            state["habits"] = {"shared": _unpack(mean[0], SHARED)} | {
                str(y): _unpack(mean[q + 1], BY_GAME) for q, y in enumerate(SEASONS)
            }
            path.with_suffix(".part").write_text(json.dumps(state, indent=1))
            path.with_suffix(".part").replace(path)
            print(k + 1, score.mean(0).round(3), score.min(0).round(3), flush=True)


def load_simulated(folder: Path, year: int, pool, jobs: int) -> dict:
    """What `human_sim --out folder` wrote, in the shape of `simulate`."""
    levels = json.loads((folder / "tracks" / f"{year}sim.levels.json").read_text())
    parts = measure_tracks(f"{year}sim", folder.name, folder.parent, levels, pool, jobs)
    return combine(parts)


def table(folder: Path, part: str, jobs: int) -> None:
    """Real and simulated spreads side by side: 10th, 50th and 90th percentile."""
    show = lambda rows, k: " ".join(  # noqa: E731
        f"{v:7.2f}" for v in np.nanpercentile(rows[k].astype(float), (10, 50, 90))
    )
    with ProcessPoolExecutor(jobs) as pool:
        for year in SEASONS:
            people, robots = real(year, part, jobs), load_simulated(folder, year, pool, jobs)
            apart = distances(robots, people)
            print(f"{year}: mean distance {loss(apart):.3f}; real {part} events, then simulated")
            for k in METRICS:
                if k in apart:
                    a, b = show(people["rows"], k), show(robots["rows"], k)
                    print(f"  {k:22}{a}  |{b}  |{apart[k]:6.2f}")
            for k in COUNTS:
                a, b = people["per_match"][k], robots["per_match"][k]
                print(f"  {k + ' per match':44}{a:8.2f}{b:8.2f}{apart[k + ' per match']:8.2f}")
            for k in ("speed_p95", "accel_p95", "cycle"):
                mid = [
                    [np.nanmedian(s["rows"][k][s["rows"]["level"] == v].astype(float))
                     for v in LEVELS] for s in (people, robots)
                ]  # fmt: skip
                print(f"  {k} by level", *(np.round(m, 2).tolist() for m in mid))
            for k, v in apart.items():
                if any(w in k for w in ("opponents", "teammates")):
                    print(f"  {k:44}{v:24.2f}")


def compare(matches: int, jobs: int) -> dict:
    """Both approaches and real `fit` events against the `check` events nobody tuned on."""
    out: dict = {}
    with ProcessPoolExecutor(jobs) as pool:
        for year in SEASONS:
            unseen = real(year, "check", jobs)
            ways = {
                "other real events": real(year, "fit", jobs),
                "rules and habits": simulate(year, matches, 77, pool, jobs),
                "real trips replayed": simulate(
                    year, matches, 77, pool, jobs, itineraries=itineraries(year)
                ),
            }
            out[str(year)] = {k: distances(v, unseen) for k, v in ways.items()}
    return out


TUNED = "\n# Tuned by `human_fit tune`, written by `human_fit apply`.\n[habits]\n"
UNSEEN = {"2025": ("2023", "2024")}  # games without recordings take the mean of these


def _toml(habits: dict) -> str:
    show = lambda v: f"[{', '.join(map(str, v))}]" if isinstance(v, list) else str(v)  # noqa: E731
    return "".join(f"{k} = {show(v)}\n" for k, v in habits.items())


def apply(folder: Path) -> None:
    """Write the tuned habits into human_play/."""
    habits = json.loads((folder / "state.json").read_text())["habits"]
    PEOPLE.write_text(
        "# How people drive, the same in every game. Tuned by `human_fit tune`, written by\n"
        "# `human_fit apply`; `HumanConfig` explains the names.\n" + _toml(habits["shared"])
    )
    for name, sources in UNSEEN.items():
        habits[name] = {
            k: np.mean([habits[s][k] for s in sources], axis=0).round(3).tolist()
            for k in habits[sources[0]]
        }
    for name in (*map(str, SEASONS), *UNSEEN):
        path = PLAY / f"{name}.toml"
        path.write_text(path.read_text().split(TUNED)[0] + TUNED + _toml(habits[name]))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("action", choices=("profiles", "tune", "apply", "compare", "table"))
    p.add_argument("--rounds", type=int, default=40)
    p.add_argument("--matches", type=int, default=90)
    p.add_argument("--jobs", type=int, default=3)
    p.add_argument("--folder", type=Path, default=OUT / "tune")
    p.add_argument("--simulated", type=Path, default=OUT / "matches", help="for `table`")
    p.add_argument("--events", choices=("fit", "check", "all"), default="all", help="for `table`")
    args = p.parse_args()
    if args.action == "profiles":
        build_profiles()
    elif args.action == "apply":
        apply(args.folder)
    elif args.action == "table":
        table(args.simulated, args.events, args.jobs)
    elif args.action == "compare":
        result = compare(args.matches, args.jobs)
        (OUT / "compare.json").write_text(json.dumps(result, indent=1))
        for year, ways in result.items():
            print(year, *(f"{k}: {loss(d):.3f}" for k, d in ways.items()), sep="   ")
            for k in ways["rules and habits"]:
                print(f"  {k:48}" + "".join(f"{d.get(k, np.nan):10.2f}" for d in ways.values()))
    else:
        tune(args.rounds, args.matches, args.jobs, args.folder)


if __name__ == "__main__":
    main()
