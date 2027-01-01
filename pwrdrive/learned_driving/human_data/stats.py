"""How humans move, as numbers that simulated opponents can be held against.

    uv run python -m pwrdrive.learned_driving.human_data.stats --split development

Writes to processed/<split>/stats/
  robot_matches.parquet   one row per robot and match with every metric below; the sample unit
  summary.json            per season and skill level: spread over robot-matches and a 95% interval
                          of the median from resampling whole events
  curves.json             closeness against chance, swerving against chance

To measure simulated robots the same way, put their tracks into a `segments.Match` and call
`measure`. Speeds and accelerations come from 0.7 s fits, so short peaks are understated, and
nothing here resolves a reaction finer than about half a second.

Metrics (metres, seconds, degrees; main part of teleop, without the last 30 s)
  moving_share, speed_median, speed_p95   over time, the last two while moving
  accel_p95, brake_p95                    change of speed over 0.5 s, per second
  side_accel_p95, turn_rate_median, turn_rate_p90      of the path, not of the chassis
  trip_winding                            path over shortest way round the structures
  trip_peak_speed                         on trips of 4 m or more
  stops_per_min, touch_and_go_share, stop_median, stop_p90, stop_score, stop_pickup
  cycle, to_score, at_score, to_pickup, at_pickup
  pass_team, pass_opponent                centre distance when driving past within 2 m
  structure_clearance                     centre to the surface it went around
  bend_pass, bend_sideways                passing distance and side step when going round a robot
  follow_gap, follow_seconds              behind an opponent
  defend_s, defend_episodes, defend_length, defend_gap, defend_goal_side, defend_touching
  defended_s, defended_headway, defended_delay     ground covered in 3 s over the robot's usual,
                                          and the seconds per encounter that this costs it
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from ...workers import WorkerPool, add_memory_options
from .clean import DT, MIN_ROBOTS, PROCESSED, load_tracks
from .download import RAW
from .segments import ENDGAME, SHIFTS, Match, angle, encounters, label, match_of, read
from .split import load

MOVING = 0.3  # m/s
LEVELS = ("low", "middle", "high")
GAP_EDGES = np.arange(0, 4.01, 0.1)
APPROACH_S = np.arange(0, 2.01, 0.1)
HEADWAY_S = 3.0
TOUCHING = 1.1  # m between centres
BOOTSTRAP = 1000


def skill(event: str) -> dict[str, float]:
    """Each team's share of its alliances' scores in qualification, by least squares."""
    matches = json.loads((RAW / "matches" / f"{event}.json").read_text())
    rows, scores = [], []
    for match in matches:
        if match["comp_level"] != "qm":
            continue
        for side in match["alliances"].values():
            if side["score"] is not None and side["score"] >= 0:
                rows.append(side["team_keys"])
                scores.append(side["score"])
    teams = sorted({t for row in rows for t in row})
    if not teams:
        return {}
    design = np.array([[t in row for t in teams] for row in rows], float)
    # A little pull toward the average keeps short schedules from blowing up.
    mean = np.mean(scores) / 3
    left = design.T @ design + np.eye(len(teams))
    value = np.linalg.solve(left, design.T @ (np.array(scores) - design.sum(1) * mean)) + mean
    return dict(zip(teams, value.tolist(), strict=True))


def skill_levels(event: str) -> dict[str, str]:
    value = skill(event)
    order = sorted(value, key=value.get)
    return {t: LEVELS[min(3 * i // len(order), 2)] for i, t in enumerate(order)}


def pct(values, q: float) -> float:
    values = np.asarray(values, float)
    values = values[np.isfinite(values)]
    return float(np.percentile(values, q)) if len(values) else float("nan")


def motion_metrics(m: Match, r: int, window: slice) -> dict[str, float]:
    speed, known = m.speed[r, window], m.known[r, window]
    vel = m.vel[r, window]
    going = known & (np.nan_to_num(speed) > MOVING)
    half = 5
    gain = (speed[half:] - speed[:-half]) / (half * DT)
    # The same fit that smooths position has a window of 0.7 s; take its slope between samples
    # 0.2 s apart for the turn of the path.
    before, after = vel[:-2], vel[2:]
    fast = np.nan_to_num(speed[1:-1]) > 0.8
    turn = angle(before, after)[fast] / (2 * DT)
    return {
        "known_s": float(known.sum() * DT),
        "moving_share": float(going.sum() / max(known.sum(), 1)),
        "speed_median": pct(speed[going], 50),
        "speed_p95": pct(speed[going], 95),
        "accel_p95": pct(gain[gain > 0], 95),
        "brake_p95": pct(-gain[gain < 0], 95),
        "side_accel_p95": pct(np.radians(turn) * speed[1:-1][fast], 95),
        "turn_rate_median": pct(turn, 50),
        "turn_rate_p90": pct(turn, 90),
    }


def passes(m: Match, r: int, window: slice, same_team: bool) -> list[float]:
    """Closest centre distances while `r` drives past another robot."""
    out = []
    for q in range(6):
        if q == r or ((q < 3) == (r < 3)) != same_team or not m.usable[q]:
            continue
        gap = np.nan_to_num(np.hypot(*(m.pos[r, window] - m.pos[q, window]).T), nan=99.0)
        speed = np.nan_to_num(m.speed[r, window])
        low = (gap < 2.0) & (gap <= np.roll(gap, 1)) & (gap < np.roll(gap, -1)) & (speed > 1.0)
        for c in np.flatnonzero(low):
            if 10 <= c < len(gap) - 10 and gap[c] == gap[c - 10 : c + 11].min():
                out.append(float(gap[c]))
    return out


def headways(m: Match, defended: list[dict], window: slice) -> list[dict]:
    """How much less ground each defended robot covered, as the net distance over HEADWAY_S
    relative to its usual one in the same match when it set out moving and nobody stuck to it."""
    n = int(HEADWAY_S / DT)
    net = np.full(m.speed.shape, np.nan)
    net[:, :-n] = np.hypot(*np.moveaxis(m.pos[:, n:] - m.pos[:, :-n], 2, 0))
    net[~(m.speed > MOVING)] = np.nan
    busy = np.zeros(net.shape, bool)
    for e in encounters(m):
        for r in e["pair"]:
            busy[r, max(e["start"] - n, 0) : e["end"]] = True
    out = []
    for row in defended:
        r, a, b = row["other"], row["start"], row["end"] - n
        usual = net[r, window][~busy[r, window]]
        if b <= a or np.isfinite(usual).sum() < 50 or not np.isfinite(net[r, a:b]).any():
            continue
        share = float(np.nanmean(net[r, a:b]) / np.nanmean(usual))
        out.append({"robot": r, "share": share, "lost": (row["end"] - a) * DT * (1 - share)})
    return out


def measure(m: Match, found: dict[str, list[dict]]) -> list[dict[str, float]]:
    """One dict of metrics per robot, from its track and the labels `segments.label` gave."""
    window = slice(m.first, m.last - ENDGAME)
    mine: dict[str, list[list[dict]]] = {}
    for name, rows in found.items():
        rows = [w for w in rows if w["end"] <= window.stop]
        mine[name] = [[w for w in rows if w["robot"] == r] for r in range(6)]
    lost = headways(m, [w for rows in mine["defend"] for w in rows], window)
    out = []
    for r in range(6):
        if not m.usable[r]:
            out.append({})
            continue
        get = lambda name, key, r=r: [w[key] for w in mine[name][r]]  # noqa: E731
        row = motion_metrics(m, r, window)
        minutes = row["known_s"] / 60
        stops = [s for s in mine["stop"][r] if s["complete"] and not s["touch_and_go"]]
        length = lambda place, stops=stops: pct(  # noqa: E731
            [s["duration_s"] for s in stops if place in (None, s["place"])], 50
        )
        long_trips = [t for t in mine["trip"][r] if t["straight_m"] >= 4]
        chased = [f for f in mine["follow"][r] if not f["same_team"]]
        targeted = [w for rows in mine["defend"] for w in rows if w["other"] == r]
        hurt = [d for d in lost if d["robot"] == r]
        row |= {
            "trip_winding": pct([t["path_m"] / t["route_m"] for t in long_trips], 50),
            "trip_peak_speed": pct([t["peak_speed"] for t in long_trips], 50),
            "stops_per_min": len(mine["stop"][r]) / minutes if minutes else float("nan"),
            "touch_and_go_share": (
                float(np.mean([s["touch_and_go"] for s in mine["stop"][r]]))
                if mine["stop"][r]
                else np.nan
            ),
            "stop_median": length(None),
            "stop_p90": pct([s["duration_s"] for s in stops], 90),
            "stop_score": length("score"),
            "stop_pickup": length("pickup"),
            "cycle": pct(get("cycle", "duration_s"), 50),
            "to_score": pct(get("cycle", "to_score_s"), 50),
            "at_score": pct(get("cycle", "at_score_s"), 50),
            "to_pickup": pct(get("cycle", "to_pickup_s"), 50),
            "at_pickup": pct(get("cycle", "at_pickup_s"), 50),
            "pass_team": pct(passes(m, r, window, True), 50),
            "pass_opponent": pct(passes(m, r, window, False), 50),
            "structure_clearance": pct(get("around_structure", "clearance_m"), 50),
            "bend_pass": pct(get("around_robot", "pass_m"), 50),
            "bend_sideways": pct(get("around_robot", "sideways_m"), 50),
            "follow_gap": pct([f["gap_median_m"] for f in chased], 50),
            "follow_seconds": pct([f["gap_seconds"] for f in chased], 50),
            "defend_s": float(sum(get("defend", "duration_s"))),
            "defend_episodes": float(len(mine["defend"][r])),
            "defend_length": pct(get("defend", "duration_s"), 50),
            "defend_gap": pct(get("defend", "gap_median_m"), 50),
            "defend_goal_side": pct(get("defend", "goal_side"), 50),
            "defend_touching": pct(
                [w["touching_s"] / w["duration_s"] for w in mine["defend"][r]], 50
            ),
            "defended_s": float(sum(w["duration_s"] for w in targeted)),
            "defended_headway": pct([d["share"] for d in hurt], 50),
            "defended_delay": pct([d["lost"] for d in hurt], 50),
        }
        out.append(row)
    return out


def approaches(m: Match, window: slice) -> list[tuple[bool, np.ndarray, float]]:
    """Moments when a robot is two seconds from driving into a slow one: (same team, how far it
    would miss it by if it held its course, at each of APPROACH_S from then on; closest distance
    over the next three seconds)."""
    out = []
    steps = len(APPROACH_S)
    for i in range(6):
        for j in range(6):
            if i == j or not (m.usable[i] and m.usable[j]):
                continue
            apart = m.pos[j, window] - m.pos[i, window]
            vel, speed = m.vel[i, window], m.speed[i, window]
            with np.errstate(invalid="ignore", divide="ignore"):
                ahead = (apart * vel).sum(1) / speed**2
                miss = np.abs(apart[:, 0] * vel[:, 1] - apart[:, 1] * vel[:, 0]) / speed
                start = (
                    (ahead > 1.8) & (ahead < 2.2) & (miss < 0.4) & (speed > 1.0)
                    & (m.speed[j, window] < 0.5)
                )  # fmt: skip
            at = 0
            for t in np.flatnonzero(start):
                end = t + 31
                if t < at or end > len(miss):
                    continue
                both = m.known[[i, j], window.start + t : window.start + end]
                if not both.all():
                    continue
                at = t + 20
                gap = np.hypot(*apart[t:end].T)
                course = np.where(ahead[t : t + steps] > 0, miss[t : t + steps], np.nan)
                out.append(((i < 3) == (j < 3), course, float(gap.min())))
    return out


def closeness(m: Match, window: slice) -> np.ndarray:
    """Samples per centre distance, (opponents, teammates) x GAP_EDGES."""
    out = np.zeros((2, len(GAP_EDGES) - 1))
    for i in range(6):
        for j in range(i + 1, 6):
            if m.usable[i] and m.usable[j]:
                gap = np.hypot(*(m.pos[i, window] - m.pos[j, window]).T)
                same = int((i < 3) == (j < 3))
                out[same] += np.histogram(gap[np.isfinite(gap)], GAP_EDGES)[0]
    return out


def measure_event(event: str, split: str):
    tracks = load_tracks(event, split)
    levels = skill_levels(event)
    rows, near, course = [], defaultdict(lambda: 0), defaultdict(list)
    for i in np.flatnonzero(tracks.usable.sum(1) >= MIN_ROBOTS):
        for shift in (0, *SHIFTS):
            m = match_of(tracks, i, shift)
            window = slice(m.first, m.last - ENDGAME)
            near[shift > 0] = near[shift > 0] + closeness(m, window)
            course[shift > 0] += approaches(m, window)
            if shift:
                continue
            for r, found in enumerate(measure(m, label(m))):
                if found:
                    team = str(tracks.teams[i, r])
                    rows.append({"season": int(event[:4]), "event": event,
                                 "key": str(tracks.keys[i]), "robot": r, "team": team,
                                 "level": levels.get(team, "middle"), **found})  # fmt: skip
    return rows, dict(near), dict(course)


NOT_METRICS = ("season", "event", "key", "robot", "team", "level")


def spread(values: np.ndarray, events: np.ndarray, rng) -> dict | None:
    ok = np.isfinite(values)
    values, events = values[ok], events[ok]
    if len(values) < 10:
        return None
    names = np.unique(events)
    groups = [values[events == e] for e in names]
    medians = [
        np.median(np.concatenate([groups[k] for k in rng.integers(0, len(names), len(names))]))
        for _ in range(BOOTSTRAP)
    ]
    low, high = np.percentile(medians, (2.5, 97.5))
    return {
        "n": len(values),
        "events": len(names),
        **{f"p{q}": round(float(np.percentile(values, q)), 4) for q in (10, 25, 50, 75, 90)},
        "median_ci95": [round(float(low), 4), round(float(high), 4)] if len(names) > 1 else None,
    }


def summarize(rows: list[dict]) -> dict:
    rng = np.random.default_rng(0)
    column = {k: np.array([r[k] for r in rows]) for k in rows[0]}
    out: dict = {}
    for season in sorted(set(column["season"].tolist())):
        for level in ("all", *LEVELS):
            pick = column["season"] == season
            if level != "all":
                pick &= column["level"] == level
            out.setdefault(str(season), {})[level] = {
                k: spread(v[pick].astype(float), column["event"][pick], rng)
                for k, v in column.items()
                if k not in NOT_METRICS
            }
    return out


def swerving(mine: list, same: bool, rng) -> dict:
    """How much farther than chance robots on a collision course come to miss the other, by time.

    Robots never hold a course for long, so the miss grows without any swerving; only the part
    that drives replayed out of step do not show is a reaction. Intervals resample events."""
    per_event = []
    for r in mine:
        pair = [[c for c in r[2].get(s, []) if c[0] == same] for s in (False, True)]
        if all(len(p) >= 5 for p in pair):
            per_event.append(pair)

    def excess(chosen):
        real, chance = ([c for pair in chosen for c in pair[k]] for k in (0, 1))
        curve = np.nanmean([c[1] for c in real], 0) - np.nanmean([c[1] for c in chance], 0)
        closer = np.mean([c[2] < TOUCHING for c in real]) / np.mean(
            [c[2] < TOUCHING for c in chance])  # fmt: skip
        return np.r_[curve, closer]

    n = len(per_event)
    draws = [excess([per_event[k] for k in rng.integers(0, n, n)]) for _ in range(BOOTSTRAP)]
    middle, low, high = excess(per_event), *np.percentile(draws, (2.5, 97.5), axis=0)
    real = [c for pair in per_event for c in pair[0]]
    chance = [c for pair in per_event for c in pair[1]]
    levels = (10, 25, 50, 75, 90)
    return {
        "events": n,
        "approaches": len(real),
        "would_miss_by_m": np.nanmean([c[1] for c in real], 0).round(3).tolist(),
        "would_miss_by_m_chance": np.nanmean([c[1] for c in chance], 0).round(3).tolist(),
        "excess_m": middle[:-1].round(3).tolist(),
        "excess_m_ci95": [low[:-1].round(3).tolist(), high[:-1].round(3).tolist()],
        "closest_m": {f"p{q}": round(float(np.percentile([c[2] for c in real], q)), 3)
                      for q in levels},
        "closest_m_chance": {f"p{q}": round(float(np.percentile([c[2] for c in chance], q)), 3)
                             for q in levels},
        "touching_over_chance": round(float(middle[-1]), 3),
        "touching_over_chance_ci95": [round(float(low[-1]), 3), round(float(high[-1]), 3)],
    }  # fmt: skip


def curves(events: list[str], results: list) -> dict:
    out: dict = {
        "gap_edges_m": GAP_EDGES.round(2).tolist(),
        "approach_s": APPROACH_S.round(2).tolist(),
    }
    rng = np.random.default_rng(0)
    for season in sorted({e[:4] for e in events}):
        mine = [r for e, r in zip(events, results, strict=True) if e.startswith(season)]
        near = {s: sum(r[1][s] for r in mine) for s in (False, True)}
        out[season] = {
            who: {
                "gap_seconds": (near[False][same] * DT).round(1).tolist(),
                "gap_seconds_chance": (near[True][same] * DT / len(SHIFTS)).round(1).tolist(),
                "swerving": swerving(mine, bool(same), rng),
            }
            for same, who in enumerate(("opponents", "teammates"))
        }
    return out


def weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    order = np.argsort(values)
    total = np.cumsum(weights[order])
    return float(values[order][np.searchsorted(total, total[-1] / 2)])


def transit_rows(split: str) -> dict[str, list[tuple[float, float, str]]]:
    """(usual seconds, seconds taken, event) of every drive between the pickup and the scoring
    place with a defender on it. Usual is what the same team took that way at the same event.

    A long drive has more time to meet a defender, so undefended drives count by their length."""
    cycles, defended = read("cycle", split), read("defend", split)
    held = defaultdict(list)
    for k, r, a, b in zip(*(defended[c] for c in ("key", "other", "start", "end")), strict=True):
        held[k, r].append((a, b))
    out = {}
    columns = ("key", "robot", "team", "start", "to_score_s", "at_score_s", "to_pickup_s",
               "endgame")  # fmt: skip
    for season in ("2023", "2024"):
        legs = defaultdict(lambda: ([], []))
        for k, r, team, a, go, stay, back, endgame in zip(
            *(cycles[c] for c in columns), strict=True
        ):
            if not k.startswith(season) or endgame:
                continue
            for way, first, length in (("go", a, go), ("back", a + (go + stay) / DT, back)):
                hit = any(s < first + length / DT and e > first for s, e in held[k, r])
                legs[k[: k.index("_")], team, way][hit].append(length)
        out[season] = [
            (weighted_median(np.array(clear), np.array(clear)), t, event)
            for (event, _, _), (clear, hit) in legs.items()
            if len(clear) >= 4
            for t in hit
        ]
    return out


def transits(split: str) -> dict:
    out = {}
    for season, rows in transit_rows(split).items():
        if len(rows) >= 10:
            usual, taken = (np.array([r[i] for r in rows]) for i in (0, 1))
            events = np.array([r[2] for r in rows])
            out[season] = {
                "usual_median_s": round(float(np.median(usual)), 2),
                "defended_median_s": round(float(np.median(taken)), 2),
                "extra_s": spread(taken - usual, events, np.random.default_rng(0)),
            }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", choices=("development", "held_out"), required=True)
    parser.add_argument("--jobs", type=int, default=3)
    add_memory_options(parser)
    args = parser.parse_args()
    events = load(args.split)
    with WorkerPool(args.jobs) as pool:
        results = list(pool.map(measure_event, events, [args.split] * len(events)))
    rows = [row for found, _, _ in results for row in found]
    out = PROCESSED / args.split / "stats"
    out.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), out / "robot_matches.parquet")
    summary = summarize(rows) | {"pickup_to_score": transits(args.split)}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    (out / "curves.json").write_text(json.dumps(curves(events, results)))
    for season in ("2022", "2023", "2024"):
        print(season)
        for name, s in summary[season]["all"].items():
            if s:
                low, middle, high = (f"{s[p]:8.2f}" for p in ("p10", "p50", "p90"))
                print(f"  {name:22}{low}{middle}{high}  n={s['n']} {s['median_ci95']}")


if __name__ == "__main__":
    main()
