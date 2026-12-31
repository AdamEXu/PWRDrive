"""Find and label stretches of driving behaviour with fixed geometric rules.

    uv run python -m pwrdrive.learned_driving.human_data.segments --split development

Writes processed/<split>/segments/<label>.parquet. Every row names its track: event, match and
robot index into `clean.load_tracks(event)`, and samples [start, end) on the match clock.

Labels
  stop              stays within half a metre for at least 0.8 s, shuffling included;
                    `touch_and_go` if it is over at once and the robot leaves the way it came
  trip              from one stop to the next; `free` if nobody came near
  cycle             leaves the pickup place, scores, and is back (2022: away from the hub and back)
  around_structure  a trip whose straight line was blocked by a structure
  around_robot      the path bends round a slow robot that the straight line would have hit
  follow            drives close behind another robot along its path
  defend            `robot` stays on opponent `other` and they move as one for a while
  contest           the same, but who defends whom cannot be told

Robots also come close by chance. `match_of(..., shift)` replays the same drives out of step with
each other, so whatever the rules still find there is chance; `chance.json` holds those counts.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.ndimage import uniform_filter1d

from ...workers import WorkerPool, add_memory_options
from ..field import NAV_MAX
from ..geometry import closest_on_obstacle, njit, route, route_table
from .clean import DT, MIN_ROBOTS, PROCESSED, Tracks, load_tracks, runs
from .fields import Season, blocked, in_box, season
from .split import load

SHIFTS = (110, 150)
LABELS = (
    "stop", "trip", "cycle", "around_structure", "around_robot", "follow", "defend", "contest",
)  # fmt: skip
ENDGAME = 300  # samples at the end, when robots climb or park

STILL, SHUFFLE = 0.3, 0.6  # m/s: where a stop is first seen, and what its ends are trimmed to
STAY = 0.5  # m from the middle of a stop
MIN_STOP = 8  # samples
TOUCH_AND_GO = 12  # samples
MIN_TRIP = 1.5  # m
MAX_WANDER = 2.5  # path over shortest way; beyond it a trip is not a way round something
NEAR = 1.8  # m between centres; opponents are closer than chance up to about here
APART = 2.3  # m that end an encounter
TOUCH_RANGE = 1.6  # m
AS_ONE = 0.5  # relative speed over the sum of both speeds; 1 for unrelated motion
AS_ONE_WINDOW = 15
MIN_AS_ONE = 20  # samples
FOLLOW_GAP, MIN_FOLLOW = 2.0, 15
MAX_WINDING = 1.4  # path over straight line; beyond it the robot turned back
MIN_EVIDENCE = 0.4  # for calling one of the two the defender
MIN_LEAD = -0.05  # a defender reacts to its target, not the other way round
BEND_REACH = (8, 12, 16, 20)  # samples before and after a pass that the straight line joins
BUMPER = 1.2  # m; centres of touching robots are 0.75 to 1.2 m apart
HUB_NEAR, HUB_FAR = 3.0, 4.2  # m from the 2022 hub


@njit
def route_lengths(F, points, goal, table):
    """Shortest way round the structures from each point to `goal`."""
    out = np.full(len(points), np.nan)
    if not np.isfinite(goal[0] + goal[1]):
        return out
    route_table(F, goal[0], goal[1], table)
    for i in range(len(points)):
        if np.isfinite(points[i, 0]):
            out[i] = route(F, table, points[i, 0], points[i, 1], goal[0], goal[1])[0]
    return out


@njit
def obstacle_distance(F, o, points):
    """Distance from each point to obstacle `o`; 0 inside it."""
    out = np.full(len(points), np.nan)
    for i in range(len(points)):
        x, y = points[i, 0], points[i, 1]
        if not np.isfinite(x):
            continue
        inside = True
        for k in range(F.poly_n[o]):
            if F.poly_h[o, k, 0] * x + F.poly_h[o, k, 1] * y > F.poly_h[o, k, 2]:
                inside = False
        dx, dy = closest_on_obstacle(F, o, x, y)
        out[i] = 0.0 if inside else np.hypot(dx, dy)
    return out


def join(spans: np.ndarray, gap: int) -> list[tuple[int, int]]:
    """Merge stretches separated by at most `gap` samples."""
    out: list[tuple[int, int]] = []
    for a, b in spans:
        if out and a - out[-1][1] <= gap:
            out[-1] = (out[-1][0], int(b))
        else:
            out.append((int(a), int(b)))
    return out


def path_length(pos: np.ndarray) -> float:
    return float(np.nansum(np.hypot(*np.diff(pos, axis=0).T)))


def angle(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Unsigned angle between vectors, degrees."""
    cross = u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]
    return np.degrees(np.abs(np.arctan2(cross, (u * v).sum(-1))))


@dataclass
class Match:
    """One match's tracks and what the labellers share. `shift` is for `null`: the two alliances
    are then seen at different times."""

    rules: Season
    pos: np.ndarray  # (6, n, 2)
    vel: np.ndarray
    known: np.ndarray
    usable: np.ndarray

    def __post_init__(self):
        self.pos, self.vel = self.pos.astype(float), self.vel.astype(float)
        self.speed = np.hypot(self.vel[..., 0], self.vel[..., 1])
        self.first = int(self.rules.teleop[0] / DT) + 5
        self.last = int(self.rules.teleop[1] / DT)
        self.table = np.zeros(NAV_MAX)

    def zone(self, name: str, r: int) -> np.ndarray:
        if self.rules.year == 2022 and name in ("score", "pickup"):
            length, width = self.rules.size
            away = np.hypot(self.pos[r, :, 0] - length / 2, self.pos[r, :, 1] - width / 2)
            return away < HUB_NEAR if name == "score" else away > HUB_FAR
        return in_box(self.pos[r], self.rules.zone(name, red=r < 3))

    def routes_to(self, r: int, a: int, b: int, goal: np.ndarray) -> np.ndarray:
        points = np.ascontiguousarray(self.pos[r, a:b])
        return route_lengths(self.rules.field.arrays, points, goal, self.table)

    @cached_property
    def stops(self) -> list[list[dict]]:
        return [self._stops(r) for r in range(6)]

    def _stops(self, r: int) -> list[dict]:
        if not self.usable[r]:
            return []
        inside = np.zeros(self.speed.shape[1], bool)
        inside[self.first : self.last] = True
        slow = self.known[r] & (np.nan_to_num(self.speed[r], nan=9.0) < STILL) & inside
        merged = []
        free = self.first
        for a, b in runs(slow):
            if b - a < 3 or b <= free:
                continue
            a, b = self._grow(r, max(a, free), b, free)
            if b - a >= MIN_STOP:
                merged.append((a, b))
                free = b
        out = []
        for a, b in merged:
            where = np.nanmean(self.pos[r, a:b], axis=0)
            place = next(
                (n for n in ("score", "pickup", "climb")
                 if (n in self.rules.zones or self.rules.year != 2022)
                 and n in self.rules.zones and self.zone(n, r)[a:b].mean() > 0.5),
                "field",
            )  # fmt: skip
            if self.rules.year == 2022 and place == "field" and self.zone("score", r)[a]:
                place = "hub"
            way = [self.vel[r, t] for t in (max(a - 4, 0), min(b + 3, self.last))]
            back = b - a <= TOUCH_AND_GO and angle(way[0], way[1]) > 90
            others = [q for q in range(6) if q != r]
            near = self._closest(r, a, b, others)
            out.append(
                {
                    "robot": r, "start": a, "end": b, "duration_s": (b - a) * DT,
                    "x": where[0], "y": where[1], "place": place,
                    "touch_and_go": bool(back),
                    "complete": bool(a > self.first and b < self.last
                                     and self.known[r, a - 1] and self.known[r, b]),
                    "nearest_teammate_m": near[: 2].min(),
                    "nearest_opponent_m": near[2:].min(),
                }
            )  # fmt: skip
        return out

    def _grow(self, r: int, a: int, b: int, free: int) -> tuple[int, int]:
        """Extend a slow stretch for as long as the robot stays put, not back past `free`."""
        pos = self.pos[r]
        total, n = pos[a:b].sum(0), b - a
        stays = lambda t: np.hypot(*(pos[t] - total / n)) <= STAY  # noqa: E731
        while b < self.last and self.known[r, b] and stays(b):
            total, n, b = total + pos[b], n + 1, b + 1
        while a > free and self.known[r, a - 1] and stays(a - 1):
            a -= 1
            total, n = total + pos[a], n + 1
        while b - a > MIN_STOP and self.speed[r, b - 1] > SHUFFLE:
            b -= 1
        while b - a > MIN_STOP and self.speed[r, a] > SHUFFLE:
            a += 1
        return int(a), int(b)

    def _closest(self, r: int, a: int, b: int, others) -> np.ndarray:
        """Smallest distance to each of `others`, teammates first, inf if never seen."""
        mates = [q for q in others if (q < 3) == (r < 3)]
        foes = [q for q in others if (q < 3) != (r < 3)]
        gaps = np.hypot(*np.moveaxis(self.pos[mates + foes, a:b] - self.pos[r, a:b], 2, 0))
        return np.nanmin(np.where(np.isfinite(gaps), gaps, np.inf), axis=1)

    def next_stop(self, r: int, after: int) -> np.ndarray | None:
        for s in self.stops[r]:
            if s["start"] >= after:
                return np.array([s["x"], s["y"]])
        return None


def trips(m: Match) -> tuple[list[dict], list[dict]]:
    """(trips, the ones that go around a structure)."""
    rows, around = [], []
    F = m.rules.field.arrays
    for r in range(6):
        for s, e in zip(m.stops[r], m.stops[r][1:], strict=False):
            a, b = s["end"], e["start"]
            if b - a < 3 or not m.known[r, a:b].all():
                continue
            pos = m.pos[r, a - 1 : b + 1]
            straight = float(np.hypot(*(pos[-1] - pos[0])))
            if straight < MIN_TRIP:
                continue
            near = m._closest(r, a, b, [q for q in range(6) if q != r])
            length = path_length(pos)
            row = {
                "robot": r, "start": a, "end": b, "duration_s": (b - a) * DT,
                "straight_m": straight, "path_m": length,
                "route_m": float(m.routes_to(r, a - 1, a, pos[-1])[0]),
                "mean_speed": length / ((b - a) * DT), "peak_speed": float(m.speed[r, a:b].max()),
                "nearest_teammate_m": near[:2].min(), "nearest_opponent_m": near[2:].min(),
                "others_known": float(np.delete(m.known[:, a:b], r, 0).mean()),
                "from_place": s["place"], "to_place": e["place"],
            }  # fmt: skip
            row["free"] = bool(near.min() > NEAR and row["others_known"] > 0.8)
            rows.append(row)
            if length > MAX_WANDER * max(row["route_m"], straight):
                continue
            line = pos[0] + np.linspace(0, 1, 60)[:, None] * (pos[-1] - pos[0])
            for o, name in enumerate(m.rules.field.obstacle_names):
                if not blocked(m.rules, line, 0.0, (name,)).any():
                    continue
                gap = obstacle_distance(F, o, np.ascontiguousarray(pos))
                if gap.min() <= 0.05 and name in m.rules.crossable:
                    continue
                at = int(gap.argmin())
                around.append(
                    {
                        **{k: row[k] for k in ("robot", "start", "end", "duration_s", "straight_m",
                                               "path_m", "route_m", "free")},
                        "structure": name, "clearance_m": float(gap[at]),
                        "speed_at_closest": float(m.speed[r, min(a - 1 + at, b)]),
                        "extra_path_m": length - straight,
                    }
                )  # fmt: skip
    return rows, around


def cycles(m: Match) -> list[dict]:
    rows = []
    for r in range(6):
        if not m.usable[r]:
            continue
        window = slice(m.first, m.last)
        slow = np.nan_to_num(m.speed[r], nan=9.0) < 1.0
        visits = []
        for kind in ("pickup", "score"):
            for a, b in join(runs(m.zone(kind, r)[window]), 10):
                a, b = a + m.first, b + m.first
                # 2022 has no pickup place: being away from the hub is enough.
                if slow[a:b].any() or (kind == "pickup" and m.rules.year == 2022):
                    visits.append((a, b, kind))
        visits.sort()
        path = [v for i, v in enumerate(visits) if i == 0 or visits[i - 1][2] != v[2]]
        ends = {v: max(w[1] for w in visits if w[2] == v[2] and w[0] >= v[0]
                       and not any(v[0] < u[0] < w[0] and u[2] != v[2] for u in visits))
                for v in path}  # fmt: skip
        for p, s, q in zip(path, path[1:], path[2:], strict=False):
            if p[2] != "pickup":
                continue
            a, b = ends[p], ends[q]
            if m.known[r, a:b].mean() < 0.8:
                continue
            rows.append(
                {
                    "robot": r, "start": a, "end": b, "duration_s": (b - a) * DT,
                    "to_score_s": (s[0] - a) * DT, "at_score_s": (ends[s] - s[0]) * DT,
                    "to_pickup_s": (q[0] - ends[s]) * DT, "at_pickup_s": (ends[q] - q[0]) * DT,
                    "known": float(m.known[r, a:b].mean()),
                }
            )  # fmt: skip
    return rows


def encounters(m: Match) -> list[dict]:
    """Opponents that stick together: side by side and moving as one for two seconds or more."""
    rows = []
    for i in range(3):
        for j in range(3, 6):
            if not (m.usable[i] and m.usable[j]):
                continue
            gap = np.nan_to_num(np.hypot(*(m.pos[i] - m.pos[j]).T), nan=99.0)
            gap[: m.first], gap[m.last :] = 99.0, 99.0
            if gap.min() > TOUCH_RANGE:
                continue
            mean = lambda v: uniform_filter1d(np.nan_to_num(v), AS_ONE_WINDOW)  # noqa: E731
            si, sj = mean(m.speed[i]), mean(m.speed[j])
            apart = mean(np.hypot(*(m.vel[i] - m.vel[j]).T)) / (si + sj + 1e-6)
            core = (gap < TOUCH_RANGE) & (apart < AS_ONE) & (np.minimum(si, sj) > 0.4)
            cores = [c for c in join(runs(core), 5) if c[1] - c[0] >= MIN_AS_ONE]
            for a, b in runs(gap < APART):
                mine = [c for c in cores if a <= c[0] < b]
                if not mine:
                    continue
                close = np.flatnonzero(gap[a:b] < NEAR)
                a, b = int(a + close[0]), int(a + close[-1] + 1)
                rows.append(
                    {
                        "pair": (i, j), "start": a, "end": b, "gap": gap[a:b],
                        "as_one_s": sum(c[1] - c[0] for c in mine) * DT,
                    }
                )  # fmt: skip
    return rows


def lead(m: Match, i: int, j: int, a: int, b: int) -> float:
    """Above 0 when i's motion repeats j's a moment later, below 0 the other way round."""
    vi, vj = np.nan_to_num(m.vel[i, a:b]), np.nan_to_num(m.vel[j, a:b])
    scale = float(np.sqrt((vi**2).sum() * (vj**2).sum())) + 1e-6
    after = before = 0.0
    for lag in range(2, 8):
        after += float((vi[lag:] * vj[:-lag]).sum()) / scale
        before += float((vj[lag:] * vi[:-lag]).sum()) / scale
    return (after - before) / 6


def productive(m: Match, cycle_rows: list[dict]) -> np.ndarray:
    """Scoring trips per robot relative to the busiest in the match, 0 to 1."""
    count = np.zeros(6)
    for c in cycle_rows:
        count[c["robot"]] += 1
    return count / max(count.max(), 1.0)


def defence(m: Match, cycle_rows: list[dict]) -> tuple[list[dict], list[dict]]:
    work = productive(m, cycle_rows)
    middle = m.rules.size[0] / 2
    rows, unclear = [], []
    for enc in encounters(m):
        a, b = enc["start"], enc["end"]
        signs = {}
        for i, j in (enc["pair"], enc["pair"][::-1]):
            goal = m.next_stop(j, b)
            side = np.nan
            if goal is not None:
                toward, apart = goal - m.pos[j, a:b], m.pos[i, a:b] - m.pos[j, a:b]
                far = np.hypot(*toward.T) > 1.0
                if far.any():
                    side = float((angle(toward, apart)[far] < 60).mean())
            intrusion = 0.0
            if m.rules.mirrored:
                across = (m.pos[i, a:b, 0] < middle) == (j >= 3)
                intrusion = float((across & ~m.zone("pickup", i)[a:b]).mean())
            closing = angle(m.pos[j, a:b] - m.pos[i, a:b], m.vel[i, a:b]) < 45
            signs[i, j] = {
                "goal_side": side, "intrusion": intrusion, "idle": 1 - work[i],
                "chases": float((closing & (m.speed[i, a:b] > 0.5)).mean()),
            }  # fmt: skip
        (i, j), (j2, i2) = enc["pair"], enc["pair"][::-1]
        ahead = lead(m, i, j, a, b)
        x, y = signs[i, j], signs[j2, i2]
        # Where the two stand is left out, so that it can be measured afterwards.
        evidence = (
            1.0 * (x["intrusion"] - y["intrusion"])
            + 1.0 * (x["idle"] - y["idle"])
            + 1.5 * np.clip(ahead, -0.4, 0.4)
        )
        if evidence < 0:
            i, j, ahead, x = j, i, -ahead, y
        row = {
            "robot": i, "other": j, "start": a, "end": b, "duration_s": (b - a) * DT,
            "as_one_s": enc["as_one_s"], "evidence": abs(float(evidence)), "lead": float(ahead),
            **x,
            "gap_median_m": float(np.nanmedian(enc["gap"])),
            "gap_min_m": float(np.nanmin(enc["gap"])),
            "touching_s": float((enc["gap"] < BUMPER).sum() * DT),
            "defender_path_m": path_length(m.pos[i, a:b]),
            "target_path_m": path_length(m.pos[j, a:b]),
        }  # fmt: skip
        clear = abs(evidence) >= MIN_EVIDENCE and ahead >= MIN_LEAD
        (rows if clear else unclear).append(row)
    return rows, unclear


def follows(m: Match) -> list[dict]:
    rows = []
    for i in range(6):
        for j in range(6):
            if i == j or not (m.usable[i] and m.usable[j]):
                continue
            apart = m.pos[j] - m.pos[i]
            gap = np.hypot(*apart.T)
            with np.errstate(invalid="ignore"):
                ok = (
                    (gap > 0.5) & (gap < FOLLOW_GAP) & (m.speed[i] > 0.8) & (m.speed[j] > 0.8)
                    & (angle(m.vel[i], m.vel[j]) < 35) & (angle(m.vel[i], apart) < 30)
                )  # fmt: skip
            ok[: m.first], ok[m.last :] = False, False
            for a, b in join(runs(ok), 2):
                if b - a < MIN_FOLLOW or not (m.known[i, a:b].all() and m.known[j, a:b].all()):
                    continue
                trail = m.pos[j, max(a - 20, 0) : b]
                off = np.hypot(*np.moveaxis(m.pos[i, a:b, None] - trail[None], 2, 0))
                off = np.nanmin(np.where(np.isfinite(off), off, np.inf), axis=1)
                if off[-5:].mean() > 0.6:
                    continue
                rows.append(
                    {
                        "robot": i, "other": j, "start": a, "end": b, "duration_s": (b - a) * DT,
                        "same_team": (i < 3) == (j < 3),
                        "gap_median_m": float(np.median(gap[a:b])),
                        "gap_seconds": float(np.median(gap[a:b] / m.speed[i, a:b])),
                        "speed_median": float(np.median(m.speed[i, a:b])),
                        "path_m": path_length(m.pos[i, a:b]),
                    }
                )  # fmt: skip
    return rows


def bends(m: Match) -> list[dict]:
    rows = []
    for i in range(6):
        for j in range(6):
            if i == j or not (m.usable[i] and m.usable[j]):
                continue
            gap = np.nan_to_num(np.hypot(*(m.pos[j] - m.pos[i]).T), nan=99.0)
            low = (gap > 0.8) & (gap < 2.5) & (gap <= np.roll(gap, 1)) & (gap < np.roll(gap, -1))
            done = 0
            for c in np.flatnonzero(low):
                if c < done or c - 20 < m.first or c + 20 >= m.last or m.speed[i, c] < 0.8:
                    continue
                if not (m.known[i, c - 20 : c + 21].all() and m.known[j, c - 20 : c + 21].all()):
                    continue
                other_speed = float(m.speed[j, c - 8 : c + 9].mean())
                if gap[c] > gap[c - 15 : c + 16].min() or other_speed > 0.8:
                    continue
                best = None
                for h in BEND_REACH:
                    a, b = m.pos[i, c - h], m.pos[i, c + h]
                    length = float(np.hypot(*(b - a)))
                    walked = path_length(m.pos[i, c - h : c + h + 1])
                    if length < 1.5 or walked > MAX_WINDING * length:
                        continue
                    along = (b - a) / length
                    left = np.array([-along[1], along[0]])
                    middle, pass_at = m.pos[j, c] - a, m.pos[i, c] - a
                    if not 0.4 < middle @ along < length - 0.4:
                        continue
                    would_miss = float(middle @ left)
                    sideways = float(pass_at @ left)
                    sideways = abs(sideways) if abs(would_miss) < 0.02 else (
                        -np.sign(would_miss) * sideways)  # fmt: skip
                    gain = sideways - abs(would_miss)
                    if best is None or gain > best[0]:
                        best = gain, h, abs(would_miss), sideways
                if best is None or best[2] > 0.3 or best[3] < 0.5:
                    continue
                h = best[1]
                line = np.linspace(m.pos[i, c - h], m.pos[i, c + h], 15)
                if blocked(m.rules, line, 0.45).any():
                    continue
                done = c + 15
                rows.append(
                    {
                        "robot": i, "other": j, "start": int(c - h), "end": int(c + h + 1),
                        "duration_s": (2 * h + 1) * DT, "closest": int(c),
                        "same_team": (i < 3) == (j < 3), "pass_m": float(gap[c]),
                        "would_miss_m": best[2], "sideways_m": best[3],
                        "speed_before": float(m.speed[i, c - h]),
                        "speed_at_pass": float(m.speed[i, c]), "other_speed": other_speed,
                    }
                )  # fmt: skip
    return rows


def label(m: Match) -> dict[str, list[dict]]:
    trip_rows, around = trips(m)
    cycle_rows = cycles(m)
    defended, unclear = defence(m, cycle_rows)
    return {
        "stop": [s for rows in m.stops for s in rows],
        "trip": trip_rows,
        "cycle": cycle_rows,
        "around_structure": around,
        "around_robot": bends(m),
        "follow": follows(m),
        "defend": defended,
        "contest": unclear,
    }


def match_of(tracks: Tracks, i: int, shift: int = 0) -> Match:
    """`shift` delays the robots by different whole multiples of that many samples of teleop, which
    keeps each one's driving and destroys every reaction to the others."""
    pos, vel, known = tracks.pos[i].copy(), tracks.vel[i].copy(), tracks.known[i].copy()
    rules = season(int(tracks.event[:4]))
    if shift:
        a, b = int(rules.teleop[0] / DT) + 5, int(rules.teleop[1] / DT) - ENDGAME
        for r in range(6):
            for field in (pos, vel, known):
                field[r, a:b] = np.roll(field[r, a:b], r * shift, axis=0)
    return Match(rules, pos, vel, known, tracks.usable[i])


def label_event(event: str, split: str, shift: int = 0) -> dict[str, list[dict]]:
    tracks = load_tracks(event, split)
    out: dict[str, list[dict]] = {name: [] for name in LABELS}
    for i in np.flatnonzero(tracks.usable.sum(1) >= MIN_ROBOTS):
        m = match_of(tracks, i, shift)
        for name, rows in label(m).items():
            for row in rows:
                where = {
                    "event": event, "match": int(i), "key": str(tracks.keys[i]),
                    "team": str(tracks.teams[i, row["robot"]]),
                    "endgame": bool(row["end"] > m.last - ENDGAME),
                }  # fmt: skip
                out[name].append(where | row)
    return out


def chance(event_counts: list[dict[str, list[dict]]]) -> dict[str, dict[str, float]]:
    """Labels found per season in drives replayed out of step, averaged over the shifts."""
    out: dict[str, dict[str, float]] = {}
    for found in event_counts:
        for name in ("around_robot", "follow", "defend", "contest"):
            for row in found[name]:
                year = out.setdefault(row["event"][:4], {})
                kind = "" if name != "follow" else (", team" if row["same_team"] else ", opponent")
                if not row["endgame"]:
                    year[name + kind] = year.get(name + kind, 0) + 1 / len(SHIFTS)
    return out


def folder(split: str, root: Path = PROCESSED) -> Path:
    return root / split / "segments"


def read(name: str, split: str = "development", root: Path = PROCESSED) -> dict[str, np.ndarray]:
    """A label's table as {column: array}."""
    table = pq.read_table(folder(split, root) / f"{name}.parquet")
    return {c: table[c].to_numpy(zero_copy_only=False) for c in table.column_names}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", choices=("development", "held_out"), required=True)
    parser.add_argument("--jobs", type=int, default=3)
    add_memory_options(parser)
    args = parser.parse_args()
    events = load(args.split)
    tables: dict[str, list[dict]] = {name: [] for name in LABELS}
    with WorkerPool(args.jobs) as pool:
        for event, found in zip(
            events, pool.map(label_event, events, [args.split] * len(events)), strict=True
        ):
            for name in LABELS:
                tables[name] += found[name]
            print(event, {k: len(v) for k, v in found.items()}, flush=True)
        jobs = [(e, args.split, shift) for e in events for shift in SHIFTS]
        shuffled = chance(list(pool.map(label_event, *zip(*jobs, strict=True))))
    folder(args.split).mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        pq.write_table(pa.Table.from_pylist(rows), folder(args.split) / f"{name}.parquet")
    (folder(args.split) / "chance.json").write_text(json.dumps(shuffled, indent=1))


if __name__ == "__main__":
    main()
