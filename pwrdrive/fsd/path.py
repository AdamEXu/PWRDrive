"""One smooth path from the robot through its goal into the next leg, with speeds on it."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .field_map import CELL, NEED, FieldMap, away, clearance_at, njit

STEP = 0.1  # m between path points
LENGTH = 9.0  # m planned ahead at most
STIFFNESS = 220.0  # bending against staying on the route: corners round over about 0.6 m
ACCEL = 3.5  # m/s^2 along the path
LATERAL = 4.0  # m/s^2 across it
MIN_CORNER = 0.7  # m/s, through the tightest corner
ARC = (0.3, 0.5)  # m, radius of the swing where the path doubles back
AROUND = 1.15  # m from the centre of a robot that stands still
LANE = 0.35  # m before and after a trench in which the path already runs down its middle
START = 1.0  # m/s asked for at once from standing
REVERSES = -0.2  # cosine between the ways in and out of a goal below which the path swings round
SWING_ROOM = 0.5  # m of clearance all along that swing
STAY_COS, STAY_ROOM = 0.15, 0.1  # by how much either must change to undo what was decided before


@dataclass(slots=True)
class Path:
    xy: np.ndarray  # (n, 2)
    s: np.ndarray  # (n,) arc length
    v: np.ndarray  # (n,) planned speed
    via: int  # index of the point nearest the current goal, -1 when beyond the path
    turn: int = 0  # how it swings round at the goal: 1 to the left, -1 to the right, 0 not at all
    start: int = 0  # the same for how it sets off


def _resample(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    seg = np.hypot(*np.diff(points, axis=0).T)
    keep = np.concatenate(([True], seg > 1e-6))
    points = points[keep]
    s = np.concatenate(([0.0], np.cumsum(np.hypot(*np.diff(points, axis=0).T))))
    n = max(int(min(s[-1], LENGTH) / STEP), 3)
    at = np.linspace(0.0, min(s[-1], LENGTH), n + 1)
    return np.column_stack((np.interp(at, s, points[:, 0]), np.interp(at, s, points[:, 1]))), at


def _bend(n: int) -> np.ndarray:
    d2 = np.zeros((n - 2, n))
    r = np.arange(n - 2)
    d2[r, r], d2[r, r + 1], d2[r, r + 2] = 1.0, -2.0, 1.0
    return d2.T @ d2


@njit
def _push(rects, pts, target, weight, first):
    pushed = 0
    for i in range(first, pts.shape[0]):
        c = clearance_at(rects, pts[i, 0], pts[i, 1])
        if c < NEED:
            gx, gy = away(rects, pts[i, 0], pts[i, 1])
            d = min(NEED - c, 0.25)
            target[i, 0], target[i, 1] = pts[i, 0] + gx * d, pts[i, 1] + gy * d
            weight[i] = 25.0
            pushed += 1
    return pushed


@njit
def _profile(pts, s, cap, v0):
    n = len(s)
    v = cap.copy()
    for i in range(1, n - 1):
        a, b = max(i - 2, 0), min(i + 2, n - 1)
        ax, ay = pts[i, 0] - pts[a, 0], pts[i, 1] - pts[a, 1]
        bx, by = pts[b, 0] - pts[i, 0], pts[b, 1] - pts[i, 1]
        turn = abs(math.atan2(ax * by - ay * bx, ax * bx + ay * by))
        k = turn / max(0.5 * (math.hypot(ax, ay) + math.hypot(bx, by)), 1e-3)
        v[i] = min(v[i], max(math.sqrt(LATERAL / max(k, 1e-3)), MIN_CORNER))
    v[0] = max(min(v0, v[0]), START)
    for i in range(1, n):
        v[i] = min(v[i], math.sqrt(v[i - 1] ** 2 + 2.0 * ACCEL * (s[i] - s[i - 1])))
    for i in range(n - 2, -1, -1):
        v[i] = min(v[i], math.sqrt(v[i + 1] ** 2 + 2.0 * ACCEL * (s[i + 1] - s[i])))
    return v


def _turn_wide(second, goal: np.ndarray, came: np.ndarray, radius: float, clear,
               was: int | None = None) -> tuple[np.ndarray, int]:  # fmt: skip
    """A leg from `goal` with an arc in front when it doubles back on the direction the robot
    `came` in, so that it swings round instead of stopping to reverse, and which way that is as
    in `Path.turn`. `was` is what the plan before chose for the same leg."""
    if len(second) < 4:
        return second, 0
    leave = second[min(6, len(second) - 1)] - goal
    n, m = float(np.hypot(*came)), float(np.hypot(*leave))
    if n < 1e-6 or m < 1e-6:
        return second, 0
    came, leave = came / n, leave / m
    margin = 0.0 if was is None else STAY_COS if was else -STAY_COS
    if came @ leave > REVERSES + margin:
        return second, 0
    left = np.array([-came[1], came[0]])

    def arc(turn: int):
        a = np.radians((40.0, 90.0, 140.0, 180.0))
        out = turn * np.outer(1.0 - np.cos(a), left)
        return goal + radius * (np.outer(np.sin(a), came) + out)

    room = {turn: min(clear(*q) for q in arc(turn)) for turn in (1, -1)}
    turn = 1 if left @ leave >= 0.0 else -1
    if room[turn] < min(NEED, room[-turn]):
        turn = -turn
    if was and room[was] >= SWING_ROOM:
        turn = was
    if max(room.values()) < SWING_ROOM + (STAY_ROOM if was == 0 else 0.0):
        return second, 0
    pts = arc(turn)
    ahead = (second - pts[-1]) @ leave > 0.3
    rest = second[int(np.argmax(ahead)) :] if ahead.any() else second[-1:]
    return np.concatenate((second[:1], pts, rest)), turn


def make_path(
    field: FieldMap,
    pos: tuple[float, float],
    vel: tuple[float, float],
    goal: tuple[float, float],
    beyond: tuple[float, float],
    to_goal: np.ndarray,
    to_beyond: np.ndarray,
    cap,
    tolerance: float,
    standing: np.ndarray,
    swing: bool = True,
    turn: int | None = None,
    start: int | None = None,
) -> Path:
    """`to_goal` and `to_beyond` are the distance grids of the two goals; `cap(xy, s, via)` gives
    the speed limit of each point; `standing` are robots to go around. The path passes within
    `tolerance` of the goal. Without `swing` it turns back at once, however the robot moves.
    `turn` and `start` are those of the last path when it had the same goals."""
    first = field.descend(to_goal, *pos)
    second = field.descend(to_beyond, *goal)
    before = first[max(len(first) - 8, 0)] if len(first) > 3 else np.array(pos)
    second, turn = _turn_wide(second, np.array(goal), np.array(goal) - before, 0.4,
                              field.clearance, turn)  # fmt: skip
    speed, off = math.hypot(*vel), 0
    if speed > 0.5 and swing:
        radius = min(max(speed**2 / LATERAL, ARC[0]), ARC[1])
        first, off = _turn_wide(first, np.array(pos), np.array(vel), radius, field.clearance,
                                start)  # fmt: skip
    route = np.concatenate((np.array([pos]), first[1:-1], np.array([goal]), second[1:],
                            np.array([beyond])))  # fmt: skip
    raw, _ = _resample(route)
    n = len(raw)
    gap = np.hypot(raw[:, 0] - goal[0], raw[:, 1] - goal[1])
    leg = float(np.hypot(*np.diff(np.concatenate((np.array([pos]), first[1:-1],
                                                  np.array([goal]))), axis=0).T).sum())  # fmt: skip
    via = int(round(leg / STEP)) if leg < LENGTH else -1
    if via >= 0:
        lo, hi = max(via - 4, 0), min(via + 5, n)
        via = lo + int(np.argmin(gap[lo:hi])) if lo < n else -1

    target, weight = raw.copy(), np.full(n, 1.0)
    weight[0], weight[-1] = 1e6, 50.0
    held = 1
    if speed > 0.4 and swing:
        # The robot cannot leave the direction it is moving in at once.
        for i in range(1, min(1 + int(speed * 0.18 / STEP), n - 1)):
            target[i] = target[0] + np.array(vel) / speed * STEP * i
            weight[i] = 400.0
            held = i + 1
    if via >= held:
        weight[via] = 40.0
    bend = STIFFNESS * _bend(n)
    pts = raw
    for _ in range(6):
        pts = np.linalg.solve(bend + np.diag(weight), weight[:, None] * target)
        again = _push(field.rects, pts, target, weight, held) > 0
        for robot in standing:
            out = pts - robot
            d = np.hypot(*out.T)
            near = d < AROUND
            near[:held] = False
            target[near] = robot + out[near] / np.maximum(d[near], 1e-6)[:, None] * (AROUND + 0.1)
            weight[near] = 25.0
            again |= bool(near.any())
        for x0, y0, x1, y1 in field.trenches:
            lane = (pts[:, 0] > x0 - LANE) & (pts[:, 0] < x1 + LANE)
            lane &= (pts[:, 1] > y0) & (pts[:, 1] < y1)
            lane[:held] = False
            target[lane, 1], weight[lane] = 0.5 * (max(y0, 0.05) + min(y1, field.width)), 400.0
        if via >= held:
            miss = math.hypot(pts[via, 0] - goal[0], pts[via, 1] - goal[1])
            if miss > tolerance:
                target[via], weight[via] = goal, weight[via] * 4.0
                again = True
        if not again:
            break
    s = np.concatenate(([0.0], np.cumsum(np.hypot(*np.diff(pts, axis=0).T))))
    along = 0.0
    if speed > 0.1 and s[2] > 1e-6:
        d = (pts[2] - pts[0]) / max(np.hypot(*(pts[2] - pts[0])), 1e-6)
        along = max(float(d @ np.array(vel)), 0.0)
    return Path(pts, s, _profile(pts, s, cap(pts, s, via), along), via, turn, off)


def straight(a: tuple[float, float], b: tuple[float, float], speed: float) -> Path:
    xy = np.linspace(a, b, 5)
    s = np.linspace(0.0, math.dist(a, b), 5)
    return Path(xy, s, np.minimum(speed, np.sqrt(ACCEL * (s[-1] - s))), 4)


__all__ = ["CELL", "Path", "make_path", "straight"]
