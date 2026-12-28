"""Moving goals: worlds whose primary follows a goal that is set again about every half second,
1.5-3 m ahead, as a strategist sweeping up fuel sets it, instead of driving to one and stopping.

A sweep follows a drawn path (straight, curved, or lanes beside each other) or leaps from goal to
goal. Its goals are the centres of the strategist's field cells or points as they are, its speed
cap stands in for the robot's top speed and may change on the way, and it ends without a verdict
(`Outcome.SWEPT`): what would have come next still counts for whoever learns from it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, fields

import numpy as np

from .config import TICK, Pair
from .geometry import clip, keepout_gap, line_free, njit, route, route_table, wrap
from .kernel import _int, _rnd, _uni

NOT_SWEEPING, STRAIGHT, CURVE, LANES, LEAPS = range(5)
CELLS_X, CELLS_Y = 24, 12  # the strategist's grid
STEP = 0.1  # m between path points
POINTS = 150
MIN_POINTS = 45
BENDS = 16
TRIES = 300
ROOM, ROOM_TURNED = 0.15, 0.05  # m beside the path, for the robot along it and at 45 degrees to it
GOAL_ROOM = 0.10
KEEP_OFF = 0.9  # m between a goal and another robot
REACHED = 0.35  # m
NEW_TRIP = 1.0  # m the goal has to move for its time limit to start again
WARM_S = 1.0  # not measured
MOVING = 0.3  # m/s
NOSE_OK = math.radians(20.0)
NOSE_FREE, NOSE_KNEE = math.radians(5.0), math.radians(50.0)


@dataclass(frozen=True, slots=True)
class Sweeps:
    share: float = 0.0  # of the worlds
    patterns: tuple[float, float, float, float] = (0.25, 0.3, 0.2, 0.25)
    alone: float = 0.2  # share of sweeps with no other robot
    moving: float = 0.5  # share of sweeps that begin under way
    ahead: Pair = (1.5, 3.0)  # m
    period: tuple[int, int] = (5, 7)  # decisions between goals
    cap: Pair = (0.8, 3.5)  # m/s
    fickle: float = 0.4  # share of sweeps whose cap changes on the way
    change: float = 0.15  # the chance of that at each of their goals
    cells: float = 0.7  # share of sweeps whose goals are cell centres
    trip_caps: float = 0.0  # share of the other worlds with a speed cap
    trip_cap: Pair = (1.2, 3.0)
    # Per route second at the robot's cap, 4 of which are paid for progress: moving with the nose
    # `nose_off` its direction of travel. A cost only, so nothing can be earned with it, and small
    # enough that driving sideways still pays no worse than standing still.
    nose: float = -5.0
    touch: float = -5.0  # running into any robot, times the share of the approach that was its own

    def __post_init__(self) -> None:
        for name in ("ahead", "period", "cap", "trip_cap"):
            low, high = getattr(self, name)
            if not 0 < low <= high:
                raise ValueError(f"{name} must be two numbers above 0, the smaller first")

    def flat(self) -> tuple[float, ...]:
        return tuple(float(v) for f in fields(self) for v in np.atleast_1d(getattr(self, f.name)))


_AT = {}
for _f in fields(Sweeps):
    _AT[_f.name] = sum(np.size(getattr(Sweeps(), g)) for g in _AT)
SWEEP_VALUES = len(Sweeps().flat())
SHARE, PATTERNS, ALONE, UNDER_WAY, AHEAD, PERIOD, CAP, FICKLE, CHANGE, CELLS, TRIP_CAPS, TRIP_CAP, NOSE, TOUCH = (  # noqa: E501
    _AT.values()
)

STATS = ("s_time", "s_move", "s_nose", "s_dist", "s_caps")


def world_fields(n: int) -> list:
    return [
        ("s_on", "i8"),  # the pattern; 0 while the primary has an ordinary target
        *((name, "i8") for name in ("s_n", "s_at", "s_tip", "s_next", "s_left", "s_until")),
        *((name, "i8") for name in ("s_cells", "s_fickle", "s_touches")),
        *((name, "f8") for name in ("s_top", "s_ahead", "s_ax", "s_ay", "s_dx", "s_dy", "s_cost")),
        *((name, "f8") for name in STATS),
        ("s_path", "f8", (POINTS, 2)),
    ]


@njit
def nose_off(err):
    """0 up to 5 degrees off the direction of travel, 0.7 at 50 and 1 at 180, never flat between."""
    err = abs(err)
    knee = clip((err - NOSE_FREE) / (NOSE_KNEE - NOSE_FREE), 0.0, 1.0)
    return 0.7 * knee + 0.3 * max(err - NOSE_KNEE, 0.0) / (math.pi - NOSE_KNEE)


@njit
def _clear(F, x, y, yaw, half):
    if keepout_gap(F, x, y, yaw, half) < ROOM:
        return False
    return keepout_gap(F, x, y, yaw + 0.25 * math.pi, half) >= ROOM_TURNED


@njit
def _bends(w, kind, size, bend):
    """Fills the lengths and curvatures of a path's pieces; returns its first heading."""
    yaw = _uni(w, -math.pi, math.pi)
    size[:], bend[:] = 0.0, 0.0
    if kind == STRAIGHT:
        size[0] = _uni(w, 5.0, 12.0)
    elif kind == CURVE:
        for k in range(BENDS):
            r = _uni(w, 0.8, 3.0)
            size[k] = r * _uni(w, math.radians(50.0), math.radians(200.0))
            bend[k] = (1.0 if _rnd(w) < 0.5 else -1.0) / r
    else:
        if _rnd(w) < 0.6:
            yaw = 0.5 * math.pi * _int(w, 0, 3)
        pitch, length = _uni(w, 0.55, 1.4), _uni(w, 2.0, 5.0)
        side = 1.0 if _rnd(w) < 0.5 else -1.0
        for k in range(0, BENDS - 1, 2):
            size[k] = length
            size[k + 1], bend[k + 1] = 0.5 * math.pi * pitch, side * 2.0 / pitch
            side = -side
    return yaw


@njit
def _lay(w, F, kind):
    """Draws a path of its kind into `w.s_path`, cut where the robot would no longer fit along it;
    returns whether there was room for one, and its first heading."""
    p, half = w.s_path, w.half[0]
    size, bend = np.empty(BENDS), np.empty(BENDS)
    for _ in range(TRIES):
        x, y = _uni(w, 0.6, F.length - 0.6), _uni(w, 0.6, F.width - 0.6)
        first = yaw = _bends(w, kind, size, bend)
        if not _clear(F, x, y, yaw, half):
            continue
        p[0, 0], p[0, 1] = x, y
        n, k, left = 1, 0, size[0]
        while n < POINTS:
            while k < BENDS and left < 0.5 * STEP:
                k += 1
                if k < BENDS:
                    left += size[k]
            if k == BENDS:
                break
            a = yaw + 0.5 * STEP * bend[k]
            x, y = x + STEP * math.cos(a), y + STEP * math.sin(a)
            yaw += STEP * bend[k]
            left -= STEP
            if not _clear(F, x, y, yaw, half):
                break
            p[n, 0], p[n, 1] = x, y
            n += 1
        if n >= MIN_POINTS:
            w.s_n = n
            return True, first
    return False, 0.0


@njit
def _cell(F, x, y, half):
    """The centre of the nearest cell a robot can stand in, or (x, y) if none is near."""
    cw, ch = F.length / CELLS_X, F.width / CELLS_Y
    i0, j0 = int(x / cw), int(y / ch)
    best, bx, by = 1e18, x, y
    for i in range(max(i0 - 2, 0), min(i0 + 3, CELLS_X)):
        for j in range(max(j0 - 2, 0), min(j0 + 3, CELLS_Y)):
            cx, cy = (i + 0.5) * cw, (j + 0.5) * ch
            d = (cx - x) ** 2 + (cy - y) ** 2
            if d < best and keepout_gap(F, cx, cy, 0.0, half) >= GOAL_ROOM:
                best, bx, by = d, cx, cy
    return bx, by


@njit
def _taken(w, x, y):
    for j in range(1, w.n):  # noqa: SIM110
        if (w.x[j] - x) ** 2 + (w.y[j] - y) ** 2 < KEEP_OFF**2:
            return True
    return False


@njit
def _along(w, F):
    """The goal on the path, past any that another robot is on; moves `s_tip`."""
    last = w.s_n - 1
    k = min(w.s_at + int(w.s_ahead / STEP + 0.5), last)
    while True:
        x, y = w.s_path[k, 0], w.s_path[k, 1]
        if w.s_cells:
            x, y = _cell(F, x, y, w.half[0])
        if k >= last or not _taken(w, x, y):
            w.s_tip = k
            return x, y
        k = min(k + 2, last)


@njit
def _leap(w, F, V, keep):
    """The next goal of a sweep without a path: roughly on past the last one, now and then
    anywhere, and with chance `keep` the same again while it is not yet reached."""
    x0, y0 = w.x[0], w.y[0]
    dx, dy = w.tx[0] - x0, w.ty[0] - y0
    if math.hypot(dx, dy) > 1.0 and _rnd(w) < keep:
        return w.tx[0], w.ty[0]
    base = math.atan2(dy, dx) if math.hypot(dx, dy) > REACHED else w.yaw[0]
    for attempt in range(60):
        turn = 0.7 * (_uni(w, -1.0, 1.0) + _uni(w, -1.0, 1.0))
        if attempt >= 30 or _rnd(w) < 0.12:
            turn = _uni(w, -math.pi, math.pi)
        d = _uni(w, V[AHEAD], V[AHEAD + 1])
        x, y = x0 + d * math.cos(base + turn), y0 + d * math.sin(base + turn)
        if w.s_cells and 0.0 < x < F.length and 0.0 < y < F.width:
            x, y = _cell(F, x, y, w.half[0])
        if (
            math.hypot(x - x0, y - y0) >= 1.0
            and keepout_gap(F, x, y, 0.0, w.half[0]) >= GOAL_ROOM
            and not _taken(w, x, y)
            and line_free(F, x0, y0, x, y)
        ):
            return x, y
    return w.tx[0], w.ty[0]


@njit
def _aim(w, F, x, y, first):
    w.s_dx, w.s_dy = (0.0, 0.0) if first else (x - w.tx[0], y - w.ty[0])
    if first or x != w.tx[0] or y != w.ty[0]:
        w.tx[0], w.ty[0] = x, y
        route_table(F, x, y, w.table[0])
    dx, dy = x - w.x[0], y - w.y[0]
    if first or math.hypot(dx, dy) > 0.2:
        w.tyaw[0] = math.atan2(dy, dx)
    w.path[0], w.wx[0], w.wy[0] = route(F, w.table[0], w.x[0], w.y[0], x, y)
    if first or math.hypot(x - w.s_ax, y - w.s_ay) > NEW_TRIP:
        w.s_ax, w.s_ay = x, y
        w.t0[0] = w.tick if first else w.tick - 1


@njit
def start_sweep(w, F, V, decision_ticks):
    """Turns the primary's task into a sweep, at the start of a path of its own unless it leaps.
    False, and the task as it was, where the field has no room for one."""
    u, kind = _rnd(w) * (V[PATTERNS] + V[PATTERNS + 1] + V[PATTERNS + 2] + V[PATTERNS + 3]), LEAPS
    for k in range(3):
        if u < V[PATTERNS + k]:
            kind = STRAIGHT + k
            break
        u -= V[PATTERNS + k]
    w.s_cells = 1 if _rnd(w) < V[CELLS] else 0
    w.s_ahead = _uni(w, V[AHEAD], V[AHEAD + 1])
    if kind == LEAPS:
        tx, ty = w.tx[0], w.ty[0]
        x, y = _leap(w, F, V, 0.0)
        if x == tx and y == ty:
            return False
        w.s_left = _int(w, 10, 24)
    else:
        found, heading = _lay(w, F, kind)
        if not found:
            return False
        w.x[0], w.y[0] = w.s_path[0, 0], w.s_path[0, 1]
        turned = _uni(w, -math.pi, math.pi)
        free = _rnd(w) < 0.5 and keepout_gap(F, w.x[0], w.y[0], turned, w.half[0]) >= ROOM
        w.yaw[0] = turned if free else wrap(heading)
        x, y = _along(w, F)
    w.s_on = kind
    _aim(w, F, x, y, True)
    w.x0[0], w.y0[0], w.path0[0] = w.x[0], w.y[0], w.path[0]
    w.s_next = decision_ticks * _int(w, 1, int(V[PERIOD + 1]))
    return True


@njit
def set_cap(w, V):
    """The speed cap a world begins with, once the others have been drawn for its real top speed."""
    w.s_top = w.max_speed[0]
    if w.s_on:
        w.max_speed[0] = min(w.s_top, _uni(w, V[CAP], V[CAP + 1]))
        w.s_fickle = 1 if _rnd(w) < V[FICKLE] else 0
        far = STEP * w.s_n if w.s_on != LEAPS else V[AHEAD + 1] * w.s_left
        w.s_until = int((2.0 * far / w.max_speed[0] + 3.0) / TICK)
    elif V[TRIP_CAPS] > 0.0 and _rnd(w) < V[TRIP_CAPS]:
        w.max_speed[0] = min(w.s_top, _uni(w, V[TRIP_CAP], V[TRIP_CAP + 1]))


@njit
def follow(w):
    """One tick of a sweep: the cost of the nose, and what is measured."""
    speed = math.hypot(w.vx[0], w.vy[0])
    err = abs(wrap(w.yaw[0] - math.atan2(w.vy[0], w.vx[0]))) if speed > 0.02 else 0.0
    w.s_cost += speed * TICK * nose_off(err)
    if w.tick * TICK <= WARM_S:
        return
    w.s_time += TICK
    w.s_dist += speed * TICK
    w.s_caps += w.max_speed[0] * TICK
    if speed > MOVING:
        w.s_move += TICK
        if err <= NOSE_OK:
            w.s_nose += TICK


@njit
def swept(w):
    """Moves the sweep's progress along its path; whether it has had its last goal long enough."""
    if w.s_on == LEAPS:
        done = w.s_left <= 0
    else:
        x, y = w.x[0], w.y[0]
        if (w.tx[0] - x) ** 2 + (w.ty[0] - y) ** 2 <= REACHED**2:
            w.s_at = max(w.s_at, w.s_tip)
        else:
            best, at = 1e18, w.s_at
            for i in range(w.s_at, min(max(w.s_at + 7, w.s_tip + 1), w.s_n)):
                d = (w.s_path[i, 0] - x) ** 2 + (w.s_path[i, 1] - y) ** 2
                if d < best:
                    best, at = d, i
            w.s_at = at
        done = w.s_tip >= w.s_n - 1
    return (done and w.tick >= w.s_next) or w.tick >= w.s_until


@njit
def next_goal(w, F, V, decision_ticks, timeout_ticks):
    """Sets the next goal, and now and then another cap, when it is time for one."""
    if w.tick >= w.s_next:
        w.s_next = w.tick + decision_ticks * _int(w, int(V[PERIOD]), int(V[PERIOD + 1]))
        w.s_left -= 1
        x, y = _leap(w, F, V, 0.3) if w.s_on == LEAPS else _along(w, F)
        _aim(w, F, x, y, False)
        if w.s_fickle and _rnd(w) < V[CHANGE]:
            w.max_speed[0] = min(w.s_top, _uni(w, V[CAP], V[CAP + 1]))
    w.t0[0] = max(w.t0[0], w.tick - (timeout_ticks - 3 * decision_ticks))
