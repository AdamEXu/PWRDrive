"""Where the strategist sends our robot on offense: a scoring or pickup spot that no robot covers
and whose quick route does not wait behind a robot in a trench.

Version 5 behind the light filter (`miss_audit`, 8000 trips on 2026) arrives at 97.5% of its
targets when its route's trench lane is free and at 83.0% when a robot stands in it for most of
the trip, and it misses a target another robot stands on. So:

- A target that a robot has covered for `cover_s` is given up for another spot of the same kind
  worth at least `similar` of it, or for the nearest safe spot beside it, whichever is quicker.
- Choosing a target, each candidate costs its quick route's time, the route the driver is
  given, plus the wait expected at every occupied lane on it (a robot moving along the lane
  clears it at its speed, one standing in it is guessed to stay `stand_s`). A spot of similar
  value replaces the first choice only if the first choice's quick route waits in a lane and
  the other saves `better_s`. The driver's route itself is not changed.
- A tap (`fsd.goto`) is never replaced: only when a robot covers it is our robot sent to the
  nearest safe spot beside it, and the reason says so.

Costs are the router's, metres at `F.route_mps` (`geometry.route`); every lane closure set of
the field gets its own node table (`lane_tables`).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np

from .geometry import keepout_gap, leg_cost, line_free, njit, push_to_free

NO_ROUTE = 1e8


@dataclass(frozen=True, slots=True)
class TargetConfig:
    on: float = 1.0
    cover_s: float = 1.0
    similar: float = 0.75
    better_s: float = 1.0
    lane_pad: float = 0.3  # m around a lane's box, as `miss_audit.lane_occupied`
    moving_mps: float = 0.5  # along the lane; slower is standing
    stand_s: float = 4.0  # GUESS: how long a robot standing in a lane stays
    look_s: float = 1.0  # a robot this close to entering a lane counts as in it
    room: float = 0.2  # m between bumpers, corner to corner, at a spot beside a target
    clearance: float = 0.15  # m of bumper gap to structures at a target


FIELDS = tuple(asdict(TargetConfig()))
(T_ON, T_COVER, T_SIMILAR, T_BETTER, T_PAD, T_MOVING, T_STAND, T_LOOK, T_ROOM,
 T_CLEARANCE) = range(len(FIELDS))  # fmt: skip
STAGE_M = np.array([1.4, 1.8, 2.4])
STAGE_ANGLES = 24

KEPT, OTHER, BESIDE, TRENCH, TAP = range(5)
REASONS = ("", "another target: a robot on it", "beside the target: a robot on it",
           "another target: its trench is busy", "beside the tap: a robot on it")  # fmt: skip

# Since when our target has been covered (-1: it is not), and the target that was timed.
ST = ("since", "x", "y")
S_SINCE, S_X, S_Y = range(len(ST))
STATE = len(ST)


def params(cfg: TargetConfig | None = None, **changes) -> np.ndarray:
    values = asdict(cfg or TargetConfig()) | changes
    return np.array([float(values[k]) for k in FIELDS], float)


@njit
def reset(st):
    st[:] = 0.0
    st[S_SINCE], st[S_X], st[S_Y] = -1.0, math.nan, math.nan


@njit
def _box_span(x0, y0, x1, y1, ax, ay, bx, by):
    t0, t1 = 0.0, 1.0
    dx, dy = x1 - x0, y1 - y0
    for k in range(4):
        if k == 0:
            p, q = -dx, x0 - ax
        elif k == 1:
            p, q = dx, bx - x0
        elif k == 2:
            p, q = -dy, y0 - ay
        else:
            p, q = dy, by - y0
        if p == 0.0:
            if q < 0.0:
                return False
        elif p < 0.0:
            t0 = max(t0, q / p)
        else:
            t1 = min(t1, q / p)
    return t0 < t1


@njit
def through(F, k, x0, y0, x1, y1):
    """Whether the segment runs between passage `k`'s faces."""
    b = F.lane[k]
    rx = b[8] if b[2] - b[0] >= b[3] - b[1] else 0.0
    ry = b[8] - rx
    return _box_span(x0, y0, x1, y1, b[4] + rx, b[5] + ry, b[6] - rx, b[7] - ry)


@njit
def _lanes_of(F, x0, y0, x1, y1):
    bits = 0
    for k in range(F.lane.shape[0]):
        if through(F, k, x0, y0, x1, y1):
            bits |= 1 << k
    return bits


@njit
def _edges(F, cost, uses):
    m = F.nav.shape[0]
    for i in range(m):
        cost[i, i] = 0.0
        for j in range(i):
            ax, ay, bx, by = F.nav[i, 0], F.nav[i, 1], F.nav[j, 0], F.nav[j, 1]
            if line_free(F, ax, ay, bx, by):
                cost[i, j] = cost[j, i] = leg_cost(F, ax, ay, bx, by)
                uses[i, j] = uses[j, i] = _lanes_of(F, ax, ay, bx, by)


def lane_tables(F) -> np.ndarray:
    """(2**lanes, M, M): least cost between routing nodes with each set of lanes closed."""
    m, L = F.nav.shape[0], F.lane.shape[0]
    cost = np.full((m, m), np.inf)
    uses = np.zeros((m, m), np.int64)
    _edges(F, cost, uses)
    out = np.empty((1 << L, m, m))
    for closed in range(1 << L):
        d = np.where((uses & closed) == 0, cost, np.inf)
        for k in range(m):
            d = np.minimum(d, d[:, k : k + 1] + d[k : k + 1, :])
        out[closed] = np.minimum(d, 1e9)
    return out


@njit
def masked_cost(F, D, closed, x0, y0, gx, gy):
    """Route cost from (x0, y0) to (gx, gy) with the lanes in bit set `closed` closed, as
    `geometry.route` works it out with none closed."""
    D = D[closed]
    px, py = push_to_free(F, x0, y0, F.route_radius)
    qx, qy = push_to_free(F, gx, gy, F.route_radius)
    if line_free(F, px, py, qx, qy) and _lanes_of(F, x0, y0, gx, gy) & closed == 0:
        return leg_cost(F, x0, y0, gx, gy)
    m = F.nav.shape[0]
    last = np.full(m, 1e18)
    for j in range(m):
        nx, ny = F.nav[j, 0], F.nav[j, 1]
        if line_free(F, nx, ny, qx, qy) and _lanes_of(F, nx, ny, gx, gy) & closed == 0:
            last[j] = leg_cost(F, nx, ny, gx, gy)
    best = 1e18
    for i in range(m):
        nx, ny = F.nav[i, 0], F.nav[i, 1]
        if not line_free(F, px, py, nx, ny) or _lanes_of(F, x0, y0, nx, ny) & closed != 0:
            continue
        first = leg_cost(F, x0, y0, nx, ny)
        for j in range(m):
            c = first + D[i, j] + last[j]
            if c < best:
                best = c
    return min(best, 1e9)


@njit
def lane_waits(F, T, S, waits):
    """Seconds our robot (slot 0) can expect to wait at each lane for the robots in it."""
    pad = T[T_PAD]
    for k in range(F.lane.shape[0]):
        b = F.lane[k]
        along_x = b[2] - b[0] >= b[3] - b[1]
        ax, ay, bx, by = b[4] - pad, b[5] - pad, b[6] + pad, b[7] + pad
        dx = max(ax - S.x[0], 0.0, S.x[0] - bx)
        dy = max(ay - S.y[0], 0.0, S.y[0] - by)
        arrive = math.hypot(dx, dy) / F.route_mps
        wait = 0.0
        for j in range(1, S.n):
            x, y, vx, vy = S.x[j], S.y[j], S.vx[j], S.vy[j]
            inside = ax <= x <= bx and ay <= y <= by
            fx, fy = x + vx * T[T_LOOK], y + vy * T[T_LOOK]
            if not inside and not (ax <= fx <= bx and ay <= fy <= by):
                continue
            u = vx if along_x else vy
            at = x if along_x else y
            lo, hi = (ax, bx) if along_x else (ay, by)
            if abs(u) < T[T_MOVING]:
                clear = T[T_STAND]
            else:
                end = hi if u > 0.0 else lo
                clear = max((abs(end - at) + 2.0 * S.half[j]) / abs(u) - arrive, 0.0)
            wait = max(wait, clear)
        waits[k] = wait


@njit
def priced_cost(F, D, waits, x0, y0, gx, gy):
    """The quick route's cost, as the driver is routed, plus the wait at every occupied lane it
    runs through; and whether it runs through one."""
    free = masked_cost(F, D, 0, x0, y0, gx, gy)
    extra = 0.0
    for k in range(waits.shape[0]):
        if waits[k] > 0.0 and masked_cost(F, D, 1 << k, x0, y0, gx, gy) > free + 1e-6:
            extra += waits[k] * F.route_mps
    return free + extra, extra > 0.0


@njit
def covered(S, x, y):
    """Whether another robot's centre is within the two robots' half sizes of (x, y)."""
    for j in range(1, S.n):  # noqa: SIM110  numba has no any()
        if math.hypot(S.x[j] - x, S.y[j] - y) < S.half[0] + S.half[j]:
            return True
    return False


@njit
def beside(F, T, S, x, y):
    """The nearest safe spot to a covered target: on the first ring out that has one, where our
    robot fits and stands clear of every other robot, the one nearest our robot. (found, x, y)."""
    h = S.half[0]
    for r in STAGE_M:
        best, bx, by = 1e18, x, y
        for a in range(STAGE_ANGLES):
            px = x + r * math.cos(2.0 * math.pi * a / STAGE_ANGLES)
            py = y + r * math.sin(2.0 * math.pi * a / STAGE_ANGLES)
            if keepout_gap(F, px, py, 0.0, h) < T[T_CLEARANCE] - 1e-9:
                continue
            room = 1e18
            for j in range(1, S.n):
                gap = math.hypot(S.x[j] - px, S.y[j] - py) - math.sqrt(2.0) * (h + S.half[j])
                room = min(room, gap)
            d = math.hypot(px - S.x[0], py - S.y[0])
            if room > T[T_ROOM] and d < best:
                best, bx, by = d, px, py
        if best < 1e18:
            return True, bx, by
    return False, x, y


@njit
def choose(F, D, T, S, cand, n, waits, cost):
    """Among `n` candidates (x, y, yaw, value), the first being the plain choice: which to
    drive to and why. `cost` gets each one's priced route cost, NO_ROUTE where covered."""
    lane_waits(F, T, S, waits)
    via = False
    for i in range(n):
        c, waited = priced_cost(F, D, waits, S.x[0], S.y[0], cand[i, 0], cand[i, 1])
        cost[i] = NO_ROUTE if covered(S, cand[i, 0], cand[i, 1]) else c
        if i == 0:
            via = waited
    if T[T_ON] == 0.0 or not via or cost[0] >= NO_ROUTE:
        return 0, KEPT
    pick = 0
    for i in range(1, n):
        if cand[i, 3] >= T[T_SIMILAR] * cand[0, 3] and cost[i] < cost[pick]:
            pick = i
    if cost[0] - cost[pick] < T[T_BETTER] * F.route_mps:
        return 0, KEPT
    return pick, TRENCH


@njit
def instead(F, D, T, S, cand, n, waits, cost):
    """For a covered first candidate: the quickest other one of similar value that no robot
    covers, or the nearest safe spot beside it, written into row 0 if it wins. Returns the row
    and the reason; -1 when there is nowhere to go."""
    if T[T_ON] == 0.0:
        return -1, KEPT
    lane_waits(F, T, S, waits)
    pick, best = -1, 1e18
    for i in range(1, n):
        if cand[i, 3] < T[T_SIMILAR] * cand[0, 3] or covered(S, cand[i, 0], cand[i, 1]):
            continue
        c, _ = priced_cost(F, D, waits, S.x[0], S.y[0], cand[i, 0], cand[i, 1])
        cost[i] = c
        if c < best:
            pick, best = i, c
    found, bx, by = beside(F, T, S, cand[0, 0], cand[0, 1])
    if found:
        c, _ = priced_cost(F, D, waits, S.x[0], S.y[0], bx, by)
        if c < best and c < NO_ROUTE:
            cand[0, 0], cand[0, 1] = bx, by
            cost[0] = c
            return 0, BESIDE
    if pick < 0 or best >= NO_ROUTE:
        return -1, KEPT
    return pick, OTHER


@njit
def cover_timer(T, st, t, S, x, y):
    """Whether our target (x, y) has been covered for `cover_s`; a new target restarts it."""
    if not (st[S_X] == x and st[S_Y] == y):
        st[S_X], st[S_Y], st[S_SINCE] = x, y, -1.0
    if not covered(S, x, y):
        st[S_SINCE] = -1.0
        return False
    if st[S_SINCE] < 0.0:
        st[S_SINCE] = t
    return t - st[S_SINCE] >= T[T_COVER] - 1e-9


@njit
def _rand(rng):
    rng[0] ^= rng[0] << np.uint64(13)
    rng[0] ^= rng[0] >> np.uint64(7)
    rng[0] ^= rng[0] << np.uint64(17)
    return float(rng[0] >> np.uint64(11)) / 9007199254740992.0


@njit
def spots(F, T, places, kind, local, team, mirrored, S, rng, cand, n, travel):
    """Up to `n` spots of `kind` for our alliance (`team` 0 blue, 1 red), drawn by the places'
    weights (`local` picks the locals' column), each at least `travel` from our robot and clear
    of structures; the value is the place's weight. Score spots face the nearest structure,
    pickups the way there. Returns how many were drawn."""
    col = 6 if local else 5
    total = 0.0
    for p in range(places.shape[0]):
        if places[p, 0] == kind:
            total += places[p, col]
    if total <= 0.0:
        return 0
    got = 0
    for _ in range(40 * n):
        if got >= n:
            break
        u = _rand(rng) * total
        at = -1
        for p in range(places.shape[0]):
            if places[p, 0] == kind:
                at = p
                u -= places[p, col]
                if u < 0.0:
                    break
        P = places[at]
        x = P[1] + _rand(rng) * (P[3] - P[1])
        y = P[2] + _rand(rng) * (P[4] - P[2])
        if team == 1:
            x = F.length - x
            y = y if mirrored else F.width - y
        x, y = push_to_free(F, x, y, F.route_radius)
        if math.hypot(x - S.x[0], y - S.y[0]) < travel:
            continue
        yaw = math.atan2(y - S.y[0], x - S.x[0])
        if kind == 0:
            yaw = _facing(F, x, y)
        if keepout_gap(F, x, y, yaw, S.half[0]) < T[T_CLEARANCE] - 1e-9:
            continue
        cand[got, 0], cand[got, 1], cand[got, 2], cand[got, 3] = x, y, yaw, P[col]
        got += 1
    return got


@njit
def place_value(F, places, kind, local, team, mirrored, x, y):
    """The weight of the place of `kind` nearest (x, y), from our alliance's view."""
    if team == 1:
        x = F.length - x
        y = y if mirrored else F.width - y
    col = 6 if local else 5
    best, worth = 1e18, 0.0
    for p in range(places.shape[0]):
        if places[p, 0] == kind:
            dx = max(places[p, 1] - x, 0.0, x - places[p, 3])
            dy = max(places[p, 2] - y, 0.0, y - places[p, 4])
            if dx * dx + dy * dy < best:
                best, worth = dx * dx + dy * dy, places[p, col]
    return worth


@njit
def _facing(F, x, y):
    best, yaw = 1e18, 0.0
    for o in range(F.poly_n.shape[0]):
        cx = cy = 0.0
        for v in range(F.poly_n[o]):
            cx += F.poly_v[o, v, 0]
            cy += F.poly_v[o, v, 1]
        cx, cy = cx / F.poly_n[o], cy / F.poly_n[o]
        d = math.hypot(cx - x, cy - y)
        if d < best:
            best, yaw = d, math.atan2(cy - y, cx - x)
    return yaw


def explain(reason: int, moved: float) -> str:
    """The target's reason in words, '' when the plain choice stands."""
    if reason == KEPT:
        return ""
    if reason == TAP:
        return f"tap moved {moved:.1f} m: a robot on it"
    return REASONS[reason]
