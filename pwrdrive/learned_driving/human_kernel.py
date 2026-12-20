"""How a human-like robot decides. One call per decision and robot, from `arena_kernel.decide`.

A driver looks up every few tenths of a second, pictures where the others will be, picks a stick
direction, and the stick reaches it a reaction time later and no faster than the robot's usual
acceleration. Between places it visits a few points off the direct way and stops at some of them.
Now and then it defends: it stays next to an opponent, roughly on the side the opponent wants to
go, and leaves after a while.

`w.ht[j]` holds what robot j is like, `w.hm[j]` what it is doing, `w.hseen[j]` the others as it
last saw them.
"""

from __future__ import annotations

import math

import numpy as np

from .config import TICK
from .field import NAV_MAX, FieldArrays
from .geometry import (
    clip,
    closest_on_obstacle,
    line_free,
    njit,
    push_to_free,
    route,
    route_table,
    wrap,
)
from .human_config import AT
from .kernel import _int, _rnd, _uni

TRAITS = (
    "level", "accel", "brake", "dwell", "dwell_sd", "effort", "detours", "spread", "hesitate",
    "again", "loyalty", "wobble", "room_team", "room_opponent", "notice_team", "notice_opponent",
    "care", "horizon", "push_on", "defend", "gap", "angle", "reaction", "look", "patience",
    "stuck_s", "pin_patience", "obey", "turn_speed", "dies_at", "itinerary", "errand", "lane",
    "berth", "late_brake",
)  # fmt: skip
MEMORY = (
    "mode", "kind", "left", "stops", "dwell", "timer", "main_x", "main_y", "stick_x", "stick_y",
    "next_x", "next_y", "next_at", "look_at", "wobble", "effort", "misjudge", "yaw", "bent",
    "stuck_x", "stuck_y", "stuck_t", "wait", "held", "until", "angle", "mark", "fav_score",
    "fav_pickup", "node", "back_x", "back_y", "final", "lane", "length", "obeys", "apart", "ways", "redraw",
)  # fmt: skip
T = {name: i for i, name in enumerate(TRAITS)}
M = {name: i for i, name in enumerate(MEMORY)}
N_TRAITS, N_MEMORY, N_SEEN = len(TRAITS), len(MEMORY), 5

(T_LEVEL, T_ACCEL, T_BRAKE, T_DWELL, T_DWELL_SD, T_EFFORT, T_DETOURS, T_SPREAD, T_HESITATE,
 T_AGAIN, T_LOYALTY, T_WOBBLE, T_ROOM_TEAM, T_ROOM_OPPONENT, T_NOTICE_TEAM, T_NOTICE_OPPONENT,
 T_CARE, T_HORIZON, T_PUSH_ON, T_DEFEND, T_GAP, T_ANGLE, T_REACTION, T_LOOK, T_PATIENCE,
 T_STUCK_S, T_PIN_PATIENCE, T_OBEY, T_TURN_SPEED, T_DIES_AT,
 T_ITINERARY, T_ERRAND, T_LANE, T_BERTH, T_LATE_BRAKE) = range(N_TRAITS)  # fmt: skip
(M_MODE, M_KIND, M_LEFT, M_STOPS, M_DWELL, M_TIMER, M_MAIN_X, M_MAIN_Y, M_STICK_X, M_STICK_Y,
 M_NEXT_X, M_NEXT_Y, M_NEXT_AT, M_LOOK_AT, M_WOBBLE, M_EFFORT, M_MISJUDGE, M_YAW, M_BENT,
 M_STUCK_X, M_STUCK_Y, M_STUCK_T, M_WAIT, M_HELD, M_UNTIL, M_ANGLE, M_MARK, M_FAV_SCORE,
 M_FAV_PICKUP, M_NODE, M_BACK_X, M_BACK_Y, M_FINAL, M_LANE, M_LENGTH, M_OBEYS,
 M_APART, M_WAYS, M_REDRAW) = range(N_MEMORY)  # fmt: skip

DRIVE, STAND, DEFEND, RETREAT, DEAD = 0.0, 1.0, 2.0, 3.0, 4.0
SCORE, PICKUP, CLIMB, START = 0, 1, 2, 3
DRIVER_ROLE, DEFENDER_ROLE = 0, 1  # `arena_config.Role`
TARGET, VISITOR = 0, 1  # `human_config.WHO`

H_SPEED_GAIN, H_ACCEL_GAIN, H_BRAKE_GAIN = AT["speed_gain"], AT["accel_gain"], AT["brake_gain"]
H_SIDE_GAIN = AT["side_gain"]
H_BEND, H_SLOW = AT["bend_cost"], AT["wait_cost"]
H_DWELL_GAIN, H_EFFORT, H_SHORT = AT["dwell_gain"], AT["effort"], AT["short_stop"]
H_PASS, H_WOBBLE_S, H_DEAD = AT["pass_through"], AT["wobble_s"], AT["dead"]
H_DEFENDERS, H_KEEN, H_CASUAL = AT["defenders"], AT["keen"], AT["casual"]
H_DEFEND_S, H_POS, H_VEL = AT["defend_s"], AT["judge_pos"], AT["judge_vel"]
H_PICKUP_STOP, H_NEAR = AT["pickup_stop"], AT["near"]
H_MISJUDGE, H_MARGIN, H_TURNS = AT["misjudge"], AT["zone_margin"], AT["turns"]

_OFFSETS = np.radians(np.array([0.0, 15, -15, 30, -30, 50, -50, 75, -75, 105, -105, 180]))
_PACES = np.array([1.0, 0.5])
ARRIVE, PASS_BY = 0.30, 0.7  # m
H_AHEAD = 0.15  # m before a zone's line at which contact is already avoided
STAND_OFF = 1.9  # m between centres when it must not touch its mark; 6 ft count as apart
MIND_S = 1.5  # s that a robot stays noticed or overlooked


@njit
def _normal(w):
    u = max(_rnd(w), 1e-300)
    return math.sqrt(-2.0 * math.log(u)) * math.cos(2.0 * math.pi * _rnd(w))


@njit
def _pair(w, h, at):
    return _uni(w, h[at], h[at + 1])


@njit
def human_setup(w, field, K, j, level, itinerary):
    """Draw what robot `j` is like. Its pose, team and plant must be set already."""
    h = K.human_habits
    t, m = w.ht[j], w.hm[j]
    t[:] = 0.0
    m[:] = 0.0
    if level < 0:
        level = _int(w, 0, 2)
    row = K.human_profiles[level, _int(w, 0, K.human_profiles.shape[1] - 1)]
    t[T_LEVEL] = level
    top = row[0] * h[H_SPEED_GAIN] * _uni(w, 0.95, 1.05)
    w.max_speed[j] = w.speed[j] = top
    t[T_ACCEL] = row[1] * h[H_ACCEL_GAIN]
    t[T_BRAKE] = row[2] * h[H_BRAKE_GAIN]
    t[T_DWELL] = row[3] * h[H_DWELL_GAIN]
    # Half the 90th percentile over the median is one standard deviation of a short sample's logs.
    t[T_DWELL_SD] = clip(math.log(max(row[4] / row[3], 1.05)) / 1.28, 0.1, 1.2)
    for trait, name in _DRAWN:
        t[trait] = _pair(w, h, name)
    t[T_DEFEND] = h[H_CASUAL]
    if _rnd(w) < h[H_DEFENDERS + level]:
        t[T_DEFEND] = _pair(w, h, H_KEEN)
    t[T_DIES_AT] = _uni(w, 0.0, 130.0) if _rnd(w) < h[H_DEAD] else 1e9
    t[T_ITINERARY] = itinerary
    # The plant has to be able to reach the speed it was drawn to have.
    w.plant[j, 3] = min(w.plant[j, 3], w.plant[j, 2] / (1.35 * top))
    m[M_YAW] = w.yaw[j]
    m[M_MARK] = m[M_WAYS] = -1.0
    m[M_FAV_SCORE] = _pick_place(w, K, SCORE)
    m[M_FAV_PICKUP] = _pick_place(w, K, PICKUP)
    m[M_KIND] = SCORE if _rnd(w) < 0.5 else PICKUP
    m[M_STUCK_X], m[M_STUCK_Y] = w.x[j], w.y[j]
    m[M_OBEYS] = 1.0 if _rnd(w) < t[T_OBEY] else 0.0
    F = ways_of(w, field, K, j)
    if itinerary < 0:
        _new_leg(w, F, K, j)
    _next_point(w, F, K, j)


_DRAWN = (
    (T_EFFORT, AT["effort"]), (T_DETOURS, AT["detours"]), (T_SPREAD, AT["detour_spread"]),
    (T_HESITATE, AT["hesitate"]), (T_AGAIN, AT["again"]), (T_LOYALTY, AT["loyalty"]),
    (T_WOBBLE, AT["wobble"]), (T_ROOM_TEAM, AT["room_team"]),
    (T_ROOM_OPPONENT, AT["room_opponent"]), (T_NOTICE_TEAM, AT["notice_team"]),
    (T_NOTICE_OPPONENT, AT["notice_opponent"]), (T_CARE, AT["care"]), (T_HORIZON, AT["horizon"]),
    (T_PUSH_ON, AT["push_on"]), (T_GAP, AT["defend_gap"]), (T_ANGLE, AT["defend_angle"]),
    (T_REACTION, AT["reaction"]), (T_LOOK, AT["look"]), (T_PATIENCE, AT["patience"]),
    (T_STUCK_S, AT["stuck_s"]), (T_PIN_PATIENCE, AT["pin_patience"]),
    (T_TURN_SPEED, AT["turn_speed"]), (T_ERRAND, AT["errand"]), (T_LANE, AT["lane"]),
    (T_BERTH, AT["berth"]), (T_LATE_BRAKE, AT["late_brake"]),
    (T_OBEY, AT["obey"]),
)  # fmt: skip


# --- the rules of the game ------------------------------------------------------------


@njit
def _depth(F, K, z, owner, x, y):
    """(how far (x, y) is inside zone `z` of alliance `owner`, way out); negative outside."""
    Z = K.human_zones
    u, v = own_view(F, K, owner, x, y)
    least, at = 1e18, 0
    for s in range(int(Z[z, 3])):
        d = Z[z, 6 + 3 * s] - Z[z, 4 + 3 * s] * u - Z[z, 5 + 3 * s] * v
        if d < least:
            least, at = d, s
    nx, ny = Z[z, 4 + 3 * at], Z[z, 5 + 3 * at]
    if owner == 1:
        nx, ny = -nx, (ny if K.human_mirrored else -ny)
    return least, nx, ny


@njit
def _applies(w, K, z):
    left = (w.ends - w.tick) * TICK if w.ends > 0 else 998.0
    return K.human_zones[z, 1] <= left < K.human_zones[z, 2]


@njit
def must_not_touch(w, F, K, j, i, margin):
    """True while contact with opponent `i` would be a foul of robot `j`: one of them is within
    `margin` of a zone that forbids it."""
    for z in range(K.human_zones.shape[0]):
        if not _applies(w, K, z):
            continue
        who = int(K.human_zones[z, 0])
        for robot, matters in ((i, who != VISITOR), (j, who != TARGET)):
            if matters:
                d, _, _ = _depth(F, K, z, w.team[i], w.x[robot], w.y[robot])
                if d > -(w.half[robot] + margin):
                    return True
    return False


@njit
def _keep_out(w, F, K, j, x, y, margin):
    """(x, y), or if robot `j` may not touch opponents there, the first place toward midfield
    where it may."""
    cx, cy = 0.5 * F.length, 0.5 * F.width
    foe, crossing = 1 - w.team[j], may_cross(w, F, K, j)
    for k in range(20):
        f = k / 20
        px, py = x + f * (cx - x), y + f * (cy - y)
        u, _ = own_view(F, K, foe, px, py)
        if _trespass(w, F, K, j, px, py, margin) <= 0.0 and (crossing or u > K.human_pin_rule[4]):
            return px, py
    return cx, cy


@njit
def _trespass(w, F, K, j, x, y, margin):
    """How far into a place where it may not touch opponents robot `j` would be at (x, y), m."""
    foe, worst = 1 - w.team[j], 0.0
    for z in range(K.human_zones.shape[0]):
        if K.human_zones[z, 0] != TARGET and _applies(w, K, z):
            d, _, _ = _depth(F, K, z, foe, x, y)
            worst = max(worst, d + w.half[j] + margin)
    return worst


@njit
def may_cross(w, F, K, j):
    """False while as many of its alliance as allowed are on the opponents' side already."""
    count, foe = 0, 1 - w.team[j]
    for i in range(w.n):
        if i != j and w.team[i] == w.team[j]:
            u, _ = own_view(F, K, foe, w.x[i], w.y[i])
            gu, _ = own_view(F, K, foe, w.tx[i], w.ty[i])
            count += min(u, gu) < K.human_pin_rule[4] - 0.4
    return count < K.human_pin_rule[3]


# --- where to go ----------------------------------------------------------------------


@njit
def _pick_place(w, K, kind):
    P = K.human_places
    total = 0.0
    for p in range(P.shape[0]):
        total += P[p, 5] if P[p, 0] == kind else 0.0
    u = _rnd(w) * total
    at = -1
    for p in range(P.shape[0]):
        if P[p, 0] == kind:
            at = p
            u -= P[p, 5]
            if u < 0.0:
                break
    return at


@njit
def own_view(F, K, team, x, y):
    """From blue's view to the field, for team 0 (blue) or 1 (red). Its own inverse."""
    if team == 0:
        return x, y
    return F.length - x, (y if K.human_mirrored else F.width - y)


@njit
def point_in(w, F, K, j, p):
    P = K.human_places
    x, y = own_view(F, K, w.team[j], _uni(w, P[p, 1], P[p, 3]), _uni(w, P[p, 2], P[p, 4]))
    return push_to_free(F, x, y, F.route_radius)


@njit
def _choose_spot(w, F, K, j):
    """A spot of the kind it needs next: rather a near one, and not where a teammate is headed."""
    m, t = w.hm[j], w.ht[j]
    kind = int(m[M_KIND])
    best = -1.0
    for _ in range(6):
        p = int(m[M_FAV_SCORE] if kind == SCORE else m[M_FAV_PICKUP])
        if _rnd(w) > t[T_LOYALTY]:
            p = _pick_place(w, K, kind)
        x, y = point_in(w, F, K, j, p)
        if m[M_OBEYS] == 1.0:
            x, y = _keep_out(w, F, K, j, x, y, 0.0)
        worth = math.exp(-math.hypot(x - w.x[j], y - w.y[j]) / K.human_habits[H_NEAR]) * _rnd(w)
        for i in range(w.n):
            if i != j and w.team[i] == w.team[j] and _rnd(w) < t[T_NOTICE_TEAM]:
                apart = min(
                    math.hypot(x - w.tx[i], y - w.ty[i]), math.hypot(x - w.x[i], y - w.y[i])
                )
                if apart < 1.2 * t[T_ROOM_TEAM]:
                    worth *= 0.05
        if worth > best:
            best, m[M_MAIN_X], m[M_MAIN_Y] = worth, x, y


@njit
def _new_leg(w, F, K, j):
    m = w.hm[j]
    m[M_REDRAW] = 1.0
    _choose_spot(w, F, K, j)
    count = 0
    if _rnd(w) < w.ht[j, T_ERRAND]:
        chance, count = math.exp(-w.ht[j, T_DETOURS]), 1
        u = _rnd(w)
        while u > chance and count < 8:
            u *= _rnd(w)
            count += 1
    m[M_LEFT] = count


@njit
def _set_goal(w, F, j, x, y):
    w.tx[j], w.ty[j] = push_to_free(F, x, y, F.route_radius)
    route_table(F, w.tx[j], w.ty[j], w.table[j])
    w.hm[j, M_LANE] = w.ht[j, T_LANE] * _normal(w)
    w.hm[j, M_LENGTH] = max(math.hypot(w.tx[j] - w.x[j], w.ty[j] - w.y[j]), 1.0)


@njit
def _give_berth(F, x, y, extra):
    """A corner waypoint moved away from the structure it belongs to."""
    best, bx, by = 1e18, 0.0, 0.0
    for o in range(F.poly_n.shape[0]):
        dx, dy = closest_on_obstacle(F, o, x, y)
        d = math.hypot(dx, dy)
        if d < best:
            best, bx, by = d, dx, dy
    return push_to_free(F, x - extra * bx / best, y - extra * by / best, F.route_radius)


@njit
def _next_point(w, F, K, j):
    """Set out for the next point of the way: a detour, the place itself, or the next leg."""
    h, t, m = K.human_habits, w.ht[j], w.hm[j]
    m[M_MODE], m[M_WAIT], m[M_STUCK_T] = DRIVE, 0.0, 0.0
    m[M_STUCK_X], m[M_STUCK_Y] = w.x[j], w.y[j]
    m[M_EFFORT] = _uni(w, t[T_EFFORT], 1.0)
    m[M_MISJUDGE] = _pair(w, h, H_MISJUDGE)
    if _rnd(w) < h[H_TURNS]:
        m[M_YAW] = _uni(w, -math.pi, math.pi)
    long_stop = t[T_DWELL] * math.exp(t[T_DWELL_SD] * _normal(w))
    if t[T_ITINERARY] >= 0.0:
        nodes = K.human_itineraries[int(t[T_ITINERARY])]
        n = int(m[M_NODE])
        if n >= nodes.shape[0] or math.isnan(nodes[n, 0]):
            m[M_MODE], m[M_TIMER] = STAND, 1e9
            return
        x, y = own_view(F, K, w.team[j], nodes[n, 0], nodes[n, 1])
        m[M_NODE] += 1.0
        m[M_DWELL] = nodes[n, 2]
        m[M_STOPS] = 1.0 if nodes[n, 2] > 0.0 else 0.0
        _set_goal(w, F, j, x, y)
        return
    if m[M_LEFT] > 0.0:
        m[M_LEFT] -= 1.0
        f, s = _uni(w, 0.1, 0.8), t[T_SPREAD]
        x = w.x[j] + f * (m[M_MAIN_X] - w.x[j]) + s * _normal(w)
        y = w.y[j] + f * (m[M_MAIN_Y] - w.y[j]) + s * _normal(w)
        if m[M_OBEYS] == 1.0:
            x, y = _keep_out(w, F, K, j, x, y, h[H_MARGIN])
        m[M_STOPS] = 1.0 if _rnd(w) < t[T_HESITATE] else 0.0
        m[M_DWELL] = h[H_SHORT] * long_stop
        m[M_FINAL] = 0.0
    else:
        x, y = m[M_MAIN_X], m[M_MAIN_Y]
        m[M_STOPS] = 0.0 if _rnd(w) < h[H_PASS] else 1.0
        m[M_DWELL] = long_stop * (h[H_PICKUP_STOP] if m[M_KIND] == PICKUP else 1.0)
        m[M_FINAL] = 1.0
    _set_goal(w, F, j, x, y)


@njit
def _done_here(w, F, K, j):
    """After a stop or a point driven past: what next."""
    h, t, m = K.human_habits, w.ht[j], w.hm[j]
    if m[M_FINAL] == 0.0 or t[T_ITINERARY] >= 0.0:
        _next_point(w, F, K, j)
        return
    if _rnd(w) < t[T_AGAIN]:
        _choose_spot(w, F, K, j)
        m[M_LEFT] = 0.0
        _next_point(w, F, K, j)
        return
    if _rnd(w) < t[T_DEFEND] and _find_mark(w, F, K, j):
        m[M_MODE] = DEFEND
        m[M_UNTIL] = h[H_DEFEND_S] * math.exp(h[H_DEFEND_S + 1] * _normal(w))
        m[M_HELD] = 0.0
        m[M_ANGLE] = t[T_ANGLE] * _uni(w, -1.0, 1.0)
        w.role[j], w.mark[j] = DEFENDER_ROLE, int(m[M_MARK])
        return
    m[M_KIND] = PICKUP if m[M_KIND] == SCORE else SCORE
    _new_leg(w, F, K, j)
    _next_point(w, F, K, j)


@njit
def _find_mark(w, F, K, j):
    """An opponent to defend: near ones are likelier, protected ones are not worth it."""
    best = 0.0
    if w.hm[j, M_OBEYS] == 1.0 and not may_cross(w, F, K, j):
        return False
    for i in range(w.n):
        if w.team[i] != w.team[j]:
            d = math.hypot(w.x[i] - w.x[j], w.y[i] - w.y[j])
            worth = _rnd(w) / (1.0 + d * d / 9.0)
            if w.hm[j, M_OBEYS] == 1.0 and must_not_touch(w, F, K, j, i, 0.0):
                worth *= 0.2
            if worth > best:
                best, w.hm[j, M_MARK] = worth, i
    return best > 0.0


@njit
def _stop_defending(w, F, K, j):
    m = w.hm[j]
    w.role[j], w.mark[j], m[M_MARK] = DRIVER_ROLE, -1, -1.0
    m[M_KIND] = PICKUP if m[M_KIND] == SCORE else SCORE
    _new_leg(w, F, K, j)
    _next_point(w, F, K, j)


@njit
def go_climb(w, field, K, j):
    """The end of a full match: park at a climbing place and stay there."""
    F = ways_of(w, field, K, j)
    p = _pick_place(w, K, CLIMB)
    m = w.hm[j]
    if p < 0 or m[M_MODE] == DEAD:
        return
    w.role[j], w.mark[j], m[M_MARK] = DRIVER_ROLE, -1, -1.0
    w.ht[j, T_ITINERARY] = -1.0
    m[M_MAIN_X], m[M_MAIN_Y] = point_in(w, F, K, j, p)
    m[M_LEFT] = 0.0
    _next_point(w, F, K, j)
    m[M_STOPS], m[M_DWELL] = 1.0, 1e9


# --- how to get there -----------------------------------------------------------------


@njit
def _see(w, K, j, spent):
    h, t = K.human_habits, w.ht[j]
    for i in range(w.n):
        if i == j:
            continue
        s = w.hseen[j, i]
        s[0] = w.x[i] + h[H_POS] * _normal(w)
        s[1] = w.y[i] + h[H_POS] * _normal(w)
        s[2] = w.vx[i] + h[H_VEL] * _normal(w)
        s[3] = w.vy[i] + h[H_VEL] * _normal(w)
        if _rnd(w) < spent / MIND_S or w.tick == 0:
            notice = t[T_NOTICE_TEAM] if w.team[i] == w.team[j] else t[T_NOTICE_OPPONENT]
            s[4] = 1.0 if _rnd(w) < notice else 0.0


@njit
def _steer(w, F, K, j, ux, uy, pace, mark, barred):
    """The stick for wanting to go (ux, uy) at `pace`: straight on, or bent or slowed to keep
    room from the robots it has noticed. `barred` has a bit for every robot it must not touch."""
    t, m = w.ht[j], w.hm[j]
    x, y = w.x[j], w.y[j]
    near = False
    ignored = -1
    for i in range(w.n):
        if i == j or i == mark:
            continue
        if math.hypot(w.hseen[j, i, 0] - x, w.hseen[j, i, 1] - y) < 4.5:
            near = True
        if not barred >> i & 1 and w.touch[j, i] < 0.3 and _rnd(w) < t[T_PUSH_ON]:
            ignored = i
    lines = False
    if m[M_OBEYS] == 1.0:
        for k in range(0, 8, 2):
            a = 0.25 * math.pi * k
            reach = 0.7 + 0.5 * pace
            ex, ey = x + reach * math.cos(a), y + reach * math.sin(a)
            lines = lines or _trespass(w, F, K, j, ex, ey, H_AHEAD) > 0.0
    here = _trespass(w, F, K, j, x, y, H_AHEAD) if lines else 0.0
    near = near or lines
    if not near:
        m[M_BENT] = 0.0
        return pace * ux, pace * uy
    horizon = t[T_HORIZON]
    best, bx, by, bent = 1e18, 0.0, 0.0, 0.0
    for k in range(_OFFSETS.shape[0]):
        a = _OFFSETS[k]
        c, s = math.cos(a), math.sin(a)
        dx, dy = c * ux - s * uy, s * ux + c * uy
        if k > 0:
            reach = min(0.6 + 0.3 * pace, 1.5)
            qx, qy = push_to_free(F, x, y, F.route_radius)
            ex, ey = qx + reach * dx, qy + reach * dy
            rx, ry = push_to_free(F, ex, ey, F.route_radius)
            if abs(rx - ex) + abs(ry - ey) > 0.05 or not line_free(F, qx, qy, ex, ey):
                continue
        turn = K.human_habits[H_BEND] * (1.0 - c) + 0.25 * abs(a - m[M_BENT]) / math.pi
        if lines:
            reach = 0.7 + 0.5 * pace
            there = _trespass(w, F, K, j, x + reach * dx, y + reach * dy, H_AHEAD)
            turn += 10.0 * max(there - 0.5 * here, 0.0)
        for q in range(_PACES.shape[0]):
            v = pace * _PACES[q]
            cost = turn + 2.0 * K.human_habits[H_SLOW] * (1.0 - _PACES[q])
            for i in range(w.n):
                o = w.hseen[j, i]
                never = barred >> i & 1
                if i == j or i == mark or i == ignored or (o[4] == 0.0 and not never):
                    continue
                room = t[T_ROOM_TEAM] if w.team[i] == w.team[j] else t[T_ROOM_OPPONENT]
                if never:
                    room = max(room, STAND_OFF)
                px, py = o[0] - x, o[1] - y
                if px * px + py * py > 36.0:
                    continue
                rvx, rvy = o[2] - v * dx, o[3] - v * dy
                when = -(px * rvx + py * rvy) / max(rvx * rvx + rvy * rvy, 1e-6)
                when = clip(when, 0.3, horizon)
                miss = math.hypot(px + when * rvx, py + when * rvy)
                if miss < room:
                    cost += t[T_CARE] * (1.0 - miss / room) * (1.25 - when / horizon)
            if cost < best:
                best, bx, by, bent = cost, v * dx, v * dy, a
    m[M_BENT] = bent
    return bx, by


@njit
def _want(w, F, K, j, spent):
    """What the driver would like the stick to do now: a field velocity."""
    h, t, m = K.human_habits, w.ht[j], w.hm[j]
    keep = math.exp(-spent / h[H_WOBBLE_S])
    m[M_WOBBLE] = keep * m[M_WOBBLE] + math.sqrt(1.0 - keep * keep) * t[T_WOBBLE] * _normal(w)
    c, s = math.cos(m[M_WOBBLE]), math.sin(m[M_WOBBLE])
    top = w.speed[j]
    late = t[T_REACTION] + TICK * w.delay[j] + 0.5 * t[T_LOOK]
    barred = 0
    if m[M_OBEYS] == 1.0:
        for i in range(w.n):
            if w.team[i] != w.team[j] and must_not_touch(w, F, K, j, i, H_AHEAD):
                barred |= 1 << i

    if m[M_MODE] == DEFEND:
        i = int(m[M_MARK])
        o = w.hseen[j, i]
        gx, gy = w.wx[i] - o[0], w.wy[i] - o[1]
        if w.hm[i, M_MODE] == STAND or math.hypot(gx, gy) < 0.5:
            a = math.atan2(w.y[j] - o[1], w.x[j] - o[0])
        else:
            a = math.atan2(gy, gx) + m[M_ANGLE]
        ahead = t[T_REACTION]
        hold = barred >> i & 1 or m[M_APART] > 0.0
        gap = STAND_OFF if hold else t[T_GAP]
        sx = o[0] + ahead * o[2] + gap * math.cos(a)
        sy = o[1] + ahead * o[3] + gap * math.sin(a)
        if m[M_OBEYS] == 1.0:
            sx, sy = _keep_out(w, F, K, j, sx, sy, h[H_MARGIN])
        apart = math.hypot(w.x[j] - o[0], w.y[j] - o[1])
        if hold or apart > 2.2:
            sx, sy = push_to_free(F, sx, sy, F.route_radius)
            px, py = push_to_free(F, w.x[j], w.y[j], F.route_radius)
            if not line_free(F, px, py, sx, sy):
                table = np.empty(NAV_MAX)
                route_table(F, sx, sy, table)
                _, sx, sy = route(F, table, w.x[j], w.y[j], sx, sy)
            ex, ey = sx - w.x[j], sy - w.y[j]
            d = max(math.hypot(ex, ey), 1e-6)
            pace = min(top, 2.0 * d) if hold else top
            if m[M_APART] > 0.0:
                barred |= 1 << i
            return _steer(w, F, K, j, ex / d, ey / d, pace, -1 if hold else i, barred)
        vx = 0.8 * o[2] + 1.8 * (sx - w.x[j])
        vy = 0.8 * o[3] + 1.8 * (sy - w.y[j])
        v = max(math.hypot(vx, vy) / top, 1.0)
        return (c * vx - s * vy) / v, (s * vx + c * vy) / v

    gx, gy, length = w.tx[j], w.ty[j], 0.0
    if m[M_MODE] == RETREAT:
        ex, ey = m[M_BACK_X], m[M_BACK_Y]
        return ex, ey
    length, gx, gy = route(F, w.table[j], w.x[j], w.y[j], gx, gy)
    w.path[j], w.wx[j], w.wy[j] = length, gx, gy
    if gx != w.tx[j] or gy != w.ty[j]:
        gx, gy = _give_berth(F, gx, gy, t[T_BERTH])
    # It steers from where it will be once the stick takes effect, or it would circle its goal.
    lead = min(late, 0.5 * math.hypot(gx - w.x[j], gy - w.y[j]) / max(top, 0.5))
    ex, ey = gx - w.x[j] - lead * w.vx[j], gy - w.y[j] - lead * w.vy[j]
    d = max(math.hypot(ex, ey), 1e-6)
    # Aim beside the way at first and at the goal in the end, which makes a shallow bow.
    aside = m[M_LANE] * clip(length / m[M_LENGTH] - 0.35, 0.0, 0.5) * clip(d - 1.0, 0.0, 1.0)
    ex, ey = ex - aside * ey / d, ey + aside * ex / d
    d = max(math.hypot(ex, ey), 1e-6)
    ux, uy = (c * ex - s * ey) / d, (s * ex + c * ey) / d
    pace = top * m[M_EFFORT]
    if m[M_STOPS] == 1.0:
        left = max(length * m[M_MISJUDGE] - 0.1, 0.0)
        b = t[T_LATE_BRAKE] * t[T_BRAKE]
        pace = min(pace, math.sqrt((b * late) ** 2 + 2.0 * b * left) - b * late + 0.15)
    elif length < 1.5:
        pace = max(0.5 * pace, 0.6)
    speed = math.hypot(w.vx[j], w.vy[j])
    if length < 2.5 and speed > 0.5:
        # Going past the goal sideways: slow down, or it ends up circling.
        pace *= clip(0.4 + 0.6 * (ux * w.vx[j] + uy * w.vy[j]) / speed, 0.15, 1.0)
    for i in range(w.n):
        # Someone stands where it wants to go.
        if i != j and m[M_FINAL] == 1.0 and length < 3.0:
            o = w.hseen[j, i]
            taken = math.hypot(o[0] - w.tx[j], o[1] - w.ty[j]) < 1.0
            if taken and math.hypot(o[2], o[3]) < 0.6:
                m[M_WAIT] += spent
                pace = min(pace, max(1.5 * (length - 1.5), 0.0))
    return _steer(w, F, K, j, ux, uy, pace, -1, barred)


@njit
def _retreat(w, F, K, j, x, y, seconds, then):
    """Back away from (x, y) for a moment."""
    m, t = w.hm[j], w.ht[j]
    a = math.atan2(w.y[j] - y, w.x[j] - x) + 0.5 * _normal(w)
    for k in range(12):
        b = a + (k + 1) // 2 * (0.5 if k % 2 else -0.5)
        ex, ey = w.x[j] + 1.2 * math.cos(b), w.y[j] + 1.2 * math.sin(b)
        qx, qy = push_to_free(F, ex, ey, F.route_radius)
        if abs(qx - ex) + abs(qy - ey) < 0.3:
            a = b
            break
    v = min(0.6 * w.speed[j], 1.2 + 0.2 * t[T_ACCEL])
    m[M_BACK_X], m[M_BACK_Y] = v * math.cos(a), v * math.sin(a)
    m[M_MODE], m[M_TIMER], m[M_FINAL] = RETREAT, seconds, then


@njit
def _watch(w, F, K, j, dt):
    """Arrivals, waiting, getting stuck, and leaving an opponent alone in time."""
    t, m = w.ht[j], w.hm[j]
    mode = m[M_MODE]
    if mode == STAND:
        m[M_TIMER] -= dt
        if m[M_TIMER] <= 0.0:
            _done_here(w, F, K, j)
        return
    if mode == RETREAT:
        m[M_TIMER] -= dt
        if m[M_TIMER] <= 0.0:
            if m[M_MARK] >= 0.0 and m[M_UNTIL] > 0.0:
                m[M_MODE], m[M_HELD] = DEFEND, 0.0
            elif m[M_MARK] >= 0.0:
                _stop_defending(w, F, K, j)
            else:
                m[M_MODE], m[M_STUCK_T] = DRIVE, 0.0
                m[M_STUCK_X], m[M_STUCK_Y] = w.x[j], w.y[j]
        return
    if mode == DEFEND:
        i = int(m[M_MARK])
        near = math.hypot(w.x[i] - w.x[j], w.y[i] - w.y[j])
        # Getting there takes time of its own, up to a point.
        m[M_UNTIL] -= dt if near < 1.8 else 0.5 * dt
        still = math.hypot(w.vx[i], w.vy[i]) < 0.4 and w.touch[j, i] < 0.2
        m[M_HELD] = m[M_HELD] + dt if still else max(m[M_HELD] - 2.0 * dt, 0.0)
        m[M_APART] -= dt
        rule = K.human_pin_rule
        held = max(m[M_HELD], w.pin[j, i] if w.touch[j, i] < 0.3 else 0.0)
        if m[M_OBEYS] == 1.0 and held > t[T_PIN_PATIENCE] * rule[0]:
            # Off for as long as it takes to count as apart, and no new pin until the wait is over.
            _retreat(w, F, K, j, w.x[i], w.y[i], rule[1] / 1.2, 1.0)
            m[M_APART], m[M_HELD] = rule[2], 0.0
        elif m[M_UNTIL] <= 0.0:
            _stop_defending(w, F, K, j)
        return
    if m[M_OBEYS] == 1.0:
        # Jammed together without meaning to defend counts as a pin all the same.
        for i in range(w.n):
            touching = w.team[i] != w.team[j] and w.touch[j, i] < 0.3
            if touching and w.pin[j, i] > t[T_PIN_PATIENCE] * K.human_pin_rule[0]:
                _retreat(w, F, K, j, w.x[i], w.y[i], K.human_pin_rule[1] / 1.2, m[M_FINAL])
                return
    away = math.hypot(w.tx[j] - w.x[j], w.ty[j] - w.y[j])
    if m[M_STOPS] == 1.0:
        if away < ARRIVE and math.hypot(w.vx[j], w.vy[j]) < 0.5:
            m[M_MODE], m[M_TIMER] = STAND, m[M_DWELL]
            return
    elif away < PASS_BY or (
        away < 1.8
        and (w.tx[j] - w.x[j]) * w.vx[j] + (w.ty[j] - w.y[j]) * w.vy[j] < 0.0
        and math.hypot(w.vx[j], w.vy[j]) > 0.8
    ):
        _done_here(w, F, K, j)
        return
    if m[M_WAIT] > t[T_PATIENCE]:
        m[M_WAIT] = 0.0
        if t[T_ITINERARY] >= 0.0:
            m[M_MODE], m[M_TIMER] = STAND, m[M_DWELL]
        else:
            _choose_spot(w, F, K, j)
            _next_point(w, F, K, j)
        return
    if math.hypot(w.x[j] - m[M_STUCK_X], w.y[j] - m[M_STUCK_Y]) > 0.35:
        m[M_STUCK_X], m[M_STUCK_Y], m[M_STUCK_T] = w.x[j], w.y[j], 0.0
        return
    m[M_STUCK_T] += dt
    if m[M_STUCK_T] > t[T_STUCK_S]:
        m[M_STUCK_T] = 0.0
        if away < 1.0 and m[M_STOPS] == 1.0:
            m[M_MODE], m[M_TIMER] = STAND, m[M_DWELL]
        elif _rnd(w) < 0.5 or t[T_ITINERARY] >= 0.0:
            _retreat(w, F, K, j, w.wx[j], w.wy[j], _uni(w, 0.4, 1.0), m[M_FINAL])
        else:
            _new_leg(w, F, K, j)
            _next_point(w, F, K, j)


@njit
def ways_of(w, F, K, j):
    """The field as robot `j` plans its ways on it: around the opponents' zones, unless it does
    not care or is in one, when the shortest way out may lead through it."""
    m, margin = w.hm[j], K.human_habits[H_MARGIN]
    k = w.team[j]
    if m[M_OBEYS] == 0.0 or _trespass(w, F, K, j, w.x[j], w.y[j], margin) > 0.1:
        k = 2
    G = FieldArrays(
        F.length, F.width, F.bound, F.poly_v, F.poly_h, F.poly_n, F.edges, F.edge_n,
        K.human_radius, K.human_grown_h[k], K.human_grown_n[k], K.human_nav[k], K.human_nav_d[k],
    )  # fmt: skip
    if m[M_WAYS] != k:
        m[M_WAYS] = k
        route_table(G, w.tx[j], w.ty[j], w.table[j])
    return G


@njit
def human_decide(w, field, K, j, dt):
    """The field-relative command of human-like robot `j`, m/s and rad/s."""
    t, m = w.ht[j], w.hm[j]
    if m[M_REDRAW] == 1.0:
        m[M_REDRAW] = 0.0
        m[M_OBEYS] = 1.0 if _rnd(w) < t[T_OBEY] else 0.0
    F = ways_of(w, field, K, j)
    now = TICK * w.tick
    if now > t[T_DIES_AT] or m[M_MODE] == DEAD:
        m[M_MODE] = DEAD
        w.role[j], w.mark[j] = DRIVER_ROLE, -1
        return 0.0, 0.0, 0.0
    _watch(w, F, K, j, dt)
    if now >= m[M_NEXT_AT]:
        m[M_STICK_X], m[M_STICK_Y] = m[M_NEXT_X], m[M_NEXT_Y]
    if now >= m[M_LOOK_AT]:
        spent = t[T_LOOK] * _uni(w, 0.6, 1.4)
        m[M_STICK_X], m[M_STICK_Y] = m[M_NEXT_X], m[M_NEXT_Y]
        m[M_LOOK_AT], m[M_NEXT_AT] = now + spent, now + t[T_REACTION]
        if m[M_MODE] == STAND:
            m[M_NEXT_X] = m[M_NEXT_Y] = 0.0
        else:
            _see(w, K, j, spent)
            m[M_NEXT_X], m[M_NEXT_Y] = _want(w, F, K, j, spent)
    ex, ey = m[M_STICK_X] - w.prev[j, 0], m[M_STICK_Y] - w.prev[j, 1]
    cx, cy = w.prev[j, 0], w.prev[j, 1]
    size = math.hypot(cx, cy)
    if size > 0.2:
        # A swerve turns harder than it gathers speed.
        cx, cy = cx / size, cy / size
        along, side = ex * cx + ey * cy, ey * cx - ex * cy
        along = clip(along, -dt * t[T_BRAKE], dt * t[T_ACCEL])
        most = dt * K.human_habits[H_SIDE_GAIN] * t[T_BRAKE]
        side = clip(side, -most, most)
        ex, ey = along * cx - side * cy, along * cy + side * cx
    else:
        most = dt * t[T_ACCEL] / max(math.hypot(ex, ey), 1e-9)
        ex, ey = ex * min(most, 1.0), ey * min(most, 1.0)
    w.prev[j, 0] += ex
    w.prev[j, 1] += ey
    turn = clip(2.5 * wrap(m[M_YAW] - w.yaw[j]), -t[T_TURN_SPEED], t[T_TURN_SPEED])
    return w.prev[j, 0], w.prev[j, 1], turn
