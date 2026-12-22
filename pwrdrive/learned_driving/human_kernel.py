"""How a human-like robot decides. One call per decision and robot, from `arena_kernel.decide`.

A driver follows its way smoothly, because the field does not move. The others do: it looks up
every few tenths of a second, acts on what it saw a reaction time later, and then leans to one
side or slows down to keep its distance. The stick never asks for more than the robot's usual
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
from .field import LANE_CLEARANCE, NAV_MAX, FieldArrays
from .geometry import (
    clip,
    closest_on_obstacle,
    in_lane_box,
    in_passage,
    line_free,
    njit,
    push_to_free,
    route,
    route_table,
    structure_gap,
    wrap,
)
from .human_config import AT, SCORING_AT
from .kernel import _int, _rnd, _uni

TRAITS = (
    "level", "accel", "brake", "dwell", "dwell_sd", "effort", "detours", "spread", "hesitate",
    "again", "loyalty", "wobble", "room_team", "room_opponent", "notice_team", "notice_opponent",
    "care", "horizon", "push_on", "defend", "gap", "angle", "reaction", "look", "patience",
    "stuck_s", "pin_patience", "obey", "turn_speed", "dies_at", "itinerary", "errand", "lane",
    "berth", "late_brake", "local", "shuffle", "settle", "switch", "points", "capacity", "fire",
    "full_time",
)  # fmt: skip
MEMORY = (
    "mode", "kind", "left", "stops", "dwell", "timer", "main_x", "main_y", "stick_x", "stick_y",
    "slow", "seen", "next_at", "look_at", "wobble", "effort", "misjudge", "yaw", "bent",
    "stuck_x", "stuck_y", "stuck_t", "wait", "held", "until", "angle", "mark", "fav_score_x",
    "fav_score_y", "fav_pickup_x", "fav_pickup_y", "node", "back_x", "back_y", "final",
    "lane", "length", "obeys", "apart", "ways", "redraw", "kept", "off", "load", "banked",
    "paused", "pressed", "scores", "trench", "trench_wait", "no_trench",
)  # fmt: skip
T = {name: i for i, name in enumerate(TRAITS)}
M = {name: i for i, name in enumerate(MEMORY)}
N_TRAITS, N_MEMORY, N_SEEN = len(TRAITS), len(MEMORY), 10

(T_LEVEL, T_ACCEL, T_BRAKE, T_DWELL, T_DWELL_SD, T_EFFORT, T_DETOURS, T_SPREAD, T_HESITATE,
 T_AGAIN, T_LOYALTY, T_WOBBLE, T_ROOM_TEAM, T_ROOM_OPPONENT, T_NOTICE_TEAM, T_NOTICE_OPPONENT,
 T_CARE, T_HORIZON, T_PUSH_ON, T_DEFEND, T_GAP, T_ANGLE, T_REACTION, T_LOOK, T_PATIENCE,
 T_STUCK_S, T_PIN_PATIENCE, T_OBEY, T_TURN_SPEED, T_DIES_AT,
 T_ITINERARY, T_ERRAND, T_LANE, T_BERTH, T_LATE_BRAKE, T_LOCAL,
 T_SHUFFLE, T_SETTLE, T_SWITCH, T_POINTS, T_CAPACITY, T_FIRE,
 T_FULL_TIME) = range(N_TRAITS)  # fmt: skip
(M_MODE, M_KIND, M_LEFT, M_STOPS, M_DWELL, M_TIMER, M_MAIN_X, M_MAIN_Y, M_STICK_X, M_STICK_Y,
 M_SLOW, M_SEEN, M_NEXT_AT, M_LOOK_AT, M_WOBBLE, M_EFFORT, M_MISJUDGE, M_YAW, M_BENT,
 M_STUCK_X, M_STUCK_Y, M_STUCK_T, M_WAIT, M_HELD, M_UNTIL, M_ANGLE, M_MARK, M_FAV_SCORE_X,
 M_FAV_SCORE_Y, M_FAV_PICKUP_X, M_FAV_PICKUP_Y, M_NODE, M_BACK_X, M_BACK_Y, M_FINAL,
 M_LANE, M_LENGTH, M_OBEYS, M_APART, M_WAYS, M_REDRAW, M_KEPT, M_OFF, M_LOAD, M_BANKED,
 M_PAUSED, M_PRESSED, M_SCORES, M_TRENCH, M_TRENCH_WAIT, M_NO_TRENCH) = range(N_MEMORY)  # fmt: skip

DRIVE, STAND, DEFEND, RETREAT, DEAD = 0.0, 1.0, 2.0, 3.0, 4.0
SCORE, PICKUP, CLIMB, START = 0, 1, 2, 3
DRIVER_ROLE, DEFENDER_ROLE = 0, 1  # `arena_config.Role`
TARGET, VISITOR = 0, 1  # `human_config.WHO`

H_SPEED_GAIN, H_ACCEL_GAIN, H_BRAKE_GAIN = AT["speed_gain"], AT["accel_gain"], AT["brake_gain"]
H_SIDE_GAIN = AT["side_gain"]
H_FLAT_OUT, H_DIRECT, H_CREEP = AT["flat_out"], AT["direct"], AT["creep"]
H_HEADWAY = AT["headway"]
H_BEND, H_SLOW = AT["bend_cost"], AT["wait_cost"]
H_DWELL_GAIN, H_EFFORT, H_SHORT = AT["dwell_gain"], AT["effort"], AT["short_stop"]
H_PASS, H_WOBBLE_S, H_DEAD = AT["pass_through"], AT["wobble_s"], AT["dead"]
H_DEFENDERS, H_KEEN, H_CASUAL = AT["defenders"], AT["keen"], AT["casual"]
H_DEFEND_SPREAD = AT["defend_spread"]
H_DEFEND_S, H_POS, H_VEL = AT["defend_s"], AT["judge_pos"], AT["judge_vel"]
H_PICKUP_STOP, H_NEAR = AT["pickup_stop"], AT["near"]
H_MISJUDGE, H_MARGIN, H_TURNS = AT["misjudge"], AT["zone_margin"], AT["turns"]
S_ON, S_SHOOT, S_SETTLE, S_SLOW = (SCORING_AT[k] for k in ("on", "shoot", "settle", "slow"))
S_OFF, S_SWITCH, S_PRESS = SCORING_AT["off"], SCORING_AT["switch"], SCORING_AT["press_room"]
S_POINTS, S_CAPACITY, S_FIRE = SCORING_AT["points"], SCORING_AT["capacity"], SCORING_AT["fire"]
S_HUB_END, S_HUB_S, S_HUBS = SCORING_AT["hub_end"], SCORING_AT["hub_s"], SCORING_AT["hub_shifts"]

_OFFSETS = np.radians(np.array([0.0, 15, -15, 30, -30, 50, -50, 75, -75, 105, -105, 180]))
_PACES = np.array([1.0, 0.5])
ARRIVE, PASS_BY = 0.30, 0.7  # m
H_AHEAD = 0.15  # m before a zone's line at which contact is already avoided
STAND_OFF = 1.9  # m between centres when it must not touch its mark
PIN_OFF = 1.0  # m between centres on top of the gap that ends a pin, which is between bumpers
OWN_SPOT = 2.2  # m between the favourite spots of teammates, if there is room
MOST_POSTS = 24  # structures looked at
MIND_S = 1.5  # s that a robot stays noticed or overlooked
# Trench lanes (`field.FieldArrays.lane`), for robots whose ways run through them: how far short of
# a lane's box a robot heading into it squares up, how far ahead on the lane's middle it steers
# for, how far off square it may be at the faces, the bumper gap it keeps to a robot ahead, the
# speed along the lane that counts as going its way, and how fast it backs out for one coming.
LANE_SQUARE_M = 2.0
LANE_AHEAD_M = 0.6
LANE_LINE_UP_M = 0.8
LANE_SQUARE_TOL = 0.3  # rad
LANE_GAP_M = 0.15
LANE_MOVING = 0.3  # m/s
LANE_BACK_MPS = 1.0
LANE_SLOW_MPS = 1.2  # the slowest it lines up at
LANE_TURN_LEAD = 0.3  # s on top of the command delay that it allows for its robot's response
SQUARE = 0.5 * math.pi
TRENCH_WAYS = 5  # `human_config.Ways` variants through the lanes follow the first five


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
    t[T_LOCAL] = 1.0 - row[5]
    if t[T_LOCAL] == 0.0:
        t[T_ERRAND] *= h[H_DIRECT]
    # The plant has to be able to reach the speed it was drawn to have.
    w.plant[j, 3] = min(w.plant[j, 3], w.plant[j, 2] / (1.35 * top))
    m[M_YAW] = w.yaw[j]
    m[M_MARK] = m[M_WAYS] = -1.0
    m[M_SLOW] = 1.0
    for kind, at in ((SCORE, M_FAV_SCORE_X), (PICKUP, M_FAV_PICKUP_X)):
        m[at], m[at + 1] = _favourite(w, field, K, j, kind, at)
    m[M_KIND] = SCORE if _rnd(w) < 0.5 else PICKUP
    m[M_STUCK_X], m[M_STUCK_Y] = w.x[j], w.y[j]
    m[M_OBEYS] = 1.0 if _rnd(w) < t[T_OBEY] else 0.0
    F = ways_of(w, field, K, j)
    if itinerary < 0:
        _new_leg(w, F, K, j)
    _next_point(w, F, K, j)
    if K.human_scoring[S_ON] == 1.0:
        _equip_to_score(w, K, j, level)


@njit
def _equip_to_score(w, K, j, level):
    S, t, m = K.human_scoring, w.ht[j], w.hm[j]
    t[T_SETTLE] = _pair(w, S, S_SETTLE)
    t[T_SWITCH] = _pair(w, S, S_SWITCH)
    t[T_POINTS] = S[S_POINTS + level] * _uni(w, 0.85, 1.15)
    t[T_CAPACITY], t[T_FIRE] = 1.0, 1e9
    if S[S_SHOOT] == 1.0:
        t[T_CAPACITY] = max(round(S[S_CAPACITY + level] * _uni(w, 0.8, 1.2)), 1.0)
        t[T_FIRE] = S[S_FIRE + level] * _uni(w, 0.8, 1.2)
    m[M_LOAD] = t[T_CAPACITY] if m[M_KIND] == SCORE else 0.0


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
    (T_OBEY, AT["obey"]), (T_SHUFFLE, AT["shuffle"]),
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
def _pick_place(w, K, j, kind):
    P = K.human_places
    c = 6 if w.ht[j, T_LOCAL] == 1.0 else 5
    total = 0.0
    for p in range(P.shape[0]):
        total += P[p, c] if P[p, 0] == kind else 0.0
    u = _rnd(w) * total
    at = -1
    for p in range(P.shape[0]):
        if P[p, 0] == kind:
            at = p
            u -= P[p, c]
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
def _favourite(w, F, K, j, kind, at):
    """A spot of its own for the whole match. Teammates talk, so they share out the spots."""
    most, bx, by = -1.0, 0.0, 0.0
    for _ in range(8):
        x, y = point_in(w, F, K, j, _pick_place(w, K, j, kind))
        away = OWN_SPOT
        for i in range(w.n):
            if i != j and w.team[i] == w.team[j] and w.ht[i, T_ACCEL] > 0.0:
                away = min(away, math.hypot(x - w.hm[i, at], y - w.hm[i, at + 1]))
        if away > most:
            most, bx, by = away, x, y
        if away >= OWN_SPOT:
            break
    return bx, by


@njit
def _choose_spot(w, F, K, j, near):
    """A spot of the kind it needs next, rather within `near` metres or so, and not where a
    teammate is headed."""
    m, t = w.hm[j], w.ht[j]
    kind = int(m[M_KIND])
    for _ in range(8):
        if _rnd(w) < t[T_LOYALTY]:
            at = M_FAV_SCORE_X if kind == SCORE else M_FAV_PICKUP_X
            x, y = m[at] + 0.3 * _normal(w), m[at + 1] + 0.3 * _normal(w)
            x, y = push_to_free(F, x, y, F.route_radius)
        else:
            x, y = point_in(w, F, K, j, _pick_place(w, K, j, kind))
        if m[M_OBEYS] == 1.0:
            x, y = _keep_out(w, F, K, j, x, y, 0.0)
        m[M_MAIN_X], m[M_MAIN_Y] = x, y
        appeal = math.exp(-math.hypot(x - w.x[j], y - w.y[j]) / near)
        for i in range(w.n):
            if i != j and w.team[i] == w.team[j] and _rnd(w) < t[T_NOTICE_TEAM]:
                aims = math.hypot(x - w.tx[i], y - w.ty[i])
                stands = math.hypot(x - w.x[i], y - w.y[i])
                if min(aims, stands) < 1.2 * t[T_ROOM_TEAM]:
                    appeal *= 0.05
        if _rnd(w) < appeal:
            break


@njit
def _new_leg(w, F, K, j):
    m = w.hm[j]
    m[M_REDRAW] = 1.0
    _choose_spot(w, F, K, j, K.human_habits[H_NEAR])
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
    w.hm[j, M_KEPT] = 0.0
    w.hm[j, M_NO_TRENCH] = w.hm[j, M_TRENCH_WAIT] = 0.0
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
        if K.human_scoring[S_SHOOT] == 1.0 and m[M_KIND] == SCORE:
            m[M_STOPS] = 1.0
        m[M_DWELL] = long_stop * (h[H_PICKUP_STOP] if m[M_KIND] == PICKUP else 1.0)
        m[M_FINAL] = 1.0
    _set_goal(w, F, j, x, y)


@njit
def _done_here(w, F, K, j):
    """After a stop or a point driven past: what next."""
    t, m = w.ht[j], w.hm[j]
    if m[M_FINAL] == 0.0 or t[T_ITINERARY] >= 0.0:
        _next_point(w, F, K, j)
        return
    if K.human_scoring[S_ON] == 1.0:
        _visit_done(w, F, K, j)
    if _rnd(w) < t[T_AGAIN]:
        _choose_spot(w, F, K, j, 1.5)
        m[M_LEFT] = 0.0
        _next_point(w, F, K, j)
        return
    if _rnd(w) < t[T_DEFEND] and start_defending(w, F, K, j):
        return
    m[M_KIND] = PICKUP if m[M_KIND] == SCORE else SCORE
    _new_leg(w, F, K, j)
    _next_point(w, F, K, j)


@njit
def start_defending(w, F, K, j):
    """Pick an opponent and stay with it for a while; False if there is none worth it."""
    h, t, m = K.human_habits, w.ht[j], w.hm[j]
    if not _find_mark(w, F, K, j):
        return False
    m[M_MODE] = DEFEND
    m[M_UNTIL] = h[H_DEFEND_S] * math.exp(h[H_DEFEND_SPREAD] * _normal(w))
    m[M_HELD] = 0.0
    m[M_ANGLE] = t[T_ANGLE] * _uni(w, -1.0, 1.0)
    w.role[j], w.mark[j] = DEFENDER_ROLE, int(m[M_MARK])
    return True


@njit
def _find_mark(w, F, K, j):
    """An opponent to defend: near ones are likelier, protected ones are not worth it."""
    best = 0.0
    if w.hm[j, M_OBEYS] == 1.0 and not may_cross(w, F, K, j):
        return False
    for i in range(w.n):
        # Two robots that defend each other would only dance.
        if w.team[i] != w.team[j] and w.hm[i, M_MODE] != DEFEND:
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
    if w.ht[j, T_FULL_TIME] == 1.0 and start_defending(w, F, K, j):
        return
    m[M_KIND] = PICKUP if m[M_KIND] == SCORE else SCORE
    _new_leg(w, F, K, j)
    _next_point(w, F, K, j)


@njit
def resume_driving(w, field, K, j):
    """Back to its own play after something else drove it: on to score if it holds game pieces,
    else to fetch some. The caller gives it back its behaviour."""
    m = w.hm[j]
    w.role[j], w.mark[j], m[M_MARK] = DRIVER_ROLE, -1, -1.0
    m[M_KIND] = SCORE if m[M_LOAD] > 0.0 else PICKUP
    m[M_PRESSED] = m[M_PAUSED] = 0.0
    w.prev[j, 0], w.prev[j, 1] = w.vx[j], w.vy[j]
    F = ways_of(w, field, K, j)
    _new_leg(w, F, K, j)
    _next_point(w, F, K, j)


@njit
def go_climb(w, field, K, j):
    """The end of a full match: park at a climbing place and stay there."""
    F = ways_of(w, field, K, j)
    p = _pick_place(w, K, j, CLIMB)
    m = w.hm[j]
    if p < 0 or m[M_MODE] == DEAD:
        return
    w.role[j], w.mark[j], m[M_MARK] = DRIVER_ROLE, -1, -1.0
    w.ht[j, T_ITINERARY] = -1.0
    if K.human_scoring[S_ON] == 1.0:
        m[M_KIND] = CLIMB
    m[M_MAIN_X], m[M_MAIN_Y] = point_in(w, F, K, j, p)
    m[M_LEFT] = 0.0
    _next_point(w, F, K, j)
    m[M_STOPS], m[M_DWELL] = 1.0, 1e9


# --- how to get there -----------------------------------------------------------------


@njit
def _see(w, K, j, spent):
    """Take a look at the others. What it saw counts once the driver has reacted."""
    h, t = K.human_habits, w.ht[j]
    for i in range(w.n):
        if i == j:
            continue
        s = w.hseen[j, i]
        s[5] = w.x[i] + h[H_POS] * _normal(w)
        s[6] = w.y[i] + h[H_POS] * _normal(w)
        s[7] = w.vx[i] + h[H_VEL] * _normal(w)
        s[8] = w.vy[i] + h[H_VEL] * _normal(w)
        if _rnd(w) < spent / MIND_S or w.tick == 0:
            notice = t[T_NOTICE_TEAM] if w.team[i] == w.team[j] else t[T_NOTICE_OPPONENT]
            s[9] = 1.0 if _rnd(w) < notice else 0.0


@njit
def _take_in(w, j):
    """Act on the last look: the others are taken to have kept going since."""
    late = w.ht[j, T_REACTION]
    for i in range(w.n):
        s = w.hseen[j, i]
        s[0], s[1] = s[5] + late * s[7], s[6] + late * s[8]
        s[2], s[3], s[4] = s[7], s[8], s[9]


@njit
def _lean(w, F, K, j, ux, uy, leg, pace, mark, barred):
    """Choose how far to turn away from the way (ux, uy) and how much to slow down, to keep room
    from the robots it has noticed. `barred` has a bit for every robot it must not touch."""
    t, m = w.ht[j], w.hm[j]
    x, y = w.x[j], w.y[j]
    near = False
    ignored = -1
    for i in range(w.n):
        if i in (j, mark):
            continue
        if math.hypot(w.hseen[j, i, 0] - x, w.hseen[j, i, 1] - y) < 4.5:
            near = True
        if w.touch[j, i] < 0.3:
            w.hseen[j, i, 4] = 1.0
            if w.team[i] != w.team[j] and not barred >> i & 1 and _rnd(w) < t[T_PUSH_ON]:
                ignored = i
    lines = False
    if m[M_OBEYS] == 1.0:
        for k in range(0, 8, 2):
            a = 0.25 * math.pi * k
            reach = 0.7 + 0.5 * pace
            ex, ey = x + reach * math.cos(a), y + reach * math.sin(a)
            lines = lines or _trespass(w, F, K, j, ex, ey, H_AHEAD) > 0.0
    here = _trespass(w, F, K, j, x, y, H_AHEAD) if lines else 0.0
    # Structures it might clip on the way to the waypoint, `leg` metres off.
    posts = 0
    clear = 1.25 * w.half[j] + 0.12
    for o in range(min(F.poly_n.shape[0], MOST_POSTS)):
        px, py = closest_on_obstacle(F, o, x, y)
        if px * px + py * py < 4.0:
            posts |= 1 << o
    near = near or lines or posts > 0
    if not near:
        m[M_BENT], m[M_SLOW] = 0.0, 1.0
        return
    horizon = t[T_HORIZON]
    best, bent, slow = 1e18, 0.0, 1.0
    for k in range(1 if m[M_TRENCH] > 0.0 else _OFFSETS.shape[0]):
        a = _OFFSETS[k]
        c, s = math.cos(a), math.sin(a)
        dx, dy = c * ux - s * uy, s * ux + c * uy
        if k > 0:
            reach = min(0.6 + 0.3 * pace, 1.5)
            if structure_gap(F, x + reach * dx, y + reach * dy, w.yaw[j], w.half[j]) < 0.0:
                continue
        turn = K.human_habits[H_BEND] * (1.0 - c) + 0.25 * abs(a - m[M_BENT]) / math.pi
        if lines:
            reach = 0.7 + 0.5 * pace
            there = _trespass(w, F, K, j, x + reach * dx, y + reach * dy, H_AHEAD)
            turn += 10.0 * max(there - 0.5 * here, 0.0)
        for o in range(MOST_POSTS):
            if posts >> o & 1:
                px, py = closest_on_obstacle(F, o, x, y)
                along = px * dx + py * dy
                miss = abs(px * dy - py * dx)
                if 0.0 < along < min(leg, 0.6 + 0.6 * pace) and miss < clear:
                    turn += 2.0 * (1.0 - miss / clear)
        for q in range(_PACES.shape[0]):
            v = pace * _PACES[q]
            cost = turn + 2.0 * K.human_habits[H_SLOW] * (1.0 - _PACES[q])
            for i in range(w.n):
                o = w.hseen[j, i]
                never = barred >> i & 1
                if i in (j, mark, ignored) or (o[4] == 0.0 and not never):
                    continue
                room = t[T_ROOM_TEAM] if w.team[i] == w.team[j] else t[T_ROOM_OPPONENT]
                if never:
                    room = max(room, STAND_OFF)
                if m[M_APART] > 0.0 and m[M_OFF] == i:
                    room = K.human_pin_rule[1] + PIN_OFF
                px, py = o[0] - x, o[1] - y
                if px * px + py * py > 36.0:
                    continue
                ahead = (px * dx + py * dy) / max(math.hypot(px, py), 1e-6)
                room += K.human_habits[H_HEADWAY] * v * max(ahead, 0.0)
                rvx, rvy = o[2] - v * dx, o[3] - v * dy
                when = -(px * rvx + py * rvy) / max(rvx * rvx + rvy * rvy, 1e-6)
                when = clip(when, 0.3, horizon)
                miss = math.hypot(px + when * rvx, py + when * rvy)
                if miss < room:
                    cost += t[T_CARE] * (1.0 - miss / room) * (1.25 - when / horizon)
            if cost < best:
                best, bent, slow = cost, a, _PACES[q]
    m[M_BENT], m[M_SLOW] = bent, slow


@njit
def _off_walls(w, F, j, vx, vy, late):
    """The stick without the part that would run the robot into a structure within `late`
    seconds."""
    c, s = math.cos(w.yaw[j]), math.sin(w.yaw[j])
    x, y = w.x[j], w.y[j]
    for o in range(F.poly_n.shape[0] + F.bound.shape[0]):
        if o < F.poly_n.shape[0]:
            nx, ny = closest_on_obstacle(F, o, x, y)
            d = math.hypot(nx, ny)
            if d > 2.5 or d < 1e-6:
                continue
            nx, ny = nx / d, ny / d
        else:
            nx, ny, off = F.bound[o - F.poly_n.shape[0]]
            d = off - nx * x - ny * y
        reach = w.half[j] * (abs(nx * c + ny * s) + abs(ny * c - nx * s)) + 0.04
        if o < F.poly_n.shape[0]:
            passing = d * abs(nx * vy - ny * vx) / max(math.hypot(vx, vy), 1e-6)
            if passing > reach:
                continue
        room = d - reach
        over = vx * nx + vy * ny - max(room, 0.0) / late
        if over > 0.0:
            vx -= over * nx
            vy -= over * ny
    return vx, vy


@njit
def _barred(w, F, K, j):
    """A bit for every opponent that robot `j` must not touch and means not to."""
    bits = 0
    if w.hm[j, M_OBEYS] == 1.0:
        for i in range(w.n):
            if w.team[i] != w.team[j] and must_not_touch(w, F, K, j, i, H_AHEAD):
                bits |= 1 << i
    if w.hm[j, M_APART] > 0.0:
        bits |= 1 << int(w.hm[j, M_OFF])
    return bits


@njit
def _beside_mark(w, F, K, j, since):
    """(x, y, at arm's length) where a defender wants to be: next to its mark, more or less on
    the side it wants to go, or at a distance while touching it is not allowed."""
    m, i = w.hm[j], int(w.hm[j, M_MARK])
    o = w.hseen[j, i]
    ox, oy = o[0] + since * o[2], o[1] + since * o[3]
    gx, gy = w.wx[i] - ox, w.wy[i] - oy
    if w.hm[i, M_MODE] == STAND or math.hypot(gx, gy) < 0.5:
        a = math.atan2(w.y[j] - oy, w.x[j] - ox)
    else:
        a = math.atan2(gy, gx) + m[M_ANGLE]
    hold = (m[M_APART] > 0.0 and m[M_OFF] == i) or (
        m[M_OBEYS] == 1.0 and must_not_touch(w, F, K, j, i, H_AHEAD)
    )
    gap = STAND_OFF if hold else w.ht[j, T_GAP]
    if m[M_APART] > 0.0 and m[M_OFF] == i:
        gap = K.human_pin_rule[1] + PIN_OFF
    x, y = ox + gap * math.cos(a), oy + gap * math.sin(a)
    if m[M_OBEYS] == 1.0:
        x, y = _keep_out(w, F, K, j, x, y, K.human_habits[H_MARGIN])
    return x, y, hold


@njit
def _route_on(w, F, j):
    """The route, but staying with the corner it was heading for while another way is hardly
    shorter. Without that it changes its mind in front of every post."""
    x, y, ox, oy = w.x[j], w.y[j], w.wx[j], w.wy[j]
    length, gx, gy = route(F, w.table[j], x, y, w.tx[j], w.ty[j])
    if w.hm[j, M_KEPT] == 1.0 and abs(gx - ox) + abs(gy - oy) > 1e-6:
        away = math.hypot(ox - x, oy - y)
        rest, _, _ = route(F, w.table[j], ox, oy, w.tx[j], w.ty[j])
        px, py = push_to_free(F, x, y, F.route_radius)
        if away > 0.7 and away + rest < length + 0.8 and line_free(F, px, py, ox, oy):
            return away + rest, ox, oy
    w.hm[j, M_KEPT] = 1.0 if gx != w.tx[j] or gy != w.ty[j] else 0.0
    return length, gx, gy


@njit
def _on_x(F, k):
    return F.lane[k, 2] - F.lane[k, 0] >= F.lane[k, 3] - F.lane[k, 1]


@njit
def _lane_frame(F, k, x, y):
    """(along, across) lane `k`'s axis."""
    return (x, y) if _on_x(F, k) else (y, x)


@njit
def _lane_ends(F, k):
    """Along lane `k`'s axis: its box's ends, then its passage's faces' ends."""
    b = F.lane[k]
    lo, hi = (b[4], b[6]) if _on_x(F, k) else (b[5], b[7])
    return lo, hi, lo + b[8], hi - b[8]


@njit
def _through(F, k, x0, y0, x1, y1):
    """Whether the leg from (x0, y0) to (x1, y1) runs along lane `k` between its faces."""
    b = F.lane[k]
    a0, c0 = _lane_frame(F, k, x0, y0)
    a1, c1 = _lane_frame(F, k, x1, y1)
    clo, chi = (b[5], b[7]) if _on_x(F, k) else (b[4], b[6])
    _, _, plo, phi = _lane_ends(F, k)
    if not (clo <= c0 <= chi and clo <= c1 <= chi):
        return False
    return min(a0, a1) < phi and max(a0, a1) > plo


@njit
def _lane_middle_across(F, k):
    b = F.lane[k]
    return 0.5 * (b[1] + b[3]) if _on_x(F, k) else 0.5 * (b[0] + b[2])


@njit
def _lane_mouth(F, k, d, x, y):
    """Where a robot at (x, y) lines up on lane `k`'s middle, driving along it the way `d`:
    LANE_LINE_UP_M short of its box, or at the box once it is closer."""
    lo, hi, _, _ = _lane_ends(F, k)
    entry, c = lo if d > 0.0 else hi, _lane_middle_across(F, k)
    a = entry - d * LANE_LINE_UP_M
    if d * (_lane_frame(F, k, x, y)[0] - a) > 0.0:
        a = entry
    return (a, c) if _on_x(F, k) else (c, a)


@njit
def _box_gap(F, k, x, y):
    b = F.lane[k]
    return math.hypot(max(b[4] - x, 0.0, x - b[6]), max(b[5] - y, 0.0, y - b[7]))


@njit
def _lane_bound(w, F, j, gx, gy, ax, ay):
    """(lane, +1 or -1 along its axis, whether robot `j` is on its box) of the trench lane that the
    robot drives through or is about to, with waypoint (gx, gy) and the one after it (ax, ay);
    lane -1 if none."""
    x, y = w.x[j], w.y[j]
    for k in range(F.lane.shape[0]):
        on = in_lane_box(F, k, x, y)
        if not on and _box_gap(F, k, x, y) > LANE_SQUARE_M:
            continue
        if in_passage(F, k, x, y):
            fx, fy, tx, ty = x, y, gx, gy
            here = abs(_lane_frame(F, k, gx, gy)[0] - _lane_frame(F, k, x, y)[0]) < 0.05
            if here or not in_lane_box(F, k, gx, gy):
                tx, ty = ax, ay
        elif _through(F, k, x, y, gx, gy):
            fx, fy, tx, ty = x, y, gx, gy
        elif in_lane_box(F, k, gx, gy) and _through(F, k, gx, gy, ax, ay):
            fx, fy, tx, ty = gx, gy, ax, ay
        elif in_lane_box(F, k, ax, ay) and (ax != w.tx[j] or ay != w.ty[j]):
            # Round the end of a trench's leg into its lane: the lane comes a waypoint later.
            _, bx, by = route(F, w.table[j], ax, ay, w.tx[j], w.ty[j])
            if not _through(F, k, ax, ay, bx, by):
                continue
            fx, fy, tx, ty = ax, ay, bx, by
        else:
            continue
        d = 1.0 if _lane_frame(F, k, tx, ty)[0] >= _lane_frame(F, k, fx, fy)[0] else -1.0
        return k, d, on
    return -1, 0.0, False


@njit
def _lane_traffic(w, F, j, k, d, on):
    """(the most speed along lane `k` that keeps robot `j` clear of the robots in it, whether to
    back out). A robot going its way is followed; one coming or standing there is waited for short
    of the lane, and of two meeting between the faces the one less far in backs out."""
    x, y = w.x[j], w.y[j]
    a, _ = _lane_frame(F, k, x, y)
    lo, hi, plo, phi = _lane_ends(F, k)
    entry, face, far_face = (lo, plo, phi) if d > 0.0 else (hi, phi, plo)
    between = in_passage(F, k, x, y)
    short = d * (entry - a) - w.half[j] - 0.1
    cap, back = 1e9, False
    for i in range(w.n):
        o = w.hseen[j, i]
        if i == j or not in_lane_box(F, k, o[0], o[1]):
            continue
        ai, _ = _lane_frame(F, k, o[0], o[1])
        ahead = d * (ai - a)
        if ahead <= 0.0:
            continue
        room = ahead - w.half[j] - w.half[i] - LANE_GAP_M
        coming = d * (o[2] if _on_x(F, k) else o[3])
        if coming > LANE_MOVING:
            cap = min(cap, max(coming + 1.5 * room, 0.0))
        elif between:
            mine, its = d * (a - face), d * (far_face - ai)
            if coming < -LANE_MOVING and (mine < its or (mine == its and j < i)):
                back = True
            cap = min(cap, max(1.5 * room, 0.0))
        elif on and short < 0.0:
            back = True
        else:
            b = w.ht[j, T_BRAKE]
            cap = min(cap, math.sqrt(2.0 * b * max(short, 0.0)))
    if back and short >= 0.0:
        back, cap = False, 0.0
    return cap, back


@njit
def _way(w, F, K, j, dt):
    """(unit vector, distance to the next corner or the goal, speed) that it would drive at with
    nobody around, but for the robots in a trench lane that it drives through."""
    t, m = w.ht[j], w.hm[j]
    top, late = w.speed[j], TICK * w.delay[j] + 0.15
    length, gx, gy = _route_on(w, F, j)
    w.path[j], w.wx[j], w.wy[j] = length, gx, gy
    corner = gx != w.tx[j] or gy != w.ty[j]
    ax, ay = w.tx[j], w.ty[j]
    if corner:
        _, ax, ay = route(F, w.table[j], gx, gy, w.tx[j], w.ty[j])
    k, lane_d, on = _lane_bound(w, F, j, gx, gy, ax, ay)
    if corner and not on:
        # Near a corner it already looks at what comes after it.
        if k < 0:
            gx, gy = _give_berth(F, gx, gy, t[T_BERTH])
        else:
            gx, gy = _lane_mouth(F, k, lane_d, w.x[j], w.y[j])
        reach = 0.6 + 0.35 * math.hypot(w.vx[j], w.vy[j])
        f = clip(1.3 - math.hypot(gx - w.x[j], gy - w.y[j]) / reach, 0.0, 1.0)
        gx, gy = gx + f * (ax - gx), gy + f * (ay - gy)
    ex, ey = gx - w.x[j] - late * w.vx[j], gy - w.y[j] - late * w.vy[j]
    if on:
        side = _lane_middle_across(F, k) - _across_ahead(w, F, k, j)
        ex, ey = (lane_d * LANE_AHEAD_M, side) if _on_x(F, k) else (side, lane_d * LANE_AHEAD_M)
    d = max(math.hypot(ex, ey), 1e-6)
    # Aim beside the way at first and at the goal in the end, which makes a shallow bow.
    if k < 0:
        aside = m[M_LANE] * clip(length / m[M_LENGTH] - 0.35, 0.0, 0.5) * clip(d - 1.0, 0.0, 1.0)
        ex, ey = ex - aside * ey / d, ey + aside * ex / d
        d = max(math.hypot(ex, ey), 1e-6)
    ux, uy = ex / d, ey / d
    pace = top * max(m[M_EFFORT], clip(m[M_LENGTH] / K.human_habits[H_FLAT_OUT], 0.0, 1.0))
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
    if m[M_FINAL] == 1.0 and length < 3.0:
        for i in range(w.n):
            o = w.hseen[j, i]
            taken = i != j and math.hypot(o[0] - w.tx[j], o[1] - w.ty[j]) < 1.0
            if taken and math.hypot(o[2], o[3]) < 0.6:
                m[M_WAIT] += dt
                pace = min(pace, max(1.5 * (length - 1.5), 0.0))
                break
    m[M_TRENCH] = k + 1.0
    if k >= 0:
        ux, uy, pace = _in_lane(w, F, j, k, lane_d, on, ux, uy, pace, dt)
    return ux, uy, d, pace


@njit
def _in_lane(w, F, j, k, d, on, ux, uy, pace, dt):
    """The way and speed of `_way` for robot `j` in or heading into lane `k`: slower while not
    square to it, kept clear of the robots in it, and when it has waited longer than its patience,
    backing off the lane and taking its ways around the trenches until its next goal."""
    m = w.hm[j]
    if m[M_NO_TRENCH] == 1.0 and on:
        return (-d, 0.0, LANE_BACK_MPS) if _on_x(F, k) else (0.0, -d, LANE_BACK_MPS)
    a, _ = _lane_frame(F, k, w.x[j], w.y[j])
    _, _, plo, phi = _lane_ends(F, k)
    if not in_passage(F, k, w.x[j], w.y[j]):
        off = abs(wrap(SQUARE * round(w.yaw[j] / SQUARE) - w.yaw[j]))
        reach = w.half[j] * (math.cos(off) + math.sin(off))
        b = F.lane[k]
        room = 0.5 * ((b[7] - b[5]) if _on_x(F, k) else (b[6] - b[4])) - reach - LANE_CLEARANCE
        wide = abs(_across_ahead(w, F, k, j) - _lane_middle_across(F, k)) > room
        if off > LANE_SQUARE_TOL or wide:
            to_face = d * ((plo if d > 0.0 else phi) - a) - reach
            pace = min(pace, max(LANE_SLOW_MPS, 2.0 * to_face))
    cap, back = _lane_traffic(w, F, j, k, d, on)
    if back:
        ux, uy = (-d, 0.0) if _on_x(F, k) else (0.0, -d)
        pace = LANE_BACK_MPS
    else:
        pace = min(pace, cap)
    if back or pace < LANE_MOVING:
        m[M_TRENCH_WAIT] += dt
        m[M_STUCK_T] = 0.0
        if m[M_TRENCH_WAIT] > w.ht[j, T_PATIENCE]:
            m[M_NO_TRENCH], m[M_TRENCH_WAIT] = 1.0, 0.0
    else:
        m[M_TRENCH_WAIT] = 0.0
    return ux, uy, pace


@njit
def _stick(w, F, K, j, dt, fresh, since):
    """What the driver wants the robot to do now, a field velocity. With `fresh` it has just
    reacted to a look, `since` seconds ago."""
    m = w.hm[j]
    mark = -1
    if m[M_MODE] == RETREAT:
        return m[M_BACK_X], m[M_BACK_Y]
    if m[M_MODE] == DEFEND:
        top = w.speed[j]
        sx, sy, hold = _beside_mark(w, F, K, j, since)
        mark = int(m[M_MARK])
        o = w.hseen[j, mark]
        if not hold and math.hypot(w.x[j] - o[0], w.y[j] - o[1]) < 2.2:
            vx = 0.8 * o[2] + 1.8 * (sx - w.x[j])
            vy = 0.8 * o[3] + 1.8 * (sy - w.y[j])
            c, s = math.cos(m[M_WOBBLE]), math.sin(m[M_WOBBLE])
            v = max(math.hypot(vx, vy) / top, 1.0)
            return (c * vx - s * vy) / v, (s * vx + c * vy) / v
        sx, sy = push_to_free(F, sx, sy, F.route_radius)
        px, py = push_to_free(F, w.x[j], w.y[j], F.route_radius)
        if not line_free(F, px, py, sx, sy):
            table = np.empty(NAV_MAX)
            route_table(F, sx, sy, table)
            _, sx, sy = route(F, table, w.x[j], w.y[j], sx, sy)
        ex, ey = sx - w.x[j], sy - w.y[j]
        leg = max(math.hypot(ex, ey), 1e-6)
        ux, uy, pace = ex / leg, ey / leg, min(top, 2.0 * leg) if hold else top
        if hold:
            mark = -1
    else:
        ux, uy, leg, pace = _way(w, F, K, j, dt)
    if fresh:
        barred = _barred(w, F, K, j)
        _lean(w, F, K, j, ux, uy, leg, pace, mark, barred)
    a = 0.0 if m[M_TRENCH] > 0.0 else m[M_BENT] + m[M_WOBBLE]
    c, s, v = math.cos(a), math.sin(a), pace * m[M_SLOW]
    return v * (c * ux - s * uy), v * (s * ux + c * uy)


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
    v = min(0.8 * w.speed[j], 1.2 + 0.35 * t[T_ACCEL])
    m[M_BACK_X], m[M_BACK_Y] = v * math.cos(a), v * math.sin(a)
    m[M_MODE], m[M_TIMER], m[M_FINAL] = RETREAT, seconds, then


@njit
def _let_go(w, F, K, j, i, then):
    """End a pin in time: off for as long as it takes to count as apart, and no new one until the
    wait is over."""
    m, rule = w.hm[j], K.human_pin_rule
    _retreat(w, F, K, j, w.x[i], w.y[i], rule[1] / 1.2, then)
    m[M_OFF], m[M_APART], m[M_HELD] = i, rule[1] / 1.2 + rule[2], 0.0


# --- scoring --------------------------------------------------------------------------


@njit
def hub_active(w, K, team):
    """2026: whether `team`'s hub counts now. Elsewhere always."""
    S = K.human_scoring
    left = (w.ends - w.tick) * TICK
    if S[S_HUBS] == 0.0 or w.ends <= 0 or left < S[S_HUB_END]:
        return True
    shift = int(S[S_HUBS]) - 1 - int((left - S[S_HUB_END]) // S[S_HUB_S])
    if shift < 0:
        return True
    first_off = int((w.seed >> np.uint64(11)) & np.uint64(1))
    return (shift % 2 == 0) != (team == first_off)


@njit
def _place_points(w, F, K, j, x, y):
    """What the score place around (x, y) is worth, as a share of a robot's usual points."""
    P = K.human_places
    u, v = own_view(F, K, w.team[j], x, y)
    best, worth = 1e18, 1.0
    for p in range(P.shape[0]):
        if P[p, 0] == SCORE:
            dx = max(P[p, 1] - u, 0.0, u - P[p, 3])
            dy = max(P[p, 2] - v, 0.0, v - P[p, 4])
            if dx * dx + dy * dy < best:
                best, worth = dx * dx + dy * dy, K.human_place_points[p]
    return worth


@njit
def _visit_done(w, F, K, j):
    """A visit counts once it is over: a full load at a pickup, a load's points at a score."""
    t, m = w.ht[j], w.hm[j]
    if m[M_KIND] == PICKUP:
        m[M_LOAD] = t[T_CAPACITY]
    elif K.human_scoring[S_SHOOT] == 0.0 and m[M_LOAD] > 0.0:
        m[M_BANKED] += t[T_POINTS] * _place_points(w, F, K, j, w.tx[j], w.ty[j])
        m[M_SCORES] += 1.0
        m[M_LOAD] = 0.0


@njit
def _in_the_way(w, K, j):
    """An opponent touches it, or stands close between it and its spot while it hardly moves."""
    gx, gy = w.tx[j] - w.x[j], w.ty[j] - w.y[j]
    if math.hypot(gx, gy) < 1.0:
        return False
    close = False
    for i in range(w.n):
        if w.team[i] != w.team[j]:
            if w.touch[j, i] < 0.1:
                return True
            dx, dy = w.x[i] - w.x[j], w.y[i] - w.y[j]
            near = math.hypot(dx, dy) < K.human_scoring[S_PRESS]
            close = close or (near and dx * gx + dy * gy > 0.0)
    return close and math.hypot(w.vx[j], w.vy[j]) < 1.0


@njit
def _elsewhere(w, F, K, j):
    """Another spot of the same kind, away from whoever is in the way."""
    m = w.hm[j]
    worst, bx, by = -1.0, m[M_MAIN_X], m[M_MAIN_Y]
    for _ in range(6):
        x, y = point_in(w, F, K, j, _pick_place(w, K, j, int(m[M_KIND])))
        if m[M_OBEYS] == 1.0:
            x, y = _keep_out(w, F, K, j, x, y, 0.0)
        near = 1e18
        for i in range(w.n):
            if w.team[i] != w.team[j]:
                near = min(near, math.hypot(w.x[i] - x, w.y[i] - y))
        if near > worst:
            worst, bx, by = near, x, y
    m[M_MAIN_X], m[M_MAIN_Y], m[M_LEFT] = bx, by, 0.0
    _next_point(w, F, K, j)


@njit
def _pressed(w, F, K, j, dt, hindered):
    """Hindered for longer than its patience: maybe it tries another place. True if it does."""
    t, m = w.ht[j], w.hm[j]
    m[M_PRESSED] = m[M_PRESSED] + dt if hindered else max(m[M_PRESSED] - dt, 0.0)
    if m[M_PRESSED] <= t[T_PATIENCE]:
        return False
    m[M_PRESSED] = 0.0
    if _rnd(w) >= t[T_SWITCH]:
        return False
    _elsewhere(w, F, K, j)
    return True


@njit
def _scoring_stop(w, F, K, j, dt):
    """A stop at a score place: it counts only while the robot stays on its spot, slow and
    untouched; a shove pauses it and costs a settle time, and a big one sends it back to the
    spot. True if the stop's clock is not to run."""
    S, t, m = K.human_scoring, w.ht[j], w.hm[j]
    off = math.hypot(w.x[j] - w.tx[j], w.y[j] - w.ty[j])
    touched = False
    for i in range(w.n):
        touched = touched or (w.team[i] != w.team[j] and w.touch[j, i] < 0.1)
    upset = touched or off > S[S_OFF] or math.hypot(w.vx[j], w.vy[j]) > S[S_SLOW]
    if _pressed(w, F, K, j, dt, upset):
        return True
    if upset:
        m[M_PAUSED] = t[T_SETTLE]
        if off > 2.0 * S[S_OFF]:
            m[M_MODE], m[M_DWELL] = DRIVE, max(m[M_TIMER], 0.0)
            m[M_STOPS], m[M_WAIT], m[M_STUCK_T] = 1.0, 0.0, 0.0
            m[M_STUCK_X], m[M_STUCK_Y] = w.x[j], w.y[j]
        return True
    if m[M_PAUSED] > 0.0:
        m[M_PAUSED] -= dt
        return True
    if S[S_SHOOT] == 1.0:
        m[M_TIMER] = 1e9
        if m[M_LOAD] <= 0.0:
            m[M_TIMER] = 0.0
        elif hub_active(w, K, w.team[j]):
            shot = min(m[M_LOAD], t[T_FIRE] * dt)
            m[M_LOAD] -= shot
            m[M_BANKED] += shot * t[T_POINTS] * _place_points(w, F, K, j, w.tx[j], w.ty[j])
            m[M_SCORES] += shot
        return True
    return False


@njit
def _watch(w, F, K, j, dt):
    """Arrivals, waiting, getting stuck, and leaving an opponent alone in time."""
    t, m = w.ht[j], w.hm[j]
    mode, patience = m[M_MODE], t[T_PIN_PATIENCE] * K.human_pin_rule[0]
    m[M_APART] -= dt
    if m[M_OBEYS] == 1.0 and mode != RETREAT and mode != DEFEND:
        # Jammed together without meaning to defend counts as a pin all the same.
        for i in range(w.n):
            touching = w.team[i] != w.team[j] and w.touch[j, i] < 0.3
            if touching and w.pin[j, i] > patience:
                _let_go(w, F, K, j, i, m[M_FINAL])
                return
    if mode == STAND:
        scoring = K.human_scoring[S_ON] == 1.0 and m[M_FINAL] == 1.0 and m[M_KIND] == SCORE
        if not (scoring and t[T_ITINERARY] < 0.0 and _scoring_stop(w, F, K, j, dt)):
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
        held = max(m[M_HELD], w.pin[j, i] if w.touch[j, i] < 0.3 else 0.0)
        if m[M_OBEYS] == 1.0 and held > patience:
            _let_go(w, F, K, j, i, 1.0)
        elif m[M_UNTIL] <= 0.0:
            _stop_defending(w, F, K, j)
        return
    away = math.hypot(w.tx[j] - w.x[j], w.ty[j] - w.y[j])
    scoring = K.human_scoring[S_ON] == 1.0 and m[M_FINAL] == 1.0 and t[T_ITINERARY] < 0.0
    if scoring and m[M_KIND] != CLIMB and _pressed(w, F, K, j, dt, _in_the_way(w, K, j)):
        return
    if m[M_STOPS] == 1.0:
        if away < ARRIVE and math.hypot(w.vx[j], w.vy[j]) < 0.5:
            m[M_MODE], m[M_TIMER] = STAND, m[M_DWELL]
            m[M_BACK_X] = m[M_BACK_Y] = 0.0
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
            _choose_spot(w, F, K, j, K.human_habits[H_NEAR])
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
            m[M_BACK_X] = m[M_BACK_Y] = 0.0
        elif _rnd(w) < 0.5 or t[T_ITINERARY] >= 0.0:
            _retreat(w, F, K, j, w.wx[j], w.wy[j], _uni(w, 0.4, 1.0), m[M_FINAL])
        else:
            _new_leg(w, F, K, j)
            _next_point(w, F, K, j)


OUR_WAYS = 9.0


@njit
def ways_of(w, F, K, j):
    """The field as robot `j` plans its ways on it: around the opponents' zones, unless it does
    not care or is in one, when the shortest way out may lead through it; through the trench
    lanes if it fits under the trenches and has not given up on them for this goal, or is still
    on one."""
    m, margin = w.hm[j], K.human_habits[H_MARGIN]
    if j == 0 and F.bump_mps != F.other_mps:
        # Our own robot on a field routed for it, which only the dashboard simulator gives a
        # human-like driver: its driver knows it cannot cross bumps and fits the trenches, and
        # plans its ways as our routing does. The match simulators route it like the others.
        if m[M_WAYS] != OUR_WAYS:
            m[M_WAYS] = OUR_WAYS
            route_table(F, w.tx[j], w.ty[j], w.table[j])
        return F
    k = w.team[j]
    if m[M_OBEYS] == 0.0 or _trespass(w, F, K, j, w.x[j], w.y[j], margin) > 0.1:
        k = 2
    elif w.ends > 0 and (w.ends - w.tick) * TICK < K.human_late:
        k += 3
    lanes = K.human_lane
    if w.trench[j] == 1 and lanes.shape[0] and (m[M_NO_TRENCH] == 0.0 or _in_a_box(lanes, w, j)):
        k += TRENCH_WAYS
    G = FieldArrays(
        F.length, F.width, F.bound, F.poly_v, F.poly_h, F.poly_n, F.edges, F.edge_n,
        K.human_radius, K.human_grown_h[k], K.human_grown_n[k], K.human_nav[k], K.human_nav_d[k],
        F.zone_v, F.zone_h, F.zone_n, K.human_lane if k >= TRENCH_WAYS else np.zeros((0, 9)),
        F.other_mps, F.other_mps, F.route_mps, F.route_accel, F.nav_shut,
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
    m[M_TRENCH] = 0.0
    now = TICK * w.tick
    if now > t[T_DIES_AT] or m[M_MODE] == DEAD:
        m[M_MODE] = DEAD
        w.role[j], w.mark[j] = DRIVER_ROLE, -1
        return 0.0, 0.0, 0.0
    _watch(w, F, K, j, dt)
    fresh = False
    if now >= m[M_LOOK_AT]:
        spent = max(t[T_LOOK] * _uni(w, 0.6, 1.4), t[T_REACTION])
        _see(w, K, j, spent)
        m[M_LOOK_AT], m[M_NEXT_AT], m[M_SEEN] = now + spent, now + t[T_REACTION], 1.0
        keep = math.exp(-spent / K.human_habits[H_WOBBLE_S])
        more = math.sqrt(1.0 - keep * keep) * t[T_WOBBLE] * _normal(w)
        m[M_WOBBLE] = keep * m[M_WOBBLE] + more
    if m[M_SEEN] == 1.0 and now >= m[M_NEXT_AT]:
        m[M_SEEN], fresh = 0.0, True
        _take_in(w, j)
    if m[M_MODE] == STAND:
        if fresh:
            m[M_BACK_X] = m[M_BACK_Y] = 0.0
            if _rnd(w) < t[T_SHUFFLE]:
                # Lining up: a short push to a point beside the spot it chose.
                ex = w.tx[j] + 0.25 * _normal(w) - w.x[j]
                ey = w.ty[j] + 0.25 * _normal(w) - w.y[j]
                v = K.human_habits[H_CREEP] * _uni(w, 0.5, 1.0) / max(math.hypot(ex, ey), 0.2)
                m[M_BACK_X], m[M_BACK_Y] = v * ex, v * ey
        m[M_STICK_X], m[M_STICK_Y] = m[M_BACK_X], m[M_BACK_Y]
    else:
        since = min(max(now - m[M_NEXT_AT], 0.0), 0.5)
        vx, vy = _stick(w, F, K, j, dt, fresh, since)
        late = 0.35 + TICK * w.delay[j]
        m[M_STICK_X], m[M_STICK_Y] = _off_walls(w, F, j, vx, vy, late)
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
    yaw = w.yaw[j]
    if m[M_TRENCH] > 0.0 or _in_a_passage(F, w.x[j], w.y[j]):
        yaw = _yaw_ahead(w, j)
        m[M_YAW] = SQUARE * round(yaw / SQUARE)
    turn = clip(2.5 * wrap(m[M_YAW] - yaw), -t[T_TURN_SPEED], t[T_TURN_SPEED])
    return w.prev[j, 0], w.prev[j, 1], turn


@njit
def _across_ahead(w, F, k, j):
    """Where robot `j` will be across lane `k` by the time a command it gives now takes hold."""
    _, across = _lane_frame(F, k, w.x[j], w.y[j])
    return across + (TICK * w.delay[j] + LANE_TURN_LEAD) * (w.vy[j] if _on_x(F, k) else w.vx[j])


@njit
def _yaw_ahead(w, j):
    """Where robot `j` will be turned to by the time a turn it asks for now takes hold."""
    return w.yaw[j] + (TICK * w.delay[j] + LANE_TURN_LEAD) * w.w[j]


@njit
def _in_a_passage(F, x, y):
    for k in range(F.lane.shape[0]):  # noqa: SIM110  numba has no any()
        if in_passage(F, k, x, y):
            return True
    return False


@njit
def _in_a_box(lane, w, j):
    x, y = w.x[j], w.y[j]
    for k in range(lane.shape[0]):  # noqa: SIM110  numba has no any()
        if lane[k, 4] <= x <= lane[k, 6] and lane[k, 5] <= y <= lane[k, 7]:
            return True
    return False
