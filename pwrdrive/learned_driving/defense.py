"""A hand-written defender, "shadow": the baseline that a learned defence skill has to beat.

It marks the opponent that has scored fastest so far, stands goal-side of it on the line to the
place where it was last seen scoring, and follows it there. At the place it pushes the mark off
its spot, unless the game protects the mark there. It keeps the game's rules as a person who
knows them would: it lets go of a pin a second into the count and stays away until the count is
over, keeps well clear of opponents near a zone that protects them and, in 2026, does not close
the second of a pair of passages. After 4-12 s on one mark it takes another, and leaves that one
alone for a few seconds. Played by the strategist (`strategist`), it follows the mark it is
given instead, and the strategist keeps the 2025 one-defender cap.

Autonomous is not simulated, so it never crosses the centre line in autonomous.
"""

from __future__ import annotations

import math

import numpy as np

from . import arena_kernel as ak
from .config import TICK
from .geometry import clip, line_free, njit, push_to_free, robot_gap, structure_gap
from .human_kernel import (
    DEAD,
    M_BANKED,
    M_MODE,
    SCORE,
    STAND_OFF,
    VISITOR,
    _applies,
    _depth,
    _keep_out,
    must_not_touch,
    own_view,
)

# Settings, a flat array for the kernels.
SHADOW = (
    "push", "ratio", "spell_lo", "spell_hi", "gap", "release", "closing", "cooldown", "apart",
    "hands_off", "edge",
)  # fmt: skip
(P_PUSH, P_RATIO, P_SPELL, _, P_GAP, P_RELEASE, P_CLOSING, P_COOLDOWN, P_APART,
 P_HANDS_OFF, P_EDGE) = range(len(SHADOW))  # fmt: skip
DEFAULTS = dict(
    push=1.0,  # drive into a mark that stands on its spot; 0 only ever stands in the way
    ratio=1.0,  # its pushing force over that of a robot of its kind: traction and motor alike
    spell_lo=4.0,  # s on one mark, drawn per spell
    spell_hi=12.0,
    gap=1.1,  # m between centres, goal-side of the mark
    release=1.0,  # s of a pin count at which it lets go; the rule allows 3, and the count runs
    # on until the robots are 72 in apart
    closing=1.5,  # m/s toward the mark at most
    cooldown=3.0,  # s before it marks a robot it has just left again
    apart=2.0,  # m between bumpers while a pin count runs out
    hands_off=1.0,  # m from a protected zone at which an opponent is left alone
    edge=1.5,  # m between its bumpers and the edge of a zone that protects opponents
)
# Its memory, per world: mark, end of the spell, end of a release, whom from and where to; then
# by robot when it may be marked again, its own pin count and how long they have been apart.
S_MARK, S_UNTIL, _, S_FROM, S_EX, S_EY = range(6)
S_COOL = 6
S_COUNT = S_COOL + ak.MAX_ROBOTS
S_APART = S_COUNT + ak.MAX_ROBOTS
S_LETGO = S_APART + ak.MAX_ROBOTS
STATE = S_LETGO + ak.MAX_ROBOTS
SEEN = 3  # by robot: its points when last seen scoring, and where
STOP_ACCEL = 2.5  # m/s^2 it plans to brake with
RELEASE_MOST_S = 8.0


def settings(**given) -> np.ndarray:
    unknown = set(given) - set(SHADOW)
    if unknown:
        raise ValueError(f"no such shadow settings: {sorted(unknown)}")
    values = DEFAULTS | given
    return np.array([values[name] for name in SHADOW], float)


@njit
def reset(st, seen):
    st[:] = 0.0
    st[S_MARK] = st[S_FROM] = -1.0
    seen[:] = 0.0


@njit
def _usual_place(w, F, K, i):
    """Where robot `i`'s alliance mostly scores, from the game file."""
    P = K.human_places
    best, bx, by = -1.0, 0.5 * F.length, 0.5 * F.width
    for p in range(P.shape[0]):
        if P[p, 0] == SCORE and P[p, 5] > best:
            best = P[p, 5]
            bx, by = own_view(F, K, w.team[i], 0.5 * (P[p, 1] + P[p, 3]), 0.5 * (P[p, 2] + P[p, 4]))
    return push_to_free(F, bx, by, F.route_radius)


@njit
def _watch_scores(w, F, K, j, seen):
    """What anyone can see: who just scored, and where."""
    for i in range(w.n):
        if w.team[i] != w.team[j] and w.hm[i, M_BANKED] > seen[i, 0]:
            seen[i, 0] = w.hm[i, M_BANKED]
            seen[i, 1], seen[i, 2] = w.x[i], w.y[i]


@njit
def deny_point(w, F, K, i, seen):
    if seen[i, 0] > 0.0:
        return seen[i, 1], seen[i, 2]
    return _usual_place(w, F, K, i)


@njit
def _markable(w, F, K, j, i, st):
    return (
        w.team[i] != w.team[j]
        and w.hm[i, M_MODE] != DEAD
        and w.tick >= st[S_COOL + i]
        and not must_not_touch(w, F, K, j, i, 0.0)
    )


@njit
def _pick_mark(w, F, K, j, st, seen):
    """The opponent with the most points per second so far; nearer ones break ties."""
    elapsed = max(w.tick * TICK, 1.0)
    best, mark = -1e18, -1
    for i in range(w.n):
        if _markable(w, F, K, j, i, st):
            near = math.hypot(w.x[i] - w.x[j], w.y[i] - w.y[j])
            worth = seen[i, 0] / elapsed - 0.001 * near
            if worth > best:
                best, mark = worth, i
    return mark


@njit
def _passage_of(F, K, passages, x, y):
    """Index of the passage around (x, y), either alliance's, or -1."""
    for q in range(passages.shape[0]):
        for team in (0, 1):
            u, v = own_view(F, K, team, x, y)
            b = passages[q]
            if b[1] <= u <= b[3] and b[2] <= v <= b[4]:
                return q, team
    return -1, -1


@njit
def _closes_both(w, F, K, j, passages, x, y):
    """G419: posting at (x, y) would close the second passage of a pair with a teammate."""
    q, side = _passage_of(F, K, passages, x, y)
    if q < 0:
        return False
    for i in range(w.n):
        if i != j and w.team[i] == w.team[j]:
            r, other = _passage_of(F, K, passages, w.x[i], w.y[i])
            if r >= 0 and r != q and other == side and passages[r, 0] == passages[q, 0]:
                return True
    return False


@njit
def _count_pins(w, F, K, j, P, st, seen):
    """Its own count, as a referee would keep it but stricter: touching an opponent that hardly
    moves. At `release` it lets go and stays apart until the count is over."""
    dt = TICK * K.decision_ticks
    for i in range(w.n):
        if w.team[i] == w.team[j]:
            continue
        gap = robot_gap(w.x[j], w.y[j], w.yaw[j], w.half[j], w.x[i], w.y[i], w.yaw[i], w.half[i])
        slow = math.hypot(w.vx[i], w.vy[i]) < 0.4
        if w.touch[j, i] < 0.1 and slow:
            st[S_COUNT + i] += dt
        st[S_APART + i] = st[S_APART + i] + dt if gap > K.pin_distance else 0.0
        if st[S_APART + i] > K.pin_clear_s:
            st[S_COUNT + i] = 0.0
        held = max(st[S_COUNT + i], w.pin[j, i])
        if held >= P[P_RELEASE] and not letting_go(w, K, st, i):
            st[S_LETGO + i] = w.tick + RELEASE_MOST_S / TICK
            st[S_COUNT + i] = 0.0
    st[S_FROM], nearest = -1.0, 1e18
    for i in range(w.n):
        if w.team[i] != w.team[j] and letting_go(w, K, st, i):
            d = math.hypot(w.x[i] - w.x[j], w.y[i] - w.y[j])
            if d < nearest:
                st[S_FROM], nearest = i, d
    if st[S_FROM] >= 0:
        st[S_EX], st[S_EY] = _escape(w, F, K, j, int(st[S_FROM]), P, st, seen)


@njit
def letting_go(w, K, st, i):
    """Letting go of a pin of `i`: until 72 in away for longer than the count's wait."""
    return w.tick < st[S_LETGO + i] and st[S_APART + i] <= K.pin_clear_s + 0.5


@njit
def let_go_first(w, F, K, j, P, st, seen, passages):
    """Before a defender hands back to its own play: while a referee counts a pin of ours or it
    is letting go of one, the command that gets it clear, and True; else nothing and False. A
    count left running would go on into its own play and end in a foul."""
    _watch_scores(w, F, K, j, seen)
    for i in range(w.n):
        if w.team[i] != w.team[j] and w.pin[j, i] > 0.0 and not letting_go(w, K, st, i):
            st[S_LETGO + i] = w.tick + RELEASE_MOST_S / TICK
            st[S_COUNT + i] = 0.0
    _count_pins(w, F, K, j, P, st, seen)
    r = int(st[S_FROM])
    if r < 0:
        return 0.0, 0.0, 0.0, False
    vx, vy, turn = steer_to(w, F, K, j, P, st, passages, r, st[S_EX], st[S_EY], 0.0)
    return vx, vy, turn, True


@njit
def _escape(w, F, K, j, r, P, st, seen):
    """Where to wait out a pin count, chosen anew at every decision: clear of structures and
    walls, reached without passing `r`, away from any other robot it lets go of, out of `r`'s
    way to its goal, and close."""
    qx, qy = deny_point(w, F, K, r, seen)
    gx, gy, _ = ak._unit(qx - w.x[r], qy - w.y[r])
    rx, ry = w.x[r] + 0.5 * w.vx[r], w.y[r] + 0.5 * w.vy[r]
    near = w.half[j] + w.half[r] + 0.2
    best, bx, by = 1e18, w.x[j], w.y[j]
    fx, fy = push_to_free(F, w.x[j], w.y[j], F.route_radius)
    for ring in (1.0, 1.5):
        reach = ring * (P[P_APART] + w.half[j] + w.half[r] + 0.3)
        for k in range(16):
            a = 2.0 * math.pi * k / 16
            cx, cy = math.cos(a), math.sin(a)
            x, y = rx + reach * cx, ry + reach * cy
            room = structure_gap(F, x, y, 0.0, w.half[j])
            if room < 0.05 or not line_free(F, fx, fy, x, y):
                continue
            if _passes(w.x[j], w.y[j], x, y, w.x[r], w.y[r]) < near:
                continue
            crowded = False
            for i in range(w.n):
                if i != r and w.team[i] != w.team[j] and letting_go(w, K, st, i):
                    crowded = crowded or math.hypot(x - w.x[i], y - w.y[i]) < reach
            if crowded:
                continue
            cost = math.hypot(x - w.x[j], y - w.y[j]) + 2.0 * max(cx * gx + cy * gy, 0.0)
            cost += 3.0 * max(0.6 - room, 0.0)
            if cost < best:
                best, bx, by = cost, x, y
    if best == 1e18:
        ux, uy, _ = ak._unit(w.x[j] - w.x[r], w.y[j] - w.y[r])
        bx, by = push_to_free(F, w.x[j] + 2.0 * ux, w.y[j] + 2.0 * uy, F.route_radius)
    return bx, by


@njit
def _passes(ax, ay, bx, by, x, y):
    """How close the way from a to b comes to (x, y)."""
    dx, dy = bx - ax, by - ay
    t = clip(((x - ax) * dx + (y - ay) * dy) / max(dx * dx + dy * dy, 1e-9), 0.0, 1.0)
    return math.hypot(ax + t * dx - x, ay + t * dy - y)


@njit
def _zone_wall(w, F, K, j, vx, vy, margin):
    """No nearer than `margin` between our bumpers and the edge of a zone that protects an
    opponent inside it: an opponent's bumpers can reach out of its zone by a robot's width."""
    foe = 1 - w.team[j]
    for z in range(K.human_zones.shape[0]):
        if K.human_zones[z, 0] == VISITOR or not _applies(w, K, z):
            continue
        d, nx, ny = _depth(F, K, z, foe, w.x[j], w.y[j])
        room = -d - w.half[j] - margin
        if room > 2.0:
            continue
        inward = -(vx * nx + vy * ny)
        most = math.sqrt(2.0 * STOP_ACCEL * max(room, 0.0)) if room > 0.0 else -min(-room, 1.0)
        if inward > most:
            vx += (inward - most) * nx
            vy += (inward - most) * ny
    return vx, vy


@njit
def _clear_of_zones(w, F, K, j, x, y, margin):
    """(x, y) moved out of every zone in which an opponent may not be touched, by `margin`."""
    foe = 1 - w.team[j]
    for _ in range(3):
        for z in range(K.human_zones.shape[0]):
            if K.human_zones[z, 0] != VISITOR and _applies(w, K, z):
                d, nx, ny = _depth(F, K, z, foe, x, y)
                if d > -margin:
                    x, y = x + (d + margin) * nx, y + (d + margin) * ny
    return x, y


@njit
def shadow_decide(w, F, K, j, P, st, seen, passages):
    """The field-relative command of the shadow in slot `j`, m/s and rad/s."""
    now = w.tick
    _watch_scores(w, F, K, j, seen)
    _count_pins(w, F, K, j, P, st, seen)
    m = int(st[S_MARK])
    if m < 0 or now >= st[S_UNTIL] or not _markable(w, F, K, j, m, st):
        if m >= 0:
            st[S_COOL + m] = now + P[P_COOLDOWN] / TICK
        m = _pick_mark(w, F, K, j, st, seen)
        st[S_MARK] = m
        st[S_UNTIL] = now + ak._uni(w, P[P_SPELL], P[P_SPELL + 1]) / TICK
    if m < 0:
        return 0.0, 0.0, 0.0
    return _steer(w, F, K, j, P, st, seen, passages, m)


@njit
def shadow_follow(w, F, K, j, P, st, seen, passages, m):
    """The shadow on mark `m`, chosen by someone else: no spells of its own."""
    _watch_scores(w, F, K, j, seen)
    _count_pins(w, F, K, j, P, st, seen)
    st[S_MARK] = m
    return _steer(w, F, K, j, P, st, seen, passages, m)


@njit
def hold_post(w, F, K, j, P, st, seen, x, y):
    """Stand at (x, y) and touch nobody."""
    _watch_scores(w, F, K, j, seen)
    _count_pins(w, F, K, j, P, st, seen)
    px, py = _keep_out(w, F, K, j, x, y, 0.3)
    px, py = _clear_of_zones(w, F, K, j, px, py, 2.0 * w.half[j] + P[P_HANDS_OFF])
    vx, vy = ak._go(w, F, j, clip(px, 0.0, F.length), clip(py, 0.0, F.width), 3.0)
    for i in range(w.n):
        if w.team[i] == w.team[j]:
            continue
        rx, ry, _ = ak._unit(w.x[i] - w.x[j], w.y[i] - w.y[j])
        bumper = robot_gap(w.x[j], w.y[j], w.yaw[j], w.half[j], w.x[i], w.y[i], w.yaw[i], w.half[i])
        if bumper < 2.0:
            vx, vy = _no_faster_toward(vx, vy, rx, ry, _stopping(w, i, rx, ry, bumper))
    vx, vy = _zone_wall(w, F, K, j, vx, vy, P[P_EDGE])
    vx, vy = _limit(w, j, vx, vy)
    return vx, vy, 0.0


@njit
def _stopping(w, i, rx, ry, bumper):
    """The most speed toward robot `i` that can still stop short of it."""
    most = math.sqrt(2.0 * STOP_ACCEL * max(bumper - 0.3, 0.0)) - 0.5
    return most + min(w.vx[i] * rx + w.vy[i] * ry, 0.0)


@njit
def _no_faster_toward(vx, vy, rx, ry, most):
    toward = vx * rx + vy * ry
    if toward > most:
        vx -= (toward - most) * rx
        vy -= (toward - most) * ry
    return vx, vy


@njit
def _limit(w, j, vx, vy):
    size = math.hypot(vx, vy)
    if size > w.speed[j]:
        vx, vy = vx * w.speed[j] / size, vy * w.speed[j] / size
    return vx, vy


@njit
def _steer(w, F, K, j, P, st, seen, passages, m):
    px, py = shadow_point(w, F, K, j, P, seen, m)
    return steer_to(w, F, K, j, P, st, passages, m, px, py, P[P_CLOSING])


@njit
def shadow_point(w, F, K, j, P, seen, m):
    """Where the shadow stands against mark `m`: goal-side of it, or pushing it off its spot."""
    dx, dy = deny_point(w, F, K, m, seen)
    lead = 0.3
    mx, my = w.x[m] + lead * w.vx[m], w.y[m] + lead * w.vy[m]
    ux, uy, far = ak._unit(dx - mx, dy - my)
    touching_allowed = not must_not_touch(w, F, K, j, m, P[P_HANDS_OFF])
    gap = P[P_GAP] if touching_allowed else STAND_OFF
    if far > gap + 0.6:
        px, py = mx + gap * ux, my + gap * uy
    elif touching_allowed and P[P_PUSH] == 1.0:
        rx, ry, _ = ak._unit(w.x[m] - w.x[j], w.y[m] - w.y[j])
        px, py = w.x[m] + 0.3 * rx, w.y[m] + 0.3 * ry
    else:
        rx, ry, _ = ak._unit(w.x[j] - w.x[m], w.y[j] - w.y[m])
        reach = gap if not touching_allowed else w.half[m] + w.half[j] + 0.05
        px, py = w.x[m] + reach * rx, w.y[m] + reach * ry
    return px, py


@njit
def steer_to(w, F, K, j, P, st, passages, m, px, py, closing):
    """The command toward (px, py) against mark `m`, under the rules: away from a pin it lets go
    of, out of protected zones and hands off the robots in them, no second passage of a pair
    closed, and toward the mark no faster than `closing` m/s over its own speed."""
    if st[S_FROM] >= 0:
        px, py = st[S_EX], st[S_EY]
    px, py = _keep_out(w, F, K, j, px, py, 0.3)
    px, py = _clear_of_zones(w, F, K, j, px, py, 2.0 * w.half[j] + P[P_HANDS_OFF])
    if _closes_both(w, F, K, j, passages, px, py):
        px, py = 0.5 * (px + w.x[m]), 0.5 * (py + w.y[m])
    vx, vy = ak._go(w, F, j, clip(px, 0.0, F.length), clip(py, 0.0, F.width), 3.0)
    for i in range(w.n):
        if w.team[i] == w.team[j]:
            continue
        rx, ry, d = ak._unit(w.x[i] - w.x[j], w.y[i] - w.y[j])
        bumper = robot_gap(w.x[j], w.y[j], w.yaw[j], w.half[j], w.x[i], w.y[i], w.yaw[i], w.half[i])
        hands_off = must_not_touch(w, F, K, j, i, P[P_HANDS_OFF])
        if letting_go(w, K, st, i):
            most = -1.0 if bumper < K.pin_distance + 0.2 else 0.0
        elif hands_off and bumper < 2.0:
            most = _stopping(w, i, rx, ry, bumper)
        elif (i != m or P[P_PUSH] == 0.0) and bumper < 0.1:
            most = 0.0
        elif i == m and d < 1.8:
            most = w.vx[i] * rx + w.vy[i] * ry + closing
        else:
            continue
        vx, vy = _no_faster_toward(vx, vy, rx, ry, most)
    vx, vy = _zone_wall(w, F, K, j, vx, vy, P[P_EDGE])
    vx, vy = _limit(w, j, vx, vy)
    face = math.atan2(w.y[m] - w.y[j], w.x[m] - w.x[j]) - w.yaw[j]
    quarter = 0.5 * math.pi
    return vx, vy, 3.0 * ((face + 0.5 * quarter) % quarter - 0.5 * quarter)


def passage_table(g) -> np.ndarray:
    """(Q, 5): pair number, then the box for blue."""
    pairs = sorted({pair for _, pair, _ in g.scoring.passages})
    rows = [(pairs.index(pair), *box) for _, pair, box in g.scoring.passages]
    return np.array(rows, float).reshape(-1, 5)
