"""The fouls a robot can commit in the 2026 match, from the game manual TU22, 6.6, 7.2 and 7.4.

One definition for both simulators: `core.sim` keeps a book of one world, `sim2d.match` one of many.
`tick` watches the robots; `launched` and `ejected` are told of balls. Everything is by world, then
by robot. Alliances are RED 0 and BLUE 1.

The manual leaves much to the referee. What the numbers below decide in its place:
G403  crossing the centre line, or contact, is a new instance after AGAIN_S without it.
G415, G416  damage is what the simulator does to an intake arm. HARM of a broken arm, done to one
      opponent or by an arm raised into it, is a foul of the robot that drove at the other faster.
G418  a robot is held while another touches it and it moves slower than HELD_MPS, though it is told
      to move and is pushed, or it stands against the field or a third robot. A pin starts after
      PIN_STARTS_S of that, which count, and then runs until the manual's own criteria end it.
G419  two robots of an alliance that stand in both trenches or on both bumps of one side for 3 s.
G420  touching the tower is being within NEAR_TOWER_M of it.
"""

from __future__ import annotations

import functools
import math
from collections import namedtuple

import numba as nb
import numpy as np

njit = nb.njit(cache=True, error_model="numpy", fastmath=False)

DT = 0.02
RED, BLUE = 0, 1
MINOR, MAJOR = 5, 15  # points, manual Table 6-6
NO_CARD, YELLOW, RED_CARD = range(3)

KINDS = ("G403", "G405", "G407", "G415", "G416", "G417", "G418", "G419", "G420")
G403, G405, G407, G415, G416, G417, G418, G419, G420 = range(len(KINDS))

ZONE_M = 158.6 * 0.0254  # manual 5.3, the starting line included
AGAIN_S = 0.5
HARM = 0.25
HELD_MPS = 0.5
PUSH_MPS = 0.3
PIN_STARTS_S = 0.5
PIN_S = 3.0  # G418
PIN_APART_M = 72.0 * 0.0254  # G418
PIN_CARD_S = 15.0  # G211 example E
BLOCK_S = 3.0  # G419
BLOCK_MPS = 0.5
BLOCK_NEAR_M = 0.15
NEAR_TOWER_M = 0.02
TOWER_FROM_S = 130.0  # G420, the last 30 s
EJECTED_S = 3.0
TIPPING = math.cos(math.radians(30.0))
TIPPED = math.cos(math.radians(60.0))

MAX_CALLS = 32

Book = namedtuple(
    "Book",
    "points count card yellow calls calls_n vel_was apart closing met harm done across "
    "hold pin pin_off pin_a pin_b tipped_by ejects block",
)
# `gates`: (side, trench or bump, low or high y, 4) x0 x1 y0 y1. `towers`: x y half-x half-y.
Rules = namedtuple("Rules", "on zone middle half towers gates")


def book(worlds: int, robots: int) -> Book:
    """`points` (w, 2) received by each alliance; `count` (w, n, KINDS) penalties of each robot;
    `card` (w, n). `calls` (w, MAX_CALLS, 5): this tick's kind, robot, opponent or -1, points, card.
    `harm` (w, n, n): damage done to the arm of the first by the second in this tick."""
    f, w, n = np.zeros, worlds, max(robots, 1)
    i, b = np.int64, bool
    out = Book(
        points=f((w, 2), i), count=f((w, n, len(KINDS)), i), card=f((w, n), i),
        yellow=f((w, n), i), calls=f((w, MAX_CALLS, 5), i), calls_n=f(w, i), vel_was=f((w, n, 2)),
        apart=f((w, n, n), i), closing=f((w, n, n)), met=f((w, n, n), i),
        harm=f((w, n, n)), done=f((w, n, n)), across=f((w, n), i), hold=f((w, n, n), i),
        pin=f((w, n, n), b), pin_off=f((w, n, n), i), pin_a=f((w, n, n, 2)), pin_b=f((w, n, n, 2)),
        tipped_by=f((w, n), i), ejects=f((w, n), i), block=f((w, 2, 2, 2), i),
    )  # fmt: skip
    clear(out, slice(None))
    return out


def clear(b: Book, at) -> None:
    for a in b:
        a[at] = 0
    b.apart[at], b.tipped_by[at], b.across[at] = 1 << 30, -1, -1


def alliance_zones(field, old: bool = False) -> np.ndarray:
    """(2, 4) x0, y0, x1, y1 of the red and the blue zone. The field file has the line at the
    middle of its 2 in tape; the manual's zone includes the tape."""
    z = np.array([field.alliance_zone("red"), field.alliance_zone("blue")], float)
    if not old:
        z[RED, 0], z[BLUE, 2] = field.length - ZONE_M, ZONE_M
    return z


def rules(config, field) -> Rules:
    m, rp = config.match, config.robot_params
    towers = {t["alliance"]: (*t["center"], *t["half"][:2]) for t in field.raw.get("towers", [])}
    nowhere = (-99.0, -99.0, 0.0, 0.0)
    gates = np.zeros((2, 2, 2, 4))
    for kind, key in enumerate(("trenches", "bumps")):
        found = sorted(field.raw.get(key, []), key=lambda e: tuple(e["center"]))
        if len(found) != 4:
            gates[:, kind] = -99.0
            continue
        for k, e in enumerate(found):
            wide = e["clear_span"] if kind == 0 else e["width_y"]
            (x, y), deep = e["center"], e["depth_x"] / 2.0 + BLOCK_NEAR_M
            gates[k // 2, kind, k % 2] = x - deep, x + deep, y - wide / 2.0, y + wide / 2.0
    return Rules(
        on=bool(m.fouls and m.rules.value == "manual"),
        zone=alliance_zones(field, m.rules.value == "old"), middle=float(field.center[0]),
        half=np.array([rp.bumper_length / 2.0, rp.bumper_width / 2.0]),
        towers=np.array([towers.get("red", nowhere), towers.get("blue", nowhere)], float),
        gates=gates,
    )  # fmt: skip


@functools.cache
def compiled() -> None:
    """Have Numba build what `core.sim` calls before a match runs, not in its first tick."""
    n, f = 2, np.zeros
    half, b = np.ones(2), book(1, n)
    z = Rules(True, f((2, 4)), 0.0, half, f((2, 4)), f((2, 2, 2, 4)))
    launched(b, z, 0, 0, 0, True, True)
    ejected(b, z, 0, 0, 0, 9.0, True)
    tick(b, z, 0, n, True, True, 0.0, f(n, np.int64), f((n, 3)), f((n, 2)), f((n, 2)),
         f((n, n), bool), f(n, bool), f(n, bool), np.ones(n))  # fmt: skip


# --- penalties --------------------------------------------------------------------------


@njit
def call(J, w, kind, robot, other, alliance, points, card):
    """A penalty for `robot` of `alliance`. Its points go to the other alliance."""
    J.points[w, 1 - alliance] += points
    J.count[w, robot, kind] += 1
    if card == YELLOW:
        J.yellow[w, robot] += 1
        if J.yellow[w, robot] > 1:  # manual 6.6.1
            card = RED_CARD
    J.card[w, robot] = max(J.card[w, robot], card)
    k = J.calls_n[w]
    if k < MAX_CALLS:
        q = J.calls[w, k]
        q[0], q[1], q[2], q[3], q[4] = kind, robot, other, points, card
        J.calls_n[w] = k + 1


@njit
def launched(J, Z, w, robot, alliance, home, scores):
    """G407: a ball launched that goes into the own hub, from wholly outside the own zone."""
    foul = Z.on and scores and not home
    if foul:
        call(J, w, G407, robot, -1, alliance, MAJOR, NO_CARD)
    return foul


@njit
def ejected(J, Z, w, robot, alliance, seconds, at_hub):
    """G405: a ball left the field `seconds` after the robot launched it, not at its hub."""
    if not Z.on or at_hub or seconds > EJECTED_S:
        return
    call(J, w, G405, robot, -1, alliance, MAJOR if J.ejects[w, robot] else MINOR, NO_CARD)
    J.ejects[w, robot] += 1


# --- geometry -----------------------------------------------------------------------------


@njit
def _reach(Z, yaw):
    """Half the size of the bumper box along x and y."""
    c, s = abs(math.cos(yaw)), abs(math.sin(yaw))
    return Z.half[0] * c + Z.half[1] * s, Z.half[0] * s + Z.half[1] * c


@njit
def in_zone(Z, alliance, x, y, yaw):
    ax, ay = _reach(Z, yaw)
    z = Z.zone[alliance]
    return x + ax >= z[0] and x - ax <= z[2] and y + ay >= z[1] and y - ay <= z[3]


@njit
def _is_across(Z, alliance, x, yaw):
    ax, _ = _reach(Z, yaw)
    return x - ax > Z.middle if alliance == BLUE else x + ax < Z.middle


@njit
def _corners_to_box(px, py, pyaw, phx, phy, qx, qy, qyaw, qhx, qhy):
    """The least distance from the corners of box p to box q."""
    c, s = math.cos(pyaw), math.sin(pyaw)
    e, f = math.cos(qyaw), math.sin(qyaw)
    best = 1e18
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            x = px + c * sx * phx - s * sy * phy - qx
            y = py + s * sx * phx + c * sy * phy - qy
            u = max(abs(e * x + f * y) - qhx, 0.0)
            v = max(abs(e * y - f * x) - qhy, 0.0)
            best = min(best, u * u + v * v)
    return math.sqrt(best)


@njit
def gap(p, hp, q, hq):
    """Edge to edge between two boxes that do not cross without a corner inside."""
    return min(
        _corners_to_box(p[0], p[1], p[2], hp[0], hp[1], q[0], q[1], q[2], hq[0], hq[1]),
        _corners_to_box(q[0], q[1], q[2], hq[0], hq[1], p[0], p[1], p[2], hp[0], hp[1]),
    )


# --- the watch ----------------------------------------------------------------------------


@njit
def _pins(J, Z, w, n, alliance, pose, vel, cmd, touch, stands):
    # 3 when the first holds the second trapped and pushes, 0 when it does not hold it
    holds = np.zeros((n, n), np.int64)
    for a in range(n):
        for b in range(n):
            if not touch[a, b] or alliance[a] == alliance[b]:
                continue
            if vel[b, 0] ** 2 + vel[b, 1] ** 2 >= HELD_MPS**2:
                continue
            dx, dy = pose[b, 0] - pose[a, 0], pose[b, 1] - pose[a, 1]
            d = max(math.hypot(dx, dy), 1e-9)
            pushes = (cmd[a, 0] * dx + cmd[a, 1] * dy) / d > PUSH_MPS
            pushed_back = -(cmd[b, 0] * dx + cmd[b, 1] * dy) / d > PUSH_MPS
            tries = math.hypot(cmd[b, 0], cmd[b, 1]) > PUSH_MPS
            trapped = stands[b]
            for c in range(n):
                trapped |= c != a and c != b and touch[b, c]
            holds[a, b] = (pushes and tries) + 2 * (trapped and (pushes or pushed_back))
    for a in range(n):
        for b in range(n):
            if alliance[a] == alliance[b]:
                continue
            held = holds[a, b] > holds[b, a]
            if not held and J.hold[w, a, b] == 0:
                continue
            pinned = False
            for c in range(n):
                pinned |= J.pin[w, c, a] and holds[c, a] > holds[a, c]
            if pinned:
                J.hold[w, a, b], J.pin[w, a, b] = 0, False
                continue
            if not J.pin[w, a, b]:
                if J.hold[w, a, b] == 0:
                    for k in range(2):
                        J.pin_a[w, a, b, k], J.pin_b[w, a, b, k] = pose[a, k], pose[b, k]
                    J.pin_off[w, a, b] = 0
                J.hold[w, a, b] += 1 if held else -1
                J.pin[w, a, b] = J.hold[w, a, b] * DT >= PIN_STARTS_S
                continue
            pa, pb = J.pin_a[w, a, b], J.pin_b[w, a, b]
            away = (
                math.hypot(pose[a, 0] - pa[0], pose[a, 1] - pa[1]) >= PIN_APART_M
                or math.hypot(pose[b, 0] - pb[0], pose[b, 1] - pb[1]) >= PIN_APART_M
                or gap(pose[a], Z.half, pose[b], Z.half) >= PIN_APART_M
            )
            if away:
                J.pin_off[w, a, b] += 1
                if J.pin_off[w, a, b] * DT > PIN_S:
                    J.hold[w, a, b], J.pin[w, a, b] = 0, False
                continue
            J.pin_off[w, a, b] = 0
            J.hold[w, a, b] += 1
            t, each = J.hold[w, a, b] - 1, round(PIN_S / DT)
            if t % each == 0:
                card = YELLOW if t == round(PIN_CARD_S / DT) else NO_CARD
                call(J, w, G418, a, b, alliance[a], MINOR if t == each else MAJOR, card)


@njit
def _damage(J, Z, w, i, j, alliance, home, raised, auto, across):
    """G415 or G416, whichever fits, for the damage to the arm of i from j."""
    harm = J.harm[w, i, j]
    J.harm[w, i, j] = 0.0
    if harm <= 0.0 or alliance[i] == alliance[j]:
        return
    if J.closing[w, j, i] > J.closing[w, i, j]:
        who, other, kind = j, i, G416
    elif raised[i] and not (auto and not across[i]):
        who, other, kind = i, j, (G416 if home[i] else G415)
    else:
        return
    J.done[w, who, other] += harm
    if J.done[w, who, other] >= HARM and not J.met[w, who, other] & 2:
        call(J, w, kind, who, other, alliance[who], MAJOR, YELLOW)
        J.done[w, who, other] = 0.0
        J.met[w, who, other] |= 2


@njit
def _blocks(J, Z, w, n, alliance, pose, vel):
    """G419: every gate of a kind on one side has a standing robot in it, too wide to pass."""
    slim = 2.0 * min(Z.half[0], Z.half[1])
    for a in range(2):
        for side in range(2):
            for kind in range(2):
                shut, first, second = 0, -1, -1
                for g in range(2):
                    x0, x1, y0, y1 = Z.gates[side, kind, g]
                    for i in range(n):
                        if alliance[i] != a or i == first:
                            continue
                        if vel[i, 0] ** 2 + vel[i, 1] ** 2 >= BLOCK_MPS**2:
                            continue
                        x, y, yaw = pose[i]
                        ax, ay = _reach(Z, yaw)
                        if x + ax <= x0 or x - ax >= x1 or y + ay <= y0 or y - ay >= y1:
                            continue
                        if y - ay - y0 < slim and y1 - y - ay < slim:
                            shut += 1
                            first, second = (i, -1) if g == 0 else (first, i)
                            break
                t = J.block[w, a, side, kind]
                if shut < 2:
                    J.block[w, a, side, kind] = max(t - 1, 0)
                    continue
                J.block[w, a, side, kind] = t + 1
                if t > 0 and t % round(BLOCK_S / DT) == 0:
                    call(J, w, G419, first, second, a, MAJOR, NO_CARD)
                    J.count[w, second, G419] += 1


@njit
def tick(J, Z, w, n, live, auto, elapsed, alliance, pose, vel, cmd, touch, stands, raised, upright):
    """One tick of world `w`, after the physics. `live`: the match runs and robots are enabled.
    pose (n, 3) x, y, yaw; vel (n, 2); cmd (n, 2) the field-relative velocity asked for;
    touch (n, n) robots in contact; stands (n) touches the field, bumps and carpet aside; raised (n) the arm is
    off its lowest place; upright (n) the z of the robot's up axis. `J.calls` has the tick's calls,
    with those `launched` and `ejected` made since the caller last set `J.calls_n` to 0."""
    if not Z.on:
        return
    again = round(AGAIN_S / DT)
    across, home = np.zeros(n, np.bool_), np.zeros(n, np.bool_)
    for i in range(n):
        x, y, yaw = pose[i, 0], pose[i, 1], pose[i, 2]
        across[i] = _is_across(Z, alliance[i], x, yaw)
        home[i] = in_zone(Z, alliance[i], x, y, yaw)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            if touch[i, j]:
                if J.apart[w, i, j] > 0:
                    dx, dy = pose[j, 0] - pose[i, 0], pose[j, 1] - pose[i, 1]
                    d = max(math.hypot(dx, dy), 1e-9)
                    J.closing[w, i, j] = (J.vel_was[w, i, 0] * dx + J.vel_was[w, i, 1] * dy) / d
                J.apart[w, i, j] = 0
            else:
                J.apart[w, i, j] += 1
                if J.apart[w, i, j] > again:
                    J.met[w, i, j] = 0
    if live:
        for i in range(n):
            if auto and across[i]:
                if J.across[w, i] < 0:
                    call(J, w, G403, i, -1, alliance[i], MAJOR, NO_CARD)
                J.across[w, i] = again
                for j in range(n):
                    if touch[i, j] and alliance[i] != alliance[j] and not J.met[w, i, j] & 1:
                        first = J.yellow[w, i] == 0
                        call(J, w, G403, i, j, alliance[i], MAJOR, YELLOW if first else NO_CARD)
                        J.met[w, i, j] |= 1
            else:
                J.across[w, i] = max(J.across[w, i] - 1, -1)
        for i in range(n):
            for j in range(n):
                _damage(J, Z, w, i, j, alliance, home, raised, auto, across)
        _tips(J, w, n, alliance, touch, upright)
        _pins(J, Z, w, n, alliance, pose, vel, cmd, touch, stands)
        if not auto:
            _blocks(J, Z, w, n, alliance, pose, vel)
        if elapsed >= TOWER_FROM_S:
            for b in range(n):
                t = Z.towers[alliance[b]]
                if gap(pose[b], Z.half, np.array([t[0], t[1], 0.0]), t[2:]) > NEAR_TOWER_M:
                    continue
                for a in range(n):
                    if touch[a, b] and alliance[a] != alliance[b] and not J.met[w, a, b] & 4:
                        call(J, w, G420, a, b, alliance[a], MAJOR, NO_CARD)
                        J.met[w, a, b] |= 4
    else:
        J.harm[w] = 0.0
    for i in range(n):
        J.vel_was[w, i, 0], J.vel_was[w, i, 1] = vel[i, 0], vel[i, 1]


@njit
def _tips(J, w, n, alliance, touch, upright):
    """G417: an opponent touched after it began to tip, that then falls over."""
    for b in range(n):
        if upright[b] >= TIPPING:
            J.tipped_by[w, b] = -1
            continue
        for a in range(n):
            if (upright[b] > TIPPED and touch[a, b] and alliance[a] != alliance[b]
                    and J.apart[w, a, b] == 0):  # fmt: skip
                J.tipped_by[w, b] = a
        a = J.tipped_by[w, b]
        if upright[b] <= TIPPED and a >= 0:
            call(J, w, G417, a, b, alliance[a], MAJOR, RED_CARD)
            J.tipped_by[w, b] = -1
