"""The fouls a robot can commit in the 2026 match, from the game manual TU22, 6.6, 7.2 and 7.4.

One definition for both simulators: `core.sim` keeps a book of one world, `sim2d.match` one of many.
`tick` watches the robots; `launched`, `ejected` and `released` are told of balls. Everything is by
world, then by robot. Alliances are RED 0 and BLUE 1.

The manual leaves much to the referee. What is decided here in its place:
G210  a robot shoved by an opponent into what would be its foul is not charged. Shoved for 48 in or
      more into a G408 or a G420, the opponent is.
G403  crossing the centre line again after AGAIN_S is a new instance. So is another contact with the
      same opponent, if the robot across the line drove into it. A robot shoved across is free until
      it drives on.
G408  a ball counts as caught in the air within CATCH_S of leaving the hub, or CAMP_S for a robot
      that stands at the exits. That one is strategic, and every FLOW_S of it is an instance.
G415, G416  HARM of a broken arm. The robot whose own motion makes up FAULT of the closing speed did
      it, unless the two had driven at each other, or the other changed its way within NOTICE_S and
      that put it in the path of one that was not after it. Bumpers against an arm inside the frame,
      and a robot's harm to its own arm, are no foul.
G417  a robot that begins to touch a tipping opponent, or drives on into it for LEAN_S.
G418  a robot is held when another, or a partner through it, drives into it and it gets nowhere,
      or as good as nowhere against something solid. If both drive, the one with its back free holds
      the other, and in the open the one that came does, unless the other only drives back at it:
      that is a shoving match. A pin starts after PIN_STARTS_S of that, which
      count, and then runs until the manual's own criteria end it. A partner that takes over a pin
      takes over its count. A robot that has fallen over is not pinned.
G419  two robots of an alliance that close both trenches, both bumps or the front of the opponent's
      tower for SHUT_S.
G420  touching the tower is being within NEAR_TOWER_M of it. After the first contact of a robot,
      only one that it drives into is a new instance.
"""

from __future__ import annotations

import functools
import math
from collections import namedtuple

import numpy as np

from pwrdrive.jit_cache import nb

njit = nb.njit(cache=True, error_model="numpy", fastmath=False)

DT = 0.02
SECOND = 50  # ticks
RED, BLUE = 0, 1
MINOR, MAJOR = 5, 15  # points, manual Table 6-6
NO_CARD, YELLOW, RED_CARD = range(3)

KINDS = (
    "G403", "G405", "G407", "G415", "G416", "G417", "G418", "G419", "G420", "G408", "G210",
)  # fmt: skip
G403, G405, G407, G415, G416, G417, G418, G419, G420, G408, G210 = range(len(KINDS))

ZONE_M = 158.6 * 0.0254  # manual 5.3, the starting line included
AGAIN_S = 0.5
SHOVED_OVER = -2
HARM = 0.25
FAULT = 0.6
NOTICE_S = 0.6
LANE_M = 0.25
CHASE_MPS = 0.7
GRAZE_M = 0.08
OUT_M = 0.02  # an arm this far beyond the bumpers is an extension
PUSH_MPS = 0.05
SHOVE_MPS = 0.3
# A robot is fully held up to half of these speeds and not at all from them on.
IDLE_MPS, HELD_MPS, TRAPPED_MPS = 0.2, 0.4, 1.2
IDLE = 0.2  # how much a push at a robot in the open that does not try to move counts
BEHIND_M, BEHIND_ROBOT_M, AGAINST_M = 0.6, 0.15, 0.03
NEAR_S = 0.3
REBOUND_S, REBOUND_M = 0.7, 0.3  # still held between two contacts
PIN_STARTS_S = 1.0
PIN_LEAK = 0.25
PIN_S = 3.0  # G418
PIN_APART_M = 72.0 * 0.0254  # G418
PIN_CARD_S = 15.0  # G211 example E
FAR_M = 48.0 * 0.0254  # G210 examples C and D
SHUT_S = 1.0
SHUT_AGAIN_S = 3.0  # G419
SHUT_MPS = 0.75
BLOCK_NEAR_M = 0.15
NEAR_TOWER_M = 0.02
TOWER_FROM_S = 130.0  # G420, the last 30 s
CATCH_S, CAMP_S, FLOW_S, FLOW_ENDS_S = 0.5, 1.5, 3.0, 1.0
EJECTED_S = 3.0
LEAN_S = 0.3
TIPPING = math.cos(math.radians(30.0))
TIPPED = math.cos(math.radians(60.0))

MAX_CALLS = 32
EVERY, PAST = 5, 14  # ticks between the samples in `Book.past`, and how many it has
LONG_AGO = -(1 << 30)
DAMAGED, ACROSS_HIT, TOWER_HIT, ACROSS_PAID = 1, 2, 4, 8  # Book.met

Book = namedtuple(
    "Book",
    "points count card yellow calls calls_n clock past touched began parted came met harm "
    "done rams verdict harmed kind across shoved shover shove_way shove_from held pin pin_off "
    "pin_a pin_b tipping lean tipped_by ejects shut opened out out_last flow flow_from tapped",
)
# `gates`: (side, trench or bump, low or high y, 4) x0 x1 y0 y1. `towers`: x y half-x half-y.
# `solid`: (k, 4) x0 x1 y0 y1. `hubs`: x y half-x half-y, and the way to the neutral zone.
# `outposts`: (k, 4) x of the wall, y0 y1, top of its opening at the floor.
Rules = namedtuple("Rules", "on zone middle half arm_half towers gates solid hubs outposts")


def book(worlds: int, robots: int, balls: int = 0) -> Book:
    """`points` (w, 2) received by each alliance; `count` (w, n, KINDS) penalties of each robot;
    `card` (w, n). `calls` (w, MAX_CALLS, 5): this tick's kind, robot, opponent or -1, points, card.
    `harm` (w, n, n, 2): damage done in this tick to the arm of the first by the bumpers and by the
    arm of the second.
    `past` (w, n, PAST, 6): x, y, yaw, vx, vy, arm of each robot, a ring."""
    f, w, n = np.zeros, worlds, max(robots, 1)
    i, b = np.int64, bool
    pair = (w, n, n)
    out = Book(
        points=f((w, 2), i), count=f((w, n, len(KINDS)), i), card=f((w, n), i),
        yellow=f((w, n), i), calls=f((w, MAX_CALLS, 5), i), calls_n=f(w, i), clock=f(w, i),
        past=f((w, n, PAST, 6)), touched=f(pair, i), began=f(pair, i),
        parted=f(pair, b), came=f(pair, b), met=f(pair, i), harm=f((*pair, 2)),
        done=f(pair), rams=f(pair, i), verdict=f(pair, b), harmed=f(pair, i), kind=f(pair, i),
        across=f((w, n), i), shoved=f((w, n), i), shover=f((w, n), i), shove_way=f((w, n, 2)),
        shove_from=f((w, n, 2)), held=f(pair), pin=f(pair, i), pin_off=f(pair, i),
        pin_a=f((*pair, 2)), pin_b=f((*pair, 2)), tipping=f((w, n), i), lean=f(pair, i),
        tipped_by=f((w, n), i), ejects=f((w, n), i), shut=f((w, 2, 5)), opened=f((w, 2, 5), i),
        out=f((w, balls), i), out_last=f(w, i), flow=f((w, n), i), flow_from=f((w, n), i),
        tapped=f((w, n), b),
    )  # fmt: skip
    clear(out, slice(None))
    return out


def clear(b: Book, at) -> None:
    for a in b:
        a[at] = 0
    for a in (b.touched, b.harmed, b.shoved, b.out, b.out_last, b.flow, b.flow_from):
        a[at] = LONG_AGO
    b.parted[at] = True
    b.tipped_by[at], b.across[at], b.tipping[at] = -1, -1, -1


def alliance_zones(field, old: bool = False) -> np.ndarray:
    """(2, 4) x0, y0, x1, y1 of the red and the blue zone. The field file has the line at the
    middle of its 2 in tape; the manual's zone includes the tape."""
    z = np.array([field.alliance_zone("red"), field.alliance_zone("blue")], float)
    if not old:
        z[RED, 0], z[BLUE, 2] = field.length - ZONE_M, ZONE_M
    return z


def rules(config, field) -> Rules:
    from pwrdrive.core.model import INTAKE_HALF_LEN, INTAKE_RADIUS

    m, rp, raw = config.match, config.robot_params, field.raw
    middle, nowhere = float(field.center[0]), (-99.0, -99.0, 0.0, 0.0)
    boxes = {
        key: {e["alliance"]: (*e["center"], *e["half"][:2]) for e in raw.get(key, [])}
        for key in ("towers", "hubs")
    }
    towers, hubs = (
        np.array([boxes[k].get(a, nowhere) for a in ("red", "blue")], float)
        for k in ("towers", "hubs")
    )
    gates = np.zeros((2, 2, 2, 4))
    for kind, key in enumerate(("trenches", "bumps")):
        found = sorted(raw.get(key, []), key=lambda e: tuple(e["center"]))
        if len(found) != 4:
            gates[:, kind] = -99.0
            continue
        for k, e in enumerate(found):
            wide = e["clear_span"] if kind == 0 else e["width_y"]
            (x, y), deep = e["center"], e["depth_x"] / 2.0 + BLOCK_NEAR_M
            gates[k // 2, kind, k % 2] = x - deep, x + deep, y - wide / 2.0, y + wide / 2.0
    solid = [
        (x - a, x + a, y - b, y + b)
        for key in ("walls", "hubs", "towers", "outposts")
        for (x, y), (a, b) in ((e["center"], e["half"][:2]) for e in raw.get(key, []))
    ]
    return Rules(
        on=bool(m.fouls and m.rules.value == "manual"),
        zone=alliance_zones(field, m.rules.value == "old"), middle=middle,
        half=np.array([rp.bumper_length / 2.0, rp.bumper_width / 2.0]),
        arm_half=INTAKE_HALF_LEN + INTAKE_RADIUS, towers=towers, gates=gates,
        solid=np.array(solid, float).reshape(-1, 4),
        hubs=np.column_stack([hubs, np.where(hubs[:, 0] <= middle, 1.0, -1.0)]),
        outposts=np.array(
            [(w["center"][0], *w["opening"][:2], w["opening"][3])
             for w in raw.get("walls", []) if "opening" in w], float,
        ).reshape(-1, 4),
    )  # fmt: skip


@functools.cache
def compiled() -> None:
    """Have Numba build what `core.sim` calls before a match runs, not in its first tick."""
    n, f, i = 2, np.zeros, np.int64
    b = book(1, n, 1)
    z = Rules(True, f((2, 4)), 0.0, np.ones(2), 0.3, f((2, 4)), f((2, 2, 2, 4)), f((1, 4)),
              f((2, 5)), f((1, 4)))  # fmt: skip
    through_the_outpost(z, 0.0, 0.0, 0.0)
    launched(b, z, 0, 0, 0, True, True)
    ejected(b, z, 0, 0, 0, 9.0, True)
    released(b, 0, 0)
    tick(b, z, 0, n, True, True, 0.0, f(n, i), f((n, 3)), f((n, 2)), f((n, 2)),
         f((n, n), bool), f(n), np.ones(n), f(1, np.int16))  # fmt: skip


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


@njit
def through_the_outpost(Z, x, y, z):
    """Whether a ball that is off the field went through the opening G405 leaves to it."""
    for k in range(Z.outposts.shape[0]):
        wall, y0, y1, top = Z.outposts[k]
        if abs(x - wall) < 1.0 and y0 < y < y1 and z < top:
            return True
    return False


@njit
def released(J, w, ball):
    """A hub let a ball out."""
    J.out[w, ball] = J.out_last[w] = J.clock[w]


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
def _boxes(px, py, pyaw, phx, phy, qx, qy, qyaw, qhx, qhy):
    """Edge to edge between two boxes that do not cross without a corner inside."""
    return min(
        _corners_to_box(px, py, pyaw, phx, phy, qx, qy, qyaw, qhx, qhy),
        _corners_to_box(qx, qy, qyaw, qhx, qhy, px, py, pyaw, phx, phy),
    )


@njit
def gap(Z, p, q):
    a, b = Z.half
    return _boxes(p[0], p[1], p[2], a, b, q[0], q[1], q[2], a, b)


@njit
def _gap_with_arms(Z, px, py, pyaw, parm, qx, qy, qyaw, qarm):
    """`gap` with the parts of the arms that are beyond the bumpers, robots GRAZE_M smaller."""
    a, b = Z.half[0] - GRAZE_M / 2.0, Z.half[1] - GRAZE_M / 2.0
    if (px - qx) ** 2 + (py - qy) ** 2 > 4.0:
        return 1.0
    best = _boxes(px, py, pyaw, a, b, qx, qy, qyaw, a, b)
    for k in range(2):
        x, y, yaw, arm = (px, py, pyaw, parm) if k == 0 else (qx, qy, qyaw, qarm)
        u, v, turn = (qx, qy, qyaw) if k == 0 else (px, py, pyaw)
        if arm > OUT_M:
            d = a + arm / 2.0
            best = min(best, _boxes(x + d * math.cos(yaw), y + d * math.sin(yaw), yaw, arm / 2.0,
                                    Z.arm_half - GRAZE_M / 2.0, u, v, turn, a, b))  # fmt: skip
    return best


@njit
def _facing(Z, p, q):
    """The way from robot p to robot q, square to the bumper where they meet."""
    dx, dy = q[0] - p[0], q[1] - p[1]
    best, ux, uy = -1e18, 1.0, 0.0
    for k in range(4):
        yaw = (p[2] if k < 2 else q[2]) + (k % 2) * math.pi / 2.0
        c, s = math.cos(yaw), math.sin(yaw)
        along, turn = dx * c + dy * s, q[2] - p[2]
        near, far = Z.half[k % 2], Z.half[1 - k % 2]
        other = (abs(math.cos(turn)) * near + abs(math.sin(turn)) * far)
        apart = abs(along) - near - other
        if apart > best + 1e-9:
            best, sign = apart, 1.0 if along >= 0.0 else -1.0
            ux, uy = c * sign, s * sign
    return ux, uy


@njit
def _something_behind(Z, n, pose, a, b, ux, uy, field_m, robot_m):
    """Robot b cannot be moved far the way (ux, uy), away from a: the field or a robot is there."""
    x, y, yaw = pose[b, 0], pose[b, 1], pose[b, 2]
    ax, ay = _reach(Z, yaw)
    fx, fy = x + ux * field_m, y + uy * field_m
    for k in range(Z.solid.shape[0]):
        x0, x1, y0, y1 = Z.solid[k]
        if fx + ax > x0 and fx - ax < x1 and fy + ay > y0 and fy - ay < y1:
            beside = x + ax <= x0 or x - ax >= x1
            if abs(ux if beside else uy) > 0.3:
                return True
    for c in range(n):
        if c in (a, b) or (pose[c, 0] - x) * ux + (pose[c, 1] - y) * uy < 0.4:
            continue
        q = pose[c]
        if _boxes(x + ux * robot_m, y + uy * robot_m, yaw, Z.half[0], Z.half[1], q[0], q[1], q[2],
                  Z.half[0], Z.half[1]) <= 0.0:  # fmt: skip
            return True
    return False


# --- what was ----------------------------------------------------------------------------------


@njit
def _sample(J, w, ticks):
    """The number of the latest sample at least `ticks` old, or the oldest there is, or -1."""
    c = J.clock[w]
    if c < 2:
        return -1
    last = (c - 2) // EVERY
    return min(max((c - 1 - ticks) // EVERY, last - PAST + 1, 0), last)


@njit
def _age(J, w, sample):
    return (J.clock[w] - EVERY * sample - 1) * DT


@njit
def _net(J, w, i, pose, ticks):
    """The mean velocity over the last `ticks`."""
    s = _sample(J, w, ticks)
    if s < 0:
        return 0.0, 0.0, False
    p, t = J.past[w, i, s % PAST], _age(J, w, s)
    return (pose[i, 0] - p[0]) / t, (pose[i, 1] - p[1]) / t, True


@njit
def _came(J, w, a, b, pose, ticks):
    """Robot a did most of the way when the two came together."""
    s = _sample(J, w, ticks)
    if s < 0:
        return False
    p, q = J.past[w, a, s % PAST], J.past[w, b, s % PAST]
    d = math.hypot(pose[b, 0] - pose[a, 0], pose[b, 1] - pose[a, 1])
    mine = math.hypot(pose[b, 0] - p[0], pose[b, 1] - p[1]) - d
    other = math.hypot(pose[a, 0] - q[0], pose[a, 1] - q[1]) - d
    return mine >= 0.02 and mine >= 2.0 * other


@njit
def _forced(J, w, a, b, pose, seconds):
    """An opponent shoved robot a towards b within the last `seconds`."""
    if (J.clock[w] - J.shoved[w, a]) * DT > seconds or J.shover[w, a] == b:
        return False
    dx, dy = pose[b, 0] - pose[a, 0], pose[b, 1] - pose[a, 1]
    d = max(math.hypot(dx, dy), 1e-9)
    return (J.shove_way[w, a, 0] * dx + J.shove_way[w, a, 1] * dy) / d > 0.2


@njit
def _shoved_far(J, w, a, pose):
    q = J.shove_from[w, a]
    return math.hypot(pose[a, 0] - q[0], pose[a, 1] - q[1]) >= FAR_M


@njit
def _shoves(J, Z, w, n, alliance, pose, vel, cmd, touch):
    """Which robots an opponent moves a way they do not drive themselves, and from where."""
    c = J.clock[w]
    for a in range(n):
        for b in range(n):
            if not touch[a, b] or alliance[a] == alliance[b]:
                continue
            ux, uy = _facing(Z, pose[b], pose[a])
            if (cmd[b, 0] * ux + cmd[b, 1] * uy > SHOVE_MPS
                    and vel[a, 0] * ux + vel[a, 1] * uy > 0.15
                    and cmd[a, 0] * ux + cmd[a, 1] * uy < 0.1):  # fmt: skip
                if (c - J.shoved[w, a]) * DT > AGAIN_S:
                    J.shove_from[w, a, 0], J.shove_from[w, a, 1] = pose[a, 0], pose[a, 1]
                J.shoved[w, a], J.shover[w, a] = c, b
                J.shove_way[w, a, 0], J.shove_way[w, a, 1] = ux, uy


# --- damage ------------------------------------------------------------------------------------

HIT_TICKS = 3  # a hit on an arm is over by then, and what still pushes is the robot leaning


@njit
def _would_hit(J, Z, w, r, v, pose, arm, first, vx, vy, moves):
    """Robot r, on the way it took since sample `first` and then straight on, meets v, had v kept
    the velocity, or with `moves` 0 the place, and the arm it had then."""
    last = (J.clock[w] - 2) // EVERY
    q = J.past[w, v, first % PAST]
    qx, qy, spin = q[3] * moves, q[4] * moves, 0.0
    if moves > 0.0 and first > max(last - PAST + 1, 0):
        turn = q[2] - J.past[w, v, (first - 1) % PAST][2]
        spin = ((turn + math.pi) % (2.0 * math.pi) - math.pi) / (EVERY * DT)
    since = _age(J, w, first)
    p = pose[v]
    moved = math.hypot(p[0] - q[0] - qx * since, p[1] - q[1] - qy * since)
    if moved + abs(arm[v] - q[5]) + abs(math.sin(p[2] - q[2] - spin * since)) * Z.half[0] < GRAZE_M:
        return True
    for s in range(first, last + 1):
        p, t = J.past[w, r, s % PAST], (s - first) * EVERY * DT
        if _gap_with_arms(Z, p[0], p[1], p[2], p[5], q[0] + qx * t, q[1] + qy * t,
                          q[2] + spin * t, q[5]) <= 0.0:  # fmt: skip
            return True
    p = pose[r]
    for k in range(9):
        t = 0.05 * k
        u = since + t
        if _gap_with_arms(Z, p[0] + vx * t, p[1] + vy * t, p[2], arm[r], q[0] + qx * u,
                          q[1] + qy * u, q[2] + spin * u, q[5]) <= 0.0:  # fmt: skip
            return True
    return False


@njit
def _before(J, w, r, v):
    """The latest sample from before the two touched, or -1."""
    since = J.clock[w] - J.began[w, r, v] if J.touched[w, r, v] == J.clock[w] else 0
    return _sample(J, w, 6 + min(since, round(NOTICE_S / DT)))


@njit
def _hit(J, w, r, v):
    """Robot r did FAULT of the closing in, and the two had not driven at each other."""
    end = _before(J, w, r, v)
    if end < 0:
        return True
    p, q = J.past[w, r, end % PAST], J.past[w, v, end % PAST]
    dx, dy = q[0] - p[0], q[1] - p[1]
    d = max(math.hypot(dx, dy), 1e-9)
    most = 0.0
    for s in range(max(_sample(J, w, SECOND), 0), end + 1):
        q = J.past[w, v, s % PAST]
        most = max(most, -(q[3] * dx + q[4] * dy) / d)
    mine = (p[3] * dx + p[4] * dy) / d
    return mine > 0.0 and mine >= FAULT * (mine + most)


@njit
def _could_avoid(J, Z, w, r, v, pose, arm):
    """False if robot v moved into the path of r too late for r to do anything about it."""
    s = _before(J, w, r, v)
    if s < 0:
        return True
    now = J.past[w, r, s % PAST]
    vx, vy = now[3], now[4]
    fast = math.hypot(vx, vy)
    back = round(NOTICE_S / DT) // EVERY
    oldest = max(_sample(J, w, 1 << 20), 0)
    then = J.past[w, r, max(s - back, oldest) % PAST]
    changed = math.hypot(vx - then[3], vy - then[4])
    for ago in range(2 * back, 0, -1):
        first = s - ago
        if first < oldest or (ago > back and changed > 0.8):
            continue
        p, q = J.past[w, r, min(first, max(s - back, oldest)) % PAST], J.past[w, v, first % PAST]
        dx, dy = now[0] - p[0], now[1] - p[1]
        off = abs(dx * vy - dy * vx) / fast if fast > 0.5 else math.hypot(dx, dy)
        if off > LANE_M or _would_hit(J, Z, w, r, v, pose, arm, first, vx, vy, 1.0):
            continue
        p = J.past[w, r, first % PAST]
        dx, dy = q[0] - p[0], q[1] - p[1]
        closing = ((p[3] - q[3]) * dx + (p[4] - q[4]) * dy) / max(math.hypot(dx, dy), 1e-9)
        if closing > CHASE_MPS and _would_hit(J, Z, w, r, v, pose, arm, first, vx, vy, 0.0):
            continue
        ux, uy = _facing(Z, pose[r], pose[v])
        flees = q[3] * ux + q[4] * uy > 0.5
        if not flees or not _something_behind(Z, 0, pose, r, v, ux, uy, BEHIND_M, 0.0):
            return False
    return True


@njit
def _damage(J, Z, w, v, r, alliance, auto, pose, arm):
    """G415 or G416, whichever fits, of robot r for the damage to the arm of v."""
    by_box, by_arm = J.harm[w, v, r]
    harm = by_box + by_arm
    if harm <= 0.0:
        return
    J.harm[w, v, r, :] = 0.0
    if alliance[r] == alliance[v]:
        return
    c = J.clock[w]
    if (c - J.harmed[w, v, r]) * DT > 0.2:
        J.verdict[w, v, r] = _hit(J, w, r, v) and _could_avoid(J, Z, w, r, v, pose, arm)
    J.harmed[w, v, r] = c
    if not J.verdict[w, v, r] or _forced(J, w, r, v, pose, NEAR_S):
        return
    kind, cleared = G416, False
    if arm[v] <= OUT_M:
        ux, uy = _facing(Z, pose[r], pose[v])
        if by_arm > 0.0 and arm[r] > OUT_M:
            x, y, yaw = pose[r]
            cleared = in_zone(Z, alliance[r], x, y, yaw) or (
                auto and not _is_across(Z, alliance[r], x, yaw)
            )
            kind = G416 if cleared else G415
        elif not _something_behind(Z, 0, pose, r, v, ux, uy, 0.1, 0.0):
            return
    J.done[w, r, v] += harm
    if J.done[w, r, v] < HARM or J.met[w, r, v] & DAMAGED:
        return
    J.done[w, r, v] = 0.0
    J.met[w, r, v] |= DAMAGED
    J.rams[w, r, v] += 1
    J.kind[w, r, v] = -1
    if not cleared or J.rams[w, r, v] > 1:
        J.kind[w, r, v] = kind
        call(J, w, kind, r, v, alliance[r], MAJOR, YELLOW)


@njit
def _tips(J, Z, w, n, alliance, pose, vel, cmd, touch, upright):
    """G417: an opponent touched or driven into after it began to tip, that then falls over."""
    now = J.clock[w]
    for b in range(n):
        if upright[b] >= TIPPING:
            if J.tipping[w, b] >= 0:
                J.tipping[w, b], J.tipped_by[w, b], J.lean[w, :, b] = -1, -1, 0
            continue
        if J.tipping[w, b] < 0:
            J.tipping[w, b] = now
        for a in range(n):
            if upright[b] <= TIPPED or not touch[a, b] or alliance[a] == alliance[b]:
                continue
            ux, uy = _facing(Z, pose[a], pose[b])
            drives = cmd[a, 0] * ux + cmd[a, 1] * uy > SHOVE_MPS
            drives |= vel[a, 0] * ux + vel[a, 1] * uy > SHOVE_MPS
            if not drives or _forced(J, w, a, b, pose, NEAR_S):
                continue
            J.lean[w, a, b] += 1
            if J.began[w, a, b] > J.tipping[w, b] + 2 or J.lean[w, a, b] * DT >= LEAN_S:
                J.tipped_by[w, b] = a
        a = J.tipped_by[w, b]
        if upright[b] <= TIPPED and a >= 0:
            points = MAJOR
            if J.met[w, a, b] & DAMAGED and J.kind[w, a, b] >= 0:
                # 7.4.4: one interaction, only the most punitive of G415 to G417.
                points = 0
                J.count[w, a, J.kind[w, a, b]] -= 1
                J.yellow[w, a] -= 1
            call(J, w, G417, a, b, alliance[a], points, RED_CARD)
            J.met[w, a, b] |= DAMAGED
            J.kind[w, a, b] = -1
            J.tipped_by[w, b] = -1


# --- pins --------------------------------------------------------------------------------------


@njit
def _pushed_by_partner(J, w, n, a, ux, uy, alliance, cmd):
    for c in range(n):
        if (c != a and alliance[c] == alliance[a] and J.touched[w, a, c] == J.clock[w]
                and cmd[c, 0] * ux + cmd[c, 1] * uy > PUSH_MPS):  # fmt: skip
            return True
    return False


@njit
def _wanted(Z, pose, cmd):
    """The velocity a robot asks for, less what drives it into the field it is against."""
    x, y = cmd[0], cmd[1]
    ax, ay = _reach(Z, pose[2])
    for k in range(Z.solid.shape[0]):
        x0, x1, y0, y1 = Z.solid[k]
        if pose[1] + ay > y0 and pose[1] - ay < y1 and (
                x > 0.0 and -0.05 < x0 - pose[0] - ax < AGAINST_M
                or x < 0.0 and -0.05 < pose[0] - ax - x1 < AGAINST_M):  # fmt: skip
            x = 0.0
        if pose[0] + ax > x0 and pose[0] - ax < x1 and (
                y > 0.0 and -0.05 < y0 - pose[1] - ay < AGAINST_M
                or y < 0.0 and -0.05 < pose[1] - ay - y1 < AGAINST_M):  # fmt: skip
            y = 0.0
    return x, y


@njit
def _hold(J, Z, w, n, a, b, alliance, pose, vel, cmd):
    """How far robot a prevents b from moving, 0 to 1, and whether b has something behind it."""
    ux, uy = _facing(Z, pose[a], pose[b])
    pushes = cmd[a, 0] * ux + cmd[a, 1] * uy > PUSH_MPS
    pushes |= _pushed_by_partner(J, w, n, a, ux, uy, alliance, cmd)
    if _pushed_by_partner(J, w, n, b, -ux, -uy, alliance, cmd):
        return 0.0, False
    came = J.came[w, a, b] and not _forced(J, w, a, b, pose, 1.0)
    to_x, to_y = _wanted(Z, pose[b], cmd[b])
    wants = math.hypot(to_x, to_y)
    tries = wants > SHOVE_MPS
    back_at_a = tries and -(to_x * ux + to_y * uy) > 0.7 * wants
    if not pushes and (not came or not tries or back_at_a):
        return 0.0, False
    trapped = _something_behind(Z, n, pose, a, b, ux, uy, BEHIND_M, BEHIND_ROBOT_M)
    if back_at_a and not trapped:
        return 0.0, False
    much = 1.0
    if not tries:
        if J.came[w, b, a] or not (trapped or came):
            return 0.0, False
        much = 1.0 if trapped else IDLE
    elif not trapped and not pushes:
        return 0.0, False
    x, y, known = _net(J, w, b, pose, 25)
    if not known:
        x, y = vel[b, 0], vel[b, 1]
    if tries and (x * to_x + y * to_y) / wants >= 0.7 * wants:
        return 0.0, False
    v = min(math.hypot(x, y), math.hypot(vel[b, 0], vel[b, 1]))
    most = TRAPPED_MPS if trapped else HELD_MPS if tries else IDLE_MPS
    return much * min(max(2.0 * (1.0 - v / most), 0.0), 1.0), trapped


@njit
def _starts(J, w, a, b, pose, ticks):
    for k in range(2):
        J.pin_a[w, a, b, k], J.pin_b[w, a, b, k] = pose[a, k], pose[b, k]
    J.pin[w, a, b], J.pin_off[w, a, b], J.held[w, a, b] = ticks, 0, 0.0


@njit
def _count_pin(J, Z, w, n, a, b, alliance, pose, held, holds):
    starts = round(PIN_STARTS_S / DT)
    if held > 0.0:
        if J.held[w, a, b] == 0.0 and J.pin[w, a, b] == 0:
            for k in range(2):
                J.pin_a[w, a, b, k], J.pin_b[w, a, b, k] = pose[a, k], pose[b, k]
        J.held[w, a, b] += held
    else:
        J.held[w, a, b] = max(J.held[w, a, b] - PIN_LEAK, 0.0)
    if J.pin[w, a, b] == 0:
        if J.held[w, a, b] >= starts:
            ticks = starts
            for d in range(n):
                if (d != a and alliance[d] == alliance[a] and J.pin[w, d, b] > ticks
                        and holds[d, b] == 0.0):  # fmt: skip
                    ticks = J.pin[w, d, b]
                    J.pin[w, d, b] = 0
            J.pin[w, a, b], J.pin_off[w, a, b], J.held[w, a, b] = ticks, 0, 0.0
        return
    pa, pb = J.pin_a[w, a, b], J.pin_b[w, a, b]
    away = (
        math.hypot(pose[a, 0] - pa[0], pose[a, 1] - pa[1]) >= PIN_APART_M
        or math.hypot(pose[b, 0] - pb[0], pose[b, 1] - pb[1]) >= PIN_APART_M
        or gap(Z, pose[a], pose[b]) >= PIN_APART_M
    )
    if away:
        if J.held[w, a, b] >= starts:
            _starts(J, w, a, b, pose, starts)
            return
        J.pin_off[w, a, b] += 1
        if J.pin_off[w, a, b] * DT > PIN_S:
            J.pin[w, a, b] = 0
        return
    J.pin_off[w, a, b], J.held[w, a, b] = 0, 0.0
    J.pin[w, a, b] += 1
    t, each = J.pin[w, a, b] - 1, round(PIN_S / DT)
    if t % each == 0:
        card = YELLOW if t == round(PIN_CARD_S / DT) else NO_CARD
        call(J, w, G418, a, b, alliance[a], MINOR if t == each else MAJOR, card)


@njit
def _pins(J, Z, w, n, alliance, pose, vel, cmd, upright):
    holds = np.zeros((n, n))
    for a in range(n):
        for b in range(a):
            since = (J.clock[w] - J.touched[w, a, b]) * DT
            if alliance[a] == alliance[b] or since > REBOUND_S:
                continue
            if since > 0.1 and gap(Z, pose[a], pose[b]) > REBOUND_M:
                continue
            on_b, b_trapped = _hold(J, Z, w, n, a, b, alliance, pose, vel, cmd)
            on_a, a_trapped = _hold(J, Z, w, n, b, a, alliance, pose, vel, cmd)
            if on_a > 0.0 and on_b > 0.0:
                if a_trapped != b_trapped:
                    on_a, on_b = (on_a, 0.0) if a_trapped else (0.0, on_b)
                else:
                    on_b *= J.came[w, a, b]
                    on_a *= J.came[w, b, a]
            holds[a, b], holds[b, a] = on_b, on_a
    for a in range(n):
        for b in range(n):
            if alliance[a] == alliance[b]:
                continue
            if upright[b] <= TIPPED:
                J.pin[w, a, b], J.held[w, a, b] = 0, 0.0
                continue
            if holds[a, b] == 0.0 and J.pin[w, a, b] == 0 and J.held[w, a, b] == 0.0:
                continue
            pinned, stuck = False, False
            for c in range(n):
                pinned |= holds[c, a] > 0.0 and (J.pin[w, c, a] > 0 or upright[a] <= TIPPED)
                stuck |= holds[c, a] >= 1.0
            if pinned:
                J.pin[w, a, b], J.held[w, a, b] = 0, 0.0
            if pinned or stuck:
                continue
            _count_pin(J, Z, w, n, a, b, alliance, pose, holds[a, b], holds)


# --- closing off -------------------------------------------------------------------------------


@njit
def _in_the_way(J, w, i, pose):
    """Robot i stands about where it is, and no opponent holds it there."""
    x, y, _ = _net(J, w, i, pose, SECOND)
    return x * x + y * y < SHUT_MPS**2 and (J.clock[w] - J.shoved[w, i]) * DT > AGAIN_S


@njit
def _gates_shut(Z, n, a, alliance, pose, stands, side, kind):
    slim = 2.0 * min(Z.half[0], Z.half[1])
    first, second = -1, -1
    for g in range(2):
        x0, x1, y0, y1 = Z.gates[side, kind, g]
        found = -1
        for i in range(n):
            if alliance[i] != a or i == first or not stands[i]:
                continue
            x, y, yaw = pose[i]
            ax, ay = _reach(Z, yaw)
            if x + ax <= x0 or x - ax >= x1 or y + ay <= y0 or y - ay >= y1:
                continue
            if y - ay - y0 < slim and y1 - y - ay < slim:
                found = i
                break
        if found < 0:
            return -1, -1
        first, second = (found, -1) if g == 0 else (first, found)
    return first, second


@njit
def _tower_shut(Z, n, a, alliance, pose, stands):
    """No room for a robot in front of the other alliance's tower, because of two of `a`."""
    x, y, hx, hy = Z.towers[1 - a]
    way = -1.0 if x > Z.middle else 1.0
    room = min(Z.half[0], Z.half[1])
    front = x + way * hx
    first, second = -1, -1
    for i in range(n):
        ax, ay = _reach(Z, pose[i, 2])
        off = (pose[i, 0] - front) * way
        if (alliance[i] == a and stands[i] and off - ax < 2.0 * room and off + ax > 0.0
                and abs(pose[i, 1] - y) < hy + ay + room):  # fmt: skip
            first, second = (i, second) if first < 0 else (first, i)
    if second < 0:
        return -1, -1
    for k in range(13):
        at, free = y - hy + hy * k / 6.0, True
        for i in (first, second):
            free &= abs(pose[i, 1] - at) >= _reach(Z, pose[i, 2])[1] + room
        if free:
            return -1, -1
    return first, second


@njit
def _blocks(J, Z, w, n, alliance, pose):
    """G419, once every EVERY ticks."""
    stands = np.zeros(n, np.bool_)
    many = np.zeros(2, np.int64)
    for i in range(n):
        stands[i] = _in_the_way(J, w, i, pose)
        many[alliance[i]] += stands[i]
    for a in range(2):
        for what in range(5):
            t = J.shut[w, a, what]
            if many[a] < 2:
                first = -1
                if t == 0.0:
                    continue
            elif what < 4:
                first, second = _gates_shut(Z, n, a, alliance, pose, stands, what // 2, what % 2)
            else:
                first, second = _tower_shut(Z, n, a, alliance, pose, stands)
            seen = round(SHUT_S / DT)
            if first < 0:
                J.opened[w, a, what] += EVERY
                if t < seen:
                    J.shut[w, a, what] = max(t - 0.5 * EVERY, 0.0)
                elif J.opened[w, a, what] >= seen:
                    J.shut[w, a, what] = 0.0
                continue
            J.opened[w, a, what] = 0
            J.shut[w, a, what] = t = t + EVERY
            over = t - seen
            if over >= 0.0 and over % round(SHUT_AGAIN_S / DT) < EVERY:
                call(J, w, G419, first, second, a, MAJOR, NO_CARD)
                J.count[w, second, G419] += 1


# --- the hub's exits, the tower, the centre line -----------------------------------------------


@njit
def _at_exits(J, Z, w, i, pose):
    """Robot i stands where a hub lets its balls out."""
    x, y, _ = _net(J, w, i, pose, SECOND)
    if x * x + y * y >= HELD_MPS**2:
        return False
    ax, ay = _reach(Z, pose[i, 2])
    for h in range(2):
        hx, hy, a, b, way = Z.hubs[h]
        off = (pose[i, 0] - hx) * way - a
        if off > 0.0 and off - ax < FAR_M and abs(pose[i, 1] - hy) < b + ay:
            return True
    return False


@njit
def _catches(J, Z, w, alliance, pose, owner):
    """G408: balls taken in before they can have touched anything."""
    now = J.clock[w]
    if (now - J.out_last[w]) * DT > CAMP_S:
        return
    for ball in range(owner.shape[0]):
        i = owner[ball]
        if i < 0 or J.out[w, ball] == LONG_AGO:
            continue
        late = (now - J.out[w, ball]) * DT
        J.out[w, ball] = LONG_AGO
        if late > CAMP_S:
            continue
        camps = _at_exits(J, Z, w, i, pose)
        if late > CATCH_S and not camps:
            continue
        ended = (now - J.flow[w, i]) * DT > FLOW_ENDS_S
        J.flow[w, i] = now
        if (now - J.shoved[w, i]) * DT <= 2.0 * AGAIN_S:
            if _shoved_far(J, w, i, pose) and ended:
                c = J.shover[w, i]
                call(J, w, G210, c, i, alliance[c], MAJOR, NO_CARD)
            continue
        if camps and (ended or (now - J.flow_from[w, i]) * DT >= FLOW_S):
            J.flow_from[w, i] = now
            call(J, w, G408, i, -1, alliance[i], MAJOR, NO_CARD)
        elif ended:
            call(J, w, G408, i, -1, alliance[i], MINOR, NO_CARD)


@njit
def _at_towers(J, Z, w, n, alliance, pose, touch):
    """G420."""
    for b in range(n):
        x, y, hx, hy = Z.towers[alliance[b]]
        if abs(pose[b, 0] - x) > hx + 1.0 or abs(pose[b, 1] - y) > hy + 1.0:
            continue
        p = pose[b]
        if _boxes(p[0], p[1], p[2], Z.half[0], Z.half[1], x, y, 0.0, hx, hy) > NEAR_TOWER_M:
            continue
        for a in range(n):
            if not touch[a, b] or alliance[a] == alliance[b] or J.met[w, a, b] & TOWER_HIT:
                continue
            J.met[w, a, b] |= TOWER_HIT
            recent = (J.clock[w] - J.shoved[w, a]) * DT <= 2.0 * AGAIN_S
            if recent and _shoved_far(J, w, a, pose):
                c = J.shover[w, a]
                call(J, w, G210, c, a, alliance[c], MAJOR, NO_CARD)
            elif _forced(J, w, a, b, pose, NEAR_S):
                continue
            elif not J.tapped[w, a] or _came(J, w, a, b, pose, 25):
                J.tapped[w, a] = True
                call(J, w, G420, a, b, alliance[a], MAJOR, NO_CARD)


@njit
def _crossings(J, Z, w, n, alliance, pose, cmd, touch):
    """G403. Book.across is SHOVED_OVER for a robot that did not get there itself."""
    again = round(AGAIN_S / DT)
    for i in range(n):
        if not _is_across(Z, alliance[i], pose[i, 0], pose[i, 2]):
            J.across[w, i] = max(J.across[w, i] - 1, -1)
            continue
        way = 1.0 if alliance[i] == BLUE else -1.0
        if (J.across[w, i] < 0 and (J.clock[w] - J.shoved[w, i]) * DT <= 2.0 * AGAIN_S
                and J.shove_way[w, i, 0] * way > 0.2):  # fmt: skip
            J.across[w, i] = SHOVED_OVER
        if J.across[w, i] == SHOVED_OVER and cmd[i, 0] * way <= SHOVE_MPS:
            continue
        if J.across[w, i] < 0:
            call(J, w, G403, i, -1, alliance[i], MAJOR, NO_CARD)
        J.across[w, i] = again
        for j in range(n):
            if touch[i, j] and alliance[i] != alliance[j] and not J.met[w, i, j] & ACROSS_HIT:
                paid = J.met[w, i, j] & ACROSS_PAID
                J.met[w, i, j] |= ACROSS_HIT | ACROSS_PAID
                if not paid or _came(J, w, i, j, pose, 25):
                    call(J, w, G403, i, j, alliance[i], MAJOR, NO_CARD)


# --- the watch ----------------------------------------------------------------------------


@njit
def tick(J, Z, w, n, live, auto, elapsed, alliance, pose, vel, cmd, touch, arm, upright, owner):
    """One tick of world `w`, after the physics. `live`: the match runs and robots are enabled.
    pose (n, 3) x, y, yaw; vel (n, 2); cmd (n, 2) the field-relative velocity asked for;
    touch (n, n) robots in contact; arm (n) how far the arm is beyond the bumpers in m; upright (n)
    the z of the robot's up axis; owner (balls) the robot a ball is in, or -1. `J.calls` has the
    tick's calls, with those `launched` and `ejected` made since the caller set `J.calls_n` to 0."""
    if not Z.on:
        return
    J.clock[w] += 1
    now = J.clock[w]
    met = False
    for i in range(n):
        for j in range(i):
            if not touch[i, j]:
                if now % EVERY == 0 and not J.parted[w, i, j]:
                    far = math.hypot(pose[i, 0] - pose[j, 0], pose[i, 1] - pose[j, 1])
                    J.parted[w, i, j] = far > PIN_APART_M + Z.half[0] + Z.half[1]
                continue
            met = True
            since = (now - J.touched[w, i, j]) * DT
            for a, b in ((i, j), (j, i)):
                if since > AGAIN_S:
                    J.met[w, a, b] &= ACROSS_PAID
                if since > 0.1:
                    J.began[w, a, b] = now
                if since > PIN_S or J.parted[w, i, j]:
                    J.came[w, a, b] = _came(J, w, a, b, pose, SECOND)
                J.touched[w, a, b] = now
            J.parted[w, i, j] = False
    if live:
        if met:
            _shoves(J, Z, w, n, alliance, pose, vel, cmd, touch)
        if auto:
            _crossings(J, Z, w, n, alliance, pose, cmd, touch)
        for i in range(n):
            for j in range(n):
                _damage(J, Z, w, i, j, alliance, auto, pose, arm)
        _tips(J, Z, w, n, alliance, pose, vel, cmd, touch, upright)
        _pins(J, Z, w, n, alliance, pose, vel, cmd, upright)
        if now % EVERY == 0:
            _blocks(J, Z, w, n, alliance, pose)
        if met and elapsed >= TOWER_FROM_S:
            _at_towers(J, Z, w, n, alliance, pose, touch)
        _catches(J, Z, w, alliance, pose, owner)
    else:
        J.harm[w] = 0.0
    if now % EVERY == 1:
        s = (now // EVERY) % PAST
        for i in range(n):
            p = J.past[w, i, s]
            p[0], p[1], p[2] = pose[i, 0], pose[i, 1], pose[i, 2]
            p[3], p[4], p[5] = vel[i, 0], vel[i, 1], arm[i]
