"""How the other robots are driven, one 20 ms tick at a time.

`part` is the whole of it. It takes plain arrays by world and robot, so that a simulator of many
worlds can call it on its own; `crew.py` calls it on `core.sim`. A driver looks round a few times a
second, and what it decides then takes effect its reaction time later. Between looks it steers: it
knows its own robot now, the others as they were a reaction time ago. It never sees a jam, only
that nothing comes out, nor any plan of another robot. Everything in here is from the driver's own
alliance wall: x is the depth from it, y to the left.
"""

from __future__ import annotations

import math
from collections import namedtuple

import numpy as np

from pwrdrive.core.ballistics import G as GRAVITY
from pwrdrive.jit_cache import nb

from .field import CELL, FINE, GOAL, STEP, TIGHT
from .mind import DEFEND, DEFENDER, FEEDER, GO, GRAB, MEMORY, WAIT

njit = nb.njit(cache=True, error_model="numpy")

DT = 0.02
RED, BLUE = 0, 1
AUTO, TELEOP = 1, 2
HALF = 0.457  # m, half a robot
REACH = 0.58  # m from its centre to where its intake takes balls
ARM_AUTO, ARM_TOP = -1, 2  # `Command.arm`: as the intake asks, all the way up
BIN = 0.5  # m, cells balls are counted in
CLOSE = 1.2  # m between centres: they touch, or nearly
APART = 2.9  # m between centres a driver backs off to after a pin: 72 in between them, G418
PIN_WAIT = 4.5  # s it leaves the other alone from then on, 3 s of it that far away
RAM = 1.5  # m/s at most towards a robot close by
CENTRE_KEEP = 0.75  # m short of the centre line a ball for AUTO lies, G403
NEUTRAL = 1.45  # m beyond the hub's middle: over the bump
STOCK = 14  # balls on its side, away from the walls, at which a feeder comes home to shoot

# pose (w, n, 3), vel (w, n, 3) vx vy omega, z (w, n), held (w, n) balls inside; ball (w, b, 3),
# kind (w, b); alliance (w, n); tick, state, elapsed, dark (w,): the match, `dark` the alliance
# whose hub is off in SHIFT 1 or -1.
View = namedtuple("View", "pose vel z held ball kind alliance tick state elapsed dark")
# chassis (w, n, 3), intake, extake, shoot (w, n) bool, arm (w, n), aim (w, n, 2)
Command = namedtuple("Command", "chassis intake extake shoot arm aim")


@njit
def _random(Q, w, i):
    z = Q.rng[w, i] + np.uint64(0x9E3779B97F4A7C15)
    Q.rng[w, i] = z
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    z ^= z >> np.uint64(31)
    return float(z >> np.uint64(11)) * 2.0**-53


@njit
def _normal(Q, w, i):
    u, v = max(_random(Q, w, i), 1e-12), _random(Q, w, i)
    return math.sqrt(-2.0 * math.log(u)) * math.cos(2.0 * math.pi * v)


@njit
def _wrap(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


@njit
def _own(M, side, x, y):
    return (x, y) if side == BLUE else (M.length - x, M.width - y)


@njit
def _near(M, x, y):
    i = min(max(int(round(x / FINE)), 0), M.near.shape[0] - 1)
    j = min(max(int(round(y / FINE)), 0), M.near.shape[1] - 1)
    return M.near[i, j]


# --- the match ------------------------------------------------------------------------------


@njit
def _pays(M, dark, side, t):
    """Whether a ball that drops into the hub of `side` at `t` counts."""
    k = int((t - M.first) // M.shift)
    if t >= M.end + M.grace:
        return False
    if dark < 0 or k < 0 or k >= M.shifts or (dark == side) != (k % 2 == 0):
        return True
    return t - M.first - k * M.shift < M.grace


@njit
def _other(V, Q, w, i, j, k):
    """Entry k of robot j's movement as driver i has it."""
    back = min(int(Q.react[w, i] / DT), MEMORY - 1, max(Q.seen_at[w], 0))
    return Q.seen[w, (Q.seen_at[w] - back) % MEMORY, j, k]


@njit
def _place(M, V, Q, w, i, j, ahead):
    side = V.alliance[w, i]
    s = 1.0 if side == BLUE else -1.0
    x, y = _own(M, side, _other(V, Q, w, i, j, 0), _other(V, Q, w, i, j, 1))
    return x + ahead * s * _other(V, Q, w, i, j, 3), y + ahead * s * _other(V, Q, w, i, j, 4)


# --- ways -----------------------------------------------------------------------------------


@njit
def _clear(M, x, y, tx, ty, room):
    d = math.hypot(tx - x, ty - y)
    n = int(d / 0.15) + 1
    for k in range(1, n + 1):
        px, py = x + (tx - x) * k / n, y + (ty - y) * k / n
        if _near(M, px, py) < room:
            return False
    return True


@njit
def _disliked(M, way, x, y, tx, ty):
    """Whether the straight line goes over the kind of passage this driver avoids."""
    for k in range(M.passage.shape[0]):
        x0, y0, x1, y1, kind = M.passage[k]
        if (x - x0) * (tx - x0) < 0.0 or (x - x1) * (tx - x1) < 0.0:
            at = y + (ty - y) * (0.5 * (x0 + x1) - x) / (tx - x)
            if y0 - 0.2 < at < y1 + 0.2 and int(kind) != way:
                return True
    return False


@njit
def _toward(M, way, x, y, tx, ty):
    """The point to steer at on the way to (tx, ty)."""
    room = 0.56
    if _clear(M, x, y, tx, ty, min(room, _near(M, tx, ty) - 0.06)) and not _disliked(
        M, way, x, y, tx, ty
    ):
        return tx, ty
    ways = M.way[way, min(max(int(tx / GOAL), 0), M.way.shape[1] - 1),
                 min(max(int(ty / GOAL), 0), M.way.shape[2] - 1)]  # fmt: skip
    i = min(max(int(x / CELL), 0), ways.shape[0] - 1)
    j = min(max(int(y / CELL), 0), ways.shape[1] - 1)
    gx, gy = tx, ty
    for k in range(14):
        d = ways[i, j]
        if d < 0:
            return (gx, gy) if k else (tx, ty)
        i, j = i + STEP[d][0], j + STEP[d][1]
        px, py = (i + 0.5) * CELL, (j + 0.5) * CELL
        if k > 2 and not _clear(M, x, y, px, py, TIGHT):
            break
        gx, gy = px, py
    return gx, gy


@njit
def _passage(M, x, y, margin):
    """The passage a robot is in or about to be, -1 for none."""
    for k in range(M.passage.shape[0]):
        x0, y0, x1, y1, _ = M.passage[k]
        if x0 - margin < x < x1 + margin and y0 - 0.15 < y < y1 + 0.15:
            return k
    return -1


@njit
def _taken(M, V, Q, w, i, k, x, way):
    """0: passage k is free. 1: wait, somebody is still at the far end. 2: make room, for another
    robot is in it or comes the other way and goes first."""
    x0, y0, x1, y1, _ = M.passage[k]
    s, out = 1.0 if V.alliance[w, i] == BLUE else -1.0, 0
    for j in range(V.pose.shape[1]):
        ox, oy = _place(M, V, Q, w, i, j, 0.0)
        if j == i or not (x0 - 1.4 < ox < x1 + 1.4 and y0 - 0.5 < oy < y1 + 0.5):
            continue
        if (ox - x) * way > 0.0 and s * way * _other(V, Q, w, i, j, 3) < 0.8:
            within = x0 - 0.2 < ox < x1 + 0.2
            out = max(out, 2 if within or j < i else 1)
    return out


# --- balls ----------------------------------------------------------------------------------


@njit
def _count(M, V, w, side, piles):
    piles[:] = 0
    for b in range(V.kind.shape[1]):
        if V.kind[w, b] == M.lying and V.ball[w, b, 2] < 0.25:
            x, y = _own(M, side, V.ball[w, b, 0], V.ball[w, b, 1])
            i, j = int(x / BIN), int(y / BIN)
            if 0 <= i < piles.shape[0] and 0 <= j < piles.shape[1]:
                piles[i, j] += 1


@njit
def _stand(M, bx, by):
    """Where the centre of a robot goes for a ball there, and whether it can."""
    near = _near(M, bx, by)
    if near >= 0.62:
        return bx, by, True, False
    i = min(max(int(round(bx / FINE)), 0), M.near.shape[0] - 1)
    j = min(max(int(round(by / FINE)), 0), M.near.shape[1] - 1)
    out = REACH + 0.08 - near
    x, y = bx + out * M.off[i, j, 0], by + out * M.off[i, j, 1]
    return x, y, _near(M, x, y) > 0.52, True


@njit
def _pick(M, V, Q, w, i, x, y, yaw, x0, x1, y0, y1, piles):
    """The ball driver i goes for in that part of the field, -1 for none, and how many there are."""
    side, n = V.alliance[w, i], V.pose.shape[1]
    best, at, stock = 1e9, -1, 0
    for b in range(V.kind.shape[1]):
        if V.kind[w, b] != M.lying or V.ball[w, b, 2] > 0.25:
            continue
        bx, by = _own(M, side, V.ball[w, b, 0], V.ball[w, b, 1])
        if not (x0 < bx < x1 and y0 < by < y1):
            continue
        if b == Q.ban[w, i] and V.tick[w] < Q.ban_until[w, i]:
            continue
        if _passage(M, bx, by, 0.35) >= 0:
            continue
        sx, sy, ok, wall = _stand(M, bx, by)
        if not ok:
            continue
        stock += 1
        d = math.hypot(sx - x, sy - y)
        ahead = math.cos(math.atan2(by - y, bx - x) - yaw)
        pile = min(piles[int(bx / BIN), int(by / BIN)], 8)
        cost = d / 1.9 + 0.5 * (1.0 - ahead) + (1.6 if wall else 0.0) - 0.3 * pile
        if b == Q.ball[w, i]:
            cost -= 0.5
        cost += Q.misjudge[w, i] * _random(Q, w, i)
        if cost >= best:
            continue
        for j in range(n):
            if j != i:
                ox, oy = _place(M, V, Q, w, i, j, 0.4)
                if math.hypot(ox - bx, oy - by) < 1.3:
                    cost += 2.0
        if cost < best:
            best, at = cost, b
    return at, stock


# --- what to do next ------------------------------------------------------------------------


@njit
def _intend(Q, w, i, mode, x, y, ball):
    Q.next_mode[w, i], Q.next_ball[w, i] = mode, ball
    Q.next_goal[w, i, 0], Q.next_goal[w, i, 1] = x, y


@njit
def _fetch(M, V, Q, w, i, x, y, yaw, x0, x1, y0, y1, piles):
    side = V.alliance[w, i]
    b, stock = _pick(M, V, Q, w, i, x, y, yaw, x0, x1, y0, y1, piles)
    if b >= 0:
        bx, by = _own(M, side, V.ball[w, b, 0], V.ball[w, b, 1])
        _intend(Q, w, i, GRAB, bx, by, b)
    return stock


@njit
def _home(M, Q, w, i, y):
    """A place on its own side to shoot from, on the side of the hub it comes in by."""
    if abs(y - M.hub[1]) < 0.8:
        y = M.hub[1] + (0.8 if _random(Q, w, i) < 0.5 else -0.8)
    side = min(max(y - M.hub[1], -2.0), 2.0)
    _intend(Q, w, i, GO, M.zone - 1.15 - 0.5 * _random(Q, w, i), M.hub[1] + side, -1)


@njit
def _scout(V, Q, w, i):
    """The opponent a defender goes for next."""
    n, total = V.pose.shape[1], 0.0
    for again in range(2):
        at = _random(Q, w, i) * total
        for j in range(n):
            if V.alliance[w, j] != V.alliance[w, i]:
                worth = (1.0, 0.45, 0.1)[Q.role[w, j]]
                if again:
                    at -= worth
                    if at <= 0.0:
                        return j
                total += worth
    return -1


@njit
def _decide(M, V, Q, w, i, x, y, yaw, piles):
    side, now = V.alliance[w, i], V.elapsed[w]
    held, role, tick = V.held[w, i], Q.role[w, i], V.tick[w]
    dark, mid = V.dark[w], M.length / 2.0
    out = M.hub[0] + NEUTRAL
    low, high = 0.15, M.width - 0.15
    _count(M, V, w, side, piles)
    if V.state[w] == AUTO:
        start = Q.start[w, i]
        if held and (x < M.zone or held >= 3 or now > 15.0):
            if x > M.zone - 0.5:
                _home(M, Q, w, i, start)
            else:
                _intend(Q, w, i, WAIT, x, y, -1)
            return
        lane = 1.35
        if abs(start - M.hub[1]) < 1.0:  # its partners have the two bumps
            _fetch(M, V, Q, w, i, x, y, yaw, 0.0, M.zone - 0.1, low, high, piles)
            return
        if now < 14.5 or x > M.zone:
            _fetch(M, V, Q, w, i, x, y, yaw, out, mid - CENTRE_KEEP, start - lane, start + lane,
                   piles)  # fmt: skip
            if Q.next_ball[w, i] < 0 and held:
                _home(M, Q, w, i, start)
                return
        if Q.next_ball[w, i] < 0:
            _fetch(M, V, Q, w, i, x, y, yaw, 0.0, M.zone - 0.1, start - lane, start + lane, piles)
        return
    pays = _pays(M, dark, side, now + 1.5)
    soon = pays or _pays(M, dark, side, now + 6.0)
    if (
        role == DEFENDER
        and now < M.end - 4.0
        and _pays(M, dark, 1 - side, now + 2.0)
        and not (dark >= 0 and now > M.end - 30.0 and pays and Q.home_until[w, i] > tick)
    ):
        if Q.prey[w, i] < 0 or tick >= Q.prey_until[w, i]:
            Q.prey[w, i] = _scout(V, Q, w, i)
            Q.prey_until[w, i] = tick + int((14.0 + 14.0 * _random(Q, w, i)) / DT)
            if now > M.end - 30.0 and _random(Q, w, i) < 0.5:
                Q.home_until[w, i] = tick + int(12.0 / DT)
        if Q.prey[w, i] >= 0 and tick >= Q.shy_until[w, i]:
            _intend(Q, w, i, DEFEND, x, y, -1)
            return
    stays = role != FEEDER
    if role == FEEDER and soon:
        if tick >= Q.home_until[w, i]:
            stock = 0
            for a in range(2, int(M.zone / BIN)):
                for b in range(1, piles.shape[1] - 1):
                    stock += piles[a, b]
            if stock > STOCK or (now > M.end - 25.0 and stock > 8):
                Q.home_until[w, i] = tick + int((10.0 + 8.0 * _random(Q, w, i)) / DT)
        stays = tick < Q.home_until[w, i]
    if stays and soon:
        if x < M.zone + 0.3 and tick >= Q.away_until[w, i]:
            stock = _fetch(M, V, Q, w, i, x, y, yaw, 0.0, M.zone - 0.05, low, high, piles)
            if stock > 5 or (stock and now > M.end - 7.0):
                return
            if held and pays:
                _home(M, Q, w, i, y)
                return
        if held >= 3 or (held and now > M.end - 8.0):
            _home(M, Q, w, i, y)
            return
        _fetch(M, V, Q, w, i, x, y, yaw, out, mid + 0.6, low, high, piles)
        if x < out:
            Q.away_until[w, i] = tick + int(4.0 / DT)
        if held and Q.next_ball[w, i] < 0:
            _home(M, Q, w, i, y)
        return
    _fetch(M, V, Q, w, i, x, y, yaw, out, mid + 2.0, low, high, piles)


@njit
def _look(M, V, Q, w, i, x, y, yaw, piles):
    tick = V.tick[w]
    _intend(Q, w, i, WAIT, x, y, -1)
    _decide(M, V, Q, w, i, x, y, yaw, piles)
    lag = Q.react[w, i] * (0.8 + 0.4 * _random(Q, w, i))
    fresh = Q.next_ball[w, i] != Q.ball[w, i] or Q.next_mode[w, i] != Q.mode[w, i]
    if fresh and V.state[w] != AUTO and _random(Q, w, i) < Q.dither[w, i]:
        lag += Q.pause[w, i] * _random(Q, w, i)
    Q.due[w, i] = tick + max(int(lag / DT), 1)
    Q.look[w, i] = Q.due[w, i] + int(Q.look_s[w, i] * (0.7 + 0.6 * _random(Q, w, i)) / DT)


# --- the turret -----------------------------------------------------------------------------


@njit
def _hub_aim(M, V, Q, w, i, x, y, yaw, vx, vy):
    """The point on the floor beyond the hub where a ball meant for it would land, off by what the
    driver is off, and how long the ball flies. The simulator takes no other aim that can miss."""
    c, s = math.cos(yaw), math.sin(yaw)
    px, py = x + c * M.launch[0] - s * M.launch[1], y + s * M.launch[0] + c * M.launch[1]
    muzzle = V.z[w, i] + M.launch[2]
    rise = max(M.rise - muzzle, 0.1)
    far = math.hypot(M.hub[0] - px, M.hub[1] - py)
    off = Q.aim[w, i] * (0.55 + 0.17 * far)
    hx, hy = M.hub[0] + off * Q.err[w, i, 0], M.hub[1] + off * Q.err[w, i, 1]
    t = 0.8
    for _ in range(4):
        dx, dy = hx - vx * t - px, hy - vy * t - py
        gone = max(math.hypot(dx, dy), 1e-6)
        d = max(gone - M.muzzle_r, 1.7)
        k = (d * M.tan - rise) / (d * d)
        across = math.sqrt(GRAVITY / (2.0 * k))
        t = d / across
    land = (M.tan + math.sqrt(M.tan * M.tan + 4.0 * k * (muzzle - M.ball_r))) / (2.0 * k)
    long = land + M.muzzle_r
    u = land / across
    return px + dx / gone * long + vx * u, py + dy / gone * long + vy * u, t, far


@njit
def _pass_aim(M, Q, w, i, x, y):
    """Where a pass goes: past the hub, on the nearer side of it that is open."""
    first = 1.0 if y > M.hub[1] else -1.0
    for s in (first, -first):
        tx, ty = 2.7, M.hub[1] + 2.3 * s
        n, ok = 16, True
        for k in range(n + 1):
            px, py = x + (tx - x) * k / n, y + (ty - y) * k / n
            for hx in (M.hub[0], M.length - M.hub[0]):
                ok &= abs(px - hx) > 1.35 or abs(py - M.hub[1]) > 1.35
        if ok:
            d = math.hypot(tx - x, ty - y)
            a = math.atan2(ty - y, tx - x) + 0.09 * Q.throw[w, i] * Q.err[w, i, 1]
            least = max((x - M.zone + 0.2) / max(-math.cos(a), 0.3), 2.2)
            d = min(max(d + 0.7 * Q.throw[w, i] * Q.err[w, i, 0], least), d + 1.2)
            tx, ty = x + d * math.cos(a), y + d * math.sin(a)
            ty = min(max(ty, 0.7), M.width - 0.7)
            return tx, ty, abs(ty - M.hub[1]) > 1.2
    return M.hub[0], M.hub[1], False


@njit
def _shoot(M, V, Q, C, w, i, x, y, yaw, vx, vy):
    side, held = V.alliance[w, i], V.held[w, i]
    if held < Q.was_held[w, i]:
        Q.err[w, i, 0], Q.err[w, i, 1] = _normal(Q, w, i), _normal(Q, w, i)
        Q.dry[w, i] = 0
    if held != Q.was_held[w, i]:
        Q.balk[w, i] = 0
    Q.was_held[w, i] = held
    reach = HALF * (abs(math.cos(yaw)) + abs(math.sin(yaw)))
    speed = math.hypot(vx, vy)
    ax, ay, flight, far = _hub_aim(M, V, Q, w, i, x, y, yaw, vx, vy)
    ready = False
    if x + 0.3 * reach < M.zone:
        ready = far > 1.75 and speed < Q.moving_shot[w, i] + 0.25
        ready &= _pays(M, V.dark[w], side, V.elapsed[w] + flight)
        ready &= _passage(M, x, y, 0.2) < 0
    elif x - reach > M.zone + 0.15 and V.state[w] == TELEOP:
        ax, ay, ready = _pass_aim(M, Q, w, i, x, y)
        carries = Q.role[w, i] != FEEDER and _pays(M, V.dark[w], side, V.elapsed[w] + 4.0)
        ready &= not (carries or Q.home_until[w, i] > V.tick[w])
        ready &= x < M.length - M.hub[0] - 1.2 and abs(V.vel[w, i, 2]) < 1.5
    Q.can[w, i] = Q.can[w, i] + 1 if ready and held else 0
    shoot = Q.can[w, i] * DT > Q.react[w, i]
    if shoot and Q.unclog[w, i] == 0:
        Q.dry[w, i] += 1
        if Q.dry[w, i] * DT > Q.unclog_s[w, i]:
            Q.unclog[w, i], Q.dry[w, i] = 45, 0
    if 0 < held < 3 and Q.mode[w, i] == GRAB:
        gx, gy = Q.goal[w, i, 0] - x, Q.goal[w, i, 1] - y
        ahead = gx * math.cos(yaw) + gy * math.sin(yaw)
        Q.balk[w, i] += 0.4 < ahead < 0.72 and abs(gy * math.cos(yaw) - gx * math.sin(yaw)) < 0.35
        if Q.balk[w, i] * DT > 0.25 * Q.unclog_s[w, i]:
            Q.unclog[w, i], Q.balk[w, i] = 45, 0
    if Q.unclog[w, i] > 0:
        Q.unclog[w, i] -= 1
        if held == 0:
            Q.unclog[w, i] = 0
        C.extake[w, i], shoot = held > 0, False
    C.shoot[w, i] = shoot
    C.aim[w, i, 0], C.aim[w, i, 1] = _own(M, side, ax, ay)
    return ready


# --- the sticks -----------------------------------------------------------------------------


@njit
def _dodge(M, V, Q, w, i, x, y, a, v, through):
    """The heading nearest to `a` that keeps clear of the others, and how fast to go there."""
    n, mine = V.pose.shape[1], V.alliance[w, i]
    s = 1.0 if mine == BLUE else -1.0
    best, turn, pace = 1e9, 0.0, 1.0
    px, py, qx, qy = np.empty(n), np.empty(n), np.empty(n), np.empty(n)
    m = 0
    for j in range(n):
        if j in (i, through):
            continue
        ox, oy = _place(M, V, Q, w, i, j, Q.react[w, i])
        if math.hypot(ox - x, oy - y) < 4.0:
            px[m], py[m] = ox, oy
            qx[m] = s * _other(V, Q, w, i, j, 3)
            qy[m] = s * _other(V, Q, w, i, j, 4)
            m += 1
    if m == 0:
        Q.swerve[w, i] *= 0.9
        return a, v
    for k in range(9):
        off = (0.0, -0.4, 0.4, -0.8, 0.8, -1.25, 1.25, -1.9, 1.9)[k]
        for p in range(2):
            u = v if p == 0 else 0.35 * v
            cx, cy = u * math.cos(a + off), u * math.sin(a + off)
            cost = 1.1 * abs(off) + 0.35 * abs(off - Q.swerve[w, i]) + (0.9 if p else 0.0)
            cost += 0.03 if off > 0.0 else 0.0
            for t in (0.25, 0.6):
                if _near(M, x + cx * t, y + cy * t) < TIGHT:
                    cost += 3.0
            for j in range(m):
                rx, ry, ux, uy = px[j] - x, py[j] - y, qx[j] - cx, qy[j] - cy
                uu = ux * ux + uy * uy
                t = min(max(-(rx * ux + ry * uy) / max(uu, 1e-6), 0.0), 1.3)
                gap = math.hypot(rx + ux * t, ry + uy * t)
                now = math.hypot(rx, ry)
                if gap < Q.room[w, i] and gap < now - 0.02:
                    cost += (3.0 - 1.3 * t) * (Q.room[w, i] - gap) / 0.5
            if cost < best:
                best, turn, pace = cost, off, u
    Q.swerve[w, i] = turn
    return a + turn, pace


@njit
def _defend(M, V, Q, w, i, x, y):
    """Where a defender stands: between its man and that robot's hub."""
    j = Q.prey[w, i]
    px, py = _place(M, V, Q, w, i, j, Q.react[w, i] + 0.25)
    hx, hy = M.length - M.hub[0] + 1.6, M.hub[1]
    if px > M.length - M.zone - 0.4:
        hx = M.length - M.hub[0]
    d = max(math.hypot(hx - px, hy - py), 1e-6)
    yaw = _other(V, Q, w, i, j, 2) + (0.0 if V.alliance[w, i] == BLUE else math.pi)
    front = ((hx - px) * math.cos(yaw) + (hy - py) * math.sin(yaw)) / d
    gap = min(1.7 if front > 0.4 else 1.05, 0.6 * d)  # clear of its intake: a broken one is G416
    gx, gy = px + gap * (hx - px) / d, py + gap * (hy - py) / d
    if _near(M, gx, gy) < 0.6:
        gx, gy = px, py
    if V.elapsed[w] > M.end - 31.0:
        gx = min(gx, M.length - 3.7)  # nobody is touched at its tower, G420
    return gx, gy, px, py


@njit
def _steer(M, V, Q, C, w, i, x, y, yaw, vx, vy, busy):
    tick, mode, auto = V.tick[w], Q.mode[w, i], V.state[w] == AUTO
    side, n = V.alliance[w, i], V.pose.shape[1]
    top, accel, held = Q.top[w, i], Q.accel[w, i], V.held[w, i]
    gx, gy, face, through, end = Q.goal[w, i, 0], Q.goal[w, i, 1], np.nan, -1, 0.0
    wall = False
    if mode == GRAB:
        bx, by = gx, gy
        gx, gy, _, wall = _stand(M, bx, by)
        far = math.hypot(bx - x, by - y)
        face = math.atan2(by - y, bx - x)
        end = 0.15 if wall else Q.grab[w, i]
        if not wall and far > 1e-6:
            gx, gy = bx + 0.3 * (bx - x) / far, by + 0.3 * (by - y) / far
    elif mode == DEFEND:
        gx, gy, px, py = _defend(M, V, Q, w, i, x, y)
        through = Q.prey[w, i]
        face = math.atan2(y - py, x - px)
        end = 0.5
    d = math.hypot(gx - x, gy - y)
    v = min(top, math.sqrt(2.0 * 0.6 * accel * max(d - 0.05, 0.0)) + end)
    if mode == WAIT or (mode == GO and d < 0.12):
        v = 0.0
    if mode == GRAB and math.hypot(Q.goal[w, i, 0] - x, Q.goal[w, i, 1] - y) < 1.0:
        v = min(v, Q.grab[w, i] if held < 3 else 0.4)
    if mode != DEFEND and held and x < M.zone and busy:
        v = min(v, max(Q.moving_shot[w, i], 0.35 if mode == GRAB else 0.0))
    tx, ty = _toward(M, Q.way[w, i], x, y, gx, gy)
    a = math.atan2(ty - y, tx - x)
    Q.wobble[w, i] += (
        DT / 0.8 * (-Q.wobble[w, i] + Q.wander[w, i] * math.sqrt(2.0 * 0.8 / DT) * _normal(Q, w, i))
    )
    inside = _passage(M, x, y, 0.0) >= 0
    if tick % 20 == 0:
        Q.gave[w, i] = max(Q.gave[w, i] - 2, 0)
    k = _passage(M, x + 0.3 * vx, y + 0.3 * vy, 0.9)
    if k >= 0 and (tx - x) * (0.5 * (M.passage[k, 0] + M.passage[k, 2]) - x) < 0 and not inside:
        k = -1
    if k >= 0 and mode != WAIT:
        x0, y0, x1, y1, kind = M.passage[k]
        v = min(v, 2.6 if kind == 0.0 else 2.0)
        face = 0.0 if abs(_wrap(yaw)) < math.pi / 2.0 else math.pi
        if kind == 1.0:
            aside = 0.5 * (y0 + y1) - y
            a = math.atan2(3.0 * aside, 1.0 if tx > x else -1.0)
            if not inside and (abs(_wrap(face - yaw)) > 0.2 or abs(aside) > 0.15):
                a = math.atan2(aside, 0.12 if tx > x else -0.12)
                v = min(v, 0.4 + 2.0 * abs(aside))
    elif not auto:
        a += Q.wobble[w, i]
    near_by = _passage(M, x, y, 1.6)
    if near_by >= 0 and not inside and mode != WAIT and Q.gave[w, i] * DT < 6.0:
        middle = 0.5 * (M.passage[near_by, 0] + M.passage[near_by, 2])
        if (tx - x) * (middle - x) > 0.0 and abs(tx - x) > 0.3:
            way = 1.0 if tx > x else -1.0
            taken = _taken(M, V, Q, w, i, near_by, x, way)
            if taken:
                Q.gave[w, i] += 1
                if Q.gave[w, i] == 100:
                    Q.way[w, i], Q.look[w, i] = 1 - Q.way[w, i], tick
                room = abs(middle - x) - (2.4 if taken == 2 else 1.5)
                a, v = (0.0 if (way > 0.0) == (room > 0.0) else math.pi), min(1.2, 2.0 * abs(room))
    if v > 0.05 and not auto and not inside:
        a, v = _dodge(M, V, Q, w, i, x, y, a, v, through)
    if math.isnan(face) and v > 0.5:
        face = a
    turn = 0.0 if math.isnan(face) else _wrap(face - yaw)
    if mode == GRAB and k < 0:
        near = math.hypot(Q.goal[w, i, 0] - x, Q.goal[w, i, 1] - y)
        if near < 1.4:
            v *= max(math.cos(turn), 0.0) ** 2
    cx, cy = v * math.cos(a), v * math.sin(a)
    if tick < Q.free_until[w, i]:
        cx, cy, turn = Q.free[w, i, 0], Q.free[w, i, 1], 0.4
    pins = False
    for j in range(n):
        if j == i:
            continue
        ox, oy = _place(M, V, Q, w, i, j, 0.0)
        dx, dy = ox - x, oy - y
        far = max(math.hypot(dx, dy), 1e-6)
        s = 1.0 if side == BLUE else -1.0
        away = s * (dx * _other(V, Q, w, i, j, 3) + dy * _other(V, Q, w, i, j, 4)) / far
        most, off = RAM + max(away, 0.0), 1.2
        if V.alliance[w, j] != side:
            yaw_j = _other(V, Q, w, i, j, 2) + (0.0 if side == BLUE else math.pi)
            if -(dx * math.cos(yaw_j) + dy * math.sin(yaw_j)) / far > 0.5:
                most, off = max(0.4 + away, -0.8), 1.45
            if ox > M.length - 2.3 and V.elapsed[w] > M.end - 31.0:
                most = 0.0  # it may be at its tower, G420
        most += math.sqrt(0.8 * accel * max(far - off, 0.0))
        if j == Q.shy_of[w, i] and tick < Q.shy_until[w, i] and far < APART:
            most = -1.6
        to = (cx * dx + cy * dy) / far
        if to > most:
            cx, cy = cx - (to - most) * dx / far, cy - (to - most) * dy / far
        slow = _other(V, Q, w, i, j, 3) ** 2 + _other(V, Q, w, i, j, 4) ** 2 < 1.0
        leans = slow and (to > 0.25 or mode == DEFEND)
        if far < CLOSE and V.alliance[w, j] != side and leans:
            Q.contact[w, i] += 1
            pins = True
            if Q.contact[w, i] * DT > Q.hold[w, i]:
                Q.contact[w, i] = 0
                Q.shy_of[w, i], Q.shy_until[w, i] = j, tick + int(PIN_WAIT / DT)
                Q.look[w, i] = tick
    if _near(M, x, y) < 0.6 and _passage(M, x, y, 0.35) < 0 and tick >= Q.free_until[w, i]:
        gi = min(max(int(round(x / FINE)), 0), M.near.shape[0] - 1)
        gj = min(max(int(round(y / FINE)), 0), M.near.shape[1] - 1)
        into = -(cx * M.off[gi, gj, 0] + cy * M.off[gi, gj, 1]) - 0.3
        if into > 0.0:
            cx, cy = cx + into * M.off[gi, gj, 0], cy + into * M.off[gi, gj, 1]
    on = _passage(M, x, y, 0.1)
    if on >= 0 and M.passage[on, 4] == 0.0 and tick >= Q.free_until[w, i]:
        # A robot that stops on the crest may hang there, its wheels off the slopes.
        ahead = vx if abs(vx) > 0.3 else cx if abs(cx) > 0.3 else x - M.hub[0]
        cx = math.copysign(max(2.3, cx * math.copysign(1.0, ahead)), ahead)
        cy = min(max(cy, -0.6), 0.6)
    if not pins and tick % 4 == 0:
        Q.contact[w, i] = max(Q.contact[w, i] - 1, 0)
    step = accel * DT
    dx, dy = cx - Q.cmd[w, i, 0], cy - Q.cmd[w, i, 1]
    if cx * cx + cy * cy < Q.cmd[w, i, 0] ** 2 + Q.cmd[w, i, 1] ** 2:
        step *= 1.4
    far = math.hypot(dx, dy)
    if far > step:
        dx, dy = dx * step / far, dy * step / far
    Q.cmd[w, i, 0] += dx
    Q.cmd[w, i, 1] += dy
    fast = 2.5 + 3.5 * Q.skill[w, i]
    spin = min(max(4.5 * turn, -fast), fast)
    Q.cmd[w, i, 2] += min(max(spin - Q.cmd[w, i, 2], -30.0 * DT), 30.0 * DT)
    _unstick(M, V, Q, w, i, a, vx, vy, k, inside)
    s = 1.0 if side == BLUE else -1.0
    C.chassis[w, i, 0], C.chassis[w, i, 1] = s * Q.cmd[w, i, 0], s * Q.cmd[w, i, 1]
    C.chassis[w, i, 2] = Q.cmd[w, i, 2]
    k = _passage(M, x, y, 0.0) if inside else k
    over = k >= 0 and M.passage[k, 4] == 0.0
    C.intake[w, i] = mode == GRAB and held < 3 and not over and not C.extake[w, i]
    if over and inside and (Q.stuck[w, i] > 20 or Q.beached[w, i] > 0):
        Q.beached[w, i] = Q.beached[w, i] + 1 if math.hypot(vx, vy) < 0.4 else 0
        if Q.beached[w, i] % 80 < 40:  # it rocks itself off the crest with its arm
            C.arm[w, i] = ARM_TOP
        else:
            C.intake[w, i] = True
    else:
        Q.beached[w, i] = 0


@njit
def _unstick(M, V, Q, w, i, a, vx, vy, k, inside):
    """No headway for a while: back out some other way and leave that ball."""
    tick = V.tick[w]
    asks = math.hypot(Q.cmd[w, i, 0], Q.cmd[w, i, 1])
    slow = asks > 0.3 and math.hypot(vx, vy) < 0.15 + 0.12 * asks
    Q.stuck[w, i] = Q.stuck[w, i] + 1 if slow and tick >= Q.free_until[w, i] else 0
    if Q.stuck[w, i] * DT <= (0.9 if Q.beached[w, i] else Q.patience[w, i]):
        return
    Q.stuck[w, i] = 0
    Q.free_until[w, i] = tick + int((0.4 + 0.6 * _random(Q, w, i)) / DT)
    b = a + math.pi + 2.0 * (_random(Q, w, i) - 0.5)
    if inside:
        b = a + math.pi + 0.3 * (_random(Q, w, i) - 0.5)
    Q.free[w, i, 0], Q.free[w, i, 1] = 1.5 * math.cos(b), 1.5 * math.sin(b)
    Q.ban[w, i], Q.ban_until[w, i] = Q.ball[w, i], tick + int(6.0 / DT)
    Q.look[w, i] = Q.free_until[w, i]
    if _random(Q, w, i) < 0.4:
        Q.way[w, i] = 1 - Q.way[w, i]


@njit
def _one(M, V, Q, C, w, i, piles):
    side, tick = V.alliance[w, i], V.tick[w]
    s = 1.0 if side == BLUE else -1.0
    x, y = _own(M, side, V.pose[w, i, 0], V.pose[w, i, 1])
    yaw = _wrap(V.pose[w, i, 2] + (0.0 if side == BLUE else math.pi))
    vx, vy = s * V.vel[w, i, 0], s * V.vel[w, i, 1]
    if Q.start[w, i] == 0.0:
        Q.start[w, i] = y
        Q.look[w, i] = tick + int(_random(Q, w, i) * Q.react[w, i] / DT)
    if tick >= Q.due[w, i] > 0:
        Q.due[w, i] = 0
        Q.mode[w, i], Q.ball[w, i] = Q.next_mode[w, i], Q.next_ball[w, i]
        Q.goal[w, i, 0], Q.goal[w, i, 1] = Q.next_goal[w, i, 0], Q.next_goal[w, i, 1]
    b = Q.ball[w, i]
    if Q.mode[w, i] == GRAB and b >= 0:
        bx, by = _own(M, side, V.ball[w, b, 0], V.ball[w, b, 1])
        gone = V.kind[w, b] != M.lying
        if not gone:
            Q.goal[w, i, 0], Q.goal[w, i, 1] = bx, by
        if (gone or V.held[w, i] >= 3) and Q.due[w, i] == 0:
            Q.look[w, i] = tick
    elif Q.mode[w, i] == GO and Q.due[w, i] == 0 and V.held[w, i] == 0:
        Q.look[w, i] = min(Q.look[w, i], tick)
    if tick >= Q.look[w, i] and Q.due[w, i] == 0:
        _look(M, V, Q, w, i, x, y, yaw, piles)
    ready = _shoot(M, V, Q, C, w, i, x, y, yaw, vx, vy)
    _steer(M, V, Q, C, w, i, x, y, yaw, vx, vy, ready)


@nb.njit(cache=True, nogil=True, error_model="numpy")
def part(first, every, M, V, Q, C, who):
    """The commands of the robots `who` (w, n) in every `every`th world from `first` on."""
    piles = np.zeros((int(M.length / BIN) + 1, int(M.width / BIN) + 1), np.int64)
    for w in range(first, V.pose.shape[0], every):
        at = Q.seen_at[w] + 1
        Q.seen_at[w] = at
        for i in range(V.pose.shape[1]):
            for k in range(3):
                Q.seen[w, at % MEMORY, i, k] = V.pose[w, i, k]
                Q.seen[w, at % MEMORY, i, 3 + k] = V.vel[w, i, k]
        for i in range(V.pose.shape[1]):
            if not who[w, i]:
                continue
            C.chassis[w, i, :] = 0.0
            C.intake[w, i] = C.extake[w, i] = C.shoot[w, i] = False
            C.arm[w, i] = ARM_AUTO
            C.aim[w, i, :] = np.nan
            if V.state[w] == AUTO or V.state[w] == TELEOP:
                _one(M, V, Q, C, w, i, piles)
