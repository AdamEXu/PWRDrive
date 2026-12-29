"""The interface between the strategist and the learned driver, over `sim2d.match` worlds.

Each world has one arena `WORLD` record per alliance, in that alliance's own frame: its wall at
x = 0, as the driver's own robot always had it in training. Red's frame is the field turned by half
a turn. The arena's own code fills in tracks, routes and observations from these records, so there
is no second definition of what the driver sees.
"""

from __future__ import annotations

import math
from collections import namedtuple

import numpy as np

from pwrdrive.core.passing import (
    HUB_KEEP,
    INSIDE,
    LANDS,
    MUZZLE,
    SHORTEST,
    keep_in,
)
from pwrdrive.core.shooting import CROSSING_S
from pwrdrive.fuel_map import fast
from pwrdrive.learned_driving import arena_kernel as ak
from pwrdrive.learned_driving import pose_error as pe
from pwrdrive.learned_driving.config import TICK
from pwrdrive.learned_driving.contact import CONTACT, MAX_CONTACTS
from pwrdrive.learned_driving.field import OUR_HALF
from pwrdrive.learned_driving.geometry import (
    keepout_gap,
    line_free,
    njit,
    route,
    route_table,
    wrap,
)
from pwrdrive.learned_driving.kernel import OBS_LIMITS, OBS_POS, OBS_PREV, TARGET_SCALE, VEL_SCALE
from pwrdrive.learned_driving.shield import HISTORY, shield_one
from pwrdrive.learned_driving.sweeps import CELLS_X, CELLS_Y, GOAL_ROOM, REACHED
from pwrdrive.others.drive import part
from pwrdrive.sim2d import match_drivers as md
from pwrdrive.sim2d import match_game as mg
from pwrdrive.sim2d import match_others as mo
from pwrdrive.sim2d import match_physics as mp
from pwrdrive.sim2d import physics as ph

from . import heat, sight, steer, tracks
from .steer import set_goal

CELLS = CELLS_X * CELLS_Y
DOWN, UP = 0, 2  # the arm
CLOSED, HUB, LOB = 0, 1, 2
LOBS = 5
ASIDE = LOBS - 1
FUELS = LOB + LOBS
CAPS = (1.0, 1.8, 3.0)
DECISION = 4  # ticks
PERIOD = 24
MIN_SWEEP = 1.5  # m, nearer than this the driver brakes for its goal
HERE = 0.5  # m, a cell this near means stand here
INTAKE_ROOM = 0.20  # m from bumper to wall, for the lowered intake to take what rests there
CLEAR_ROOM = 0.25  # with which it stays off the wall
AT_WALL = 0.35  # m from a wall within which fuel is seen where some of it rests at the wall
ROLLED = 0.3  # m
PUSH = 1.0  # m past MIN_SWEEP a near goal is looked for
OUTSIDE = 1.1  # m from the hub's face to the lobs on its neutral side
EARLY_S, LATE_S = 0.2, 0.4  # around the time a ball taken in now is launched
HARD = 2.0  # m/s
# m/s, a hard hit on the lowered intake. The damage model of both simulators counts nothing slower,
# and nineteen in twenty of its touches of walls are slower.
INTAKE_HARD = 1.2
SLOW_TOUCH = 0.3  # m/s, slower ones are nobody's fault
STALLED = 0.15  # m/s
NEAR_FOE = 1.5  # m
APART_S = 0.5
DULL = (0.06, 1.0 / 60.0)  # ASSUMED: a ball slows the wheels by 5.6 to 13.8% (2026-10-14)
STOW_S = 1.0  # past the time a ball takes through the robot: then none is thought to be in it

Brain = namedtuple(
    "Brain",
    "learns drives fuels told goal stop first moved anchor since due lit fuel cap last home open "
    "held act state kind face ball lay there sent "
    "near nose slow room wait opens out ago frees jam asked "
    "bumps mix over shut since_over bump start want idle "
    "felt jolt touch dull",
)
# `idle`: ticks since its intake was last open or it felt a ball leave. `felt`: how
# often it did, `jolt`: whether in this tick, `dull`: the share it misses and those a second that
# are none.
Stats = namedtuple(
    "Stats",
    "taken hub scored wasted missed illegal passed bumped rammed walled crashed stalled enabled "
    "given drew broke scraped rams bumps leant scrapes crashes leans aboard most "
    "struck strikes struck_mms struck_top strike_cost had touched shoved struck_at struck_v",
)
UNCOUNTED = (
    "had",
    "touched",
    "shoved",
    "struck_at",
    "struck_v",
)  # the state the counts above are made from
# `given`: points its penalties gave the opponents, `drew`: those of penalties against it,
# `scraped`: touches of walls and structures as the simulator has them, half a second apart.
# `rams`, `bumps`: hard hits and touches of robots that it brought more of the speed to, `leant`:
# ticks against a structure, `aboard`: balls in it, added up over the ticks, and the `most` of them.
# `scrapes`, `crashes`, `leans`: `scraped`, `crashed` and `leant` without those it was pushed into,
# `shoved`: ticks for which it still counts as pushed.
# `struck`, `strikes`: hard hits on its intake, and those of its own fault, `struck_mms`,
# `struck_top`: the speeds of the former in mm/s, added up and the highest, `strike_cost`:
# thousandths of (speed / `INTAKE_HARD`)^2 of the latter. Hits within half a second are one, with
# the highest speed.
# `walled` is by the arena's outlines, whose walls stand 0.05 m further out, and misses most.
# In an alliance's own frame. `line`: depth of its zone; `hubs`, `roofs`: rectangles; `kinds`: the
# robot in the arena's table with its intake down, half way and up; `spots`, `ok`: `cell_spots`;
# `aims`: a robot sent to a cell with its intake open goes for the fuel in it;
# `gun`: `passing.Gun`; `clear`: `CLEAR_ROOM` is kept to walls.
Rule = namedtuple(
    "Rule",
    "length width line half hubs roofs lobs way gap far close kinds spots ok aims gun clear",
)


@njit
def _turned(a, F, x, y):
    return (F.length - x, F.width - y) if a == mg.RED else (x, y)


@njit
def copy_poses(v, S, F, w, a):
    s = -1.0 if a == mg.RED else 1.0
    for i in range(v.n):
        x, y, yaw = S.pose[w, i]
        v.x[i], v.y[i] = _turned(a, F, x, y)
        v.yaw[i] = wrap(yaw + math.pi) if a == mg.RED else wrap(yaw)
        v.vx[i], v.vy[i], v.w[i] = s * S.vel[w, i, 0], s * S.vel[w, i, 1], S.vel[w, i, 2]


# --- goals ------------------------------------------------------------------------------


@njit
def centre(F, cell):
    i, j = cell // CELLS_Y, cell % CELLS_Y
    return (i + 0.5) * F.length / CELLS_X, (j + 0.5) * F.width / CELLS_Y


@njit
def cell_of(F, x, y):
    i = min(max(int(x * CELLS_X / F.length), 0), CELLS_X - 1)
    j = min(max(int(y * CELLS_Y / F.width), 0), CELLS_Y - 1)
    return i * CELLS_Y + j


@njit
def _room_ahead(F, x, y, face):
    """From the bumper of a robot that looks along an axis of the field to what its intake faces."""
    c, s = math.cos(face), math.sin(face)
    room = 1e9
    for k in range(F.bound.shape[0]):
        nx, ny = F.bound[k, 0], F.bound[k, 1]
        if nx * c + ny * s > 0.5:
            room = min(room, F.bound[k, 2] - nx * x - ny * y)
    for o in range(F.poly_n.shape[0]):
        near, left, right = 1e9, -1e9, 1e9
        for k in range(F.poly_n[o]):
            dx, dy = F.poly_v[o, k, 0] - x, F.poly_v[o, k, 1] - y
            side = dy * c - dx * s
            near, left, right = min(near, dx * c + dy * s), max(left, side), min(right, side)
        if near > 0.0 and right < steer.NOSE_SIDE + steer.NOSE_R > -left:
            room = min(room, near)
    return room - OUR_HALF


@njit
def _back(F, half, spot):
    """Moves a place at a wall back from it until the lowered intake has room."""
    x, y, face = spot
    back = max(CLEAR_ROOM - _room_ahead(F, x, y, face), 0.0)
    x, y = x - back * math.cos(face), y - back * math.sin(face)
    if keepout_gap(F, x, y, 0.0, half) >= GOAL_ROOM - 1e-9:
        spot[0], spot[1] = x, y


@njit
def cell_spots(F, half, walls, clear=True):
    """(CELLS, 3) and which cells may be chosen: where a robot sent to each cell goes, its centre
    if there is room. With `walls` a cell whose centre is too near a wall has a place inside it
    from which the lowered intake reaches the wall, and the way to face there; NaN elsewhere."""
    spots, ok = np.full((CELLS, 3), np.nan), np.zeros(CELLS, np.bool_)
    for c in range(CELLS):
        cx, cy = centre(F, c)
        spots[c, 0], spots[c, 1] = cx, cy
        ok[c] = keepout_gap(F, cx, cy, 0.0, half) >= GOAL_ROOM
        if ok[c] or not walls:
            continue
        for room in (INTAKE_ROOM, GOAL_ROOM):
            best = 1e9
            for a in range(-12, 13):
                for b in range(-12, 13):
                    x = cx + a / 25.0 * F.length / CELLS_X
                    y = cy + b / 25.0 * F.width / CELLS_Y
                    d = math.hypot(x - cx, y - cy)
                    if d < best and keepout_gap(F, x, y, 0.0, half) >= room:
                        best, spots[c, 0], spots[c, 1] = d, x, y
            if best < 1e9:
                way = math.atan2(cy - spots[c, 1], cx - spots[c, 0])
                spots[c, 2], ok[c] = 0.5 * math.pi * round(way / (0.5 * math.pi)), True
                if clear:
                    _back(F, half, spots[c])
                break
    return spots, ok


@njit
def nearest_cell(F, R, x, y):
    c = cell_of(F, x, y)
    if R.ok[c]:
        return c
    best, at = 1e18, 0
    for c in range(CELLS):
        if R.ok[c]:
            d = (R.spots[c, 0] - x) ** 2 + (R.spots[c, 1] - y) ** 2
            if d < best:
                best, at = d, c
    return at


@njit
def place(F, R, x, y, gx, gy, cells, here):
    """(x, y, stop) of the driver's goal for a wish to go to (gx, gy): one too near to drive
    through at speed is moved on along the same line, or is a place to stop where none is free."""
    d = math.hypot(gx - x, gy - y)
    if d >= MIN_SWEEP:
        return gx, gy, False
    if d <= here:
        return gx, gy, True
    ux, uy = (gx - x) / d, (gy - y) / d
    for k in range(int(PUSH / 0.1) + 1):
        far = MIN_SWEEP + 0.1 * k
        px, py = x + far * ux, y + far * uy
        if not (0.0 < px < F.length and 0.0 < py < F.width):
            break
        if cells:
            c = cell_of(F, px, py)
            if not R.ok[c] or not math.isnan(R.spots[c, 2]):
                continue
            px, py = R.spots[c, 0], R.spots[c, 1]
        elif keepout_gap(F, px, py, 0.0, OUR_HALF) < GOAL_ROOM:
            continue
        if math.hypot(px - x, py - y) >= MIN_SWEEP - 0.1 and line_free(F, gx, gy, px, py):
            return px, py, False
    return gx, gy, True


@njit
def fuel_in(E, B, w, i, a, F, cell):
    """The ball nearest the centre of a cell that robot `i` knows of, -1 for none."""
    cx, cy = centre(F, cell)
    best, at = 1e18, -1
    for b in range(B.state.shape[1]):
        lies, x, y = sight.ball(E, B, w, i, b)
        if lies:
            x, y = _turned(a, F, x, y)
            d = (x - cx) ** 2 + (y - cy) ** 2
            if d < best and cell_of(F, x, y) == cell:
                best, at = d, b
    return at


@njit
def fuel_at(H, E, B, w, i, a, F, cell):
    """(0 or the ball of the list, -1 for no fuel, x, y in the field's frame): the fuel that a robot
    sent to a cell goes for."""
    if not H.on[0]:
        b = fuel_in(E, B, w, i, a, F, cell)
        return (b, 0.0, 0.0) if b < 0 else (b, *sight.ball(E, B, w, i, b)[1:])
    cx, cy = _turned(a, F, *centre(F, cell))
    hx, hy = 0.5 * F.length / CELLS_X, 0.5 * F.width / CELLS_Y
    there, x, y = heat.most_in(H, w, i, cx - hx, cy - hy, cx + hx, cy + hy)
    return 0 if there else -1, x, y


@njit
def cell_goal(F, R, H, E, B, w, i, a, x, y, cell, open_):
    """(x, y, stop, way to face or NaN, fuel, its x, y in the field's frame) of the driver's goal
    in a cell. `fuel`: -1 where it goes for none."""
    gx, gy, face = R.spots[cell]
    ball, lx, ly = -1, 0.0, 0.0
    if R.aims and open_:
        ball, lx, ly = fuel_at(H, E, B, w, i, a, F, cell)
    here = HERE
    if ball >= 0:
        bx, by = _turned(a, F, lx, ly)
        if not math.isnan(face):
            c, s = math.cos(face), math.sin(face)
            along, on = c * (by - gy) - s * (bx - gx), 0.0
            if R.clear and _room_ahead(F, bx, by, face) + OUR_HALF < AT_WALL:
                on = max(_room_ahead(F, gx, gy, face) - INTAKE_ROOM, 0.0)
            bx, by = gx - along * s + on * c, gy + along * c + on * s
        if keepout_gap(F, bx, by, 0.0, OUR_HALF) >= GOAL_ROOM:
            gx, gy, here = bx, by, 0.05
    if not math.isnan(face):
        return gx, gy, True, face, ball, lx, ly
    gx, gy, stop = place(F, R, x, y, gx, gy, not R.aims, here)
    return gx, gy, stop, np.nan, ball, lx, ly


@njit
def way_to(F, x, y, gx, gy):
    """The corners of the route the driver is shown from (x, y) to a goal."""
    out, table, n = np.empty((12, 2)), np.empty(F.nav.shape[0]), 1
    out[0, 0], out[0, 1] = x, y
    route_table(F, gx, gy, table)
    while n < out.shape[0]:
        _, x, y = route(F, table, x, y, gx, gy)
        out[n, 0], out[n, 1] = x, y
        n += 1
        if x == gx and y == gy:
            break
    return out[:n]


@njit
def _reached(v, A, w, i):
    return math.hypot(A.goal[w, i, 0] - v.x[i], A.goal[w, i, 1] - v.y[i]) <= REACHED


@ph.nb.njit(cache=True, nogil=True, error_model="numpy")
def choose_part(W, first, every, S, B, G, V, F, R, H, E, T, A, who, cells, wish, fuel, cap,
                exact):  # fmt: skip
    """The strategist's choices for the robots `who`. `wish`: a point each in place of the cell,
    for experiments; `exact` False where the cell counts."""
    for w in range(first, S.pose.shape[0], every):
        for i in range(S.n[w]):
            if not who[w, i]:
                continue
            a = G.alliance[w, i]
            v = V[w, a]
            told = tracks.own(T, v, i, True)
            pe.swap(v, i, told)
            if exact:
                x, y, stop = place(F, R, v.x[i], v.y[i], wish[w, i, 0], wish[w, i, 1], False, HERE)
                face, ball, lx, ly = np.nan, -1, 0.0, 0.0
            else:
                x, y, stop, face, ball, lx, ly = cell_goal(
                    F, R, H, E, B, w, i, a, v.x[i], v.y[i], cells[w, i], fuel[w, i] != CLOSED
                )
            A.want[w, i, 0], A.want[w, i, 1], A.want[w, i, 2], A.want[w, i, 3] = x, y, stop, face
            if A.over[w, i] == steer.FREE:
                set_goal(v, F, A, w, i, x, y, stop, face)
            else:
                ball = -1
            A.there[w, i] = _reached(v, A, w, i)
            A.ball[w, i] = ball
            if ball >= 0:
                A.lay[w, i, 0], A.lay[w, i, 1] = lx, ly
            A.fuel[w, i] = fuel[w, i]
            if fuel[w, i] != CLOSED:
                A.last[w, i] = fuel[w, i]
            A.cap[w, i] = cap[w, i]
            if A.over[w, i] != steer.CROSSING:
                v.max_speed[i] = cap[w, i]
            A.since[w, i], A.due[w, i] = 0, False
            pe.swap(v, i, told)


# --- the lockout ------------------------------------------------------------------------


@njit
def _under(R, x, y):
    for k in range(R.roofs.shape[0]):
        x0, y0, x1, y1 = R.roofs[k]
        if x0 - MUZZLE < x < x1 + MUZZLE and y0 < y < y1:
            return True
    return False


@njit
def at_home(R, x, y, yaw, leaving):
    """Whether a launch at the hub is legal with room to spare: every bumper inside our zone."""
    reach = R.half * (abs(math.cos(yaw)) + abs(math.sin(yaw)))
    return x + reach + CROSSING_S * max(leaving, 0.0) < R.line - INSIDE and not _under(R, x, y)


@njit
def can_lob(R, x, y, tx, ty):
    d = math.hypot(tx - x, ty - y)
    if d < max(SHORTEST, R.close) or d > R.far or _under(R, x, y):
        return False
    for k in range(40):
        px, py = x + (tx - x) * k / 39.0, y + (ty - y) * k / 39.0
        for q in range(R.hubs.shape[0]):
            x0, y0, x1, y1 = R.hubs[q]
            if x0 - HUB_KEEP < px < x1 + HUB_KEEP and y0 - HUB_KEEP < py < y1 + HUB_KEEP:
                return False
    return True


@njit
def aside(R, x, y):
    best, bx, by = 1e18, 0.0, 0.0
    for q in range(R.hubs.shape[0]):
        cx, cy = 0.5 * (R.hubs[q, 0] + R.hubs[q, 2]), 0.5 * (R.hubs[q, 1] + R.hubs[q, 3])
        d = math.hypot(x - cx, y - cy)
        if d < best:
            best, bx, by = d, cx, cy
    ux, uy = (x - bx) / max(best, 1e-6), (y - by) / max(best, 1e-6)
    return (
        min(max(x + SHORTEST * ux, LANDS), R.length - LANDS),
        min(max(y + SHORTEST * uy, LANDS), R.width - LANDS),
    )


@njit
def lob_from(R, x, y, spot):
    """(whether it can be, x, y) of lob `spot` from here; -1 is the nearer of the two at home."""
    if spot == ASIDE:
        tx, ty = aside(R, x, y)
        return not _under(R, x, y), tx, ty
    if spot >= 0:
        return can_lob(R, x, y, R.lobs[spot, 0], R.lobs[spot, 1]), R.lobs[spot, 0], R.lobs[spot, 1]
    near = 1 if y > 0.5 * R.width else 0
    for k in (near, 1 - near):
        if can_lob(R, x, y, R.lobs[k, 0], R.lobs[k, 1]):
            return True, R.lobs[k, 0], R.lobs[k, 1]
    return False, R.lobs[near, 0], R.lobs[near, 1]


@njit
def launch_to(R, x, y, yaw, leaving, fuel):
    """(at our hub, x, y): where a ball let go now is sent. The one place that says hub, and only
    where that is legal."""
    if fuel == HUB:
        if at_home(R, x, y, yaw, leaving):
            return True, 0.0, 0.0
        can, tx, ty = lob_from(R, x, y, -1)
    else:
        can, tx, ty = lob_from(R, x, y, fuel - LOB)
    if not can:
        tx, ty = aside(R, x, y)
    return False, tx, ty


@njit
def _sensible(R, x, y, fuel):
    if fuel == HUB:
        return at_home(R, x, y, 0.25 * math.pi, 0.0)
    return lob_from(R, x, y, fuel - LOB)[0]


@njit
def _ahead(v, A, w, i, t):
    """Where the robot is `t` s from now, on its way to its goal at its present speed."""
    dx, dy = A.goal[w, i, 0] - v.x[i], A.goal[w, i, 1] - v.y[i]
    d = math.hypot(dx, dy)
    k = min(math.hypot(v.vx[i], v.vy[i]) * t / max(d, 1e-6), 1.0)
    return v.x[i] + k * dx, v.y[i] + k * dy


@njit
def _fuel_tick(v, G, C, A, R, F, H, w, i):
    a = G.alliance[w, i]
    lift = steer.lifts(v, A, w, i)
    fuel = CLOSED if lift else A.fuel[w, i]
    at_hub, tx, ty = launch_to(R, v.x[i], v.y[i], v.yaw[i], v.vx[i], A.last[w, i])
    A.home[w, i] = at_hub
    if at_hub:
        C.aim[w, i, 0] = C.aim[w, i, 1] = np.nan
    else:
        rpm = 0.5 * (G.rpm[w, i, 0] + G.rpm[w, i, 1])
        tx, ty = keep_in(R.gun, R.length, R.width, R.line, R.hubs, v.x[i], v.y[i], v.vx[i], v.vy[i],
                         rpm, tx, ty)  # fmt: skip
        C.aim[w, i, 0], C.aim[w, i, 1] = _turned(a, F, tx, ty)
    take = fuel != CLOSED
    if take:
        held = H.load[w, i] if H.on[0] else float(G.path_n[w, i])
        way = max(R.way, (held + 1.0) * R.gap)
        for t in (max(way - EARLY_S, 0.0), way, way + LATE_S):
            x, y = _ahead(v, A, w, i, t)
            take &= _sensible(R, x, y, fuel)
    C.intake[w, i] = C.shoot[w, i] = take
    C.extake[w, i] = False
    C.arm[w, i] = UP if lift else DOWN


@njit
def masks(v, R, i, auto, middle, cells, fuels):
    """Which cells and fuel actions robot `i` may choose now."""
    for c in range(CELLS):
        cells[c] = R.ok[c]
    if auto:
        for c in range(CELLS):
            cells[c] = cells[c] and (c // CELLS_Y + 1) * R.length / CELLS_X <= middle
    x, y = v.x[i], v.y[i]
    fuels[:] = True
    soon = x + R.way * v.vx[i], y + R.way * v.vy[i]
    fuels[HUB] = at_home(R, x, y, v.yaw[i], v.vx[i]) or at_home(R, *soon, 0.25 * math.pi, 0.0)


@ph.nb.njit(cache=True, nogil=True, error_model="numpy")
def mask_part(W, first, every, S, G, V, R, T, A, cells, fuels):
    for w in range(first, S.pose.shape[0], every):
        auto = mg.state_of(G, w) in (mg.BEFORE, mg.AUTO)
        for i in range(S.n[w]):
            if A.learns[w, i]:
                v = V[w, G.alliance[w, i]]
                told = tracks.own(T, v, i, True)
                pe.swap(v, i, told)
                masks(v, R, i, auto, 0.5 * R.length, cells[w, i], fuels[w, i])
                pe.swap(v, i, told)


# --- contact and what is counted ----------------------------------------------------------


@njit
def _bump(c, v, Z, w, vx, vy):
    """A new touch: how fast the two closed, from their speeds `vx`, `vy` before the tick."""
    fast = vx[c.b] * c.nx + vy[c.b] * c.ny
    if c.a >= 0:
        fast -= vx[c.a] * c.nx + vy[c.a] * c.ny
    fast = max(-fast, 0.0)
    if c.a < 0:
        if v.stouch[c.b] > APART_S:
            Z.walled[w, c.b] += 1
            Z.crashed[w, c.b] += fast >= 1.0
            Z.crashes[w, c.b] += fast >= 1.0 and Z.shoved[w, c.b] == 0
    elif v.touch[c.a, c.b] > APART_S:
        for i in (c.a, c.b):
            Z.bumped[w, i] += 1
            Z.rammed[w, i] += fast >= HARD
        theirs = -(vx[c.b] * c.nx + vy[c.b] * c.ny)
        ours = vx[c.a] * c.nx + vy[c.a] * c.ny
        i = c.a if ours > theirs else c.b
        Z.rams[w, i] += fast >= HARD
        Z.bumps[w, i] += fast >= SLOW_TOUCH


@njit
def _shove(c, S, Z, w, side):
    """Robots in contact: one that the other drives into harder than it drives itself is pushed.
    By what the two are commanded: held against a wall both stand still."""
    for i, j, s in ((c.a, c.b, side), (c.b, c.a, -side)):
        ours = s * (S.eff[w, i, 0] * c.nx + S.eff[w, i, 1] * c.ny)
        theirs = -s * (S.eff[w, j, 0] * c.nx + S.eff[w, j, 1] * c.ny)
        if theirs > max(ours, SLOW_TOUCH):
            Z.shoved[w, i] = round(APART_S / TICK)


@njit
def against(S, B, G, Z, w):
    """Counts who touches a structure in the tick just played."""
    for i in range(S.n[w]):
        if B.touch[w, i] & mp.ON_STRUCTURE:
            new = G.tick[w] - Z.touched[w, i] > APART_S / TICK
            alone = Z.shoved[w, i] == 0
            Z.scraped[w, i] += new
            Z.scrapes[w, i] += new and alone
            Z.leant[w, i] += 1
            Z.leans[w, i] += alone
            Z.touched[w, i] = G.tick[w]


@njit
def struck(S, G, Z, w, vel):
    """Counts the hard hits on intakes that began in the tick just played, by the speed along the
    normal that the damage is reckoned with. `vel`: the robots' before the tick."""
    for i in range(S.n[w]):
        for e in range(mg.EPISODES):
            q = G.episodes[w, i, e]
            if q[0] == 0.0 or q[mg.COUNTED] > 0.0:
                continue
            q[mg.COUNTED] = 1.0
            if q[5] > 0.0 or q[1] < INTAKE_HARD:
                continue
            j, own = int(q[mg.STRUCK]), Z.shoved[w, i] == 0
            if j >= 0:
                dx, dy = S.pose[w, j, 0] - S.pose[w, i, 0], S.pose[w, j, 1] - S.pose[w, i, 1]
                own = (vel[i, 0] + vel[j, 0]) * dx + (vel[i, 1] + vel[j, 1]) * dy > 0.0
            if G.tick[w] - Z.struck_at[w, i] > APART_S / TICK:
                Z.struck[w, i] += 1
                Z.strikes[w, i] += own
                Z.struck_at[w, i], Z.struck_v[w, i] = G.tick[w], 0
            fast, was = round(1000 * q[1]), Z.struck_v[w, i]
            if fast > was:
                Z.struck_mms[w, i] += fast - was
                Z.struck_top[w, i] = max(Z.struck_top[w, i], fast)
                if own:
                    Z.strike_cost[w, i] += round((fast**2 - was**2) / (1e3 * INTAKE_HARD**2))
                Z.struck_v[w, i] = fast


@njit
def _touches(v, F, K, was, cs):
    """Who came within touching distance in the tick that led from `was` to here, found as the
    arena finds it: by its outlines, at the start of each of its substeps. Returns how many."""
    n, B = v.n, K.bumpers[0]
    T = ph.State(v.b_pose, v.b_vel, v.b_az, v.b_set_az, v.b_set_v, v.b_queue, v.b_eff, v.b_whole,
                 v.b_flag, v.b_vbus, v.b_brown, v.b_recover, v.b_touch, v.b_hit, v.b_seed,
                 v.b_kind, v.b_n)  # fmt: skip
    P = ph.Plant(v.b_mass, v.b_moi, v.b_cof, v.b_efficiency, v.b_voc, v.b_rpack, v.b_steer,
                 v.b_offset, v.b_whole, v.b_amps, v.b_friction, v.b_friction, v.b_friction,
                 v.b_friction)  # fmt: skip
    outlines = ph.Shapes(B.verts, B.count, B.radius, B.soft, B.parts, B.reach, B.tall)
    solids = ph.Field(F.solid_v, F.solid_h, F.solid_n, F.solid_n.shape[0], F.bump_box,
                      B.bump_shape[0], B.bump_shape[1], B.bump_shape[2])  # fmt: skip
    v.b_n[0] = n
    for i in range(n):
        T.pose[0, i] = was[i, :3]
        T.vel[0, i] = was[i, 3:]
    near_box, near_bot = np.empty((n, F.solid_n.shape[0]), np.bool_), np.empty((n, n), np.bool_)
    if not ph._broad(T, outlines, solids, 0, near_box, near_bot):
        return 0
    C, L = np.empty((ph.MAX_CONTACTS, 18)), np.empty((48, ph.LOG))
    work = (np.empty((2, ph.MAX_PARTS, ph.MAX_VERTS, 2)),
            np.empty((2, ph.MAX_PARTS, ph.MAX_VERTS, 2)))  # fmt: skip
    logged = 0
    for k in range(ph.SUBSTEPS):
        count = ph._find(T, outlines, solids, 0, B.touch_gap, near_box, near_bot, C, work)
        if count:
            ph._aim(T, P, 0, C, count)
            logged = ph._note(C, count, L, logged)
        to = (k + 1) / ph.SUBSTEPS
        for i in range(n):
            T.vel[0, i, 0] = was[i, 3] + to * (v.vx[i] - was[i, 3])
            T.vel[0, i, 1] = was[i, 4] + to * (v.vy[i] - was[i, 4])
            T.vel[0, i, 2] = was[i, 5] + to * (v.w[i] - was[i, 5])
            for q in range(3):
                T.pose[0, i, q] += T.vel[0, i, q] * ph.DT
    for k in range(logged):
        c, o = cs[k], L[k]
        c.a, c.b, c.nx, c.ny, c.gap = max(int(o[0]), -1), int(o[1]), o[4], o[5], o[6]
    return logged


@njit
def watch(v, S, F, K, Z, w, a, cs, counts):
    """One tick later: poses, who touches whom, pins and the estimate each robot has of itself."""
    was = np.empty((v.n, 6))
    for i in range(v.n):
        was[i, 0], was[i, 1], was[i, 2] = v.x[i], v.y[i], v.yaw[i]
        was[i, 3], was[i, 4], was[i, 5] = v.vx[i], v.vy[i], v.w[i]
    copy_poses(v, S, F, w, a)
    n = _touches(v, F, K, was, cs)
    v.tick += 1
    v.stouch[:] += TICK
    v.touch[:] += TICK
    if counts:
        for i in range(v.n):
            Z.shoved[w, i] = max(Z.shoved[w, i] - 1, 0)
        for k in range(n):
            if cs[k].a >= 0:
                _shove(cs[k], S, Z, w, -1.0 if a == mg.RED else 1.0)
    for k in range(n):
        c = cs[k]
        if counts:
            _bump(c, v, Z, w, was[:, 3], was[:, 4])
        if c.a >= 0:
            v.touch[c.a, c.b] = v.touch[c.b, c.a] = 0.0
        else:
            v.stouch[c.b] = 0.0
    ak._judge_pins(v, K, cs, n)
    if K.bumpers[0].pose_error:
        B = K.bumpers[0]
        for i in range(v.n):
            if v.behaviour[i] == ak.BRAIN:
                on = F.zone_n.shape[0] > 0 and ak._bump_depth(
                    F, v.x[i], v.y[i], v.yaw[i], v.half[i]
                ) > 0.0  # fmt: skip
                pe.follow(v, i, B.tags, B.n_tags, on)


@njit
def credited(G, w, a, tick, pause):
    """Whether a ball that drops into alliance `a`'s hub at `tick` scores (`match_game._arrive`)."""
    t = mg.enabled(max(0, tick - G.began[w]), pause) * mg.TICK
    if t >= mg.MATCH_S + mg.GRACE_S:
        return False
    return mg.dark_hub(G, w, t) != a or t - mg.SHIFTS[mg.shift_of(t)] <= mg.GRACE_S


@njit
def count(S, F, G, K, Z, w, i, x, y, yaw):
    """Robot `i`'s balls and time in the tick just played, from its pose before it."""
    a, n = G.alliance[w, i], G.path_n[w, i]
    Z.taken[w, i] += max(n - Z.had[w, i] + (1 if G.left[w, i] else 0), 0)
    Z.had[w, i] = n
    Z.aboard[w, i] += n
    Z.most[w, i] = max(Z.most[w, i], n)
    if G.left[w, i]:
        for b in range(F.state.shape[1]):
            if F.state[w, b] != mp.FLYING or G.shot_by[w, b] != i:
                continue
            if G.launched[w, b] != G.tick[w] - 1:
                continue
            hits, home = G.arrives[w, b] >= 0, mg.in_zone(K.field, a, x, y, yaw)
            if not (G.at_hub[w, b] or hits):
                Z.passed[w, i] += 1
                continue
            Z.hub[w, i] += 1
            Z.illegal[w, i] += not home
            Z.missed[w, i] += not hits
            if hits and G.counts[w, b]:
                if credited(G, w, a, G.arrives[w, b], K.pause):
                    Z.scored[w, i] += 1
                else:
                    Z.wasted[w, i] += 1
    if not G.running[w] or mg.state_of(G, w) != mg.TELEOP:
        return
    Z.enabled[w, i] += 1
    if math.hypot(S.vel[w, i, 0], S.vel[w, i, 1]) >= STALLED or n:
        return
    for j in range(S.n[w]):
        if G.alliance[w, j] != a and math.hypot(
            S.pose[w, j, 0] - S.pose[w, i, 0], S.pose[w, j, 1] - S.pose[w, i, 1]
        ) < NEAR_FOE:  # fmt: skip
            return
    Z.stalled[w, i] += 1


# --- a decision -----------------------------------------------------------------------------


@njit
def tell(o, A, w, i):
    q = ak.OBS_GOAL
    if A.told[w, i] and not A.stop[w, i]:
        o[q] = 1.0
        o[q + 1], o[q + 2] = A.moved[w, i, 0] / TARGET_SCALE, A.moved[w, i, 1] / TARGET_SCALE


@ph.nb.njit(cache=True, nogil=True, error_model="numpy")
def sense_part(W, first, every, S, G, V, K, T, A, which, fresh):
    """Every learner's own estimate and its tracks of the others, once per decision."""
    for w in range(first, S.pose.shape[0], every):
        if not which[w]:
            continue
        if not fresh:
            for a in range(2):
                ak._judge_camping(V[w, a], K, DECISION * TICK)
        for i in range(S.n[w]):
            if not A.learns[w, i]:
                continue
            v = V[w, G.alliance[w, i]]
            if not T.on[0]:
                ak.sense(v, K, i, fresh)
                continue
            if T.real[: tracks.OWN].all():
                tracks.look(T, v, K, w, i, fresh)
            else:
                if not fresh:
                    tracks.tell_plain(T, v, w, i)
                ak.sense(v, K, i, fresh)
                tracks.keep_plain(T, v, w, i)
            tracks.follow(T, S, v, w, i, DECISION * TICK)


@ph.nb.njit(cache=True, nogil=True, error_model="numpy")
def observe_part(W, first, every, S, G, V, F, K, T, A, obs):
    """What the driver of every learner sees, bound for its present goal."""
    for w in range(first, S.pose.shape[0], every):
        for i in range(S.n[w]):
            if not A.drives[w, i]:
                continue
            v = V[w, G.alliance[w, i]]
            v.t0[i] = max(v.t0[i], v.tick - (K.timeout_ticks - 3 * K.decision_ticks))
            tracks.tell(T, v, w, i, tracks.DRIVER)
            tracks.swap_contacts(T, v, w, i)
            if T.on[0] and T.real[tracks.OWN]:
                told = tracks.own(T, v, i, False)
                pe.swap(v, i, told)
                v.path[i], v.wx[i], v.wy[i] = route(F, v.table[i], v.x[i], v.y[i], v.tx[i], v.ty[i])
                ak.write_agent(v, F, K, i, obs[w, i])
                pe.swap(v, i, told)
                tracks.swap_contacts(T, v, w, i)
                tracks.blank(obs[w, i])
                tell(obs[w, i], A, w, i)
                continue
            v.path[i], v.wx[i], v.wy[i] = route(F, v.table[i], v.x[i], v.y[i], v.tx[i], v.ty[i])
            if K.bumpers[0].pose_error:
                ak._write_estimated(v, F, K, i, obs[w, i])
            else:
                ak.write_agent(v, F, K, i, obs[w, i])
            tracks.swap_contacts(T, v, w, i)
            tracks.blank(obs[w, i])
            tell(obs[w, i], A, w, i)


@njit
def _true_history(o, A, w, i):
    """The commands still on their way, as the safety filter reads them: shares of the present
    speed cap. The driver was trained on shares of the cap each was given under, so what it sees
    stays as it is."""
    top = max(o[OBS_LIMITS] * VEL_SCALE, 0.5)
    for k in range(HISTORY):
        q = OBS_PREV if k == 0 else ak.OBS_PAST + 6 * (k - 1) + 3
        o[q], o[q + 1] = A.sent[w, i, k, 0] / top, A.sent[w, i, k, 1] / top
    A.state[w, i].last[0], A.state[w, i].last[1] = o[OBS_PREV], o[OBS_PREV + 1]


@ph.nb.njit(cache=True, nogil=True, error_model="numpy")
def around_part(W, first, every, S, G, V, F, T, A):
    for w in range(first, S.pose.shape[0], every):
        for i in range(S.n[w]):
            if A.drives[w, i] and A.bumps[w, i]:
                v = V[w, G.alliance[w, i]]
                tracks.tell(T, v, w, i, tracks.STEERING)
                told = tracks.own(T, v, i, False)
                pe.swap(v, i, told)
                steer.way_round(v, F, A, w, i, DECISION)
                pe.swap(v, i, told)


@njit
def _ordinary(v, F, N, K, A, w, i, a, net, down):
    """The network's action `net`, or as much of ordinary steering's in its place as is due."""
    crossing = A.over[w, i] == steer.CROSSING
    may = A.near[w, i] or A.over[w, i] != steer.FREE
    due = crossing or (may and steer.takes_over(v, A, w, i))
    share = A.mix[w, i] + (steer.BLEND if due else -steer.BLEND)
    before, A.mix[w, i] = A.mix[w, i], min(max(share, 0.0), 1.0)
    top, out = v.max_speed[i], np.empty(3)
    size = max(math.hypot(net[0], net[1]), 1.0)
    theirs = net[0] / size * top, net[1] / size * top, min(max(net[2], -1.0), 1.0) * K.max_omega
    A.asked[w, i, 1, 0], A.asked[w, i, 1, 1] = theirs[0], theirs[1]
    if A.mix[w, i] == 0.0 and before == 0.0:
        return net
    if crossing:
        ours = steer.cross_command(v, F, A, w, i)
    else:
        bx, by = _turned(a, F, A.lay[w, i, 0], A.lay[w, i, 1])
        ours = steer.near_command(v, F, N, A, w, i, bx, by)
        for q in range(2):
            A.asked[w, i, 1, q] += A.mix[w, i] * (ours[q] - theirs[q])
        if A.nose[w, i]:
            gx, gy = A.goal[w, i]
            there = math.hypot(gx - v.x[i], gy - v.y[i]) < REACHED
            fuel = A.ball[w, i] >= 0
            slow = A.slow[w, i]
            ours = steer.keep_off(v, F, i, there, fuel, down, slow, *ours)
            theirs = steer.keep_off(v, F, i, there, fuel, down, slow, *theirs)
    if steer.blended(A, w, i, theirs, ours, DECISION * TICK, out):
        A.mix[w, i] = max(A.mix[w, i], 1e-6)
    out[0], out[1], out[2] = out[0] / top, out[1] / top, out[2] / K.max_omega
    return out


@njit
def _freed(v, F, K, A, C, w, i, want, down):
    """The command `want`, or what gets a robot that is caught on something free."""
    top, size = v.max_speed[i], max(math.hypot(want[0], want[1]), 1.0)
    ux, uy, spin = want[0] / size * top, want[1] / size * top, want[2] * K.max_omega
    sent, asked = A.sent[w, i, 0], A.asked[w, i]
    on = C.gated[w, i, 0] != 0.0 or C.gated[w, i, 1] != 0.0 or (sent[0] == 0.0 and sent[1] == 0.0)
    if math.hypot(v.tx[i] - v.x[i], v.ty[i] - v.y[i]) < steer.FAR:
        asked[0] = 0.0
    x, y, turn, backs = steer.unjam(
        v, F, A.jam[w, i], sent, asked[0], on, i, down, DECISION * TICK, ux, uy, spin
    )  # fmt: skip
    asked[0] = asked[1]
    if backs and A.nose[w, i]:
        x, y, turn = steer.keep_off(v, F, i, True, False, down, A.slow[w, i], x, y, turn)
    if x == ux and y == uy and turn == spin:
        return want
    return np.array([x / top, y / top, turn / K.max_omega])


@njit
def _opened(v, F, K, A, w, i, want):
    """The command `want`, or what opens a passage that it closes along with a partner's."""
    top, size = v.max_speed[i], max(math.hypot(want[0], want[1]), 1.0)
    ux, uy, spin = want[0] / size * top, want[1] / size * top, want[2] * K.max_omega
    x, y, turn = steer.open_gate(v, F, A.out[w, i], A.ago[w, i], i, DECISION * TICK, ux, uy, spin)
    if x == ux and y == uy and turn == spin:
        return want
    return np.array([x / top, y / top, turn / K.max_omega])


@njit
def _with_room(v, A, w, i, want, down):
    """The command `want` as far as the tracked robots leave room for it."""
    top, size = v.max_speed[i], max(math.hypot(want[0], want[1]), 1.0)
    ux, uy = want[0] / size * top, want[1] / size * top
    x, y = steer.give_room(v, i, down, ux, uy)
    if steer.pushes(v, A.wait[w, i], i, math.hypot(ux - x, uy - y), DECISION * TICK):
        return want
    return np.array([x / top, y / top, want[2]])


@njit
def _slows(A, w, i):
    return A.nose[w, i] and A.slow[w, i]


@njit
def _let_go(v, F, K, T, A, w, i, want, down, auto):
    """The command `want`, or the way out from an opponent that a pin is or soon will be counted
    on (`tracks._press`). The goal stays as it is."""
    top, size = v.max_speed[i], max(math.hypot(want[0], want[1]), 1.0)
    ux, uy, at, near = want[0] / size * top, want[1] / size * top, -1, 1e9
    apart = K.pin_distance + tracks.CLEAR_M + tracks.WIDE
    for j in range(v.n):
        if T.leave[w, i, j] == tracks.FREE or tracks.lost(v, i, j):
            continue
        if T.left[w, i, j, 1] == 0.0:
            if T.beside[w, i, j, 0] < near:
                near, at = T.beside[w, i, j, 0], j
        else:
            ux, uy = steer.stay_out(v, i, j, apart, ux, uy)
    if at >= 0:
        most_x = 0.5 * F.length - 2.0 * OUR_HALF if auto else F.length
        out = A.out[w, i]
        ux, uy = steer.way_out(v, F, i, at, A.sent[w, i, 0], most_x, out[1], ux, uy)
        steer.leaves_by(v, F, out, i, ux)
    elif ux == want[0] / size * top and uy == want[1] / size * top:
        return want
    if _slows(A, w, i):
        ux, uy = steer.past_walls(v, F, i, down, ux, uy)
    return np.array([ux / top, uy / top, want[2]])


@ph.nb.njit(cache=True, nogil=True, error_model="numpy")
def command_part(W, first, every, S, G, V, F, K, P, R, T, A, C, obs, act, shield, N, bare):
    """The network's action, or ordinary steering's, through the safety filter to the chassis
    command, held for the decision, and the driver's memory of it. `N`: how ordinary steering
    follows a route; `bare`: the field with its bumps open, for a robot that crosses one."""
    planner = np.full(3, np.nan)
    for w in range(first, S.pose.shape[0], every):
        for i in range(S.n[w]):
            if not A.drives[w, i]:
                continue
            v = V[w, G.alliance[w, i]]
            out, crossing = A.act[w, i], A.over[w, i] == steer.CROSSING
            tracks.tell(T, v, w, i, tracks.STEERING)
            told = tracks.own(T, v, i, False)
            pe.swap(v, i, told)
            net, down = act[w, i].astype(np.float64), C.arm[w, i] != UP
            want = _ordinary(v, F, N, K, A, w, i, G.alliance[w, i], net, down)
            if A.out[w, i, 1] != 0.0:
                # Held before a passage it has left, it stands on purpose.
                A.jam[w, i] = A.asked[w, i] = 0.0
            elif A.frees[w, i] and not crossing:
                want = _freed(v, F, K, A, C, w, i, want, down)
            if crossing:
                A.out[w, i, :4] = 0.0
            elif A.opens[w, i]:
                want = _opened(v, F, K, A, w, i, want)
            if A.room[w, i] and not crossing:
                want = _with_room(v, A, w, i, want, down)
            if T.on[0] and T.lets[0] and not crossing:
                auto = mg.state_of(G, w) == mg.AUTO
                want = _let_go(v, F, K, T, A, w, i, want, down, auto)
            pe.swap(v, i, told)
            if shield:
                o = obs[w, i].astype(np.float64)
                _true_history(o, A, w, i)
                x, y = o[OBS_POS] * F.length, o[OBS_POS + 1] * F.width
                tracks.for_filter(T, v, w, i, x, y, K.pin_limit_s, o)
                jammed = A.jam[w, i, 1] > 0.0 or A.jam[w, i, 2] > 0.0
                if crossing or jammed or A.out[w, i, 1] != 0.0:
                    # Its own planner knows no way over a bump and would take the robot back, and
                    # into the passage it has just left. One that is caught it would keep turning.
                    st = A.state[w, i]
                    st.escalated = st.fallback = st.corrected = st.since_best = st.idle_s = 0.0
                    st.recent = 0
                A.kind[w, i] = shield_one(
                    bare if crossing else F, P, R, o, want, A.state[w, i], out, planner,
                )  # fmt: skip
            else:
                out[:] = want
            if _slows(A, w, i) and not crossing:
                size = max(math.hypot(out[0], out[1]), 1.0) / v.max_speed[i]
                ux, uy = out[0] / size, out[1] / size
                pe.swap(v, i, told)
                if A.mix[w, i] > 0.0:
                    share = steer.wall_share(v, F, i, down, ux, uy)
                    out[0], out[1] = share * out[0], share * out[1]
                else:
                    x, y = steer.past_walls(v, F, i, down, ux, uy)
                    if x != ux or y != uy:
                        out[0], out[1] = x / v.max_speed[i], y / v.max_speed[i]
                pe.swap(v, i, told)
            if K.bumpers[0].pose_error:
                s = v.e_seen[i]
                ak.remember(v, i, s[3], s[4], s[5])
            else:
                ak.remember(v, i, v.vx[i], v.vy[i], v.w[i])
            ax, ay = min(max(out[0], -1.0), 1.0), min(max(out[1], -1.0), 1.0)
            aw = min(max(out[2], -1.0), 1.0)
            size = max(math.hypot(ax, ay), 1.0)
            v.prev[i, 0], v.prev[i, 1], v.prev[i, 2] = ax / size, ay / size, aw
            s = -1.0 if G.alliance[w, i] == mg.RED else 1.0
            A.held[w, i, 0] = s * v.prev[i, 0] * v.max_speed[i]
            A.held[w, i, 1] = s * v.prev[i, 1] * v.max_speed[i]
            A.held[w, i, 2] = aw * K.max_omega
            for k in range(HISTORY - 1, 0, -1):
                A.sent[w, i, k] = A.sent[w, i, k - 1]
            for q in range(2):
                A.sent[w, i, 0, q] = v.prev[i, q] * v.max_speed[i]
            A.sent[w, i, 0, 2] = aw * K.max_omega


@njit
def _events(v, H, E, B, G, A, w, i):
    """Whether the strategist decides again: time is up, our hub changed, the goal is reached or
    the ball it went for is gone."""
    A.since[w, i] += 1
    lit = mg.dark_hub(G, w, max(G.clock[w], 0) * mg.TICK) != G.alliance[w, i]
    reached = _reached(v, A, w, i)
    A.due[w, i] |= A.since[w, i] >= PERIOD or lit != A.lit[w, i]
    A.due[w, i] |= reached and not A.there[w, i]
    A.there[w, i] |= reached
    b = A.ball[w, i]
    if b >= 0:
        if H.on[0]:
            m, x, y = heat.around(H, w, i, A.lay[w, i, 0], A.lay[w, i, 1])
            lies = m >= heat.GONE
        else:
            lies, x, y = sight.ball(E, B, w, i, b)
        A.due[w, i] |= not lies or math.hypot(x - A.lay[w, i, 0], y - A.lay[w, i, 1]) > ROLLED
    A.lit[w, i] = lit


@njit
def feel(G, A, w, i):
    """Whether the robot takes a dip of its wheel speed for a ball that left in this tick."""
    u = fast._uniform(A.touch[w, i])
    if G.left[w, i]:
        A.jolt[w, i] = u >= A.dull[w, i, 0]
    else:
        A.jolt[w, i] = G.readied[w, i] == mg.READIED and u < A.dull[w, i, 1] * TICK
    if A.jolt[w, i]:
        A.felt[w, i] += 1
        A.idle[w, i] = 0


@ph.nb.njit(cache=True, nogil=True, error_model="numpy")
def ticks_part(W, first, every, S, P, M, B, F, G, K, Q, D, T, Y, C, J, held, which, scripted,
               others, V, FA, KA, R, H, E, X, A, Z, ticks):  # fmt: skip
    """`ticks` whole ticks of the match, every robot commanded in here."""
    play, OF, OV, OQ, OC = others
    worlds = S.pose.shape[0]
    cs = np.empty(MAX_CONTACTS, CONTACT)
    was, vel = np.empty((ak.MAX_ROBOTS, 3)), np.empty((ak.MAX_ROBOTS, 3))
    for w in range(first, worlds, every):
        for _ in range(ticks):
            for i in range(S.n[w]):
                was[i], vel[i] = S.pose[w, i], S.vel[w, i]
            if play:
                mo.look_part(w, worlds, B, G, OV)
                part(w, worlds, OF, OV, OQ, OC, scripted)
            for i in range(S.n[w]):
                if scripted[w, i] and not play:
                    md.drive(S, F, G, T, Y, C, w, i)
                    C.shoot[w, i] = True
                if A.drives[w, i]:
                    C.chassis[w, i] = A.held[w, i]
                if A.fuels[w, i]:
                    v = V[w, G.alliance[w, i]]
                    told = tracks.own(X, v, i, True)
                    pe.swap(v, i, told)
                    _fuel_tick(v, G, C, A, R, FA, H, w, i)
                    pe.swap(v, i, told)
                if A.learns[w, i]:
                    A.open[w, i] = C.intake[w, i] and C.arm[w, i] != UP
                    A.idle[w, i] = 0 if A.open[w, i] else A.idle[w, i] + 1
                    ready = A.idle[w, i] * TICK <= R.way + STOW_S
                    G.readied[w, i] = mg.READIED if ready else mg.STOWED
                if G.damage[w, i] >= 1.0:  # the simulator only notes that an intake is broken
                    C.intake[w, i] = False
                    Z.broke[w, i] = 1
            mg.before_part(W, w, worlds, S, P, B, F, G, K, D, C, J)
            mp.tick_part(W, w, worlds, S, P, M, B, F, Q, D, C.gated, held, which, 1, True,
                         K.old)  # fmt: skip
            mg.after_part(W, w, worlds, S, B, F, G, K, Q, D, C, J)
            against(S, B, G, Z, w)
            struck(S, G, Z, w, vel)
            for k in range(J.calls_n[w]):
                Z.given[w, J.calls[w, k, 1]] += J.calls[w, k, 3]
                if J.calls[w, k, 2] >= 0:
                    Z.drew[w, J.calls[w, k, 2]] += J.calls[w, k, 3]
            counted = False
            for a in range(2):
                v = V[w, a]
                if v.n:
                    for i in range(S.n[w]):
                        u = G.wrist[w, i]
                        down = u <= K.arm.u_bottom + K.arm.tolerance
                        up = u >= K.arm.u_top - K.arm.tolerance
                        v.b_kind[0, i] = R.kinds[0 if down else 2 if up else 1]
                    watch(v, S, FA, KA, Z, w, a, cs, not counted)
                    counted = True
            heat.note(H, S, F, G, w)
            for i in range(S.n[w]):
                count(S, F, G, K, Z, w, i, was[i, 0], was[i, 1], was[i, 2])
                if A.learns[w, i]:
                    feel(G, A, w, i)
                    v = V[w, G.alliance[w, i]]
                    if X.on[0] and X.real[tracks.OWN]:
                        heat.aim_by(v, G, w, i)
                    red = G.alliance[w, i] == mg.RED
                    tracks.feel(X, v, FA, KA, M, S, w, i, C.gated[w, i], red)
                    told = tracks.own(X, v, i, True)
                    pe.swap(v, i, told)
                    _events(v, H, E, F, G, A, w, i)
                    pe.swap(v, i, told)
