"""Where to go next: hand-written rules, nothing learned.

The robot stores nothing: a ball taken in is launched moments later, so balls are collected where
they can be launched from. Balls on our side are shot into our hub while it pays; out in the
neutral zone they are passed to our side. A pickup goal is a ball, priced by the seconds each ball
costs from there; a scoring goal is a spot in our own alliance zone to drive through."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from enum import Enum

import numba as nb
import numpy as np

from pwrdrive.core import aiming
from pwrdrive.core.exact import python_hypot
from pwrdrive.core.fuel import FuelState
from pwrdrive.core.passing import INSIDE, MUZZLE, PASS_LONG, PASS_SHORT, Passes, passes_from

from .field_map import CELL, HALF, NEED, REACH, FieldMap, njit
from .field_map import _descend as descend
from .field_map import _signed as nearest
from .field_map import away as away_from

REACHED_M = 0.35  # m from the robot's centre to the goal
CRUISE = 2.4  # m/s, what a metre of route is priced at
MIN_LEG = 1.5  # m, a scoring goal is never chosen closer than this to the one before it
MIN_PICKUP = 0.8  # m, the same for a pickup goal
TURN_PRICE = 2.5  # s for each unit of cosine a turn is sharper than about 70 degrees
CROWDED = 1.4  # m, another robot this close to a goal makes it a bad one
CENTER_KEEP = 1.0  # m, how far short of the centre line AUTO keeps us (G403)
OPEN = 0.75  # m of clearance from which a ball can be driven over
STANDOFF = REACH + 0.10  # m from a wall at which the intake takes a ball lying against it
NOSE_IN = 1.5  # s, what driving up to a wall and back costs
PASS_FAR = 10.2  # m from our wall, the farthest ball fetched for a pass
ACROSS = 4.0  # s, the price of driving home past where no pass can be made
SHADOW = 0.6  # m a ball lies clear of where the hub is in the way: the robot moves on with it
SLOWER = (1.0, 0.8, 0.6, 0.4)  # of the speed it would drive at, tried for a shot
STAY = 0.2  # of its cost by which another pickup must beat the one already chosen
STAY_BALL_S, STAY_SPOT_S = 0.1, 0.7  # s, at least: for each ball, and on the way to a spot
SAME = 0.4  # m within which it is still the same goal
POST_GAP = 1.7  # m between centres: clear of the opponent's intake, which G416 protects
POST_NEAR = 1.5  # m, the least of that where a structure moves the spot
POST_ASIDE = (0.0, 0.5, -0.5, 1.0, -1.0, 1.5, -1.5, 2.0, -2.0, 2.5, -2.5)  # rad off that way
POST_BEHIND = 1.6  # m past the middle of their hub, where an opponent coming home goes
THEIR_TOWER = 3.7  # m from their wall: no robot is touched at its tower there, G420
STAY_MARK = 3.0  # m by which another opponent must be nearer
A_BALL_IS = 1.0  # m nearer that each ball inside makes an opponent
WORST = HALF * math.sqrt(2.0)  # m the bumpers reach from the centre, whichever way it faces


class Kind(Enum):
    PICKUP = "pickup"
    SCORE = "score"
    POINT = "point"  # given from outside: the robot stops there
    POST = "post"  # in the way of an opponent: the robot stops there


class Plan(Enum):
    SCORE = "score"  # shoot the balls on our side
    PASS = "pass"  # move balls there
    DEFEND = "defend"  # stand in the way of an opponent, for a robot whose intake is broken


@dataclass(frozen=True, slots=True)
class Goal:
    kind: Kind
    x: float
    y: float
    face: float | None = None  # rad, for a ball against a wall
    ball: tuple[float, float] | None = None

    @property
    def xy(self) -> tuple[float, float]:
        return self.x, self.y

    def distance(self, x: float, y: float) -> float:
        return math.hypot(self.x - x, self.y - y)

    def same(self, other: Goal | None) -> bool:
        return other is not None and self.kind is other.kind and self.distance(*other.xy) < SAME


@njit
def _walls(solid, balls):
    """How far each ball is from the nearest structure, and the direction off it."""
    out = np.empty((balls.shape[0], 3))
    for k in range(balls.shape[0]):
        out[k, 0] = nearest(solid, balls[k, 0], balls[k, 1])[0]
        out[k, 1], out[k, 2] = away_from(solid, balls[k, 0], balls[k, 1])
    return out


@nb.njit("i8[:](f8[:, :], b1[:])", cache=True, error_model="numpy")
def _company(balls, ok):
    """How many balls lie around each that is `ok`, itself too, up to 6."""
    out = np.zeros(balls.shape[0], np.int64)
    for k in np.flatnonzero(ok):
        for n in range(balls.shape[0]):
            dx, dy = balls[n, 0] - balls[k, 0], balls[n, 1] - balls[k, 1]
            if abs(dx) < 0.5 and abs(dy) < 0.5 and math.hypot(dx, dy) < 0.5:
                out[k] += 1
                if out[k] == 6:
                    break
    return out


@nb.njit("f8[:, :](f8[:, :], i8[:, :])", cache=True, error_model="numpy")
def _first_direction(dist, cells):
    """The direction the route from the origin of `dist` to each cell sets off in."""
    out = np.zeros((cells.shape[0], 2))
    for k in range(cells.shape[0]):
        i, j = cells[k]
        if not np.isfinite(dist[i, j]):
            continue
        pts = descend(dist, i, j, 400)
        a, b = pts[-1], pts[max(len(pts) - 9, 0)]
        n = python_hypot(b[0] - a[0], b[1] - a[1])
        if n > 0.0:
            out[k, 0], out[k, 1] = (b[0] - a[0]) / n, (b[1] - a[1]) / n
    return out


@nb.njit("b1[:](f8[:, :], f8[:, :], f8[:, :], f8[:, :], b1, f8, f8, f8)", cache=True)
def _can_pass(pts, trenches, spots, hubs, red, length, line, middle):
    out = np.zeros(pts.shape[0], np.bool_)
    for k in range(pts.shape[0]):
        x, y = pts[k]
        if not line + WORST < (length - x if red else x) < PASS_FAR:
            continue
        for r in range(trenches.shape[0]):
            x0, y0, x1, y1 = trenches[r]
            if x0 - 0.3 < x < x1 + 0.3 and y0 < y < y1:
                break
        else:
            out[k] = passes_from(x, y, spots, hubs, middle) >= 0
    return out


def fastest_shot(
    config, pose, way, top: float, to, passes=False, robot=0
) -> tuple[float, aiming.Shot]:
    """The highest speed up to `top` at which a robot at `pose` (x, y, z, yaw), driving along the
    unit vector `way`, can launch at the point `to` (x, y, z), into our hub or as a pass, and that
    shot; `ok` is False when there is none. The one place that knows what the shooter can do: where
    balls are collected and how fast the robot drives with one due both follow it."""
    for share in SLOWER:
        speed = share * top
        shot = aiming.shot(config, pose, (speed * way[0], speed * way[1], 0.0), to,
                           PASS_SHORT if passes else None, robot)  # fmt: skip
        if passes and shot.why == aiming.TOO_CLOSE and shot.miss < PASS_LONG:
            shot = replace(shot, ok=True, why="")
        if shot.ok:
            break
    return speed, shot


class Goals(Passes):
    def __init__(self, field: FieldMap, size: tuple[float, float],
                 zone: tuple[float, float, float, float], red: bool, hubs: np.ndarray):  # fmt: skip
        """`size`: of the field, wall to wall. `hubs`: the rectangles of both hubs."""
        super().__init__(size, zone, red, hubs)
        self.field = field
        mid = self.width / 2.0
        spots = [(2.7, mid + dy) for dy in (-2.8, -1.6, 0.0, 1.6, 2.8)] + [
            (1.9, mid + dy) for dy in (-1.3, 1.3)
        ]
        self.spots = [(self.length - x, self.width - y) if red else (x, y) for x, y in spots]
        home = [field.distances(*s) for s in self.spots]
        self.to_zone = np.minimum.reduce(home)

    def on_our_half(self, x):
        """Whether a ball there can be fetched in AUTO (G403)."""
        return self.depth(x) < self.length / 2.0 - CENTER_KEEP

    def bumpers_in_zone(self, x: float, yaw: float) -> bool:
        """Whether any part of the bumpers is within our ALLIANCE ZONE."""
        return self.depth(x) - HALF * (abs(math.cos(yaw)) + abs(math.sin(yaw))) < self.line

    def may_launch(self, x: float, y: float, yaw: float) -> bool:
        """G407 asks for BUMPERS partially or fully within our ALLIANCE ZONE; this asks for all of
        them, which leaves nothing to argue about."""
        reach = HALF * (abs(math.cos(yaw)) + abs(math.sin(yaw)))
        inside = self.depth(x) + reach < self.line - INSIDE
        return inside and not self.field.trench_at(x, y, MUZZLE)

    def can_pass(self, x: float, y: float) -> bool:
        """Whether a robot there, all of it out of our zone, can pass to our side."""
        return bool(self.can_pass_from(np.array(((x, y),), float))[0])

    def can_pass_from(self, pts: np.ndarray) -> np.ndarray:
        """`can_pass` for every point."""
        return _can_pass(pts, self.field.trench_rects, self._to, self._rects, self.red,
                         self.length, self.line, self.width / 2.0)  # fmt: skip

    def pass_aim(self, x: float, y: float) -> tuple[float, float]:
        return self.landing(x, y) or self.aside(x, y)

    def _price(self, cells, xy, dist, heading, robots):
        """Seconds to each candidate: the route, the turn it asks for, robots near it."""
        price = dist[cells[:, 0], cells[:, 1]] / CRUISE
        if heading is not None:
            ways = _first_direction(dist, cells)
            turn = ways @ heading
            price += TURN_PRICE * np.where(turn < 0.3, 0.3 - turn, 0.0)
        for r in robots:
            soon = r[:2] + 0.8 * r[2:]
            d = np.minimum(np.hypot(*(xy - r[:2]).T), np.hypot(*(xy - soon).T))
            price += np.where(d < CROWDED, 4.0, 0.0) + np.where(d < 2.2, 1.0, 0.0)
        return price

    def _stands(self, state):
        """Every ball on the carpet that can be had: the ball, where the robot's centre goes for it
        and whether that is up against a wall."""
        f = self.field
        free = (state.fuel_state == int(FuelState.IN_PLAY)) & (state.fuel_pos[:, 2] < 0.3)
        balls = state.fuel_pos[free][:, :2].astype(float)
        speed = np.hypot(*state.fuel_vel[free][:, :2].T)
        cells = np.clip((balls / CELL).astype(int), 0, (f.nx - 1, f.ny - 1))
        wall = f.clear[cells[:, 0], cells[:, 1]] <= OPEN
        off = _walls(f.solid, balls)
        stand = balls + np.where(wall, STANDOFF - off[:, 0], 0.0)[:, None] * off[:, 1:]
        cells = np.clip((stand / CELL).astype(int), 0, (f.nx - 1, f.ny - 1))
        room = f.clear[cells[:, 0], cells[:, 1]]
        ok = np.where(wall, (room > STANDOFF - 0.06) & (speed < 0.3), room > OPEN)
        return balls, stand, wall, cells, ok

    def stock(self, state, avoid=()) -> int:
        """Balls on our side that can be had."""
        balls, stand, _, _, ok = self._stands(state)
        for g in avoid:
            ok &= np.hypot(stand[:, 0] - g[0], stand[:, 1] - g[1]) > 0.5
        return int((ok & (self.depth(balls[:, 0]) < self.line)).sum())

    def pickup(self, start, heading, state, robots, dist, plan: Plan, auto: bool,
               avoid=(), keep: Goal | None = None, stay=STAY) -> Goal | None:  # fmt: skip
        """The ball from which each ball costs the least time; None when there is none to be had.
        `keep`, chosen before, stays unless another costs less by a share `stay`, or for as long
        as it can be had when that is 1."""
        balls, stand, wall, cells, ok = self._stands(state)
        if len(balls) == 0:
            return None
        route = dist[cells[:, 0], cells[:, 1]] / CRUISE
        depth = self.depth(balls[:, 0])
        ok &= np.isfinite(route)
        if plan is Plan.PASS:
            ok &= (depth > self.outside + 0.4) & (depth < PASS_FAR)
        else:
            ok &= depth < self.line
        if auto:
            ok &= self.on_our_half(balls[:, 0])
        leg = np.hypot(stand[:, 0] - start[0], stand[:, 1] - start[1])
        kept = self._kept(keep, stand, ok & (leg > np.where(wall, 0.12, REACHED_M)), plan)
        ok &= leg >= np.where(wall, 0.3, MIN_PICKUP)
        for g in avoid:
            ok &= np.hypot(stand[:, 0] - g[0], stand[:, 1] - g[1]) > np.where(wall, 0.5, 1.0)
        if plan is Plan.PASS:
            for dy in (0.0, -SHADOW, SHADOW):
                ok[np.flatnonzero(ok)] = self.can_pass_from(stand[ok] + (0.0, dy))
            if self.can_pass(*start):  # drive through where no pass can be made only at need
                legs = np.linspace(start, stand[ok], 6)[1:-1]
                clear = self.can_pass_from(legs.reshape(-1, 2)).reshape(4, -1).all(axis=0)
                if clear.any():
                    ok[np.flatnonzero(ok)] = clear
        if kept is not None:
            ok[kept] = True
        if not ok.any():
            return None
        near = _company(balls, ok).astype(float)
        extra = np.where(wall, NOSE_IN, 0.5)
        got = np.where(wall, np.minimum(near, 1.0 if plan is Plan.PASS else 2.0), near)
        rough = np.full(len(balls), np.inf)
        rough[ok] = (extra + route)[ok] / got[ok] - 0.02 * near[ok]
        best = np.argsort(rough)[:40]
        best = best[np.isfinite(rough[best])]
        if kept is not None:
            best = np.array([kept]) if stay >= 1.0 else np.append(best[best != kept], kept)
        price = self._price(cells[best], stand[best], dist, heading, robots)
        cost = (extra[best] + price) / got[best] - 0.02 * near[best]
        if kept is not None:
            cost[-1] -= max(stay * cost[-1], STAY_BALL_S)
        k = best[int(np.argmin(cost))]
        ball = float(balls[k, 0]), float(balls[k, 1])
        if not wall[k]:
            return Goal(Kind.PICKUP, *ball, ball=ball)
        face = math.atan2(balls[k, 1] - stand[k, 1], balls[k, 0] - stand[k, 0])
        return Goal(Kind.PICKUP, float(stand[k, 0]), float(stand[k, 1]), face, ball)

    def _kept(self, keep: Goal | None, stand, ok, plan: Plan) -> int | None:
        """The ball of the goal chosen before, if it can still be had."""
        if keep is None or keep.kind is not Kind.PICKUP:
            return None
        gap = np.where(ok, np.hypot(*(stand - keep.xy).T), np.inf)
        k = int(np.argmin(gap))
        if gap[k] >= SAME or (plan is Plan.PASS and not self.can_pass(*stand[k])):
            return None
        return k

    def _crosses(self, dist, xy) -> bool:
        """Whether the route there leads out of where a pass can be made and back into it."""
        route = self.field.descend(dist, *xy)[::-6]
        can = self.can_pass_from(route)
        return bool(can[int(np.argmin(can)) :].any()) and not can.all()

    def mark(self, start, opponents, held, keep: int | None = None) -> int:
        """Which of `opponents` (k, 2) to defend against: a near one, or one that holds balls."""
        price = np.hypot(*(opponents - start).T) - A_BALL_IS * held
        if keep is not None:
            price[keep] -= STAY_MARK
        return int(np.argmin(price))

    def post(self, start, x: float, y: float, climbs: bool = False) -> Goal:
        """Where a robot at `start` stands between an opponent at (x, y) and that robot's hub.
        `climbs`: it may be at its tower, where nobody touches it."""
        x0, y0, x1, y1 = self.hubs[0 if self.red else 1]
        hx, hy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        out = -1.0 if self.red else 1.0
        tx = hx + out * POST_BEHIND * (self.depth(x) < self.length - self.line - 0.4)
        way = math.atan2(hy - y, tx - x)
        for aside in POST_ASIDE:
            spot = self.field.make_room(x + POST_GAP * math.cos(way + aside),
                                        y + POST_GAP * math.sin(way + aside), start)  # fmt: skip
            near_tower = climbs and self.depth(spot[0]) > self.length - THEIR_TOWER
            clear = math.dist(spot, (x, y)) >= POST_NEAR and self.field.clearance(*spot) >= NEED
            if clear and not near_tower:
                return Goal(Kind.POST, *spot)
        return Goal(Kind.POST, *self.field.make_room(hx - out * POST_BEHIND, hy, start))

    def score(self, start, heading, robots, dist, avoid=(), keep: Goal | None = None) -> Goal:
        xy = np.array(self.spots)
        cells = np.array([self.field.cell(*s) for s in self.spots])
        price = self._price(cells, xy, dist, heading, robots)
        price += np.where(np.hypot(xy[:, 0] - start[0], xy[:, 1] - start[1]) < MIN_LEG, 10.0, 0.0)
        for g in avoid:
            price += np.where(np.hypot(xy[:, 0] - g[0], xy[:, 1] - g[1]) < 1.0, 10.0, 0.0)
        if self.can_pass(*start):
            price += [ACROSS if self._crosses(dist, s) else 0.0 for s in self.spots]
        if keep is not None and keep.kind is Kind.SCORE:
            price[np.hypot(*(xy - keep.xy).T) < SAME] -= STAY_SPOT_S
        k = int(np.argmin(price))
        return Goal(Kind.SCORE, *self.spots[k])
