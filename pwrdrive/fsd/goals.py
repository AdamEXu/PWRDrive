"""Where to go next: hand-written rules, nothing learned.

The robot stores nothing: a ball taken in is launched moments later, so balls are collected where
they can be launched from. Balls on our side are shot into our hub while it pays; out in the
neutral zone they are passed to our side. A pickup goal is a ball, priced by the seconds each ball
costs from there; a scoring goal is a spot in our own alliance zone to drive through."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum

import numpy as np

from pwrdrive.core import ballistics
from pwrdrive.core.fuel import FuelState

from .field_map import CELL, HALF, REACH, FieldMap, njit
from .field_map import _signed as nearest
from .field_map import away as away_from

REACHED_M = 0.35  # m from the robot's centre to the goal
CRUISE = 2.4  # m/s, what a metre of route is priced at
MIN_LEG = 1.5  # m, a scoring goal is never chosen closer than this to the one before it
MIN_PICKUP = 0.8  # m, the same for a pickup goal
MUZZLE = 0.15  # m from a trench roof the robot's centre stays while it fires
INSIDE = 0.10  # m from the line to the nearest bumper when launching at the hub
TURN_PRICE = 2.5  # s for each unit of cosine a turn is sharper than about 70 degrees
CROWDED = 1.4  # m, another robot this close to a goal makes it a bad one
CENTER_KEEP = 1.0  # m, how far short of the centre line AUTO keeps us (G403)
OPEN = 0.75  # m of clearance from which a ball can be driven over
STANDOFF = REACH + 0.10  # m from a wall at which the intake takes a ball lying against it
NOSE_IN = 1.5  # s, what driving up to a wall and back costs
PASS_DEPTH, PASS_SIDE = 2.9, 2.3  # m from our wall and from the hub's middle: where passes land
CARRY = 0.7  # m a ball aimed at a point as high as the hub flies on before it is down
PASS_FAR = 10.2  # m from our wall, the farthest ball fetched for a pass
ACROSS = 4.0  # s, the price of driving home past where no pass can be made
SHADOW = 0.6  # m a ball lies clear of where the hub is in the way: the robot moves on with it
NEAREST = 1.5  # m, the shortest distance the shooter is set for
# Whether the robot code leads a moving shot by the time its ball is in the air. While it does not,
# the point it is given is corrected here and the robot slows to FIRING_SPEED for shots at the hub.
AIMS_WHILE_MOVING = False
FIRING_SPEED = 1.3  # m/s
SHORTEST = 2.0  # m, the shortest pass
WORST = HALF * math.sqrt(2.0)  # m the bumpers reach from the centre, whichever way it faces
LANDS = 0.35  # m inside the edges of our zone that a pass must come down
HUB_KEEP = 0.7  # m a pass stays off both hubs, seen from above: nobody takes it for a shot


class Kind(Enum):
    PICKUP = "pickup"
    SCORE = "score"
    POINT = "point"  # given from outside: the robot stops there


class Plan(Enum):
    SCORE = "score"  # shoot the balls on our side
    PASS = "pass"  # move balls there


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


@njit
def _walls(solid, balls):
    """How far each ball is from the nearest structure, and the direction off it."""
    out = np.empty((balls.shape[0], 3))
    for k in range(balls.shape[0]):
        out[k, 0] = nearest(solid, balls[k, 0], balls[k, 1])[0]
        out[k, 1], out[k, 2] = away_from(solid, balls[k, 0], balls[k, 1])
    return out


def in_the_air(far: float, rise: float) -> float:
    """Seconds until a ball aimed at a point `far` m off and `rise` above the muzzle is there."""
    speed = float(ballistics.required_speed(far, rise))
    return far / (speed * math.cos(ballistics.LAUNCH_ELEVATION))


def aim_for(start, vel, to, rise: float, carry: float = 0.0) -> tuple[float, float]:
    """Where a robot moving at `vel` has to point for the ball to come down at `to`. The robot code
    turns the turret, and sets the wheels, for the point it is given less its own motion over
    `ballistics.flight_time`, about twice what the ball takes; this works back from there.
    `carry`: m the ball flies on below the height of the hub's opening."""
    rx, ry = to[0] - start[0], to[1] - start[1]
    if AIMS_WHILE_MOVING:
        far = max(math.hypot(rx, ry), 1e-6)
        k = max(far - carry, NEAREST) / far
        return start[0] + k * rx, start[1] + k * ry
    dx, dy = rx, ry
    for _ in range(6):
        d = max(math.hypot(dx, dy), NEAREST)
        t, k = in_the_air(d, rise), (d + carry) / d
        dx, dy = rx / k - vel[0] * t, ry / k - vel[1] * t
    far = math.hypot(dx, dy)
    if far < NEAREST:
        dx, dy = (v * NEAREST / max(far, 1e-6) for v in (dx, dy))
    ax, ay = dx, dy
    for _ in range(25):
        t = float(ballistics.flight_time(math.hypot(ax, ay)))
        ax, ay = dx + vel[0] * t, dy + vel[1] * t
    return start[0] + ax, start[1] + ay


def fastest_shot() -> float:
    """The speed to slow to for a shot at the hub, in m/s."""
    return math.inf if AIMS_WHILE_MOVING else FIRING_SPEED


def hub_shot(start, vel, hub, rise: float) -> tuple[bool, tuple[float, float]]:
    """Whether a ball launched at the hub from here, moving like this, can go in, and the point to
    aim at. The one place that knows: where balls are collected, how fast the robot drives with one
    due and where the turret points all follow it."""
    can = math.dist(start, hub) > NEAREST and math.hypot(*vel) < fastest_shot() + 0.01
    return can, aim_for(start, vel, hub, rise)


class Goals:
    def __init__(self, field: FieldMap, size: tuple[float, float],
                 zone: tuple[float, float, float, float], red: bool, hubs: np.ndarray):  # fmt: skip
        """`size`: of the field, wall to wall. `hubs`: the rectangles of both hubs."""
        self.field, self.red, self.hubs = field, red, hubs
        self.length, self.width = size
        self.line = zone[2] - zone[0]
        self._middle = [(0.5 * (a + c), 0.5 * (b + d)) for a, b, c, d in hubs]
        mid = self.width / 2.0
        spots = [(2.7, mid + dy) for dy in (-2.8, -1.6, 0.0, 1.6, 2.8)] + [
            (1.9, mid + dy) for dy in (-1.3, 1.3)
        ]
        self.outside = max(self.length - r[0] if red else r[2] for r in hubs
                           if (r[0] > self.length / 2.0) == red)  # fmt: skip
        self.spots = [(self.length - x, self.width - y) if red else (x, y) for x, y in spots]
        home = [field.distances(*s) for s in self.spots]
        self.to_zone = np.minimum.reduce(home)

    def depth(self, x):
        """Metres from our alliance wall."""
        return self.length - x if self.red else x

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

    def landing(self, x: float, y: float) -> tuple[float, float] | None:
        """Where a pass from here comes down: on our side, past the nearer side of the hub if the
        way there is clear of both hubs, else past the other."""
        at, mid = self.length - PASS_DEPTH if self.red else PASS_DEPTH, self.width / 2.0
        for side in (1.0, -1.0) if y > mid else (-1.0, 1.0):
            to = at, mid + side * PASS_SIDE
            if math.dist(to, (x, y)) >= SHORTEST and self.pass_lands(np.linspace((x, y), to, 40)):
                return to
        return None

    def aside(self, x: float, y: float) -> tuple[float, float]:
        """Where a ball that has to go now lands when neither the hub nor our side can be had from
        here: on the floor, away from both hubs."""
        k = min(range(2), key=lambda k: math.dist(self._middle[k], (x, y)))
        dx, dy = x - self._middle[k][0], y - self._middle[k][1]
        far = max(math.hypot(dx, dy), 1e-6)
        to = x + SHORTEST * dx / far, y + SHORTEST * dy / far
        return min(max(to[0], LANDS), self.length - LANDS), min(max(to[1], LANDS),
                                                               self.width - LANDS)  # fmt: skip

    def can_pass(self, x: float, y: float) -> bool:
        """Whether a robot there, all of it out of our zone, can pass to our side."""
        outside = self.line + WORST < self.depth(x) < PASS_FAR
        return outside and not self.field.trench_at(x, y, 0.3) and self.landing(x, y) is not None

    def pass_aim(self, x, y, vel, rise: float) -> tuple[float, float]:
        """Where to point for a pass to come down at `landing`, or `aside` when there is none.
        `rise`: how far the hub's opening is above the muzzle."""
        return aim_for((x, y), vel, self.landing(x, y) or self.aside(x, y), rise, CARRY)

    def pass_lands(self, arc: np.ndarray) -> bool:
        """Whether a pass along `arc`, (n, 2) points until it comes down, stays off the hubs and
        ends well inside our zone."""
        for x0, y0, x1, y1 in self.hubs:
            over = (arc[:, 0] > x0 - HUB_KEEP) & (arc[:, 0] < x1 + HUB_KEEP)
            if (over & (arc[:, 1] > y0 - HUB_KEEP) & (arc[:, 1] < y1 + HUB_KEEP)).any():
                return False
        depth, y = self.depth(arc[-1, 0]), arc[-1, 1]
        return LANDS < depth < self.line - LANDS and LANDS < y < self.width - LANDS

    def _price(self, cells, xy, dist, heading, robots):
        """Seconds to each candidate: the route, the turn it asks for, robots near it."""
        price = dist[cells[:, 0], cells[:, 1]] / CRUISE
        if heading is not None:
            ways = self._first_direction(dist, cells)
            turn = ways @ heading
            price += TURN_PRICE * np.where(turn < 0.3, 0.3 - turn, 0.0)
        for r in robots:
            soon = r[:2] + 0.8 * r[2:]
            d = np.minimum(np.hypot(*(xy - r[:2]).T), np.hypot(*(xy - soon).T))
            price += np.where(d < CROWDED, 4.0, 0.0) + np.where(d < 2.2, 1.0, 0.0)
        return price

    def _first_direction(self, dist, cells):
        """The direction the route from the origin of `dist` to each cell sets off in."""
        out = np.zeros((len(cells), 2))
        for k, (i, j) in enumerate(cells):
            if not np.isfinite(dist[i, j]):
                continue
            pts = self.field.descend(dist, (i + 0.5) * CELL, (j + 0.5) * CELL)
            a, b = pts[-1], pts[max(len(pts) - 9, 0)]
            n = math.hypot(b[0] - a[0], b[1] - a[1])
            if n > 0.0:
                out[k] = (b - a) / n
        return out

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
               avoid=()) -> Goal | None:  # fmt: skip
        """The ball from which each ball costs the least time; None when there is none to be had."""
        balls, stand, wall, cells, ok = self._stands(state)
        if len(balls) == 0:
            return None
        route = dist[cells[:, 0], cells[:, 1]] / CRUISE
        depth = self.depth(balls[:, 0])
        ok &= np.isfinite(route)
        ok &= np.hypot(stand[:, 0] - start[0], stand[:, 1] - start[1]) >= np.where(
            wall, 0.3, MIN_PICKUP)  # fmt: skip
        if plan is Plan.PASS:
            ok &= (depth > self.outside + 0.4) & (depth < PASS_FAR)
        else:
            ok &= depth < self.line
        if auto:
            ok &= self.on_our_half(balls[:, 0])
        for g in avoid:
            ok &= np.hypot(stand[:, 0] - g[0], stand[:, 1] - g[1]) > np.where(wall, 0.5, 1.0)
        if plan is Plan.PASS:
            for k in np.flatnonzero(ok):
                x, y = stand[k]
                ok[k] = all(self.can_pass(x, y + dy) for dy in (0.0, -SHADOW, SHADOW))
            if self.can_pass(*start):  # drive through where no pass can be made only at need
                legs = np.linspace(start, stand[ok], 6)[1:-1]
                clear = [all(self.can_pass(*q) for q in legs[:, n]) for n in range(ok.sum())]
                if any(clear):
                    ok[np.flatnonzero(ok)] = clear
        if not ok.any():
            return None
        near = np.zeros(len(balls))
        for k in np.flatnonzero(ok):
            near[k] = min((np.hypot(*(balls - balls[k]).T) < 0.5).sum(), 6)
        extra = np.where(wall, NOSE_IN, 0.5)
        got = np.where(wall, np.minimum(near, 1.0 if plan is Plan.PASS else 2.0), near)
        rough = np.full(len(balls), np.inf)
        rough[ok] = (extra + route)[ok] / got[ok] - 0.02 * near[ok]
        best = np.argsort(rough)[:40]
        best = best[np.isfinite(rough[best])]
        price = self._price(cells[best], stand[best], dist, heading, robots)
        k = best[int(np.argmin((extra[best] + price) / got[best] - 0.02 * near[best]))]
        ball = float(balls[k, 0]), float(balls[k, 1])
        if not wall[k]:
            return Goal(Kind.PICKUP, *ball, ball=ball)
        face = math.atan2(balls[k, 1] - stand[k, 1], balls[k, 0] - stand[k, 0])
        return Goal(Kind.PICKUP, float(stand[k, 0]), float(stand[k, 1]), face, ball)

    def _crosses(self, dist, xy) -> bool:
        """Whether the route there leads out of where a pass can be made and back into it."""
        route = self.field.descend(dist, *xy)[::-6]
        can = [self.can_pass(*q) for q in route]
        first = can.index(False) if False in can else len(can)
        return any(can[first:])

    def score(self, start, heading, robots, dist, avoid=()) -> Goal:
        xy = np.array(self.spots)
        cells = np.array([self.field.cell(*s) for s in self.spots])
        price = self._price(cells, xy, dist, heading, robots)
        price += np.where(np.hypot(xy[:, 0] - start[0], xy[:, 1] - start[1]) < MIN_LEG, 10.0, 0.0)
        for g in avoid:
            price += np.where(np.hypot(xy[:, 0] - g[0], xy[:, 1] - g[1]) < 1.0, 10.0, 0.0)
        if self.can_pass(*start):
            price += [ACROSS if self._crosses(dist, s) else 0.0 for s in self.spots]
        k = int(np.argmin(price))
        return Goal(Kind.SCORE, *self.spots[k])
