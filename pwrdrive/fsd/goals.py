"""Where to go next: hand-written rules, nothing learned.

The robot fills up, drives home, empties itself on the move and goes out again. A pickup goal is a
ball with others around it, priced by the time a whole load takes from there; a scoring goal is a
spot in our own alliance zone to drive through while the shooter empties the robot."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum

import numpy as np

from pwrdrive.core.fuel import FuelState

from .field_map import CELL, FieldMap

REACHED_M = 0.35  # m from the robot's centre to the goal
CRUISE = 2.4  # m/s, what a metre of route is priced at
FULL = 3  # balls, all the robot holds
MIN_LEG = 1.5  # m, a scoring goal is never chosen closer than this to the one before it
MIN_PICKUP = 0.8  # m, the same for a pickup goal
BALL_TIME = 2.0  # s, what fetching one more ball from somewhere else costs
MUZZLE = 0.15  # m ahead of the robot's centre at most: past the trench roof before it fires
TURN_PRICE = 2.5  # s for each unit of cosine a turn is sharper than about 70 degrees
CROWDED = 1.4  # m, another robot this close to a goal makes it a bad one
CENTER_KEEP = 1.0  # m, how far short of the centre line AUTO keeps us (G403)


class Kind(Enum):
    PICKUP = "pickup"
    SCORE = "score"
    POINT = "point"  # given from outside: the robot stops there


@dataclass(frozen=True, slots=True)
class Goal:
    kind: Kind
    x: float
    y: float

    @property
    def xy(self) -> tuple[float, float]:
        return self.x, self.y

    def distance(self, x: float, y: float) -> float:
        return math.hypot(self.x - x, self.y - y)


class Goals:
    def __init__(self, field: FieldMap, zone: tuple[float, float, float, float], red: bool):
        self.field, self.red = field, red
        self.zone_line = zone[0] if red else zone[2]
        mid = field.width / 2.0
        spots = [(2.7, mid + dy) for dy in (-2.8, -1.6, 0.0, 1.6, 2.8)] + [
            (1.9, mid + dy) for dy in (-1.3, 1.3)
        ]
        if red:
            self.roof = max(x1 for _, _, x1, _ in field.roofs) + MUZZLE
        else:
            self.roof = min(x0 for x0, *_ in field.roofs) - MUZZLE
        self.spots = [(field.length - x, field.width - y) if red else (x, y) for x, y in spots]
        home = [field.distances(*s) for s in self.spots]
        self.to_zone = np.minimum.reduce(home)

    def in_zone(self, x: float) -> bool:
        """Whether a shot counts (G407: the bumper partly over our zone) and clears the trench."""
        return x > self.roof if self.red else x < self.roof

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

    def pickup(
        self, start, heading, state, robots, dist, need: int, auto: bool, avoid=()
    ) -> Goal | None:
        """The ball from which the `need` balls that fill the robot come home soonest."""
        f = self.field
        balls = state.fuel_pos[(state.fuel_state == int(FuelState.IN_PLAY))]
        balls = balls[balls[:, 2] < 0.3][:, :2].astype(float)
        if len(balls) == 0:
            return None
        cells = np.clip((balls / CELL).astype(int), 0, (f.nx - 1, f.ny - 1))
        ok = f.clear[cells[:, 0], cells[:, 1]] > 0.75
        ok &= np.isfinite(dist[cells[:, 0], cells[:, 1]])
        ok &= np.hypot(balls[:, 0] - start[0], balls[:, 1] - start[1]) >= MIN_PICKUP
        if auto:
            limit = f.length / 2.0
            ok &= (balls[:, 0] > limit + CENTER_KEEP) if self.red else (
                balls[:, 0] < limit - CENTER_KEEP)  # fmt: skip
        for g in avoid:
            ok &= np.hypot(balls[:, 0] - g[0], balls[:, 1] - g[1]) > 1.0
        if not ok.any():
            return None
        near = np.zeros(len(balls))
        for k in np.flatnonzero(ok):
            near[k] = min((np.hypot(*(balls - balls[k]).T) < 0.5).sum(), 6)
        worth = BALL_TIME * np.maximum(need - near, 0.0)
        worth += self.to_zone[cells[:, 0], cells[:, 1]] / CRUISE - 0.1 * near
        rough = worth + dist[cells[:, 0], cells[:, 1]] / CRUISE
        rough[~ok] = np.inf
        best = np.argsort(rough)[:40]
        best = best[np.isfinite(rough[best])]
        price = worth[best] + self._price(cells[best], balls[best], dist, heading, robots)
        k = best[int(np.argmin(price))]
        return Goal(Kind.PICKUP, float(balls[k, 0]), float(balls[k, 1]))

    def score(self, start, heading, robots, dist, avoid=()) -> Goal:
        xy = np.array(self.spots)
        cells = np.array([self.field.cell(*s) for s in self.spots])
        price = self._price(cells, xy, dist, heading, robots)
        price += np.where(np.hypot(xy[:, 0] - start[0], xy[:, 1] - start[1]) < MIN_LEG, 10.0, 0.0)
        for g in avoid:
            price += np.where(np.hypot(xy[:, 0] - g[0], xy[:, 1] - g[1]) < 1.0, 10.0, 0.0)
        k = int(np.argmin(price))
        return Goal(Kind.SCORE, *self.spots[k])
