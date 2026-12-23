"""Where a pass to our side goes and whether a ball gets there: for self-driving, which chooses where
to pass from, and for the shooter, which lets no other ball go from outside our zone."""

from __future__ import annotations

import math

import numpy as np

PASS_DEPTH, PASS_SIDE = 2.9, 2.3  # m from our wall and from the hub's middle: where passes land
PASS_SHORT, PASS_LONG = 0.7, 2.0  # m a pass may come down before and beyond where it is meant to
SHORTEST = 2.0  # m, the shortest pass
LANDS = 0.35  # m inside the edges of our zone that a pass must come down
HUB_KEEP = 0.7  # m a pass stays off both hubs, seen from above: nobody takes it for a shot
MUZZLE = 0.15  # m from a trench roof the robot's centre stays while it fires
INSIDE = 0.10  # m from the line to the nearest bumper when launching at the hub


class Passes:
    def __init__(self, size: tuple[float, float], zone: tuple[float, float, float, float],
                 red: bool, hubs: np.ndarray):  # fmt: skip
        """`size`: of the field, wall to wall. `hubs`: the rectangles of both hubs."""
        self.red, self.hubs = red, hubs
        self.length, self.width = size
        self.line = zone[2] - zone[0]
        self._middle = [(0.5 * (a + c), 0.5 * (b + d)) for a, b, c, d in hubs]
        self.outside = max(self.length - r[0] if red else r[2] for r in hubs
                           if (r[0] > self.length / 2.0) == red)  # fmt: skip

    def depth(self, x):
        """Metres from our alliance wall."""
        return self.length - x if self.red else x

    def _spots(self, y: float) -> list[tuple[float, float]]:
        at, mid = self.length - PASS_DEPTH if self.red else PASS_DEPTH, self.width / 2.0
        return [(at, mid + side * PASS_SIDE) for side in ((1.0, -1.0) if y > mid else (-1.0, 1.0))]

    def landing(self, x: float, y: float) -> tuple[float, float] | None:
        """Where a pass from here comes down: on our side, past the nearer side of the hub if the
        way there is clear of both hubs, else past the other."""
        for to in self._spots(y):
            if math.dist(to, (x, y)) >= SHORTEST and self.pass_lands(np.linspace((x, y), to, 40)):
                return to
        return None

    def has_landing(self, xy: np.ndarray) -> np.ndarray:
        """Whether there is a `landing` from each row of `xy`."""
        found = np.zeros(len(xy), bool)
        for to in self._spots(0.0):
            arc = np.linspace(xy, np.broadcast_to(to, xy.shape), 40)
            hit = np.zeros(len(xy), bool)
            for x0, y0, x1, y1 in self.hubs:
                over = (arc[..., 0] > x0 - HUB_KEEP) & (arc[..., 0] < x1 + HUB_KEEP)
                over &= (arc[..., 1] > y0 - HUB_KEEP) & (arc[..., 1] < y1 + HUB_KEEP)
                hit |= over.any(axis=0)
            found |= ~hit & (np.hypot(*(xy - to).T) >= SHORTEST) & self.pass_lands(np.array([to]))
        return found

    def next_landing(self, x: float, y: float) -> tuple[float, float]:
        """Where to point while there is no pass from here: at the nearer spot."""
        return self._spots(y)[0]

    def aside(self, x: float, y: float) -> tuple[float, float]:
        """Where a ball that has to go now lands when neither the hub nor our side can be had from
        here: on the floor, away from both hubs."""
        k = min(range(2), key=lambda k: math.dist(self._middle[k], (x, y)))
        dx, dy = x - self._middle[k][0], y - self._middle[k][1]
        far = max(math.hypot(dx, dy), 1e-6)
        to = x + SHORTEST * dx / far, y + SHORTEST * dy / far
        return min(max(to[0], LANDS), self.length - LANDS), min(max(to[1], LANDS),
                                                               self.width - LANDS)  # fmt: skip

    def pass_lands(self, arc: np.ndarray) -> bool:
        """Whether a pass along `arc`, (n, 2) points until it comes down, stays off the hubs and
        ends well inside our zone."""
        for x0, y0, x1, y1 in self.hubs:
            over = (arc[:, 0] > x0 - HUB_KEEP) & (arc[:, 0] < x1 + HUB_KEEP)
            if (over & (arc[:, 1] > y0 - HUB_KEEP) & (arc[:, 1] < y1 + HUB_KEEP)).any():
                return False
        depth, y = self.depth(arc[-1, 0]), arc[-1, 1]
        return LANDS < depth < self.line - LANDS and LANDS < y < self.width - LANDS
