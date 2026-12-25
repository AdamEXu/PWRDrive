"""Where a pass to our side goes and whether a ball gets there: for self-driving, which chooses where
to pass from, and for the shooter, which lets no other ball go from outside our zone."""

from __future__ import annotations

import math

import numpy as np

from pwrdrive.core.exact import njit, python_hypot
from pwrdrive.jit_cache import nb

PASS_DEPTH, PASS_SIDE = 2.9, 2.3  # m from our wall and from the hub's middle: where passes land
PASS_SHORT, PASS_LONG = 0.7, 2.0  # m a pass may come down before and beyond where it is meant to
SHORTEST = 2.0  # m, the shortest pass
LANDS = 0.35  # m inside the edges of our zone that a pass must come down
HUB_KEEP = 0.7  # m a pass stays off both hubs, seen from above: nobody takes it for a shot
MUZZLE = 0.15  # m from a trench roof the robot's centre stays while it fires
INSIDE = 0.10  # m from the line to the nearest bumper when launching at the hub
POINTS = 40  # along a pass that are looked at


@njit
def _over(x, y, x0, y0, x1, y1):
    inside = (x > x0 - HUB_KEEP) & (x < x1 + HUB_KEEP)
    return inside & (y > y0 - HUB_KEEP) & (y < y1 + HUB_KEEP)


@nb.njit("b1(f8[:, :], f8[:, :])", cache=True)
def _crosses(arc, hubs):
    for h in range(hubs.shape[0]):
        x0, y0, x1, y1 = hubs[h]
        for k in range(arc.shape[0]):
            if _over(arc[k, 0], arc[k, 1], x0, y0, x1, y1):
                return True
    return False


@njit
def _straight_crosses(x, y, to_x, to_y, hubs):
    """`_crosses` for `np.linspace((x, y), (to_x, to_y), POINTS)`, to the same last digit."""
    dx, dy = to_x - x, to_y - y
    sx, sy = dx / (POINTS - 1), dy / (POINTS - 1)
    flat = sx == 0.0 or sy == 0.0
    for h in range(hubs.shape[0]):
        x0, y0, x1, y1 = hubs[h]
        if _over(to_x, to_y, x0, y0, x1, y1):
            return True
        for k in range(POINTS - 1):
            if flat:
                px, py = k / (POINTS - 1) * dx + x, k / (POINTS - 1) * dy + y
            else:
                px, py = k * sx + x, k * sy + y
            if _over(px, py, x0, y0, x1, y1):
                return True
    return False


@nb.njit("i8(f8, f8, f8[:, :], f8[:, :], f8)", cache=True)
def passes_from(x, y, spots, hubs, middle):
    """Which of `spots`, the lower one first, a pass from here can come down at; -1 for neither."""
    for k in (1, 0) if y > middle else (0, 1):
        to_x, to_y = spots[k]
        far = python_hypot(to_x - x, to_y - y) >= SHORTEST
        if far and not _straight_crosses(x, y, to_x, to_y, hubs):
            return k
    return -1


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
        self._rects = np.array(hubs, float).reshape(-1, 4)
        self._to = np.array(self._spots(-math.inf))

    def depth(self, x):
        """Metres from our alliance wall."""
        return self.length - x if self.red else x

    def _spots(self, y: float) -> list[tuple[float, float]]:
        at, mid = self.length - PASS_DEPTH if self.red else PASS_DEPTH, self.width / 2.0
        return [(at, mid + side * PASS_SIDE) for side in ((1.0, -1.0) if y > mid else (-1.0, 1.0))]

    def landing(self, x: float, y: float) -> tuple[float, float] | None:
        """Where a pass from here comes down: on our side, past the nearer side of the hub if the
        way there is clear of both hubs, else past the other."""
        k = passes_from(x, y, self._to, self._rects, self.width / 2.0)
        return None if k < 0 else (float(self._to[k, 0]), float(self._to[k, 1]))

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
        arc = np.asarray(arc, float)
        depth, y = self.depth(arc[-1, 0]), arc[-1, 1]
        inside = LANDS < depth < self.line - LANDS and LANDS < y < self.width - LANDS
        return bool(inside and not _crosses(arc, self._rects))
