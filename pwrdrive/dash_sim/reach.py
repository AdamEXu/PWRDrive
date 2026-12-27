"""Where our robot can stand on a plan field, and which of those spots it can get to."""

from __future__ import annotations

import math

import numpy as np

from pwrdrive.learned_driving.field import LANE_CLEARANCE, NAV_MAX, FieldArrays
from pwrdrive.learned_driving.geometry import keepout_gap, njit, route, route_table, structure_gap
from pwrdrive.learned_driving.shield import ShieldConfig, _off_square, _on_lanes
from pwrdrive.parts import nearest_cell, parts

CELL = 0.1
FIT_M = LANE_CLEARANCE  # m of bumper gap our robot needs where it stands
# m of bumper gap, however it is turned, at which the safety filter lets our robot turn on the spot:
# the filter's margin a second ahead.
TURN_M = ShieldConfig().margin + ShieldConfig().margin_growth
SQUARE = 0.04  # rad off square to the field that is as good as square
NEAR_M = 0.5  # m within which the best spot is looked for all round, finer than the cells
NO_ROUTE = 1e8  # route cost at and above which there is none
NOBODY = np.zeros((0, 2))
TURNS = np.radians(np.arange(0.0, 91.0, 3.0))


@njit
def _fits(F, x, y, yaw, half):
    return keepout_gap(F, x, y, yaw, half) >= FIT_M - 1e-9


@njit
def _turns(F, x, y, half):
    """Whether the safety filter lets our robot turn to any heading: on a lane it keeps the robot
    square, and elsewhere turning takes room for the corners."""
    return not _on_lanes(F, x, y) and keepout_gap(F, x, y, 0.0, 0.0) >= math.sqrt(2) * half + TURN_M


@njit
def _stands(F, x, y, yaw, half):
    square = abs(_off_square(yaw)) <= SQUARE
    return _fits(F, x, y, yaw, half) and (square or _turns(F, x, y, half))


@njit
def _nearby(F, x, y, yaw, half):
    if _stands(F, x, y, yaw, half):
        return x, y
    square = abs(_off_square(yaw)) <= SQUARE
    for ring in range(1, round(NEAR_M / 0.01) + 1):
        best, bx, by = -np.inf, x, y
        for k in range(72):
            a = k * math.pi / 36
            px, py = x + 0.01 * ring * math.cos(a), y + 0.01 * ring * math.sin(a)
            gap = keepout_gap(F, px, py, yaw, half)
            if gap < FIT_M - 1e-9 or gap <= best:
                continue
            if square or _turns(F, px, py, half):
                best, bx, by = gap, px, py
        if best > -np.inf:
            return bx, by
    return x, y


@njit
def _cost(F, x0, y0, x, y, table):
    route_table(F, x, y, table)
    return route(F, table, x0, y0, x, y)[0]


@njit
def _survey(F, half, nx, ny):
    """Per cell: whether our robot fits there, whether a route leads there, whether its centre
    can be there at all, whether it can turn there to any heading."""
    fits = np.zeros((nx, ny), np.bool_)
    routed, passable, turns = fits.copy(), fits.copy(), fits.copy()
    table = np.empty(NAV_MAX)
    m = F.nav.shape[0]
    for i in range(nx):
        for j in range(ny):
            x, y = (i + 0.5) * CELL, (j + 0.5) * CELL
            passable[i, j] = structure_gap(F, x, y, 0.0, 0.0) > 0.0
            fits[i, j] = _fits(F, x, y, 0.0, half)
            if fits[i, j]:
                turns[i, j] = _turns(F, x, y, half)
                route_table(F, x, y, table)
                routed[i, j] = m == 0 or table[:m].min() < NO_ROUTE
    return fits, routed, passable, turns


@njit
def _fitting(F, spots, yaw, half):
    out = spots.copy()
    for i in range(spots.shape[0]):
        for j in range(spots.shape[1]):
            if spots[i, j]:
                out[i, j] = _fits(F, (i + 0.5) * CELL, (j + 0.5) * CELL, yaw, half)
    return out


class Reach:
    def __init__(self, F: FieldArrays, half: float):
        self.F, self.half = F, half
        shape = math.ceil(F.length / CELL), math.ceil(F.width / CELL)
        self.fit, self.routed, passable, self.turns = _survey(F, half, *shape)
        self.part = parts(self.fit, passable)
        everywhere = set(np.unique(self.part[self.fit]).tolist())
        self._pockets = everywhere - set(self.part[self.fit & self.routed].tolist())
        self.table = np.empty(NAV_MAX)

    def fits(self, x: float, y: float, yaw: float = 0.0) -> bool:
        return bool(_fits(self.F, x, y, yaw, self.half))

    def cost(self, start: tuple[float, float], x: float, y: float) -> float:
        """Route cost, metres at top speed."""
        return float(_cost(self.F, *start, x, y, self.table))

    def _cell(self, x: float, y: float) -> tuple[int, int]:
        i = min(max(int(x / CELL), 0), self.part.shape[0] - 1)
        return i, min(max(int(y / CELL), 0), self.part.shape[1] - 1)

    def _open_to(self, start: tuple[float, float]) -> np.ndarray:
        """The spots a robot at `start` can get to: those a route leads to, but in a pocket too
        narrow for the routing every one there."""
        part = self.part[self._cell(*start)]
        if part in self._pockets:
            return self.fit & (self.part == part)
        routed = self.fit & self.routed
        return routed & (self.part == part) if part else routed

    def ok(self, start: tuple[float, float], x: float, y: float, yaw: float | None) -> bool:
        """Whether our robot at `start` can get to (x, y) and stand there, turned to `yaw` or,
        with None, square to the field."""
        here, there = self.part[self._cell(*start)], self.part[self._cell(x, y)]
        if not _stands(self.F, x, y, yaw or 0.0, self.half) or here not in (0, there):
            return False
        return self.cost(start, x, y) < NO_ROUTE or bool(there in self._pockets)

    def nearest(
        self,
        start: tuple[float, float],
        x: float,
        y: float,
        yaw: float | None,
        robots: np.ndarray = NOBODY,
        room: float = 0.0,
    ) -> tuple[float, float]:
        """The spot nearest to (x, y) that our robot can get to from `start`, `room` from the
        centres of `robots`."""
        if not len(robots):
            spot = _nearby(self.F, x, y, yaw or 0.0, self.half)
            if self.ok(start, *spot, yaw):
                return spot
        spots = self._open_to(start)
        if yaw is not None:
            square = abs(_off_square(yaw)) <= SQUARE
            spots = _fitting(self.F, spots, yaw, self.half) if square else spots & self.turns
        i, j = nearest_cell(spots, CELL, x, y, *start, robots, room)
        return (float(i + 0.5) * CELL, float(j + 0.5) * CELL) if i >= 0 else (x, y)

    def turned(self, x: float, y: float, yaw: float) -> float:
        """The heading nearest to `yaw` in which our robot fits at (x, y)."""
        for turn in TURNS:
            for side in (yaw + turn, yaw - turn):
                if self.fits(x, y, side):
                    return float(side)
        return yaw
