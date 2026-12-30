"""The driver's fuel map made steady to look at, for ``/dash/game/fuel`` alone.

The driver's own map takes over most of a cell at every look, 12.5 times a second, and smears balls
into the hubs, where no camera can look. Here the balls in a cell follow the map's over about
``SETTLE_S`` of simulation time, and the hubs are known to be empty. A cell that was unknown takes
the map's balls at once, and ``seen`` is the map's own everywhere else, so nothing is made to look
better known than it is."""

from __future__ import annotations

import math
from collections.abc import Iterable

import numpy as np

from pwrdrive.dash_sim import contract as c

SETTLE_S = 0.5
UNKNOWN = 0.05  # of `seen`: at or below it the map too starts a cell over


def hub_cells(hubs: Iterable[dict]) -> np.ndarray:
    """[row, col]: whether the cell's centre is in one of a field file's ``hubs``."""
    x = (np.arange(c.FUEL_COLS) + 0.5) * c.FUEL_CELL_MM / 1000
    y = (np.arange(c.FUEL_ROWS)[:, None] + 0.5) * c.FUEL_CELL_MM / 1000
    inside = np.zeros((c.FUEL_ROWS, c.FUEL_COLS), bool)
    for hub in hubs:
        (hx, hy), (half_x, half_y) = hub["center"], hub["half"][:2]
        inside |= (abs(x - hx) < half_x) & (abs(y - hy) < half_y)
    return inside


class FuelDisplay:
    def __init__(self, hubs: Iterable[dict]):
        self.hubs = hub_cells(hubs)
        self.forget()

    def forget(self) -> None:
        self.time = math.inf
        self.balls = self.known = None

    def look(self, sim_time: float, amount: np.ndarray, seen: np.ndarray) -> None:
        """Every look of the driver's, also those that are not sent. Its arrays are only read."""
        if sim_time <= self.time:
            self.balls = amount.astype(np.float64)
        else:
            share = -math.expm1((self.time - sim_time) / SETTLE_S)
            follows = (self.known > UNKNOWN) & (seen > UNKNOWN)
            self.balls = np.where(follows, self.balls + share * (amount - self.balls), amount)
        self.time, self.known = sim_time, seen.copy()

    def shown(self) -> tuple[np.ndarray, np.ndarray]:
        """``balls`` and ``seen`` as `contract.pack_fuel` takes them."""
        return np.where(self.hubs, 0.0, self.balls), np.where(self.hubs, 1.0, self.known)
