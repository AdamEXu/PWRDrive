"""Where a ball clears the rim of our hub. It has to come down steeply enough, so the robot must
stay off the hub."""

from __future__ import annotations

import math

import numpy as np

from pwrdrive.config.models import Config
from pwrdrive.core import aiming

from .field_map import CELL, FieldMap

NEAREST, FARTHEST = 0.8, 4.5  # m from the hub's middle: no shot goes in, every shot does
ROOM = 0.05  # m more than it takes
KEEP_OFF = 0.15  # m, the same for a route
PRICE = 0.5, 3.0  # added to a metre of route that is too close, and more for each metre it is so


class Rim:
    def __init__(self, config: Config, robot: int, hub: tuple[float, float, float], z: float,
                 field: FieldMap, red: bool, speed: float):  # fmt: skip
        """`speed`: at which balls are picked up."""
        self.hub = np.array(hub[:2])
        out = 1.0 if red else -1.0

        def nearest(across: float) -> float:
            near, far = NEAREST, FARTHEST
            for _ in range(9):
                mid = 0.5 * (near + far)
                pose = hub[0] + out * mid, hub[1], z, math.pi if red else 0.0
                ok = aiming.shot(config, pose, (0.0, across, 0.0), hub, robot=robot).ok
                near, far = (near, mid) if ok else (mid, far)
            return far

        # The nearest to the hub's middle that the robot scores from.
        self.standing, self.passing = nearest(0.0), nearest(speed)
        x, y = ((np.arange(n) + 0.5) * CELL for n in (field.nx, field.ny))
        away = np.hypot(x[:, None] - hub[0], y[None] - hub[1])
        inside = self.standing + KEEP_OFF - away
        self.price = np.where(inside > 0.0, PRICE[0] + PRICE[1] * inside, 0.0)

    def in_reach(self, stand: np.ndarray, wall: np.ndarray) -> np.ndarray:
        """Which balls can be scored at all: at a `wall` the robot stops, the others it takes on
        the way past the hub if need be."""
        away = np.hypot(*(stand - self.hub).T)
        return away >= np.where(wall, self.standing, self.passing) + ROOM
