"""Where a ball clears the rim of our hub. It has to come down steeply enough, so the robot must
stay off the hub, the farther the faster it drives at it."""

from __future__ import annotations

import math

import numpy as np

from pwrdrive.config.models import Config
from pwrdrive.core import aiming

from .field_map import CELL, FieldMap

CLOSING = np.linspace(-2.4, 2.4, 9)  # m/s towards the hub
ASIDE = np.linspace(0.0, 2.4, 4)  # m/s across the way there
FARTHEST = 4.5  # m, a shot goes in from there at any of these speeds
ROOM = 0.05  # m more than it takes
KEEP_OFF = 0.15  # m, the same for a route
AT_MOUTH = 0.5  # m from the robot's centre to a ball as it is taken in
PRICE = 0.5, 3.0  # added to a metre of route that is too close, and more for each metre it is so


class Rim:
    def __init__(self, config: Config, robot: int, hub: tuple[float, float, float], z: float,
                 field: FieldMap, red: bool):  # fmt: skip
        self.hub = np.array(hub[:2])
        self._way = config.feed_times(robot)[0]
        out = 1.0 if red else -1.0
        yaw = math.pi if red else 0.0

        def goes_in(away: float, closing: float, aside: float) -> bool:
            pose = hub[0] + out * away, hub[1], z, yaw
            return aiming.shot(config, pose, (-out * closing, aside, 0.0), hub, robot=robot).ok

        def nearest(closing: float, aside: float) -> float:
            near, far = 0.8, FARTHEST
            for _ in range(9):
                mid = 0.5 * (near + far)
                near, far = (near, mid) if goes_in(mid, closing, aside) else (mid, far)
            return far

        self._nearest = np.array([[nearest(c, a) for a in ASIDE] for c in CLOSING])
        x, y = ((np.arange(n) + 0.5) * CELL for n in (field.nx, field.ny))
        away = np.hypot(x[:, None] - hub[0], y[None] - hub[1])
        inside = self.standing + KEEP_OFF - away
        self.price = np.where(inside > 0.0, PRICE[0] + PRICE[1] * inside, 0.0)

    @property
    def standing(self) -> float:
        """The nearest to the hub's middle that a robot at rest scores from."""
        return float(self._nearest[len(CLOSING) // 2, 0])

    def nearest(self, closing, aside):
        """The same for a robot that drives at `closing` m/s towards the hub and `aside` across."""
        i = np.clip((closing - CLOSING[0]) / (CLOSING[1] - CLOSING[0]), 0.0, len(CLOSING) - 1.001)
        j = np.clip(np.abs(aside) / ASIDE[1], 0.0, len(ASIDE) - 1.001)
        a, b = np.floor(i).astype(int), np.floor(j).astype(int)
        u, v, t = i - a, j - b, self._nearest
        return (1 - u) * ((1 - v) * t[a, b] + v * t[a, b + 1]) + u * (
            (1 - v) * t[a + 1, b] + v * t[a + 1, b + 1]
        )

    def _clears(self, at, way, speed):
        """Whether a ball let go at each of `at` by a robot driving along `way` goes in."""
        to = self.hub - at
        away = np.maximum(np.hypot(*to.T), 1e-6)
        closing = (way * to).sum(axis=1) / away
        aside = np.sqrt(np.maximum(1.0 - closing**2, 0.0))
        return away >= self.nearest(speed * closing, speed * aside) + ROOM

    def scores(self, start, balls, stand, wall, speeds) -> np.ndarray:
        """Which balls, fetched straight from `start` at one of `speeds`, are ready to leave where
        they go in. At a `wall` the robot stops to take one."""
        way = balls - start
        way /= np.maximum(np.hypot(*way.T), 1e-6)[:, None]
        moving = np.zeros(len(balls), bool)
        for v in speeds:
            moving |= self._clears(balls + (v * self._way - AT_MOUTH) * way, way, v)
        return np.where(wall, self._clears(stand, way, 0.0), moving)

    def in_reach(self, stand, wall, speed: float) -> np.ndarray:
        """Which balls can be scored at all, passing the hub if need be."""
        away = np.hypot(*(stand - self.hub).T)
        return away >= np.where(wall, self.standing, self.nearest(0.0, speed)) + ROOM
