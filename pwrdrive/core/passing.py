"""Where a pass to our side goes and whether a ball gets there: for self-driving, which chooses where
to pass from, and for the shooter, which lets no other ball go from outside our zone."""

from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np

from pwrdrive.core import aiming
from pwrdrive.core.ballistics import LAUNCH_ELEVATION, G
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
RAIL_KEEP = 0.7  # m inside the walls that a ball must come down, or it bounces over them
ENOUGH = 1.2  # m inside the walls, more is no better
WAYS = 36  # directions tried for a ball that has to go somewhere else
REACHES = 16  # ranges tried, the shortest first, for a robot that drives faster than that throws

_TAN = math.tan(LAUNCH_ELEVATION)


class Gun(NamedTuple):
    near: float  # m, the ranges the wheels can be set for, meant for a shot at the hub
    far: float
    rise: float  # m from the muzzle up to the hub's opening
    drop: float  # m from the muzzle down to a ball on the floor
    per_m: float  # rpm = per_m * range + base
    base: float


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


@njit
def _carry(gun, reach, share):
    """(m over the floor, s in the air) of a ball let go by wheels that are set for `reach` and turn
    at `share` of that."""
    across = share * reach * math.sqrt(G / (2.0 * (reach * _TAN - gun.rise)))
    climb = across * _TAN
    t = (climb + math.sqrt(climb * climb + 2.0 * G * gun.drop)) / G
    return across * t, t


@njit
def comes_down(gun, x, y, vx, vy, rpm, to_x, to_y):
    """Where a ball aimed at a point on the floor comes down if the robot lets it go now, with its
    wheels at `rpm`. The aim is that of `aiming.shot`."""
    low, high = gun.near, gun.far
    for k in range(25):
        reach = low if k == 0 else 0.5 * (low + high)
        far, t = _carry(gun, reach, 1.0)
        dx, dy = to_x - x - vx * t, to_y - y - vy * t
        if math.hypot(dx, dy) > far:
            low = reach
        elif k == 0:
            break
        else:
            high = reach
    way = math.atan2(dy, dx)
    far, t = _carry(gun, reach, max(rpm / (gun.per_m * reach + gun.base), 1.0))
    return x + vx * t + far * math.cos(way), y + vy * t + far * math.sin(way)


@njit
def _room(x, y, length, width):
    return min(x, length - x, y, width - y)


@njit
def keep_in(gun, length, width, line, hubs, x, y, vx, vy, rpm, to_x, to_y):
    """Where to aim a ball that is meant for a point on the floor and may leave now: there, unless
    it would leave the field, which it does near a wall because the shortest shot is 3 m long and
    the wheels take time to slow down. Then to where it stays in, clear of both hubs, in our zone
    if it can be. In the frame of our alliance, whose wall is at x = 0."""
    lx, ly = comes_down(gun, x, y, vx, vy, rpm, to_x, to_y)
    if _room(lx, ly, length, width) >= RAIL_KEEP:
        return to_x, to_y
    best = -math.inf
    for n in range(REACHES):
        reach = gun.near + n * (gun.far - gun.near) / (REACHES - 1)
        far, t = _carry(gun, reach, 1.0)
        hot, longer = _carry(gun, reach, max(rpm / (gun.per_m * reach + gun.base), 1.0))
        stays = False
        for k in range(WAYS):
            c, s = math.cos(2.0 * math.pi * k / WAYS), math.sin(2.0 * math.pi * k / WAYS)
            ax, ay = x + vx * t + far * c, y + vy * t + far * s
            bx, by = x + vx * longer + hot * c, y + vy * longer + hot * s
            room = min(_room(ax, ay, length, width), _room(bx, by, length, width))
            worth = min(room, ENOUGH) - 0.1 * max(ax, 0.0)
            if room < RAIL_KEEP:
                worth -= 10.0
            else:
                stays = True
            if _straight_crosses(x, y, ax, ay, hubs) or _straight_crosses(x, y, bx, by, hubs):
                worth -= 5.0
            if max(ax, bx) < line - LANDS:
                worth += 1.0
            if worth > best:
                best, to_x, to_y = worth, ax, ay
        if stays:
            break
    return to_x, to_y


def gun_of(config, robot: int) -> Gun:
    if not config.our_shooter.on(robot):
        raise ValueError(f"robot {robot} does not have our shooter")
    s, launch = config.shooter, config.launch(robot)
    muzzle = config.robot_params.robot_height / 2.0 + launch.turret_offset[2]
    rise = max(config.shooting.hub_opening_z - muzzle, aiming.LOWEST)
    near = aiming.shortest(config, launch, robot, rise)
    return Gun(near, max((s.max_rpm - s.rpm_intercept) / s.rpm_per_m, near), rise,
               muzzle - config.fuel.diameter / 2.0, s.rpm_per_m, s.rpm_intercept)  # fmt: skip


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
        ends = np.array((self.length, self.width) * 2)
        self._home_rects = np.roll(ends - self._rects, 2, axis=1) if red else self._rects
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

    def kept_in(self, gun: Gun, x: float, y: float, vel, rpm: float,
                to: tuple[float, float]) -> tuple[float, float]:  # fmt: skip
        """`keep_in`, in the field's frame."""
        s = -1.0 if self.red else 1.0

        def turned(px, py):
            return (self.length - px, self.width - py) if self.red else (px, py)

        return turned(*keep_in(
            gun, self.length, self.width, self.line, self._home_rects,
            *turned(x, y), s * vel[0], s * vel[1], rpm, *turned(*to),
        ))  # fmt: skip

    def pass_lands(self, arc: np.ndarray) -> bool:
        """Whether a pass along `arc`, (n, 2) points until it comes down, stays off the hubs and
        ends well inside our zone."""
        arc = np.asarray(arc, float)
        depth, y = self.depth(arc[-1, 0]), arc[-1, 1]
        inside = LANDS < depth < self.line - LANDS and LANDS < y < self.width - LANDS
        return bool(inside and not _crosses(arc, self._rects))
