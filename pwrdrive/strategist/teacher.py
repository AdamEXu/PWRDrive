"""The hand-written self-driving behind the strategist's interface: `Sighted` plays by what a policy
is told, `Teacher` makes its decisions as choices of a policy, without steering."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from pwrdrive.fsd.goals import SAME
from pwrdrive.fsd.path import ACCEL
from pwrdrive.fsd.pilot import AT_WALL, DT, PICKUP_SPEED, STANDOFF, Drive, Pilot

from . import kernel as sk
from .tracks import NOWHERE


@dataclass(frozen=True, slots=True)
class Wish:
    """In the field's frame. `stop`: the robot is to stand there. `paced`: the cap is not one the
    strategy needs (to wait, to back out), so it may be that of the way the driver takes."""

    x: float
    y: float
    stop: bool
    fuel: int
    cap: float
    paced: bool = False


AHEAD = 4.0  # m of the way that the cap looks at
SLACK = 1.15


def cap_for(v: float) -> float:
    return min(sk.CAPS, key=lambda c: abs(math.log(c / max(v, 0.1))))


class Sighted(Pilot):
    """Self-driving by what `Interface.informed` tells it: it leaves out the robots it has no track
    of, and allows for fuel by a wall that does not stay where it was seen. It plans and steers by
    the pose as published, and shoots by `state.now`, as the interface does for a policy."""

    def _point(self, state, x, y, yaw) -> None:
        now = getattr(state, "now", state)
        super()._point(now, *map(float, now.robot_pose[self.robot]))

    def _others(self, state) -> np.ndarray:
        robots = super()._others(state)
        return robots[robots[:, 0] > 0.5 * NOWHERE[0]]

    def _reached(self, state, x: float, y: float) -> bool:
        g = self.goal
        if g.face is None or g.distance(x, y) >= 0.7:
            return super()._reached(state, x, y)
        left = np.hypot(state.fuel_pos[:, 0] - g.ball[0], state.fuel_pos[:, 1] - g.ball[1])
        return g.distance(x, y) <= AT_WALL or not (left[state.fuel_state == 0] < SAME).any()


class Teacher(Sighted):
    def _follow(self, state, x, y, yaw, robots) -> Drive:
        self._backing = max(self._backing - 1, 0)
        return Drive(shoot=self._collect)

    def _fuel(self) -> int:
        if not self._collect:
            return sk.CLOSED
        if self._at_hub:
            return sk.HUB
        to = self.goals.landing(*self._ahead(self._way))
        if to is None:
            return sk.LOB + sk.ASIDE
        high = to[1] > 0.5 * self.goals.width
        return sk.LOB + int(high != self.goals.red)

    def wish(self, state, R=None, F=None, ball: bool = False) -> Wish:
        """What it wants for the next half second: a point far enough ahead on its path, by the
        cells of the rule `R` if there is one; with `ball` the ball itself that it goes for."""
        x, y = self._now
        fuel, p = self._fuel(), self.path
        robots = self._others(state)
        if self._backing:
            wx, wy = self._way_out
            return Wish(x + sk.MIN_SWEEP * wx, y + sk.MIN_SWEEP * wy, False, fuel, sk.CAPS[0])
        side = self._off_bump(x, y, float(state.robot_vel[self.robot, 0]), robots)
        if side:
            return Wish(x + sk.MIN_SWEEP * side, y, False, fuel, sk.CAPS[1])
        if p is None:
            return Wish(x, y, True, fuel, sk.CAPS[1])
        k = int(np.argmin(np.hypot(*(p.xy[:15] - (x, y)).T)))
        v = float(np.interp(np.linspace(0.1, 0.8, 8) + p.s[k], p.s, p.v).mean())
        end = len(p.xy) - 1
        g = self.goal
        if self._waiting():
            left = max(g.distance(x, y) - STANDOFF, 0.0)
            v = max(left / max(self._opens - 0.7, 0.1), 0.3)
            end = max(int(np.searchsorted(p.s, p.s[k] + left)), k)
            if left < sk.MIN_SWEEP:
                return Wish(*map(float, p.xy[min(end, len(p.xy) - 1)]), True, fuel, max(v, 0.5))
        elif g.face is not None and g.distance(x, y) < sk.MIN_SWEEP and not ball:
            return Wish(g.x, g.y, True, fuel, v)
        paced = not self._waiting()
        if ball:
            return Wish(*(g.ball or g.xy), False, fuel, v, paced)
        n = k
        while n < end:
            n += 1
            px, py = p.xy[n]
            if R is not None:
                px, py = own_cell(R, F, px, py, self.goals.red)
            if math.dist((px, py), (x, y)) >= sk.MIN_SWEEP:
                break
        return Wish(float(p.xy[n, 0]), float(p.xy[n, 1]), False, fuel, v, paced)

    def pace(self, corners: np.ndarray, state) -> float:
        """The highest of the caps with which the robot, driving that way until the next choice,
        can still slow down in time for what lies on it."""
        s = np.concatenate(([0.0], np.cumsum(np.hypot(*np.diff(corners, axis=0).T))))
        at = np.arange(0.0, min(s[-1], AHEAD) + 0.05, 0.1)
        pts = np.column_stack([np.interp(at, s, corners[:, k]) for k in (0, 1)])
        most = self._caps(pts, state) if len(pts) > 2 else np.full(1, PICKUP_SPEED)
        for cap in sorted(sk.CAPS, reverse=True):
            left = np.maximum(at[: len(most)] - cap * sk.PERIOD * DT, 0.0)
            if (cap <= SLACK * np.sqrt(most**2 + 2.0 * ACCEL * left)).all():
                return cap
        return sk.CAPS[0]


def own_cell(R, F, x, y, red) -> tuple[float, float]:
    """The centre, in the field's frame, of the nearest cell a robot can stand in."""
    if red:
        x, y = F.length - x, F.width - y
    cx, cy, _ = R.spots[sk.nearest_cell(F, R, x, y)]
    return (F.length - cx, F.width - cy) if red else (cx, cy)
