"""What our robot's cameras make of the other robots: the tracker behind `/dash/robots`.

Detections come at camera rate from the true robots. A robot is missed more often the farther
it is, never seen through a hub or tower, and now and then hidden for a while (a robot in the
way, motion blur); coasting tracks grow their sigma and lose confidence, and one unseen for
DROP_S is dropped, so the robot comes back under a new id. A few false tracks appear and fade.
Heading is measured only from close up and velocity only once a track has a few hits.
`perfect=True` reports the truth: every robot, sigma 0, confidence 100%, age 0.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from . import contract as c

FRAME_LOOPS = 2  # cameras at 25 Hz
REUSE_S = 10.0
DROP_S = 1.5
NEAR_M, FAR_M = 3.0, 12.0
P_NEAR, P_FAR = 0.97, 0.5
SIGMA_M, SIGMA_PER_M = 0.04, 0.015
COAST_MPS = 0.6  # sigma grows this fast while unseen
HIDE_PER_S = 0.08
HIDE_S = (0.3, 2.5)
FALSE_PER_S = 0.05
FALSE_LIFE_S = (0.2, 1.0)
HEADING_M = 5.0
HEADING_SIGMA = math.radians(4.0)
HEADING_FRESH_S = 0.5
ALLIANCE_M = 9.0
VELOCITY_HITS = 4
ALPHA, BETA = 0.5, 0.15
OCCLUDERS = 4  # the first polygons of the 2026 field are the hubs and towers


class IdIssuer:
    """Section 9.4 robot rule 5: the next id after the last one issued, wrapping 255 to 1,
    never one in use or one dropped less than REUSE_S ago."""

    def __init__(self):
        self.last = 0
        self.dropped: dict[int, float] = {}

    def issue(self, t: float, in_use: set[int]) -> int | None:
        k = self.last
        for _ in range(255):
            k = k % 255 + 1
            if k in in_use or t - self.dropped.get(k, -math.inf) < REUSE_S:
                continue
            self.last = k
            return k
        return None

    def drop(self, track_id: int, t: float) -> None:
        self.dropped[track_id] = t


@dataclass
class Track:
    robot: int  # index in the world; -1 for a false track
    id: int  # 0 until an id is issued
    x: float
    y: float
    vx: float = 0.0
    vy: float = 0.0
    t: float = 0.0  # time of the estimate above
    seen: float = 0.0
    born: float = 0.0
    hits: int = 1
    sigma: float = 0.0  # of the last measurement
    heading: float | None = None
    heading_t: float = -math.inf
    alliance: int = c.Alliance.UNKNOWN
    conf: float = 1.0
    dies: float = math.inf


def _blocked(F, x0, y0, x1, y1) -> bool:
    for o in range(min(OCCLUDERS, len(F.poly_n))):
        v = F.poly_v[o, : F.poly_n[o]]
        lo, hi = v.min(0), v.max(0)
        t0, t1 = 0.0, 1.0
        for a0, d, mn, mx in ((x0, x1 - x0, lo[0], hi[0]), (y0, y1 - y0, lo[1], hi[1])):
            if abs(d) < 1e-12:
                if a0 < mn or a0 > mx:
                    break
                continue
            ta, tb = sorted(((mn - a0) / d, (mx - a0) / d))
            t0, t1 = max(t0, ta), min(t1, tb)
            if t0 > t1:
                break
        else:
            return True
    return False


class Tracker:
    def __init__(self, field, seed: int = 0, perfect: bool = False):
        self.F = field
        self.perfect = perfect
        self.rng = np.random.default_rng(seed ^ 0x7EA5)
        self.ids = IdIssuer()
        self.tracks: list[Track] = []
        self.hidden: dict[int, float] = {}
        self.loops = 0

    def step(self, t: float, us: tuple[float, float], robots: Sequence) -> None:
        """One 50 Hz loop; `robots` are `world.Robot`s, the truth, in world order from index 1."""
        self.loops += 1
        if self.perfect:
            self._perfect(t, robots)
        elif self.loops % FRAME_LOOPS == 0:
            self._frame(t, us, robots)
        self._prune(t)

    def _perfect(self, t, robots) -> None:
        by_robot = {k.robot: k for k in self.tracks}
        for j, r in enumerate(robots, 1):
            k = by_robot.get(j) or self._new(j, r.x, r.y, t)
            k.x, k.y, k.vx, k.vy, k.t, k.seen = r.x, r.y, r.vx, r.vy, t, t
            k.hits, k.sigma, k.conf = VELOCITY_HITS, 0.0, 1.0
            k.heading, k.heading_t = r.yaw, t
            k.alliance = c.Alliance.BLUE if r.blue else c.Alliance.RED

    def _frame(self, t, us, robots) -> None:
        dt = FRAME_LOOPS * c.LOOP_S
        rng = self.rng
        by_robot = {k.robot: k for k in self.tracks if k.robot > 0}
        for j, r in enumerate(robots, 1):
            if j in self.hidden:
                if t < self.hidden[j]:
                    continue
                del self.hidden[j]
            elif rng.random() < HIDE_PER_S * dt:
                self.hidden[j] = t + rng.uniform(*HIDE_S)
                continue
            d = math.hypot(r.x - us[0], r.y - us[1])
            p = np.interp(d, (NEAR_M, FAR_M), (P_NEAR, P_FAR))
            if rng.random() > p or _blocked(self.F, us[0], us[1], r.x, r.y):
                continue
            sigma = SIGMA_M + SIGMA_PER_M * d
            mx, my = r.x + rng.normal(0, sigma), r.y + rng.normal(0, sigma)
            k = by_robot.get(j)
            if k is None:
                k = self._new(j, mx, my, t)
            else:
                self._update(k, mx, my, t)
            k.sigma = sigma
            k.conf = min(0.99, 1.0 - 0.6 * 0.6**k.hits) * float(np.interp(d, (0, FAR_M), (1, 0.8)))
            if d <= HEADING_M:
                k.heading, k.heading_t = r.yaw + rng.normal(0, HEADING_SIGMA), t
            if d <= ALLIANCE_M and k.hits >= 2:
                k.alliance = c.Alliance.BLUE if r.blue else c.Alliance.RED
        if rng.random() < FALSE_PER_S * dt:
            k = self._new(-1, rng.uniform(0.5, self.F.length - 0.5),
                          rng.uniform(0.5, self.F.width - 0.5), t)  # fmt: skip
            k.sigma, k.conf = rng.uniform(0.3, 0.6), rng.uniform(0.15, 0.45)
            k.dies = t + rng.uniform(*FALSE_LIFE_S)

    def _new(self, j: int, x: float, y: float, t: float) -> Track:
        k = Track(robot=j, id=0, x=x, y=y, t=t, seen=t, born=t)
        self.tracks.append(k)
        return k

    def _update(self, k: Track, mx: float, my: float, t: float) -> None:
        dt = max(t - k.t, 1e-6)
        px, py = k.x + k.vx * dt, k.y + k.vy * dt
        rx, ry = mx - px, my - py
        k.x, k.y = px + ALPHA * rx, py + ALPHA * ry
        k.vx, k.vy = k.vx + BETA * rx / dt, k.vy + BETA * ry / dt
        k.t, k.seen, k.hits = t, t, k.hits + 1

    def _prune(self, t: float) -> None:
        keep = []
        for k in self.tracks:
            if t - k.seen >= DROP_S or t >= k.dies:
                if k.id:
                    self.ids.drop(k.id, t)
                continue
            keep.append(k)
        self.tracks = keep
        in_use = {k.id for k in keep if k.id}
        for k in keep:
            if not k.id:
                k.id = self.ids.issue(t, in_use) or 0
                if k.id:
                    in_use.add(k.id)

    def estimate(self, t: float) -> tuple[list[c.DetectedRobot], dict[int, int]]:
        """At most MAX_ROBOTS robots at time `t`, and the track id of each listed world robot."""
        out = []
        for k in self.tracks:
            if not k.id:
                continue
            age = max(0.0, t - k.seen)
            coast = max(0.0, t - k.t)
            known = k.hits >= VELOCITY_HITS and k.robot > 0
            sigma = math.hypot(k.sigma, COAST_MPS * age)
            conf = k.conf * math.exp(-age / 1.0)
            heading = k.heading if t - k.heading_t <= HEADING_FRESH_S else None
            out.append((k, c.DetectedRobot(
                k.id, k.alliance, k.x + k.vx * coast * known, k.y + k.vy * coast * known,
                k.vx if known else None, k.vy if known else None, heading, sigma, conf, age,
            )))  # fmt: skip
        out.sort(key=lambda p: -p[1].conf)
        out = out[: c.MAX_ROBOTS]
        return [r for _, r in out], {k.robot: r.id for k, r in out if k.robot > 0}
