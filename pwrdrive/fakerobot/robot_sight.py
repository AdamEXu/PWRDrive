"""What our cameras make of the other robots: `/dash/robots` as a robot would publish it.

Every ``frame_ticks`` the cameras take a frame of the true robots (``belief.bumpers``); its
detections reach the tracker a latency later, and the feed reads the tracker's belief. Field
structures hide bumpers with the outlines of the simulator's own field file.
"""

from __future__ import annotations

import math
import tomllib
from collections import deque
from typing import Any

import numpy as np

from pwrdrive.belief import bumpers as b
from pwrdrive.belief.bumpers import Noise, Out
from pwrdrive.config.models import RobotSightConfig
from pwrdrive.core.field_plan import blocks, tops
from pwrdrive.dash_sim import contract as c
from pwrdrive.fakerobot.robot_tracks import COLOURS, BumperDetection, SightTracker
from pwrdrive.perception.calibration import CAMERA_CALIB
from pwrdrive.perception.robot_detect import StaticBox, band_cov, reject_static
from pwrdrive.render.cameras import CAMERA_ORDER, FORWARD_LENS, FORWARD_MOUNT, reconciled_mounts

MAX_SPEED = 15.0  # m/s, a pose that moved faster was teleported
ROBOT_CLEARANCE = 0.3  # m from a robot's centre to a structure or the field's edge, at least


def camera_layout(forward: bool = False) -> np.ndarray:
    """``cams`` of ``bumpers.see`` for the simulator's active camera rig, with ``forward`` the
    hypothetical forward camera after them."""
    rows = []
    for name in CAMERA_ORDER:
        m, k = reconciled_mounts()[name], CAMERA_CALIB[name]
        fx, fy = k.K[0, 0], k.K[1, 1]
        hfov, vfov = 2 * math.atan(k.width / 2 / fx), 2 * math.atan(k.height / 2 / fy)
        rows.append((m.x, m.y, m.z, m.yaw, hfov, vfov, fx))
    if forward:
        x, y, z, yaw, _ = FORWARD_MOUNT
        rows.append((x, y, z, yaw, *rows[CAMERA_ORDER.index(FORWARD_LENS)][4:]))
    return np.array(rows)


def field_outline(field: dict) -> np.ndarray:
    """``outline`` of ``bumpers.see``: hubs, towers, outposts, trench legs and the bumps' crests."""
    top = tops(field)
    rows = [b.box_outline(*at, top[name]) for name, *at in blocks(field)]
    for e in field.get("bumps", ()):
        (cx, cy), half = e["center"], e["width_y"] / 2
        rows.append(np.array([[cx, cy - half, cx, cy + half, e["height"]]]))
    return np.vstack(rows) if rows else np.zeros((0, 5))


class RobotSight:
    """``step`` once per control tick, ``estimate`` whenever a value is due."""

    def __init__(self, sim: Any, us: int, others: list[int], alliances: list[int]):
        self.c: RobotSightConfig = sim.config.robot_sight
        self.us, self.others = us, others
        self.rng = np.random.default_rng([int(sim.config.seed), self.c.seed])
        with sim.config.field_file.open("rb") as fh:
            field = tomllib.load(fh)
        self.length, self.width = field["field"]["length"], field["field"]["width"]
        self.outline = field_outline(field)
        self.solids = [
            StaticBox(*at, tops(field)[name])
            for name, *at in blocks(field)
            if name.startswith(("hub_", "tower_"))
        ]
        self.bumps = field.get("bumps", [])
        self.cams = camera_layout(self.c.forward_camera)
        self.params = b.params(self.c)

        real = b.load_table(self.c.bumpers)
        self.plain = len(real.names)  # the ring the detector has in mind
        self.table = b.Table(
            (*real.names, "expected"),
            np.vstack([real.size, [self.c.side, self.c.side]]),
            np.concatenate([real.cover, np.zeros((1, 4, b.CELLS))]),
            np.append(real.period, math.pi / 2),
        )
        n = len(others) + 1  # the last one is a look-alike, absent most of the time
        self.kind = np.append(self.rng.integers(0, self.plain, len(others)), b.ABSENT)
        self.wear = np.append(self.rng.random(len(others)) < self.c.worn_share, False).astype(float)
        self.alliance = np.append([alliances[i] for i in others], 1).astype(np.int64)
        self.solid = np.arange(n) < len(others)
        self.robots, self.velocity = np.zeros((n, 3)), np.zeros((n, 2))
        self.slow = self.rng.standard_normal((len(self.cams), n, 2))
        self.blind_until = np.full((len(self.cams), n), -math.inf)
        self.lookalike_until = -math.inf
        self.shown = np.zeros(n)  # each robot's best chance of a detection in the last frame

        self.tracker = SightTracker(self.c, self.length, self.width)
        self.t = 0.0  # never goes back, unlike sim_time
        self.sim_time: float | None = None
        self.here: np.ndarray | None = None  # where we stand
        self.ticks = 0
        self.last: tuple[float, np.ndarray] | None = None
        self.arrived = -math.inf
        self.queue: deque[tuple[float, float, np.ndarray, np.ndarray]] = deque()
        self._see(np.zeros(3), np.zeros(3), self.robots, self.velocity, self.kind,
                  np.zeros((len(self.cams), n, b.NOISES)))  # compiles  # fmt: skip

    def step(self, state: Any) -> None:
        now = float(state.sim_time)
        elapsed = c.LOOP_S if self.sim_time is None else now - self.sim_time
        self.sim_time = now
        if not 0.0 <= elapsed < 1.0:
            self.tracker.forget(self.t)
            self.queue.clear()
            self.last, elapsed = None, c.LOOP_S
        self.t += elapsed
        self.here = np.array(state.robot_pose[self.us][:2], dtype=float)
        if self.ticks % self.c.frame_ticks == 0:
            self._expose(state.robot_pose)
        self.ticks += 1
        while self.queue and self.queue[0][0] <= self.t + 1e-9:
            _, t, ego, out = self.queue.popleft()
            self.tracker.cycle(t, self._detections(out), lambda xy, ego=ego: self._chance(ego, xy))

    def estimate(self) -> list[c.DetectedRobot]:
        return self.tracker.estimate(self.t, self.here)

    def _expose(self, poses: np.ndarray) -> None:
        moved = np.zeros_like(poses)
        dt = self.c.frame_ticks * c.LOOP_S
        if self.last is not None and self.t > self.last[0]:
            dt = self.t - self.last[0]
            moved = (poses - self.last[1]) / dt
            moved[:, 2] = np.remainder(moved[:, 2] * dt + math.pi, 2 * math.pi) - math.pi
            moved[:, 2] /= dt
            moved[np.hypot(moved[:, 0], moved[:, 1]) > MAX_SPEED] = 0.0
        self.last = self.t, poses.copy()
        k = len(self.others)
        self.robots[:k], self.velocity[:k] = poses[self.others], moved[self.others, :2]
        self._lookalike(dt)
        out = self._see(poses[self.us], moved[self.us], self.robots, self.velocity, self.kind,
                        self._noise(dt), self.wear, self.solid)  # fmt: skip
        lag = np.clip(self.rng.normal(self.c.latency, self.c.latency_sigma), *self.c.latency_range)
        self.arrived = max(self.arrived, self.t + float(lag))
        self.shown = out[..., Out.P].max(axis=0)
        self.queue.append((self.arrived, self.t, poses[self.us].copy(), out))

    def _noise(self, dt: float) -> np.ndarray:
        shape = self.slow.shape[:2]
        keep = math.exp(-dt / self.c.slow_tau)
        self.slow = keep * self.slow + math.sqrt(1 - keep**2) * self.rng.standard_normal(
            (*shape, 2)
        )
        noise = b.draw_noise(self.rng, shape)
        noise[..., Noise.RANGE_SLOW :] = self.slow
        starts = self.rng.random(shape) < self.c.blackout_rate * dt
        lengths = self.rng.uniform(*self.c.blackout_s, shape)
        self.blind_until = np.where(starts, self.t + lengths, self.blind_until)
        noise[..., Noise.DETECT][self.t < self.blind_until] = 1.0
        return noise

    def _lookalike(self, dt: float) -> None:
        start, which, face, along, length = self.rng.random(5)
        if self.t < self.lookalike_until:
            return
        self.kind[-1] = b.ABSENT
        if self.bumps and start < self.c.lookalike_rate * dt:
            e = self.bumps[int(which * len(self.bumps))]
            (cx, cy), side = e["center"], self.c.side
            out = e["depth_x"] / 2 - side / 2
            self.robots[-1] = (
                cx + (out if face < 0.5 else -out),
                cy + (along - 0.5) * (e["width_y"] - side),
                0.0,
            )
            self.alliance[-1] = c.Alliance.BLUE if "blue" in e["name"] else c.Alliance.RED
            self.kind[-1] = self.plain
            lo, hi = self.c.lookalike_s
            self.lookalike_until = self.t + lo + length * (hi - lo)

    def _see(self, ego, spin, robots, velocity, kind, noise, wear=None, solid=None) -> np.ndarray:
        one = [None if a is None else a[None] for a in (wear, solid)]
        alliance = self.alliance if len(kind) == len(self.alliance) else np.ones(len(kind), int)
        return b.see(self.params, self.table, self.cams, ego[None], spin[None], robots[None],
                     velocity[None], kind[None], alliance[None], self.outline, noise[None],
                     wear=one[0], solid=one[1])[0]  # fmt: skip

    def _chance(self, ego: np.ndarray, xy: np.ndarray) -> np.ndarray:
        """From what the robot knows: the field map and where the tracks are."""
        others = [tr.pos for tr in self.tracker.tracks if not (xy == tr.pos).all(axis=1).any()]
        points = np.vstack([xy, *others])
        n = len(points)
        rings, still = np.column_stack([points, np.zeros(n)]), np.zeros((n, 2))
        out = self._see(ego, np.zeros(3), rings, still, np.full(n, self.plain),
                        np.zeros((len(self.cams), n, b.NOISES)))  # fmt: skip
        return 1.0 - np.prod(1.0 - out[:, : len(xy), Out.P], axis=0)

    def _detections(self, out: np.ndarray) -> list[BumperDetection]:
        found = []
        for camera, robot in np.argwhere(out[..., Out.SEEN] > 0):
            row = out[camera, robot]
            x, y = float(row[Out.X]), float(row[Out.Y])
            margin = ROBOT_CLEARANCE
            if not (margin < x < self.length - margin and margin < y < self.width - margin):
                continue
            los, along, cross = float(row[Out.LOS]), float(row[Out.ALONG]), float(row[Out.CROSS])
            slow = band_cov(los, float(row[Out.ALONG_SLOW]), float(row[Out.CROSS_SLOW]), 0.0)
            pointed = row[Out.PERIOD] > 0.0
            found.append(BumperDetection(
                body_xy=np.full(2, np.nan), field_xy=np.array([x, y]),
                cov=band_cov(los, along, cross, 0.0), alliance=COLOURS[int(row[Out.ALLIANCE])],
                visible_fraction=float(row[Out.VISIBLE]), confidence=float(row[Out.P]),
                range_m=float(row[Out.RANGE]), bearing_rad=los, elevation=0.0,
                n_cols=int(row[Out.PIXELS]), estimator="bumpers", sigma_along=along,
                sigma_cross=cross, field_bearing_rad=los, slow=slow,
                heading=float(row[Out.HEADING]) if pointed else None,
                heading_sigma=float(row[Out.HEADING_SIGMA]), period=float(row[Out.PERIOD]),
                colour=int(row[Out.ALLIANCE]), robot=int(robot),
                camera=int(camera),
            ))  # fmt: skip
        return reject_static(found, self.solids, ROBOT_CLEARANCE)

