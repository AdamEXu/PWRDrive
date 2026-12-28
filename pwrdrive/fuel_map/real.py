"""Camera images to a robot-centred ground grid of fuel.

    mapper = FuelMapper(load(), field_occluders(), field_bumps())
    mapper.push_pose(t, x, y, yaw, pitch, roll)      # every estimate, at least at the image rate
    mapper.add_image("front_left", rgb, t_capture)   # every image, when it arrives
    grid = mapper.grid(t)                            # (2, size, size): balls per cell, known 0..1

Each image is masked for yellow, each column's stretches of yellow are put on the floor with the
pose at the capture time, and cells the camera looked at without finding any are emptied. The
memory is fixed to the field; `grid` cuts out the part around the robot.
"""

from __future__ import annotations

import math
from collections import deque

import numpy as np

from .config import FuelMapConfig, ride
from .geometry import (
    BALL_R,
    C_F,
    C_U0,
    C_U1,
    OCC_COLS,
    OCC_MAX,
    ROBOT_CORE,
    camera_frame,
    deposit,
    fade,
    first_row,
    mark_visible,
    njit,
    occlusion,
    remember,
    robot_boxes,
    undistort,
    view,
)

MAX_RUNS = 20000
NO_BOXES = np.zeros((0, 6))
NO_BUMPS = np.zeros((0, 4))


@njit
def yellow_runs(rgb, row0, stride, chroma, gr_lo, gr_hi, value, gap, min_run, runs):
    """Vertical stretches of yellow in every `stride`-th column: (column, first row, last row)."""
    h, w, _ = rgb.shape
    cols = (w + stride - 1) // stride
    start = np.full(cols, -1, np.int32)
    last = np.zeros(cols, np.int32)
    k_mx, k_lo, k_hi = int(200 * chroma), int(100 * gr_lo), int(100 * gr_hi)
    n = 0
    for v in range(row0, h):
        for c in range(cols):
            u = c * stride
            r, g, b = int(rgb[v, u, 0]), int(rgb[v, u, 1]), int(rgb[v, u, 2])
            top = max(r, g)
            if (
                top >= value
                and 100 * (r + g - 2 * b) >= k_mx * top
                and k_lo * r <= 100 * g <= k_hi * r
            ):
                if start[c] < 0:
                    start[c] = v
                elif v - last[c] > gap + 1:
                    if last[c] - start[c] + 1 >= min_run and n < runs.shape[0]:
                        runs[n, 0], runs[n, 1], runs[n, 2] = u, start[c], last[c]
                        n += 1
                    start[c] = v
                last[c] = v
    for c in range(cols):
        if start[c] >= 0 and last[c] - start[c] + 1 >= min_run and n < runs.shape[0]:
            runs[n, 0], runs[n, 1], runs[n, 2] = c * stride, start[c], last[c]
            n += 1
    return n


@njit
def runs_to_ground(
    runs, n, cam, m, o, stride, grid, gx0, gy0, cell, max_range, pile_depth, min_size
):
    width = stride / cam[C_F]
    for k in range(n):
        u, v0, v1 = runs[k]
        if u < cam[C_U0] or u >= cam[C_U1]:
            continue
        xa, ya = undistort(cam, u, v0 - 0.5)
        xb, yb = undistort(cam, u, v1 + 0.5)
        deposit(
            grid, gx0, gy0, cell, m, o, 0.5 * (xa + xb), ya, yb, width,
            max_range, pile_depth, min_size,
        )  # fmt: skip


def yellow_mask(rgb: np.ndarray, cfg: FuelMapConfig) -> np.ndarray:
    """The same colour rule on a whole image, for pictures and tests."""
    r, g, b = (rgb[..., k].astype(np.int32) for k in range(3))
    top = np.maximum(r, g)
    lo, hi = cfg.green_red
    return (
        (top >= cfg.value)
        & (100 * (r + g - 2 * b) >= int(200 * cfg.chroma) * top)
        & (int(100 * lo) * r <= 100 * g)
        & (100 * g <= int(100 * hi) * r)
    )


class FuelMapper:
    def __init__(self, cfg: FuelMapConfig, occluders=NO_BOXES, bumps=NO_BUMPS):
        self.cfg = cfg
        self.static = np.asarray(occluders, dtype=np.float64).reshape(-1, 6)
        self.bumps = bumps
        self.index = {n: k for k, n in enumerate(cfg.names)}
        self.poses: deque[tuple[float, np.ndarray]] = deque(maxlen=200)
        self._runs = np.zeros((MAX_RUNS, 3), np.int32)
        self._new = np.zeros(cfg.shape, np.float32)
        self._looked = np.zeros(cfg.shape, np.float32)
        self._occ = (
            np.zeros(OCC_COLS, np.int64),
            np.zeros((OCC_COLS, OCC_MAX)),
            np.zeros((OCC_COLS, OCC_MAX)),
        )
        self.reset()

    def reset(self) -> None:
        self.amount = np.zeros(self.cfg.shape, np.float32)
        self.seen = np.zeros(self.cfg.shape, np.float32)
        self.taken = np.full(self.cfg.shape, -math.inf)
        self.poses.clear()
        self.t = -math.inf

    def push_pose(self, t, x, y, yaw, pitch=0.0, roll=0.0, z=None) -> None:
        """`z` is the robot's height on a bump; left out, it comes from the bumps under it."""
        if z is None:
            z = ride(x, y, yaw, self.bumps)[2]
        self.poses.append((float(t), np.array([x, y, yaw, pitch, roll, z], dtype=np.float64)))

    def pose_at(self, t: float) -> np.ndarray:
        after = None
        for when, pose in reversed(self.poses):
            if when <= t:
                if after is None or after[0] == when:
                    return pose
                s = (t - when) / (after[0] - when)
                d = after[1] - pose
                d[2:5] = (d[2:5] + math.pi) % (2 * math.pi) - math.pi
                return pose + s * d
            after = (when, pose)
        if after is None:
            raise ValueError("no pose yet")
        return after[1]

    def _keep(self, t: float) -> float:
        dt = max(0.0, t - self.t) if math.isfinite(self.t) else 0.0
        self.t = max(self.t, t)
        return math.exp(-dt / self.cfg.fade)

    def measure(self, camera: str, rgb: np.ndarray, pose: np.ndarray, robots=NO_BOXES):
        """One image alone: (balls per cell, cells looked at), both on the memory's grid."""
        c, cam = self.cfg, self.cfg.cameras[self.index[camera]]
        m, o = np.empty((3, 3)), np.empty(3)
        camera_frame(cam, pose, m, o)
        self._new[:] = 0.0
        self._looked[:] = 0.0
        n = yellow_runs(
            rgb, first_row(cam, m), c.stride, c.chroma, *c.green_red, c.value, c.gap, c.min_run,
            self._runs,
        )  # fmt: skip
        runs_to_ground(
            self._runs, n, cam, m, o, c.stride, self._new, 0.0, 0.0, c.memory_cell,
            c.max_range, c.pile_depth, c.min_size,
        )  # fmt: skip
        robots = np.asarray(robots, np.float64).reshape(-1, 6)
        boxes = np.empty((len(self.static) + 2 * len(robots), 6))
        boxes[: len(self.static)] = self.static
        robot_boxes(robots, ROBOT_CORE, boxes[len(self.static) :])
        occlusion(cam, m, o, boxes, *self._occ)
        mark_visible(self._looked, 0.0, 0.0, c.memory_cell, cam, m, o, *self._occ, c.max_range, 1.0)
        return self._new, self._looked

    def add_image(self, camera: str, rgb: np.ndarray, t_capture: float, robots=NO_BOXES) -> None:
        """`robots` are boxes (x, y, half length, half width, yaw, height) of robots known to
        stand in the way; without them the floor behind a robot counts as seen and empty."""
        new, looked = self.measure(camera, rgb, self.pose_at(t_capture), robots)
        keep = self._keep(t_capture)
        remember(
            self.amount, self.seen, self.taken, t_capture, new, looked, self.cfg.gain, keep
        )  # fmt: skip

    def grid(self, t: float, pose=None) -> np.ndarray:
        fade(self.amount, self.seen, self._keep(t))
        x, y, yaw = (self.pose_at(t) if pose is None else pose)[:3]
        c = self.cfg
        out = np.empty((2, c.size, c.size), np.float32)
        turn = yaw if c.axes == "robot" else 0.0
        view(self.amount, self.seen, 0.0, 0.0, c.memory_cell, x, y, turn, c.cell, out)
        return out


__all__ = ["BALL_R", "FuelMapper", "yellow_mask"]
