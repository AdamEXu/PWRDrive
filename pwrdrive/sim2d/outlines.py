"""What a bumper-recognition model is given and gives back, and what stands in for one."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .robots import Robots


@dataclass(frozen=True)
class Outlines:
    """What is there to be recognised, for every robot in every world. All in field axes."""

    pose: np.ndarray  # (W, R, 3) x, y, heading
    velocity: np.ndarray  # (W, R, 3)
    size: np.ndarray  # (W, R, 2) length and width over the bumpers
    spans: np.ndarray  # (W, R, S, 4) x0, y0, x1, y1 on the outside of the bumper
    state: np.ndarray  # (W, R, S) robots.GAP, SEEN or BLOCKED; -1 beyond the last span
    present: np.ndarray  # (W, R) bool


@dataclass(frozen=True)
class Detections:
    """What every robot knows of every other: [world, viewer, seen]."""

    pose: np.ndarray  # (W, R, R, 3)
    velocity: np.ndarray  # (W, R, R, 3)
    size: np.ndarray  # (W, R, R, 2)
    valid: np.ndarray  # (W, R, R)
    source: str


def outlines(table: Robots, kind, pose, velocity, count) -> Outlines:
    """`kind` (W, R) into `table`, `count` (W,) robots in each world."""
    c, s = np.cos(pose[..., 2]), np.sin(pose[..., 2])
    local = table.spans[kind]  # (W, R, S, 5)
    out = np.empty((*local.shape[:3], 4))
    for k in (0, 2):
        x, y = local[..., k], local[..., k + 1]
        out[..., k] = pose[..., None, 0] + c[..., None] * x - s[..., None] * y
        out[..., k + 1] = pose[..., None, 1] + s[..., None] * x + c[..., None] * y
    used = np.arange(local.shape[2]) < table.n_spans[kind][..., None]
    return Outlines(
        pose=pose.copy(), velocity=velocity.copy(), size=table.size[kind], spans=out,
        state=np.where(used, local[..., 4].astype(np.int8), np.int8(-1)),
        present=np.arange(pose.shape[1]) < np.asarray(count)[:, None],
    )  # fmt: skip


def ground_truth(seen: Outlines) -> Detections:
    """Stands in for the bumper-recognition model: every other robot, exactly, everywhere."""
    w, r = seen.present.shape
    every = lambda a: np.broadcast_to(a[:, None], (w, r, *a.shape[1:])).copy()  # noqa: E731
    valid = every(seen.present) & seen.present[:, :, None] & ~np.eye(r, dtype=bool)
    return Detections(every(seen.pose), every(seen.velocity), every(seen.size), valid,
                      "ground truth")  # fmt: skip
