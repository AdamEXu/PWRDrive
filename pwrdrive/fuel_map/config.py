"""Reads `fuel_map.toml` and the field file into the arrays the kernels take."""

from __future__ import annotations

import math
import tomllib
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from .geometry import CAM_SIZE, memory_shape

DEFAULT = Path(__file__).with_name("fuel_map.toml")
FIELD_FILE = Path(__file__).resolve().parents[2] / "assets" / "field" / "rebuilt_2026.toml"


@dataclass(frozen=True)
class FuelMapConfig:
    names: tuple[str, ...]
    cameras: np.ndarray
    fps: float
    latency: float
    exposure: float
    chroma: float
    green_red: tuple[float, float]
    value: int
    stride: int
    gap: int
    min_run: int
    min_size: float
    cell: float
    size: int
    axes: str
    memory_cell: float
    max_range: float
    pile_depth: float
    gain: float
    fade: float
    field: tuple[float, float]

    @property
    def shape(self) -> tuple[int, int]:
        return memory_shape(*self.field, self.memory_cell)

    def but(self, **changes) -> FuelMapConfig:
        return replace(self, **changes)


def camera_rows(rig: dict, mounts: dict, names) -> np.ndarray:
    w, h = rig["resolution"]
    rows = np.zeros((len(names), CAM_SIZE))
    for row, name in zip(rows, names, strict=True):
        x, y, z, yaw, pitch = mounts[name]
        row[:] = (
            *(x, y, z, math.radians(yaw), math.radians(pitch)),
            *(rig["focal_px"], w / 2 - 0.5, h / 2 - 0.5, w, h),
            *rig["distortion"],
            *rig.get("clear_columns", {}).get(name, (0, w)),
        )
    return rows


def load(path: Path = DEFAULT, use: tuple[str, ...] | None = None) -> FuelMapConfig:
    c = tomllib.loads(Path(path).read_text())
    rig, y, g, m = c["rig"], c["yellow"], c["grid"], c["memory"]
    names = tuple(use or rig["use"])
    field = tomllib.loads(FIELD_FILE.read_text())["field"]
    return FuelMapConfig(
        names=names,
        cameras=camera_rows(rig, c["mounts"], names),
        fps=rig["fps"],
        latency=rig["latency_s"],
        exposure=rig["exposure_s"],
        chroma=y["chroma"],
        green_red=tuple(y["green_red"]),
        value=y["value"],
        stride=y["column_stride"],
        gap=y["gap_px"],
        min_run=y["min_run_px"],
        min_size=y["min_size"],
        cell=g["cell"],
        size=g["size"],
        axes=g["axes"],
        memory_cell=g["memory_cell"],
        max_range=g["max_range"],
        pile_depth=g["pile_depth"],
        gain=m["gain"],
        fade=m["fade_s"],
        field=(field["length"], field["width"]),
    )


def field_occluders(path: Path = FIELD_FILE) -> np.ndarray:
    """The structures that hide the floor. A bump is its crest; the towers are open frames."""
    f = tomllib.loads(Path(path).read_text())
    boxes = [(*b["center"], b["half"][0], b["half"][1], 0.0, b["half"][2]) for b in f["hubs"]]
    boxes += [(*b["center"], 0.08, b["width_y"] / 2, 0.0, b["height"]) for b in f["bumps"]]
    for t in f["trenches"]:
        x, y = t["center"]
        lo, hi = y - t["clear_span"] / 2, y + t["clear_span"] / 2
        for a, b in ((t["arm_lo"], lo), (hi, t["arm_hi"])):
            if b - a > 0.02:
                boxes.append((x, (a + b) / 2, t["depth_x"] / 2, (b - a) / 2, 0.0, 1.0))
    return np.array(boxes, dtype=np.float64)


WHEELS = 0.2921
RAMP = math.radians(15.0)


def floor_height(x, y, bumps: np.ndarray):
    """Height of the carpet or bump at a point. `bumps` rows: x, y, half width in y, crest."""
    z = np.zeros(np.broadcast(x, y).shape)
    for bx, by, hy, crest in bumps:
        ramp = crest - np.abs(np.asarray(x) - bx) * math.tan(RAMP)
        z = np.maximum(z, np.where(np.abs(np.asarray(y) - by) <= hy, ramp, 0.0))
    return z


def field_bumps(path: Path = FIELD_FILE) -> np.ndarray:
    rows = tomllib.loads(Path(path).read_text())["bumps"]
    return np.array([(*b["center"], b["width_y"] / 2, b["height"]) for b in rows])


def ride(x: float, y: float, yaw: float, bumps: np.ndarray) -> tuple[float, float, float]:
    """(pitch, roll, z) of a robot whose four wheels rest on the bumps: the plane that fits them."""
    c, s = math.cos(yaw), math.sin(yaw)
    w = WHEELS * np.array([[1, 1], [1, -1], [-1, 1], [-1, -1]])
    h = floor_height(x + c * w[:, 0] - s * w[:, 1], y + s * w[:, 0] + c * w[:, 1], bumps)
    ahead = (h @ w[:, 0]) / (w[:, 0] @ w[:, 0])
    left = (h @ w[:, 1]) / (w[:, 1] @ w[:, 1])
    return math.atan(-ahead), math.atan(left * math.cos(math.atan(ahead))), float(h.mean())
