"""The three recorded games' fields: metres, blue alliance wall at x = 0, as in the simulator.

`season_fields/<year>.toml` are ordinary simulator field files with a few extra keys."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np

from ..field import FieldMap, load_field

FEET = 0.3048
FIELDS = Path(__file__).with_name("season_fields")
ROUTE_RADIUS = 0.45

Box = tuple[float, float, float, float]


@dataclass(frozen=True, slots=True)
class Season:
    year: int
    field: FieldMap
    mirrored: bool
    teleop: tuple[float, float]
    zones: dict[str, Box]
    crossable: tuple[str, ...]
    ledges: tuple[Box, ...]
    recording_end: tuple[float, ...]
    min_spread: float

    @property
    def size(self) -> tuple[float, float]:
        return self.field.arrays.length, self.field.arrays.width

    def zone(self, name: str, red: bool) -> Box:
        x0, y0, x1, y1 = self.zones[name]
        if not red:
            return x0, y0, x1, y1
        length, width = self.size
        if self.mirrored:
            return length - x1, y0, length - x0, y1
        return length - x1, width - y1, length - x0, width - y0


@cache
def season(year: int) -> Season:
    path = FIELDS / f"{year}.toml"
    raw = tomllib.loads(path.read_text())
    return Season(
        year,
        load_field(path, route_radius=ROUTE_RADIUS),
        raw["mirrored"],
        tuple(raw["teleop"]),
        {k: tuple(v) for k, v in raw["zones"].items()},
        tuple(raw.get("crossable", ())),
        tuple(tuple(b) for b in raw.get("ledges", ())),
        tuple(raw["recording_end"]),
        raw["min_spread"],
    )


def blocked(s: Season, points: np.ndarray, margin: float, names: tuple | None = None) -> np.ndarray:
    """Where a robot centre cannot be, for a robot reaching `margin` to every side. With `names`
    only those obstacles count and the walls do not."""
    F = s.field.arrays
    if names is None:
        out = (points @ F.bound[:, :2].T > F.bound[:, 2] - margin).any(-1)
    else:
        out = np.zeros(points.shape[:-1], bool)
    for name, h, n in zip(s.field.obstacle_names, F.poly_h, F.poly_n, strict=True):
        if names is None or name in names:
            out |= (points @ h[:n, :2].T <= h[:n, 2] + margin).all(-1)
    return out


def in_box(points: np.ndarray, box: Box) -> np.ndarray:
    low, high = np.array(box[:2]), np.array(box[2:])
    return ((points >= low) & (points <= high)).all(-1)
