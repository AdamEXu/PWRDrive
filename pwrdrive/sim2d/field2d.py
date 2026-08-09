"""Bake `assets/field/rebuilt_2026.toml` into plan-view collision geometry.

Parsed with `tomllib` directly rather than through `core.model.load_field`: the TOML is
the source of truth, and sim2d must not pull MuJoCo (or `pwrdrive.config`) into its import
graph. `tests/test_sim2d.py` asserts the parsed footprints against the file.

Everything is world-frame and axis-aligned, so a robot-vs-static test is OBB-vs-AABB.
"""

from __future__ import annotations

import math
import tomllib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .dynamics import FLOAT

_REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_FIELD = _REPO_ROOT / "assets" / "field" / "rebuilt_2026.toml"

# The BUMP builder in core/model.py fits two `ramp_angle_deg` ramps plus a flat crest, so
# the plan-view footprint is 2*run + 2*crest_hx and not the CAD `depth_x`.
_BUMP_CREST_HX = 0.05


@dataclass(frozen=True, slots=True)
class Field2D:
    length: float
    width: float
    boxes: np.ndarray  # (K, 4) [cx, cy, hx, hy] interior obstacles
    names: tuple[str, ...]
    gates: np.ndarray  # (G, 4) trench clear-span rects, obstacles unless the robot is stowed
    gate_names: tuple[str, ...]
    zones: dict[str, tuple[float, float, float, float]]
    hubs: dict[str, tuple[float, float]]
    ceiling_z: float

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        """Interior playing rectangle. The perimeter is a clamp, not four SAT boxes."""
        return (0.0, 0.0, self.length, self.width)


def _rect_inside(cx: float, cy: float, hx: float, hy: float, length: float, width: float) -> bool:
    return cx + hx > 0.0 and cx - hx < length and cy + hy > 0.0 and cy - hy < width


def load_field2d(path: str | Path = DEFAULT_FIELD) -> Field2D:
    with Path(path).open("rb") as fh:
        raw = tomllib.load(fh)
    f = raw["field"]
    length, width = float(f["length"]), float(f["width"])

    boxes: list[tuple[float, float, float, float]] = []
    names: list[str] = []

    def add(name: str, cx: float, cy: float, hx: float, hy: float) -> None:
        if _rect_inside(cx, cy, hx, hy, length, width):
            boxes.append((cx, cy, hx, hy))
            names.append(name)

    for key in ("hubs", "towers", "outposts"):
        for e in raw.get(key, []):
            cx, cy = e["center"]
            hx, hy = e["half"][0], e["half"][1]
            add(e["name"], float(cx), float(cy), float(hx), float(hy))

    for b in raw.get("bumps", []):
        cx, cy = b["center"]
        run = float(b["height"]) / math.tan(math.radians(float(b["ramp_angle_deg"])))
        add(b["name"], float(cx), float(cy), run + _BUMP_CREST_HX, float(b["width_y"]) / 2.0)

    gates: list[tuple[float, float, float, float]] = []
    gate_names: list[str] = []
    ceiling_z = 0.0
    for t in raw.get("trenches", []):
        cx, cy = float(t["center"][0]), float(t["center"][1])
        hx = float(t["depth_x"]) / 2.0
        clear = float(t["clear_span"])
        leg_hy = max((float(t["span_y"]) - clear) / 4.0, 0.03)
        leg_off = clear / 2.0 + leg_hy
        for sign, tag in ((-1.0, "leg_lo"), (1.0, "leg_hi")):
            add(f"{t['name']}_{tag}", cx, cy + sign * leg_off, hx, leg_hy)
        gates.append((cx, cy, hx, clear / 2.0))
        gate_names.append(t["name"])
        ceiling_z = float(t["ceiling_z"])

    zones = {z["name"]: tuple(float(v) for v in z["rect"]) for z in raw.get("zones", [])}
    hubs = {
        h["alliance"]: (float(h["center"][0]), float(h["center"][1]))
        for h in raw.get("hubs", [])
    }

    return Field2D(
        length=length,
        width=width,
        boxes=np.asarray(boxes, FLOAT).reshape(-1, 4),
        names=tuple(names),
        gates=np.asarray(gates, FLOAT).reshape(-1, 4),
        gate_names=tuple(gate_names),
        zones=zones,
        hubs=hubs,
        ceiling_z=ceiling_z,
    )
