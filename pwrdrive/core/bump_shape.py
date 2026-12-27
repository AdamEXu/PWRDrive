"""The cross-section of a field file's bump, for both simulators."""

from __future__ import annotations

import math
from typing import NamedTuple


class BumpShape(NamedTuple):
    run: float  # m along x of one ramp
    top: float  # m, half the flat top
    height: float
    lip: float  # m, height of the ramp's edge above the carpet

    @property
    def half_depth(self) -> float:
        return self.run + self.top


def bump_shape(bump: dict) -> BumpShape:
    height = float(bump["height"])
    tan = math.tan(math.radians(float(bump["ramp_angle_deg"])))
    if "crest_x" not in bump:
        # Recordings and drivers made on rebuilt_2026.toml depend on this wrong shape.
        return BumpShape(height / tan, 0.05, height, 0.0)
    top = float(bump["crest_x"]) / 2.0
    run = float(bump["depth_x"]) / 2.0 - top
    return BumpShape(run, top, height, height - run * tan)
