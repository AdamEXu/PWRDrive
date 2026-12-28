"""Off the crest of a bump on which the robot hangs, whatever drives it."""

from __future__ import annotations

import math

import numpy as np

from pwrdrive.config.models import Config
from pwrdrive.core.bump_shape import bump_shape
from pwrdrive.core.model import BUMPER_CLEARANCE, load_field

from .field_map import FieldMap

LEAVE_BUMP = 2.0  # m/s, enough to not hang on the crest
AT_REST = 0.2  # m/s
PERCHED_TICKS = 25  # at rest on a bump before the robot counts as hanging on its crest


class Crest:
    def __init__(self, config: Config, field: FieldMap):
        self.field = field
        self._reach = config.robot_params.module_offset
        shapes = [bump_shape(b) for b in load_field(config.field_file).raw["bumps"]]
        # A wheel finds a foothold on a top that is wider than it is.
        self.sharp = all(s.top < config.robot_params.wheel_radius for s in shapes)
        # Half the distance between wheels astride a crest that just touches the belly.
        self._astride = min(
            (BUMPER_CLEARANCE * s.run / (s.height - s.lip) + s.top for s in shapes),
            default=math.inf,
        )
        self.perched = 0  # ticks at rest on it

    def reset(self) -> None:
        self.perched = 0

    @property
    def hanging(self) -> bool:
        return self.perched >= PERCHED_TICKS

    def middle(self, x: float, y: float) -> float | None:
        """The x of the crest of the bump the robot is on, None when it is on none."""
        for x0, y0, x1, y1 in self.field.bump_spans:
            if x0 - 0.1 < x < x1 + 0.1 and y0 < y < y1:
                return 0.5 * (x0 + x1)
        return None

    def hangs(self, x: float, y: float, yaw: float, speed: float) -> bool:
        """Whether the robot has come to rest on a sharp crest. It then hangs until it is off the
        bump. Call once a tick."""
        middle = self.middle(x, y)
        if self.hanging and middle is not None:
            return True
        at_rest = (
            self.sharp and middle is not None and speed < AT_REST and self._over(x - middle, yaw)
        )
        self.perched = self.perched + 1 if at_rest else 0
        return self.hanging

    def _over(self, off: float, yaw: float) -> bool:
        """Whether the crest reaches above the line between the wheels on either side of it by more
        than the belly's clearance: farther off it, all wheels drive."""
        reach = self._reach * (abs(math.cos(yaw)) + abs(math.sin(yaw)))
        return off * off < reach * (reach - self._astride)

    def side(self, x: float, y: float) -> float:
        """The way off: only wheels on the side the centre lies on touch a ramp, and they push the
        robot off no other way, whoever stands there."""
        return math.copysign(1.0, x - self.middle(x, y))

    def way_off(self, x: float, y: float) -> tuple[float, float]:
        return self.side(x, y) * LEAVE_BUMP, self.clear_of_ends(x, y)

    def clear_of_ends(self, x: float, y: float) -> float:
        """Sideways speed that keeps a robot leaving a bump off the hub and the trench arm."""
        room = self.field.solid_clearance(x, y)
        if room > 0.7:
            return 0.0
        return 0.5 * float(np.sign(self.field.solid_clearance(x, y + 0.05) - room))
