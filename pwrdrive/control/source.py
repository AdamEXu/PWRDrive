"""ControlSource protocol + Idle source (DESIGN §4).

Structured so HID/joystick sources slot in at build step 4 behind the same interface.
A source produces a per-robot chassis command (field-relative vx, vy, omega) plus
mechanism flags; the app assembles these into a `Controls` for `Sim.step`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable


@dataclass(frozen=True)
class RobotCommand:
    """One robot's command for a tick (field-relative). `shoot` is wired in step 3."""

    vx: float = 0.0
    vy: float = 0.0
    omega: float = 0.0
    intake_active: bool = False
    extake: bool = False
    shoot: bool = False
    # Command the wrist all the way to the TOP stow pose. Without it the wrist only ever
    # reaches its MID idle setpoint, since releasing intake idles rather than stows. The
    # app translates this to Controls.wrist_cmd; the driver-facing intent stays a bool so
    # `control/` keeps no dependency on `core`.
    stow: bool = False
    # Field point the turret aims at. With one, `shoot` alone says when a ball leaves.
    aim: tuple[float, float] | None = None


@runtime_checkable
class ControlSource(Protocol):
    """Maps external input to a robot command. Implementations: KeyboardSource (now),
    IdleSource (now), joystick/scripted/policy (future) — same interface."""

    def poll(self) -> RobotCommand:
        """Return the current command. Called once per control tick by the app."""
        ...


class IdleSource:
    """A robot that does nothing (DESIGN §4). Opponents default to idle in step 1."""

    def poll(self) -> RobotCommand:
        return RobotCommand()
