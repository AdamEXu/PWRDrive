"""What `Switch` and `rig.apply` ask of whatever drives the robot while self-driving is on."""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

import numpy as np

from pwrdrive.core.sim import Controls, State

if TYPE_CHECKING:
    from .goals import Goal
    from .path import Path
    from .pilot import Drive


class SelfDriver(Protocol):
    robot: int
    engaged: bool
    path: Path | None  # what it follows, or would if engaged now; None while there is no plan
    point: Goal | None  # the given point it drives to, None while it plays on its own
    heading: float | None  # rad at that point, None for any
    maps_fuel: bool

    @property
    def hub_xy(self) -> tuple[float, float]:
        """Where the turret points while `Drive.aim` is None."""

    def fuel_map(self) -> tuple[float, np.ndarray, np.ndarray] | None:
        """The `sim_time` it is of, the balls in each cell and exp(-age / 3 s) of its last look,
        [row, col] from the blue corner. None before the first look and without `maps_fuel`."""

    def warm_up(self, state: State) -> None:
        """Compile and load everything. What it does afterwards must not depend on this."""

    def reset(self) -> None:
        """The simulator was reset. It may still be engaged: the next tick disengages it."""

    def tipped(self, state: State) -> bool:
        """Whether the robot lies too far over to be driven: the one refusal of its own."""

    def engage(self, state: State) -> str:
        """Takes over from any pose and speed. "" or why it cannot, which `Switch` does not
        read: it has asked its own rules already."""

    def disengage(self, why: str = "off") -> None:
        """Also called while it is not engaged. Drops the plan and the point."""

    def go_to(self, x: float, y: float, heading: float | None = None) -> None:
        """Drive to a point and stop there, until `own_play`."""

    def own_play(self) -> None: ...

    def drive(self, state: State) -> Drive:
        """The command for this tick, once a tick while engaged."""

    def commanded(self, controls: Controls, state: State) -> None:
        """Every tick, whoever drives: the controls the simulator is about to step with."""

    def settle(self, state: State) -> None:
        """Every tick, whoever drives: the state after the simulator's step."""

    def preview(self, state: State) -> None:
        """Plan as if engaged now, while a person drives. Without such a plan `path` stays None."""

    def refresh(self, state: State) -> None:
        """The path of the last `preview` from where the robot is now, on the ticks between."""

    def ahead(self, state: State, points: int, step_s: float) -> np.ndarray:
        """Where `path` has the robot now and every `step_s` from now on, (points, 2)."""

    def overlay(self, state: State) -> dict:
        """The `fsd_*` fields of `HudOverlayState` while it is engaged."""
