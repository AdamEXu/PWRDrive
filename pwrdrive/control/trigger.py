"""When the balls of the robot a person drives may leave (`shooting.manual_fire`)."""

from __future__ import annotations

import numpy as np

from pwrdrive.dash_sim.contract import Drive


def fire_at_once(controls) -> None:
    """Hold the trigger down for every robot whose driver does not pull it himself."""
    own = getattr(controls, "fires", None)
    controls.shoot[slice(None) if own is None else ~own] = True


class Trigger:
    """Every other robot holds its trigger down, or has a driver who aims. This one fires while the
    driver does. It has no hopper, so let go of, it takes nothing more in and shoots what is inside;
    what it was loaded with before the match waits for the first pull."""

    def __init__(self, config, robot: int):
        self.robot = robot
        self.has_auton = config.robots[robot].auton_routine is not None
        self.running = False
        self.refused = False  # the intake is asked for and takes nothing, because fire is not

    def reset(self) -> None:
        self.running = self.refused = False

    def apply(self, controls, state, base: Drive, engaged: bool = False) -> None:
        """`base`: who drives while self-driving does not. `engaged`: self-driving does."""
        i = self.robot
        pulled, inside = bool(controls.shoot[i]), bool(state.robot_hopper[i])
        fire_at_once(controls)
        self.refused = False
        if engaged:
            controls.shoot[i] = pulled
            self.running = True
            return
        if base == Drive.AUTO:
            self.running = self.has_auton
            return
        if base == Drive.PARKED:
            self.running = False
            return
        self.running = pulled or (self.running and inside)
        self.refused = bool(controls.intake_active[i]) and not pulled
        controls.shoot[i] = pulled
        controls.hold = np.zeros(len(controls.shoot), dtype=bool)
        controls.hold[i] = not self.running
