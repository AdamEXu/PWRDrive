"""Planar mechanism state. v1 models the intake wrist, which is the mechanism a drivetrain
policy must actually command: it gates the trench, and it is what gets damaged.

The wrist is a first-class simulated state, not a timer. The dynamics are not here — they
are `pwrdrive.dynamics.wrist`, the same second-order direction-asymmetric model the 3D host
integrates — so this file is only the batch bookkeeping and the discrete command mapping.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from pwrdrive.config.models import DomainRandomization
from pwrdrive.dynamics.wrist import WristParams, WristState
from pwrdrive.dynamics.wrist import hold_current as _hold_current

from .dynamics import FLOAT

CMD_BOTTOM = 0
CMD_MIDDLE = 1
CMD_TOP = 2

# Draw order for the wrist parameters, fixed so world 0's draw does not depend on W. The
# intervals themselves live in `DomainRandomization` and nowhere else.
WRIST_DR_ORDER: tuple[str, ...] = (
    "k_up",
    "k_down",
    "w_up0",
    "w_up1",
    "w_down_cap",
    "a_down0",
    "a_down1",
    "a_up",
    "a_brake",
    "tau",
    "deadband",
    "deadtime",
    "u_bottom",
    "u_mid",
)
_DR_FIELD = {name: f"wrist_{name}" for name in WRIST_DR_ORDER}
_DR_FIELD["tau"] = "wrist_tau_s"
_DR_FIELD["deadtime"] = "wrist_deadtime_s"
_DR_FIELD["deadband"] = "wrist_deadband_rot"


@dataclass(slots=True)
class IntakeState:
    wrist: WristState
    command: np.ndarray  # (W, R) int8 in {CMD_BOTTOM, CMD_MIDDLE, CMD_TOP}

    @property
    def position(self) -> np.ndarray:
        """(W, R) rotations, unwrapped: bottom 0.005 .. top 0.338."""
        return self.wrist.u

    @property
    def velocity(self) -> np.ndarray:
        return self.wrist.w

    @classmethod
    def zeros(cls, worlds: int, robots: int, p: WristParams) -> IntakeState:
        return cls(
            wrist=WristState.at((worlds, robots), float(np.max(p.u_top)), FLOAT),
            command=np.full((worlds, robots), CMD_TOP, np.int8),
        )

    def copy(self) -> IntakeState:
        return IntakeState(self.wrist.copy(), self.command.copy())


class IntakeBank:
    """Batched wrist. `p`'s fields become (W, 1) arrays once a world is randomized, so the
    shared `dynamics.wrist.step` broadcasts over the batch unchanged."""

    def __init__(self, worlds: int, robots: int, p: WristParams):
        self.p = p
        self.worlds = worlds
        self.robots = robots

    def randomize(self, streams: list[np.random.Generator]) -> None:
        dr = DomainRandomization()
        drawn: dict[str, np.ndarray] = {}
        for name, rng in zip(WRIST_DR_ORDER, streams, strict=True):
            spec = getattr(dr, _DR_FIELD[name])
            if name == "u_mid":  # a discrete setpoint history, not an interval
                drawn[name] = rng.choice(np.asarray(spec, FLOAT), size=(self.worlds, 1))
            else:
                drawn[name] = rng.uniform(spec[0], spec[1], size=(self.worlds, 1)).astype(FLOAT)
        self.p = replace(self.p, **drawn)

    def setpoint(self, command: np.ndarray) -> np.ndarray:
        p = self.p
        return np.where(
            command == CMD_BOTTOM,
            p.u_bottom,
            np.where(command == CMD_MIDDLE, p.u_mid, p.u_top),
        ).astype(FLOAT)

    def step(self, state: IntakeState, dt: float) -> None:
        state.wrist.command(self.setpoint(state.command), self.p)
        state.wrist.advance(dt, self.p)

    def stowed(self, state: IntakeState) -> np.ndarray:
        return state.wrist.stowed(self.p)

    def deployed(self, state: IntakeState) -> np.ndarray:
        """On the floor and maximally exposed to another robot's bumper."""
        return state.wrist.deployed(self.p)

    def trench_safe(self, state: IntakeState) -> np.ndarray:
        """Under the 0.5652 m trench ceiling. NOT the complement of `stowed`: the worst
        fouling pose is u = 0.282, so an aborted raise fouls harder than a completed one."""
        return state.wrist.trench_safe(self.p)

    def current_a(self, state: IntakeState) -> np.ndarray:
        return _hold_current(state.wrist.u, state.wrist.w, self.p)

    def encoder_raw(self, state: IntakeState) -> np.ndarray:
        """The absolute encoder as the robot code sees it: rotations on [0, 1), with the
        wrap boundary INSIDE the bottom plateau, so values near 1.000 are past fully-down."""
        return state.wrist.encoder_raw()

    def reset_where(self, state: IntakeState, mask: np.ndarray) -> None:
        top = np.broadcast_to(np.asarray(self.p.u_top, FLOAT), state.wrist.u.shape)
        w = state.wrist
        w.u[...] = np.where(mask, top, w.u)
        w.w[...] = np.where(mask, 0.0, w.w)
        w.sp[...] = np.where(mask, top, w.sp)
        w.sp_cmd[...] = np.where(mask, top, w.sp_cmd)
        w.dead_t[...] = np.where(mask, 0.0, w.dead_t)
        state.command[...] = np.where(mask, np.int8(CMD_TOP), state.command)
