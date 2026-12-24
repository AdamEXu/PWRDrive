"""Parameters and domain randomization for the 2D host.

The swerve constants are not here: they come from `pwrdrive/config/models.RobotParams`
through `pwrdrive.dynamics.from_robot_params`, and the randomization ranges from
`DomainRandomization`, so neither simulator holds a private copy of a plant parameter. What
IS here is the 2D host's own configuration — its contact solver, its intake, the draw order
that makes a world's parameters independent of the batch width.

Ranges are the identification's, not decoration: the point estimates are only the centres
of the intervals the real robot was measured across, and a policy that only ever sees the
centre will not transfer.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from pwrdrive.config.models import DomainRandomization, MechanismConfig, RobotParams
from pwrdrive.dynamics import (
    SwerveParams,
    WristParams,
    from_mechanism_config,
    from_robot_params,
)

from .dynamics import FLOAT

_RP = RobotParams()
_MC = MechanismConfig()
FRAME = 2.0 * _RP.module_offset  # m, wheelbase == trackwidth
BUMPER = _RP.bumper_length  # m, square bumper footprint
ROBOT_RADIUS = float(BUMPER / 2.0 * np.sqrt(2.0))  # 0.64657 m circumscribed


@dataclass(frozen=True, slots=True)
class Range:
    lo: float
    hi: float

    @classmethod
    def of(cls, pair: tuple[float, float]) -> Range:
        return cls(float(pair[0]), float(pair[1]))

    def sample(self, rng: np.random.Generator, n: int) -> np.ndarray:
        return rng.uniform(self.lo, self.hi, size=(n, 1)).astype(FLOAT)

    @property
    def mid(self) -> float:
        return 0.5 * (self.lo + self.hi)


# Fixed draw order; each field gets its own child stream so world 0's draw does not depend
# on W (docs/sim2d.md §7 determinism).
DR_ORDER: tuple[str, ...] = (
    "drive_tau",
    "drive_gain",
    "accel_a0",
    "accel_droop",
    "steer_k",
    "wheel_cof",
    "mass",
    "moi",
    "cg_height",
    "steer_delay_ticks",
)


_DR = DomainRandomization()


@dataclass(frozen=True, slots=True)
class DomainRandomizer:
    """Per-world sampling ranges, every one of them read out of
    `pwrdrive/config/models.DomainRandomization`. The provenance of each interval — which
    log, which estimator, why the ends are where they are — lives there and only there.
    """

    drive_tau: Range = Range.of(_DR.drive_tau)
    drive_gain: Range = Range.of(_DR.drive_gain)
    accel_a0: Range = Range.of(_DR.accel_a0)
    accel_droop: Range = Range.of(_DR.accel_droop)
    steer_k: Range = Range.of(_DR.steer_k)
    wheel_cof: Range = Range.of(_DR.wheel_cof)
    mass: Range = Range.of(_DR.mass)
    moi: Range = Range.of(_DR.moi)
    cg_height: Range = Range.of(_DR.cg_height)
    steer_delay_ticks: tuple[int, ...] = tuple(
        range(_DR.steer_delay_ticks[0], _DR.steer_delay_ticks[1] + 1)
    )

    def apply(
        self, base: SwerveParams, worlds: int, streams: list[np.random.Generator]
    ) -> tuple[SwerveParams, dict[str, np.ndarray]]:
        """Return a `SwerveParams` whose randomized fields are shaped (W, 1)."""
        drawn: dict[str, np.ndarray] = {}
        for name, rng in zip(DR_ORDER, streams, strict=True):
            spec = getattr(self, name)
            if isinstance(spec, Range):
                drawn[name] = spec.sample(rng, worlds)
            else:
                drawn[name] = rng.choice(np.asarray(spec, np.int64), size=(worlds, 1))
        return replace(base, **drawn), dict(drawn)


def default_params(**overrides) -> SwerveParams:
    """The 2D host's point estimates: `RobotParams` plus the identified surrogate law."""
    return from_robot_params(_RP, drive_law="tracker", **overrides)


def broadcast_scalar(value: float, worlds: int) -> np.ndarray:
    return np.full((worlds, 1), value, FLOAT)


def wrist_params(**overrides) -> WristParams:
    """The wrist plant, read out of `MechanismConfig` and nowhere else. The 2D host used
    to carry its own four-transit-time parameterisation seeded with 10-90% RISE times,
    which raised the intake about twice as fast as the hardware; the settle-time model in
    `pwrdrive.dynamics.wrist` supersedes it (docs/mechanism_parameters.md §1.2, §7.9)."""
    return from_mechanism_config(_MC, **overrides)


@dataclass(frozen=True, slots=True)
class Sim2DParams:
    """Everything the 2D host owns that is not swerve dynamics."""

    dt: float = 0.02  # 50 Hz control tick
    bumper: float = BUMPER
    robot_radius: float = ROBOT_RADIUS
    restitution: float = 0.1
    bumper_friction: float = 0.4
    solver_iterations: int = 3
    load_transfer_tau: float = 0.05  # s, chassis pitch lag on the normal-force estimate
    position_beta: float = 0.2
    # Cap on one iteration's penetration correction. Without it a trench gate flipping from
    # transparent to solid under a robot already 1.05 m inside it teleported the robot
    # 0.515 m in one 20 ms tick.
    max_position_correction: float = 0.02  # m per solver iteration
    collisions: bool = True
    trench_gates: bool = True
    # Feed per-module load transfer into the friction cap. OFF: cg_height is an estimate,
    # and the front/rear normal split it produces makes the two axles saturate at different
    # forces, which manufactures yaw from a pure strafe (see quasi_static_normals).
    load_transfer_grip: bool = False
    fuel: bool = False  # docs/sim2d.md §5; the disc layer is stage-2
