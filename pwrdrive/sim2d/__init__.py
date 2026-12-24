"""sim2d — planar, massively-batched swerve simulator (docs/sim2d.md).

A COARSENING of the MuJoCo sim, not a second model of it. Swerve actuator and traction
dynamics live in `pwrdrive/dynamics/swerve.py`, which `pwrdrive/core/drivetrain.py` calls
too; `normal_force` is the only fidelity seam. What this package owns is the planar host:
batched integration, its own contact solver, the disc fuel layer, and the choices
docs/sim2d.md §4 records as deliberately dropped.
"""

from .dynamics import (
    MODULE_CAN_IDS,
    MODULE_SIGNS,
    MODULES,
    ModuleBankOutput,
    ModuleBankState,
    SwerveParams,
    body_wrench,
    clamp_envelope,
    drive_stiffness,
    forward_kinematics,
    inverse_kinematics,
    module_positions,
    optimize_azimuth,
    quantize_azimuth,
    quasi_static_normals,
    static_normals,
    step_modules,
    wrap_pi,
)
from .field2d import Field2D, load_field2d
from .mechanism2d import CMD_BOTTOM, CMD_MIDDLE, CMD_TOP, IntakeBank, IntakeState
from .params import DomainRandomizer, Range, Sim2DParams, default_params, wrist_params
from .world import Sim2D, SingleSim2D, State2D

__all__ = [
    "MODULES",
    "MODULE_CAN_IDS",
    "MODULE_SIGNS",
    "CMD_BOTTOM",
    "CMD_MIDDLE",
    "CMD_TOP",
    "DomainRandomizer",
    "Field2D",
    "IntakeBank",
    "wrist_params",
    "IntakeState",
    "ModuleBankOutput",
    "ModuleBankState",
    "Range",
    "Sim2D",
    "Sim2DParams",
    "SingleSim2D",
    "State2D",
    "SwerveParams",
    "body_wrench",
    "clamp_envelope",
    "default_params",
    "drive_stiffness",
    "forward_kinematics",
    "inverse_kinematics",
    "load_field2d",
    "module_positions",
    "optimize_azimuth",
    "quantize_azimuth",
    "quasi_static_normals",
    "static_normals",
    "step_modules",
    "wrap_pi",
]
