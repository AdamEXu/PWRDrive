"""The shared swerve actuator + traction model, and the one bridge to `RobotParams`.

`swerve.step_modules` is the only implementation of swerve dynamics in this repository.
`pwrdrive/core/drivetrain.py` (MuJoCo, one robot per body, 4 ms substeps) and
`pwrdrive/sim2d/world.py` (planar, batched over worlds x robots, 20 ms ticks) are both
adapters over it; the entire 2D/3D fidelity seam is the `normal_force` argument.
"""

from .params import (
    DRIVE_LAWS,
    FROM_MECHANISM_CONFIG,
    FROM_ROBOT_PARAMS,
    from_mechanism_config,
    from_robot_params,
)
from .power import (
    FlywheelState,
    PowerParams,
    accessory_current,
    gross_current,
    step_flywheel,
)
from .swerve import *  # noqa: F403
from .swerve import __all__ as _swerve_all
from .wrist import WristParams, WristState

__all__ = [
    *_swerve_all,
    "DRIVE_LAWS",
    "FROM_MECHANISM_CONFIG",
    "FROM_ROBOT_PARAMS",
    "FlywheelState",
    "PowerParams",
    "WristParams",
    "WristState",
    "accessory_current",
    "from_mechanism_config",
    "from_robot_params",
    "gross_current",
    "step_flywheel",
]
