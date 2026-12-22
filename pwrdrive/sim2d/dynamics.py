"""Re-export of the shared swerve core, which now lives at `pwrdrive/dynamics/swerve.py`.

It moved out of this package the day `pwrdrive/core/drivetrain.py` started calling it: a
module that the 3D simulator depends on cannot sit inside the 2D simulator's package. This
shim exists so `from .dynamics import ...` keeps working across sim2d and so the name
`pwrdrive.sim2d.dynamics` in docs and scripts still resolves.
"""

from __future__ import annotations

from pwrdrive.dynamics.swerve import *  # noqa: F403
from pwrdrive.dynamics.swerve import FLOAT, __all__  # noqa: F401
