"""HEADLESS simulation core (DESIGN §3).

Purity contract (DESIGN §3.0): this package imports only mujoco / numpy / config. It
must NEVER touch the offscreen render API, mujoco.gl*, or any GL context. Enforced by
tests in tests/test_purity.py (grep-lint + no-display-import subprocess).
"""

from pwrdrive.core.fuel import FuelState, FuelSystem, FuelTransitionError
from pwrdrive.core.sim import (
    CONTROL_SCHEMA_V1,
    CONTROL_SCHEMA_V2,
    CONTROL_SCHEMA_V3,
    STATE_SCHEMA_V1,
    STATE_SCHEMA_V2,
    STATE_SCHEMA_V5,
    STATE_SCHEMA_V6,
    STATE_SCHEMA_V7,
    WRIST_CMD_AUTO,
    WRIST_CMD_BOTTOM,
    WRIST_CMD_MIDDLE,
    WRIST_CMD_TOP,
    Controls,
    Sim,
    State,
)

__all__ = [
    "CONTROL_SCHEMA_V1",
    "CONTROL_SCHEMA_V2",
    "CONTROL_SCHEMA_V3",
    "STATE_SCHEMA_V1",
    "STATE_SCHEMA_V2",
    "STATE_SCHEMA_V5",
    "STATE_SCHEMA_V6",
    "STATE_SCHEMA_V7",
    "WRIST_CMD_AUTO",
    "WRIST_CMD_BOTTOM",
    "WRIST_CMD_MIDDLE",
    "WRIST_CMD_TOP",
    "Controls",
    "FuelState",
    "FuelSystem",
    "FuelTransitionError",
    "Sim",
    "State",
]
