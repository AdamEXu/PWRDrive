"""Config: the single config root — pydantic models + TOML loader (DESIGN §7)."""

from pwrdrive.config.loader import load_config, render_meshes_explicit
from pwrdrive.config.models import (
    Config,
    RenderConfig,
    RobotEntry,
    RobotParams,
    SolverConfig,
)

__all__ = [
    "Config",
    "RenderConfig",
    "RobotEntry",
    "RobotParams",
    "SolverConfig",
    "load_config",
    "render_meshes_explicit",
]
