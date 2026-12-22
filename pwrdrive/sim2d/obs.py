"""One observation spec, intended for both simulators.

`az0..az3` and `ws0..ws3` index `dynamics.MODULE_SIGNS` order — FL, FR, RL, RR, which is
`pwrdrive/core/drivetrain.py`'s `_r_m` order, so the same index names the same physical
module in both. The 3D sim does not build this vector today (docs/sim2d.md §9).

Dimensions that only the 3D sim can fill are listed in `DIMS_3D_ONLY` and are filled with
**NaN** by the 2D host, never zero. A policy or reward that reads one fails loudly on the
first step instead of quietly learning from a constant.
"""

from __future__ import annotations

import numpy as np

from . import dynamics as dyn

DIMS: tuple[str, ...] = (
    "pos_x",
    "pos_y",
    "yaw_cos",
    "yaw_sin",
    "vel_body_x",
    "vel_body_y",
    "omega",
    "az0", "az1", "az2", "az3",
    "ws0", "ws1", "ws2", "ws3",
    "wrist",
    "tip_margin",
    "contact",
    "intake_damage",
    "body_z",
    "pitch",
    "roll",
    "tipped",
)

DIMS_3D_ONLY: frozenset[str] = frozenset({"body_z", "pitch", "roll", "tipped"})

INDEX: dict[str, int] = {name: i for i, name in enumerate(DIMS)}
DIM = len(DIMS)


def observe(sim, out: np.ndarray | None = None) -> np.ndarray:
    """(W, R, DIM) float32 observation from a `Sim2D`."""
    s = sim.state
    w, r = s.yaw.shape
    out = np.empty((w, r, DIM), dyn.FLOAT) if out is None else out
    cy, sy = np.cos(s.yaw), np.sin(s.yaw)
    out[..., INDEX["pos_x"]] = s.pos[..., 0]
    out[..., INDEX["pos_y"]] = s.pos[..., 1]
    out[..., INDEX["yaw_cos"]] = cy
    out[..., INDEX["yaw_sin"]] = sy
    out[..., INDEX["vel_body_x"]] = cy * s.vel[..., 0] + sy * s.vel[..., 1]
    out[..., INDEX["vel_body_y"]] = -sy * s.vel[..., 0] + cy * s.vel[..., 1]
    out[..., INDEX["omega"]] = s.omega
    az = dyn.quantize_azimuth(s.modules.azimuth, sim.p)
    out[..., INDEX["az0"]: INDEX["az0"] + 4] = az
    out[..., INDEX["ws0"]: INDEX["ws0"] + 4] = sim.out.wheel_speed
    out[..., INDEX["wrist"]] = s.intake.position
    out[..., INDEX["tip_margin"]] = sim.tip_margin()
    out[..., INDEX["contact"]] = s.contact
    out[..., INDEX["intake_damage"]] = s.intake_damage
    for name in DIMS_3D_ONLY:
        out[..., INDEX[name]] = np.nan
    return out
