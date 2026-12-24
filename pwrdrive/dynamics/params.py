"""The one bridge from `pwrdrive/config/models.RobotParams` to the shared swerve core.

`from_robot_params` is the ONLY legal `SwerveParams` constructor. Both simulators go
through it, so neither holds a private copy of a plant constant. `swerve.py` itself stays
import-free of `pwrdrive.config`; its dataclass defaults are a fallback for a standalone
probe and `tests/test_shared_dynamics.py::test_the_core_defaults_match_robot_params` fails
if they drift from the config.
"""

from __future__ import annotations

from dataclasses import replace

from pwrdrive.config.models import MechanismConfig, RobotParams

from .swerve import FLOAT, SwerveParams, module_positions
from .wrist import WristParams

# Every SwerveParams field that is a plant constant, and the RobotParams field it comes
# from. Read by the drift test as well as by the constructor, so a field added to one side
# and forgotten on the other is a test failure rather than a silent second copy.
FROM_ROBOT_PARAMS: dict[str, str] = {
    "mass": "mass",
    "moi": "moi",
    "cg_height": "cg_height",
    "wheel_radius": "wheel_radius",
    "drive_ratio": "drive_gear_ratio",
    "steer_ratio": "steer_ratio",
    "drive_tau": "drive_tau",
    "drive_gain": "drive_gain",
    "accel_a0": "accel_a0",
    "accel_droop": "accel_droop",
    "steer_k": "steer_k",
    "steer_rate_cap": "steer_rate_max",
    "steer_deadband": "steer_deadband",
    "steer_optimize": "steer_optimize",
    "steer_delay_ticks": "steer_delay_ticks",
    "steer_quantum": "steer_quantum",
    "wheel_cof": "wheel_cof",
    "max_vel": "max_vel",
    "max_omega": "max_omega",
    "command_latency_ticks": "command_latency_ticks",
    "motor_kt": "motor_kt",
    "motor_ke": "motor_ke",
    "motor_resistance": "motor_resistance",
    "drive_kp": "drive_kp",
    "drive_ki": "drive_ki",
    "drive_kv": "drive_kv",
    "drive_stator_limit": "drive_stator_limit",
    "drive_supply_limit": "drive_supply_limit",
    "drive_efficiency": "drive_efficiency",
    "battery_v_oc": "battery_v_oc",
    "battery_r_pack": "battery_r_pack",
    "battery_tau": "battery_tau",
    "battery_v_floor": "battery_v_floor",
    "battery_v_recover": "battery_v_recover",
    "battery_recover_s": "battery_recover_s",
    "battery_v_ceiling": "battery_v_ceiling",
    "module_lat_kp": "module_lat_kp",
}

DRIVE_LAWS = ("torque", "tracker")


def from_robot_params(rp: RobotParams, *, drive_law: str, dtype=FLOAT, **overrides):
    """Build a `SwerveParams` from the checked-in robot configuration.

    `drive_law` is the host's choice of force law, not a plant property: the 3D host runs
    the forward torque model, the batched 2D host its identified surrogate. `module_xy` is
    derived from `module_offset`, never literal. `overrides` exists for probes and for the
    per-robot arrays a domain draw produces.
    """
    if drive_law not in DRIVE_LAWS:
        raise ValueError(f"drive_law must be one of {DRIVE_LAWS}, got {drive_law!r}")
    p = SwerveParams(
        module_xy=module_positions(2.0 * rp.module_offset, dtype),
        drive_law=drive_law,
        **{k: getattr(rp, v) for k, v in FROM_ROBOT_PARAMS.items()},
    )
    return replace(p, **overrides) if overrides else p


# Same contract as FROM_ROBOT_PARAMS, for the wrist: every WristParams field and the
# MechanismConfig field it comes from, so a constant added on one side and forgotten on
# the other is a test failure rather than a second copy.
FROM_MECHANISM_CONFIG: dict[str, str] = {
    "u_bottom": "wrist_u_bottom",
    "u_mid": "wrist_u_mid",
    "u_top": "wrist_u_top",
    "u_ceiling": "wrist_u_ceiling",
    "u_trench_safe": "wrist_u_trench_safe",
    "tolerance": "wrist_tolerance_rot",
    "deadband": "wrist_deadband_rot",
    "k_up": "wrist_k_up",
    "k_down": "wrist_k_down",
    "w_up0": "wrist_w_up0",
    "w_up1": "wrist_w_up1",
    "w_down_cap": "wrist_w_down_cap",
    "a_down0": "wrist_a_down0",
    "a_down1": "wrist_a_down1",
    "a_up": "wrist_a_up",
    "a_brake": "wrist_a_brake",
    "tau": "wrist_tau_s",
    "deadtime": "wrist_deadtime_s",
    "current_limit_a": "wrist_current_limit_a",
    "hold_i_bottom_a": "wrist_hold_i_bottom_a",
    "hold_i_mid_a": "wrist_hold_i_mid_a",
    "hold_i_top_a": "wrist_hold_i_top_a",
}


def from_mechanism_config(mc: MechanismConfig, **overrides) -> WristParams:
    """The ONLY legal `WristParams` constructor for code running inside a simulator."""
    p = WristParams(**{k: getattr(mc, v) for k, v in FROM_MECHANISM_CONFIG.items()})
    return replace(p, **overrides) if overrides else p
