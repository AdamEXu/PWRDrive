"""Quasi-static reference solution of the drive torque law and its battery, for tests.

Written from ``RobotParams`` alone and deliberately importing nothing from
``pwrdrive.core.drivetrain``: an acceptance test that predicts the sim with the sim's own
code predicts nothing. This solves the steady state the 250 Hz substep loop converges to,
which is what a launch rides once the first tick's transient is past.

The pack is why this exists as a separate module rather than a closed form. Below the
battery increment the sag was a small correction (1.25 V) and ``a_max(v)`` could be written
down ignoring it; at the measured 0.050 ohm the pack presents 4*R_pack = 0.2 ohm of source
impedance against the motor's own 0.033 ohm, so the bus, the stator current and the supply
draw are mutually determined and have to be solved together.
"""

from __future__ import annotations

import numpy as np

from pwrdrive.config.models import RobotParams


def _consts(rp: RobotParams) -> tuple[float, float, float, float]:
    kt_gr = rp.motor_kt * rp.drive_gear_ratio / rp.wheel_radius
    ke_w = rp.motor_ke * rp.drive_gear_ratio / rp.wheel_radius
    circ = 2.0 * np.pi * rp.wheel_radius
    return kt_gr, ke_w, rp.drive_kp / circ, rp.drive_kv / circ


def stator_current(
    rp: RobotParams, v: float, s_cmd: float, accessory_a: float = 0.0
) -> tuple[float, float]:
    """(stator current A, bus voltage V) for one module rolling at ``v`` under ``s_cmd``.

    ``accessory_a`` is the non-drivetrain pack load, net of the standing draw ``battery_v_oc``
    already contains (`pwrdrive.dynamics.power`). It belongs here because it is in the same
    pack: leaving it out predicts a robot whose intake and shooter are free.

    Solved by bisection, NOT by iterating the sim's own explicit update. Raising the bus
    raises the current, which raises the draw, which lowers the target bus, so
    ``target(V_bus) - V_bus`` is strictly decreasing and has exactly one root -- but the map
    has slope -6.1 at the shipped constants, so plain fixed-point iteration diverges into
    the same two-substep limit cycle the sim's relaxation exists to prevent. Bisection has
    no such failure mode and pins the true steady state the relaxation converges to.
    """
    _, ke_w, kp_w, kv_w = _consts(rp)
    r_m, i_lim = rp.motor_resistance, rp.drive_stator_limit
    bemf = ke_w * v

    def current(vb: float) -> float:
        v_cmd = min(kv_w * s_cmd + kp_w * (s_cmd - v), vb)
        i = float(np.clip((v_cmd - bemf) / r_m, -i_lim, i_lim))
        if i * (bemf + i * r_m) > rp.drive_supply_limit * vb:
            root = (-bemf + np.sqrt(bemf * bemf + 4.0 * r_m * rp.drive_supply_limit * vb)) / (
                2.0 * r_m
            )
            i = float(min(root, i_lim))
        return i

    def residual(vb: float) -> float:
        i = current(vb)
        draw = 4.0 * i * (bemf + i * r_m) / max(vb, 1e-6) + accessory_a
        # 0.0, not battery_v_floor: that is the brownout trip, not a clamp on the pack.
        target = np.clip(rp.battery_v_oc - rp.battery_r_pack * draw, 0.0, rp.battery_v_ceiling)
        return float(target) - vb

    lo, hi = 0.0, rp.battery_v_ceiling
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if residual(mid) > 0.0:
            lo = mid
        else:
            hi = mid
    vb = 0.5 * (lo + hi)
    return current(vb), vb


def accel(rp: RobotParams, v: float, s_cmd: float, accessory_a: float = 0.0) -> float:
    """Chassis acceleration, m/s^2, with all four modules aligned with the motion."""
    kt_gr, _, _, _ = _consts(rp)
    i, _ = stator_current(rp, v, s_cmd, accessory_a)
    return 4.0 * rp.drive_efficiency * kt_gr * i / rp.mass


def time_to_speed(
    rp: RobotParams, v_target: float, s_cmd: float, n: int = 2000, accessory_a: float = 0.0
) -> float:
    """Seconds from rest to ``v_target``, integrating dv / a(v). Excludes transport delay."""
    v = np.linspace(0.0, v_target, n)
    a = np.array([accel(rp, float(x), s_cmd, accessory_a) for x in v])
    if np.any(a <= 0.0):
        return float("inf")
    return float(np.trapezoid(1.0 / a, v))


def speed_after(rp: RobotParams, seconds: float, s_cmd: float, dt: float = 0.002) -> float:
    """Speed reached from rest after ``seconds`` of full command, integrating dv/dt = a(v)."""
    v = 0.0
    for _ in range(int(round(seconds / dt))):
        v += accel(rp, v, s_cmd) * dt
    return v
