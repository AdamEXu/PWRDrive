"""Reduced intake-wrist model fitted to the March REV logs, plus its validation harness.

State is the absolute-encoder angle in rotations (0 = arm horizontal / deployed on the floor,
0.338 = retracted). Up-travel is 20 A current-limited against gravity; down-travel is a braked
gravity fall, which is why the same displacement takes about twice as long upward.

    uv run python scripts/mechanism/wrist_model.py
"""

from __future__ import annotations

import math

DEADBAND = 0.0064
K_UP, K_DN = 1.99, 3.91
W_UP0, W_UP1 = 0.2214, 0.0797
W_DN_CAP = 0.845
A_DN0, A_DN1 = 2.91, 0.27
A_UP, A_BRAKE = 1.20, 2.40
TAU = 0.043
THETA_MIN, THETA_MAX = 0.005, 0.3385

SETPOINTS = {"BOTTOM": 0.0, "MIDDLE": 0.1, "TOP": 0.338}
HOLD_CURRENT_A = {"BOTTOM": 0.3, "MIDDLE": 9.5, "TOP": 2.6}


def step(theta: float, omega: float, theta_sp: float, dt: float) -> tuple[float, float]:
    e = theta_sp - theta
    if abs(e) < DEADBAND and abs(omega) < 0.02:
        omega = 0.0
    else:
        if e > 0:
            omega_cmd = min(K_UP * e, W_UP0 - W_UP1 * math.cos(2 * math.pi * theta))
        else:
            omega_cmd = max(K_DN * e, -W_DN_CAP)
        dw = omega_cmd - omega
        if dw > 0:
            a_lim = A_UP if omega >= 0 else A_BRAKE
        else:
            a_lim = (A_DN0 + A_DN1 * math.cos(2 * math.pi * theta)) if omega <= 0 else A_BRAKE
            a_lim = max(a_lim, 0.2)
        omega += max(-a_lim, min(a_lim, dw / TAU)) * dt
    theta += omega * dt
    if theta <= THETA_MIN:
        theta, omega = THETA_MIN, max(omega, 0.0)
    elif theta >= THETA_MAX:
        theta, omega = THETA_MAX, min(omega, 0.0)
    return theta, omega


def transit(theta0: float, theta_sp: float, dt: float = 0.002) -> tuple[float, float]:
    theta, omega, t = theta0, 0.0, 0.0
    last_moving, peak = 0.0, 0.0
    while t < 6.0:
        theta, omega = step(theta, omega, theta_sp, dt)
        t += dt
        if abs(omega) > 0.02:
            last_moving = t
        if abs(omega) > abs(peak):
            peak = omega
    return last_moving, peak


# (start, setpoint, measured duration s, measured peak rot/s) from scripts/mechanism/wrist_dynamics.py
MEASURED = [
    (0.005, 0.100, 1.07, +0.134), (0.0974, 0.005, 0.71, -0.275),
    (0.005, 0.150, 1.43, +0.145), (0.147, 0.005, 0.82, -0.378),
    (0.147, 0.338, 1.91, +0.230), (0.3376, 0.150, 0.91, -0.542),
    (0.0974, 0.338, 2.13, +0.215), (0.3376, 0.100, 0.97, -0.637),
    (0.005, 0.338, 2.61, +0.223), (0.3376, 0.005, 1.13, -0.793),
]


def main() -> None:
    print(f"{'move':<16}{'meas_s':>8}{'sim_s':>8}{'err%':>7}{'meas_w':>9}{'sim_w':>9}")
    for a, b, dm, wm in MEASURED:
        d, w = transit(a, b)
        print(f"{a:.3f}->{b:.3f}   {dm:8.2f}{d:8.2f}{100 * (d - dm) / dm:+7.1f}{wm:9.3f}{w:9.3f}")


if __name__ == "__main__":
    main()
