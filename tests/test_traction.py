"""Traction-cap test (DESIGN §3.5): a commanded step response must never exceed the
mu*g planar acceleration limit by more than 5% — the cap is what keeps pushing matches
and launches honest."""

from __future__ import annotations

import numpy as np

from pwrdrive.config.models import Config, RobotEntry
from pwrdrive.core.sim import Controls, Sim

MU = 1.2  # wheelCOF (robot_code.md / PathPlanner)
G = 9.81
TICK_DT = 0.02  # 50 Hz


def test_step_response_respects_traction_cap():
    # Clear-lane spawn: the staged fuel pile occupies the field center (x ~5.6-10.9)
    # and, since the CAD field geometry change, the HUB/BUMP/TRENCH now reach ~x=5.2
    # (they shifted ~0.6 m toward field center and the BUMP widened in y to y=6.786).
    # That leaves no clear +y lane BETWEEN the colliders (x<=5.22) and the pile
    # (x>=5.66), so the free-driving run now goes UP the x=3.5 column, LEFT of every
    # blue collider (all at x>=4.029) and clear of the pile for the whole 80 ticks.
    # Lane moved x=5.3 -> x=3.5 (the old x=5.3 lane clips BUMP blue_low, y up to 3.52).
    # This measures the free-driving step response, not ball/wall impacts.
    cfg = Config(robots=(RobotEntry(name="r0", start_pose=(3.5, 1.0, 0.0)),))
    sim = Sim(cfg)
    sim.reset(0)

    c = Controls.zeros(1)
    c.chassis[0] = [0.0, 3.5, 0.0]  # full-envelope step from rest, +y lane

    prev = np.zeros(2)
    max_accel = 0.0
    for _ in range(80):
        s = sim.step(c)
        vel = s.robot_vel[0, :2]
        accel = float(np.linalg.norm(vel - prev) / TICK_DT)
        max_accel = max(max_accel, accel)
        prev = vel.copy()

    limit = MU * G * 1.05
    assert max_accel <= limit, (
        f"planar accel {max_accel:.2f} m/s^2 exceeds mu*g+5% = {limit:.2f}"
    )
    # Sanity: the robot actually accelerated (the cap isn't just zero force).
    assert float(np.linalg.norm(prev)) > 3.0, "robot never reached commanded speed"
