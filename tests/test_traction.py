"""Traction-cap test (DESIGN §3.5): a commanded step response must never exceed the
mu*g planar acceleration limit by more than 5% — the cap is what keeps pushing matches
and launches honest."""

from __future__ import annotations

import math

import mujoco
import numpy as np

from pwrdrive.config.models import (
    Config,
    FuelConfig,
    MatchConfig,
    RobotEntry,
    RobotParams,
)
from pwrdrive.core.sim import Controls, Sim

MU = 1.2  # wheelCOF (robot_code.md / PathPlanner)
G = 9.81
TICK_DT = 0.02  # 50 Hz


def test_step_response_respects_traction_cap():
    # This measures the FREE-DRIVING step response, so the lane has to stay off every
    # collider for all 80 ticks, and `touched` below is what enforces that -- the field
    # geometry has moved this lane three times and a comment is not a guard.
    #
    # The lane runs +y up the x=2.5 column: left of every blue collider (bump ramp edge
    # x=3.952, trench legs x>=4.029) and clear of the staged pile (x>=5.66). It needs
    # 0.54 m of margin, not the bumper's 0.4572, because a step from rest to a full +y
    # command LURCHES 0.540 m in +x before the modules come round -- the wheels start
    # pointing +x and are immediately commanded to 3.5 m/s, and this robot code applies no
    # cosine compensation and never waits for the azimuth (SwerveDrive.drive0 sets speed
    # and angle in the same call). That lurch is the real robot's behaviour, not an
    # artifact, and it is why x=3.0 had exactly 0 mm of margin: the bumper reached x=3.966
    # against the ramp edge at 3.952, and what the mu*g assertion then caught was a 2 mm
    # ramp climb rather than the drivetrain.
    cfg = Config(robots=(RobotEntry(name="r0", start_pose=(2.5, 1.0, 0.0)),))
    sim = Sim(cfg)
    sim.reset(0)
    model, data, bid = sim._model, sim._data, sim._body_ids[0]  # noqa: SLF001

    c = Controls.zeros(1)
    c.chassis[0] = [0.0, 3.5, 0.0]  # full-envelope step from rest, +y lane

    prev = np.zeros(2)
    max_accel = 0.0
    touched: set[str] = set()
    for _ in range(80):
        s = sim.step(c)
        vel = s.robot_vel[0, :2]
        accel = float(np.linalg.norm(vel - prev) / TICK_DT)
        max_accel = max(max_accel, accel)
        prev = vel.copy()
        for ci in range(data.ncon):
            pair = (int(data.contact.geom1[ci]), int(data.contact.geom2[ci]))
            for g, other in (pair, pair[::-1]):
                if model.geom_bodyid[g] == bid:
                    touched.add(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, other))

    assert touched == {"carpet"}, f"lane is not clear; robot also touched {touched - {'carpet'}}"
    limit = MU * G * 1.05
    assert max_accel <= limit, (
        f"planar accel {max_accel:.2f} m/s^2 exceeds mu*g+5% = {limit:.2f}"
    )
    # Sanity: the robot actually accelerated (the cap isn't just zero force).
    assert float(np.linalg.norm(prev)) > 3.0, "robot never reached commanded speed"


def test_no_module_transmits_more_than_its_share_of_the_friction_budget():
    """One contact patch, one ground force, bounded by mu*N/4 however it splits between
    rolling and sliding.

    Without the friction circle the lateral term is an unbounded viscous spring
    (``-module_lat_kp * v_lat``, no motor bound and no grip bound), and the only thing
    holding it back is the chassis-level force cap. Two consequences, both measured by the
    search below over ~20k contact-free ticks of randomized command:

      * a single module transmitted 2.70x what its patch can hold;
      * the chassis force cap and the yaw-torque cap were applied INDEPENDENTLY, so one
        maneuver drew mu*m*g of force AND mu*m*g*L of torque in the same substep -- twice
        the friction the robot owns. In units of what a symmetric four-module allocation
        must actually spend, (|F| + |Tz|/L) / (mu*N), that is 1.278.

    After the circle: per-module utilization 1.000 (at the cap, never above) and joint
    utilization 1.173, the remainder being asymmetric allocations that four independently
    capped patches genuinely can produce. The residual force above the four-motor bound
    (627 N vs 542 N) is lateral SKID, which is friction and not motor work, and it is
    dissipative by construction: ``f_lat`` always opposes ``v_lat``.
    """
    rp = RobotParams()
    cfg = Config(
        seed=0,
        match=MatchConfig(practice_mode=True),
        fuel=FuelConfig(pool_size=0, depot_count=0, chute_count=0, preload=0),
        robots=(RobotEntry(name="r0", start_pose=(8.27, 5.7, 0.0)),),
    )
    rng = np.random.default_rng(7)
    worst_module = 0.0
    worst_joint = 0.0
    n = 0
    for _ in range(24):
        sim = Sim(cfg)
        sim.reset(0)
        dt = sim._drivetrain  # noqa: SLF001
        c = Controls.zeros(1)
        for k in range(200):
            if k % 15 == 0:
                c.chassis[0] = [
                    rng.uniform(-3.5, 3.5),
                    rng.uniform(-3.5, 3.5),
                    rng.uniform(-rp.max_omega, rp.max_omega),
                ]
            s = sim.step(c)
            x, y = float(s.robot_pose[0, 0]), float(s.robot_pose[0, 1])
            # Contact-free only: on carpet the traction normal is exactly the weight, and a
            # wall/bump squeeze is a different question with its own tests.
            normal = float(dt._m_normal[0])  # noqa: SLF001
            if not (1.5 < x < 14.5 and 5.2 < y < 6.2):
                break
            # Free driving on carpet: the CHASSIS total is the weight. Not to the bit --
            # the robot rides on four compliant wheel contacts and pitches under load
            # transfer, so the measured total bounces by a few tenths of a percent about
            # m*g. A wall or bump squeeze is orders of magnitude away from this band.
            if abs(normal / float(dt._weight[0]) - 1.0) > 0.02:  # noqa: SLF001
                continue
            f_ground, cap_m = dt.module_ground_force()
            # A module that has fully unloaded under load transfer has a zero cap and the
            # circle clips its force to exactly zero; the ratio is 0/0.
            worst_module = max(
                worst_module,
                float(
                    np.max(
                        np.hypot(f_ground[0, :, 0], f_ground[0, :, 1])
                        / np.maximum(cap_m[0], 1e-9)
                    )
                ),
            )
            fx, fy, tz = sim._data.xfrc_applied[sim._body_ids[0], [0, 1, 5]]  # noqa: SLF001
            budget = rp.wheel_cof * normal
            worst_joint = max(
                worst_joint,
                (float(np.hypot(fx, fy)) + abs(float(tz)) / (rp.module_offset * math.sqrt(2.0)))
                / budget,
            )
            n += 1

    assert n > 2000, f"only {n} contact-free ticks sampled"
    assert worst_module <= 1.0 + 1e-9, (
        f"a module transmitted {worst_module:.3f} x mu*N/4 of ground force - the friction "
        f"circle is not bounding it"
    )
    assert worst_joint < 1.25, (
        f"force and yaw torque together spent {worst_joint:.3f} of one friction budget "
        f"(independent caps allow 2.0); the caps have come uncoupled again"
    )
    # Non-vacuity: the search has to have actually reached the cap, or the bound above is
    # being met by a robot that never asked for much.
    assert worst_module > 0.99, "the friction circle was never reached - search too gentle"
