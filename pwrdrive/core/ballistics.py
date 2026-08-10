"""The shot solution, ported from the robot code rather than invented.

Every number and every formula here has a named counterpart in
``/Users/adam/Developer/FIR/src/2026Rebuilt``:

    ``TURRET_THETA``          TurretConstants.kTurretTheta = 45 deg
    ``flight_time``           ShooterConstants.DistanceFromTargetToTime
    ``lead_compensate``       ContinuousAimCommand.GetCompensatedSpeed
    ``aim_solution``          ContinuousAimCommand.CalculateAimSolution

The rest of the module is the piece the robot code does NOT contain: the map from
flywheel speed to ball exit velocity. See ``muzzle_speed`` for what is known, what is
assumed, and the one place the robot's own numbers are internally inconsistent.

Purity: numpy only.
"""

from __future__ import annotations

import math

import numpy as np

# TurretConstants.kTurretTheta, the robot's nominal launch elevation. It is DEAD CODE:
# the only reader is ContinuousAimCommand.calculateTf, which is called only from
# calculateAimAngleRate (private, @SuppressWarnings("unused")) and from a commented-out
# block. The live aim path never reads it.
#
# It is also not usable as-is. A 45 deg launch from the 0.395 m muzzle is still CLIMBING
# when it reaches the hub's 1.829 m opening at any range under 2.86 m, so it cannot drop
# through the top — 45 deg makes the whole near-hub half of the alliance zone a dead zone,
# and the team's own shot data starts at 1.05 m. The sim therefore launches at
# LAUNCH_ELEVATION instead, and says so rather than pretending 45 deg was ported.
TURRET_THETA = math.radians(45.0)

# ASSUMPTION, and the only one in this module. Derived from the geometry that IS known:
# a robot can get its muzzle no closer than about 1.37 m to the hub centre (hub half-extent
# 0.597 m + bumper half-diagonal 0.647 m, less the muzzle's 0.13 m reach), so the shooter
# has to be able to drop a ball through the opening from there. min_descending_range gives
# tan(theta) >= 2 * 1.434 / 1.37, i.e. theta >= 64.5 deg... except that every degree of
# extra elevation costs apex height at long range, so this is the SHALLOWEST angle that
# keeps the near-hub area live at all: 60 deg leaves a 0.29 m sliver against the hub face
# unscoreable and keeps the 7.9 m shot's apex at 4.3 m instead of 5.3.
LAUNCH_ELEVATION = math.radians(60.0)

# ShooterConstants.DistanceFromTargetToTime: kOutMultTime * (0.295 d + 0.433) + 0.0.
FLIGHT_TIME_SLOPE = 0.295
FLIGHT_TIME_INTERCEPT = 0.433

G = 9.81


def flight_time(distance):
    """ShooterConstants.DistanceFromTargetToTime — the robot's own time-of-flight model.

    It is what ContinuousAimCommand leads the target by. It is NOT a ballistic flight
    time: at 3.5 m it returns 1.47 s against the 0.97 s the ball actually spends in the air,
    so the real robot over-leads a moving shot by about 1.5x. That error is ported
    deliberately — reproducing it is the point of the sim.
    """
    return FLIGHT_TIME_SLOPE * np.asarray(distance, dtype=float) + FLIGHT_TIME_INTERCEPT


def to_robot_frame(vx, vy, yaw):
    """Rotate a field-frame vector into the robot frame (ContinuousAimCommand:99-103)."""
    c, s = np.cos(yaw), np.sin(yaw)
    return vx * c + vy * s, -vx * s + vy * c


def lead_compensate(target_rel, vel_robot, fly_time):
    """ContinuousAimCommand.GetCompensatedSpeed: target_robot - v_robot * flyTime.

    ``target_rel`` (..., 2) target in the robot frame, ``vel_robot`` (..., 2) chassis
    velocity in the robot frame, ``fly_time`` (...) from :func:`flight_time`.
    """
    t = np.asarray(fly_time, dtype=float)[..., None]
    return np.asarray(target_rel, dtype=float) - np.asarray(vel_robot, dtype=float) * t


def aim_solution(target_rel, vel_robot):
    """ContinuousAimCommand.CalculateAimSolution -> (turret angle, compensated distance).

    ``target_rel`` (N,2) is the hub in the robot frame (their ``relativeTo(selfPose)``,
    taken about the ROBOT origin, not the muzzle — that is where the real code takes it).
    Returns the commanded turret azimuth and the compensated range ContinuousShooter
    feeds to DistanceFromTargetToVelocity.
    """
    target_rel = np.asarray(target_rel, dtype=float)
    raw = np.linalg.norm(target_rel, axis=-1)
    comp = lead_compensate(target_rel, vel_robot, flight_time(raw))
    return np.arctan2(comp[..., 1], comp[..., 0]), np.linalg.norm(comp, axis=-1)


def min_descending_range(rise, theta=LAUNCH_ELEVATION):
    """Shortest range at which a ``theta`` launch is still FALLING when it reaches a
    target ``rise`` metres above the muzzle — i.e. the closest a shot can drop through the
    hub's top opening. Below it the ball is still climbing and hits the structure."""
    return 2.0 * rise / math.tan(theta)


def required_speed(distance, rise, theta=LAUNCH_ELEVATION):
    """Exit speed that puts a no-drag ``theta`` launch through a point ``distance`` away
    and ``rise`` above the muzzle. NaN where the shot is geometrically impossible.

    Same point-mass model as ContinuousAimCommand.calculateTf (``t_f = sqrt((X tan(theta)
    - Y) / 4.9)``), solved for speed instead of time — the robot's own ballistics, at the
    elevation the sim actually launches at (see LAUNCH_ELEVATION).
    """
    d = np.asarray(distance, dtype=float)
    denom = 2.0 * math.cos(theta) ** 2 * (d * math.tan(theta) - rise)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.sqrt(np.where(denom > 0.0, G * d * d / denom, np.nan))


def muzzle_speed(rpm, rpm_setpoint, distance_calibrated, rise, theta=LAUNCH_ELEVATION):
    """Ball exit speed, in m/s, from the flywheel state.

    NOTHING in the robot code or in any log measures ball exit velocity, so this map has
    to be constructed. It is built from the one calibration that does exist —
    ``ShooterConstants.DistanceFromTargetToVelocity``, ``rpm = 135 d + 1928``, which the
    team tuned until shots at range ``d`` went in:

      * AT SETPOINT the exit speed is by definition the speed that drops the ball through
        the opening at the range the wheels were spun for. That is what their regression
        asserts, and adopting it means a well-conditioned shot scores at every range the
        real robot scores at.
      * OFF SETPOINT the speed scales with actual wheel speed, which is the only physical
        relation there is any evidence for. So a shot taken before spin-up, or on the
        12.7% velocity dip the previous ball cost, leaves slow and falls short — by
        geometry, not by a probability.

    Stated plainly because it is a real inconsistency and not a modelling choice: a fixed
    launch angle with a fixed wheel-to-ball slip needs roughly 340 RPM per metre of range at
    this scale, and their regression has 135. The robot's shooter therefore cannot be a
    fixed-geometry launcher (the turret group's CAD is a "Deflector" — a hood), and no log
    records what the hood does. Rather than invent a hood schedule, the sim treats the
    team's regression as the calibration and models only the deviation from it.

    ``distance_calibrated`` is the range the flywheel setpoint corresponds to,
    ``(rpm_setpoint - 1928) / 135``, so the max-RPM clamp shows up here as a real maximum
    range: past it the wheels saturate and the ball falls short.
    """
    d_min = min_descending_range(rise, theta) * 1.0001
    d_eff = np.maximum(np.asarray(distance_calibrated, dtype=float), d_min)
    v_set = required_speed(d_eff, rise, theta)
    sp = np.asarray(rpm_setpoint, dtype=float)
    safe = np.where(sp > 0.0, sp, 1.0)
    return v_set * np.where(sp > 0.0, np.asarray(rpm, dtype=float) / safe, 0.0)


def launch_velocity(azimuth, speed, theta=LAUNCH_ELEVATION):
    """World-frame launch velocity for a turret pointing at world ``azimuth``."""
    ch, sh = math.cos(theta), math.sin(theta)
    az = np.asarray(azimuth, dtype=float)
    return np.stack(
        [speed * ch * np.cos(az), speed * ch * np.sin(az), speed * sh * np.ones_like(az)],
        axis=-1,
    )


def position_at(p0, v0, t):
    """No-drag position of a launched ball ``t`` seconds after release."""
    t = np.asarray(t, dtype=float)
    out = np.asarray(p0, dtype=float) + np.asarray(v0, dtype=float) * t
    out[..., 2] -= 0.5 * G * t * t
    return out


def velocity_at(v0, t):
    out = np.array(v0, dtype=float)
    out[..., 2] -= G * np.asarray(t, dtype=float)
    return out


def descent_time(p0_z, v0_z, plane_z):
    """Time at which a ball released at ``p0_z`` with vertical speed ``v0_z`` FALLS to
    ``plane_z``, or None if it never gets that high."""
    disc = v0_z * v0_z - 2.0 * G * (plane_z - p0_z)
    if disc < 0.0:
        return None
    return (v0_z + math.sqrt(disc)) / G


def opening_pass(p0, v0, opening_xy, opening_z, opening_radius):
    """Does this launch drop through the hub's top opening? -> (passes, time, miss_vector).

    Manual p22/p46: FUEL scores when it passes through the TOP OPENING of the HUB (41.7 in
    across, 72 in up) and the sensor array under it. So the test is the descending crossing
    of the opening plane, and ``miss_vector`` is where in that plane the ball actually
    crossed relative to the opening centre — which is what makes a miss explainable
    ("0.4 m short", "0.6 m left") instead of a dice roll.

    A ball that never climbs to the opening height returns ``(False, None, None)``.
    """
    t = descent_time(float(p0[2]), float(v0[2]), opening_z)
    if t is None or t <= 0.0:
        return False, None, None
    x = float(p0[0]) + float(v0[0]) * t
    y = float(p0[1]) + float(v0[1]) * t
    off = np.array([x - opening_xy[0], y - opening_xy[1]])
    return bool(np.hypot(*off) <= opening_radius), t, off
