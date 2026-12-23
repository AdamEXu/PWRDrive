"""Whether a shot or a pass from a moving robot can get where it is meant to go, and the aim it
needs: :func:`shot`. The turret and the wheels of the simulated robots follow the same answer.

The ball leaves the hood at a fixed elevation with the robot's velocity added to its own, and is in
the air for ``t``. So the turret points at, and the wheels are set for, the target less ``vel * t``,
where ``t`` belongs to that shot and not to the range the robot stands at. The robot code on main
leads by ``0.295 d + 0.433`` s, which is 1.5 to 1.75 times what the ball simulated here takes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from pwrdrive.config.models import Config
from pwrdrive.core.ballistics import LAUNCH_ELEVATION, G
from pwrdrive.core.match import TICK_DT

_TAN = math.tan(LAUNCH_ELEVATION)
# The softest shot tops out this much above the hub's opening, as a share of the climb from the
# muzzle: one that only just gets there stays below when the wheels are a few rpm short.
SPARE_CLIMB = 1.005
TOO_CLOSE = "too close"
TOO_FAR = "too far"
TURNING = "the turret cannot keep up"
WHEELS = "the wheels cannot speed up fast enough"


@dataclass(frozen=True)
class Shot:
    ok: bool  # the ball gets there and the robot lets go of it
    why: str  # why not, "" if it is ok
    miss: float  # m by which the best aim the mechanism has goes past or falls short
    turret: float  # rad in the robot frame, where to point the turret now
    distance: float  # m, the range to set the wheels for now
    rpm: float
    flight: float  # s in the air


def _softest(rise: float) -> float:
    return 2.0 * rise / _TAN * (SPARE_CLIMB + math.sqrt(SPARE_CLIMB * (SPARE_CLIMB - 1.0)))


def _solve(config: Config, x, y, z, yaw, vx, vy, target):
    """(range for the wheels, field azimuth, seconds in the air, how far short it falls)."""
    c, ox, oy = config.shooting, *config.shooting.turret_offset[:2]
    muzzle = z + c.turret_offset[2]
    dx = target[0] - x - math.cos(yaw) * ox + math.sin(yaw) * oy
    dy = target[1] - y - math.sin(yaw) * ox - math.cos(yaw) * oy
    rise, up = c.hub_opening_z - muzzle, target[2] - muzzle

    def off(far):
        across = far * math.sqrt(G / (2.0 * (far * _TAN - rise)))
        climb = across * _TAN
        t = (climb + math.sqrt(max(climb * climb - 2.0 * G * up, 0.0))) / G
        px, py = dx - vx * t, dy - vy * t
        return math.hypot(px, py) - c.muzzle_radius - across * t, t, math.atan2(py, px)

    s = config.shooter
    near = _softest(rise)
    far = max((s.max_rpm - s.rpm_intercept) / s.rpm_per_m, near)
    short, t, azimuth = off(near)
    if short <= 0.0:
        return near, azimuth, t, short
    short, t, azimuth = off(far)
    if short >= 0.0:
        return far, azimuth, t, short
    for _ in range(24):
        mid = 0.5 * (near + far)
        short, t, azimuth = off(mid)
        near, far = (mid, far) if short > 0.0 else (near, mid)
    return mid, azimuth, t, short


def shot(config: Config, pose, vel, target, within: float | None = None) -> Shot:
    """Whether a ball let go now, by a robot at `pose` (x, y, z, yaw) moving at `vel` (vx, vy, yaw
    rate), field frame, comes down through `target` (x, y, z), and the aim for it. A hub is
    ``FieldData.hub_opening_center``; for a pass give the point on the floor, z a ball's radius.
    `within`: m it may be off, by default what lets the whole ball through the hub's opening."""
    s = config.shooter
    if within is None:
        within = config.shooting.opening_radius - 0.5 * config.fuel.diameter
    x, y, z, yaw = (float(q) for q in pose)
    vx, vy, spin = (float(q) for q in vel)
    distance, azimuth, flight, short = _solve(config, x, y, z, yaw, vx, vy, target)
    # The turret trails a moving aim by `track_tau`, so it is sent where the aim will be by then.
    lag = s.track_tau
    soon, later, *_ = _solve(
        config, x + vx * lag, y + vy * lag, z, yaw + spin * lag, vx, vy, target
    )
    swing = math.remainder(later - azimuth - spin * lag, math.tau)
    # The wheels trail too, and the ball's speed with them: they are set for a range that makes up
    # for it. `gain`: the share of speed one more metre takes, next to nothing at the softest shot.
    trailing = (soon - distance) / lag * s.rpm_per_m * (s.spinup_tau - TICK_DT)
    rise = config.shooting.hub_opening_z - z - config.shooting.turret_offset[2]
    gain = 1.0 / distance - _TAN / (2.0 * (distance * _TAN - rise))
    wheels = distance + trailing / (s.rpm_per_m * distance + s.rpm_intercept) / max(gain, 0.05)
    hardest = max((s.max_rpm - s.rpm_intercept) / s.rpm_per_m, distance)
    wheels = min(max(wheels, _softest(rise)), hardest)
    why = ""
    if abs(short) > within:
        why = TOO_FAR if short > 0.0 else TOO_CLOSE
    elif abs(swing) > s.aim_tolerance:
        why = TURNING
    elif trailing > s.spunup_band_rpm:
        why = WHEELS
    return Shot(
        ok=not why,
        why=why,
        miss=abs(short),
        turret=math.remainder(azimuth - yaw + swing, math.tau),
        distance=wheels,
        rpm=min(max(s.rpm_per_m * wheels + s.rpm_intercept, s.min_rpm), s.max_rpm),
        flight=flight,
    )
