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
from functools import lru_cache
from pathlib import Path

from pwrdrive.config.models import Config
from pwrdrive.core.ballistics import LAUNCH_ELEVATION, G
from pwrdrive.core.exact import njit, python_hypot
from pwrdrive.core.match import TICK_DT
from pwrdrive.jit_cache import nb

_TAN = math.tan(LAUNCH_ELEVATION)
# How high a shot tops out, as a share of the climb from the muzzle to the hub's opening. One that
# only just gets there stays below when the wheels are a few rpm short: SOFTEST allows for 5 rpm,
# FIRM for all the 60 at which the robot code lets a ball go. A shot softer than FIRM is aimed up to
# PAST m beyond the middle of the opening, which buys height. Our robot feeds faster than its wheels
# recover, so its softest shot also allows for what the balls before have cost: `_softest`.
SOFTEST, FIRM, PAST = 1.005, 1.06, 0.25
LOWEST = 0.1  # m of climb assumed for a robot thrown into the air, above the hub's opening
TOO_CLOSE = "too close"
TOO_FAR = "too far"
TURNING = "the turret cannot keep up"
WHEELS = "the wheels cannot speed up fast enough"


@dataclass(frozen=True)
class Shot:
    ok: bool  # the ball gets there and the robot lets go of it
    why: str  # why not, "" if it is ok
    miss: float  # m past or short of the target with the best aim the mechanism has
    turret: float  # rad in the robot frame, where to send the turret now
    azimuth: float  # rad in the robot frame, where it points as the ball leaves
    distance: float  # m, the range to set the wheels for now
    rpm: float
    flight: float  # s in the air


def _topping_out(at: float, rise: float) -> float:
    """The range at which a shot tops out at `at` times `rise`."""
    return 2.0 * rise / _TAN * (at + math.sqrt(at * (at - 1.0)))


def _softest(config: Config, launch, robot: int) -> float:
    if launch is config.shooting:
        return SOFTEST
    s = config.shooter
    kept = 1.0 - launch.ball_speed_loss * (1.0 + s.follower_loss_ratio) / 2.0
    ticks = math.ceil(config.feed_times(robot)[1] / TICK_DT)
    left = (1.0 - TICK_DT / s.spinup_tau) ** ticks
    slow = (1.0 - kept) * left / (1.0 - kept * left)
    return SOFTEST / (1.0 - slow) ** 2


def shortest(config: Config, launch, robot: int, rise: float) -> float:
    return _topping_out(_softest(config, launch, robot), rise)


@njit
def _off(far, dx, dy, vx, vy, rise, up, muzzle_radius):
    """(how far short a shot set for `far` falls, seconds in the air, where to, x and y)."""
    across = far * math.sqrt(G / (2.0 * (far * _TAN - rise)))
    climb = across * _TAN
    t = (climb + math.sqrt(max(climb * climb - 2.0 * G * up, 0.0))) / G
    px, py = dx - vx * t, dy - vy * t
    return python_hypot(px, py) - muzzle_radius - across * t, t, px, py


@njit
def _reaching(past, near, far, dx, dy, vx, vy, rise, up, muzzle_radius):
    if _off(near, dx, dy, vx, vy, rise, up, muzzle_radius)[0] <= -past:
        return near
    if _off(far, dx, dy, vx, vy, rise, up, muzzle_radius)[0] >= -past:
        return far
    low = near
    for _ in range(24):
        mid = 0.5 * (low + far)
        if _off(mid, dx, dy, vx, vy, rise, up, muzzle_radius)[0] > -past:
            low = mid
        else:
            far = mid
    return mid


@nb.njit("UniTuple(f8, 4)(f8, f8, f8, f8, f8, f8, f8, f8, f8, f8)", cache=True, error_model="numpy")
def _best(near, far, firm, dx, dy, vx, vy, rise, up, muzzle_radius):
    best = _reaching(0.0, near, far, dx, dy, vx, vy, rise, up, muzzle_radius)
    if up > 0.0 and best < firm:
        best = max(best, _reaching(PAST, near, firm, dx, dy, vx, vy, rise, up, muzzle_radius))
    short, t, px, py = _off(best, dx, dy, vx, vy, rise, up, muzzle_radius)
    return best, math.atan2(py, px), t, short


def _solve(config: Config, launch, softest, x, y, z, yaw, vx, vy, target):
    """(range for the wheels, field azimuth, seconds in the air, how far short it falls)."""
    ox, oy, oz = launch.turret_offset
    muzzle = z + oz
    dx = target[0] - x - math.cos(yaw) * ox + math.sin(yaw) * oy
    dy = target[1] - y - math.sin(yaw) * ox - math.cos(yaw) * oy
    rise = max(config.shooting.hub_opening_z - muzzle, LOWEST)
    s = config.shooter
    near = _topping_out(softest, rise)
    far = max((s.max_rpm - s.rpm_intercept) / s.rpm_per_m, near)
    return _best(near, far, _topping_out(FIRM, rise), dx, dy, vx, vy, rise, target[2] - muzzle,
                 launch.muzzle_radius)  # fmt: skip


@lru_cache
def _opening_flats(field_file: Path) -> float:
    from pwrdrive.core.model import load_field

    return load_field(field_file).opening_flats


def _over_the_rim(flat, radius, rise, slowed, azimuth, distance, flight, short, vx, vy) -> bool:
    """Whether a ball that leaves at `slowed` of its speed clears the edge of the six-sided
    opening on its way in."""
    across = distance * math.sqrt(G / (2.0 * (distance * _TAN - rise)))
    c, s = math.cos(azimuth), math.sin(azimuth)
    x, y = -short * c - (across * c + vx) * flight, -short * s - (across * s + vy) * flight
    across *= slowed
    u, v = across * c + vx, across * s + vy
    t = 0.0
    for k in range(6):
        nx, ny = math.cos(math.pi * (2 * k + 1) / 6.0), math.sin(math.pi * (2 * k + 1) / 6.0)
        inwards = -(u * nx + v * ny)
        if inwards > 1e-9:
            t = max(t, (x * nx + y * ny - flat) / inwards)
    climb = across * _TAN - G * t
    above = across * _TAN * t - 0.5 * G * t * t - rise
    return above * math.hypot(u, v) >= radius * math.hypot(u, v, climb)


def shot(
    config: Config,
    pose,
    vel,
    target,
    within: float | None = None,
    robot: int = 0,
    flats: float | None = None,
) -> Shot:
    """Whether a ball let go now, by a robot at `pose` (x, y, z, yaw) moving at `vel` (vx, vy, yaw
    rate), field frame, comes down through `target` (x, y, z), and the aim for it. A hub is
    ``FieldData.hub_opening_center``; for a pass give the point on the floor, z a ball's radius.
    `within`: m it may be off, by default what lets the whole ball through the hub's opening.
    `flats`: ``FieldData.opening_flats``, by default read from the config's field file."""
    s, launch = config.shooter, config.launch(robot)
    if within is None:
        within = config.shooting.opening_radius - 0.5 * config.fuel.diameter
    softest = _softest(config, launch, robot)
    x, y, z, yaw = (float(q) for q in pose)
    vx, vy, spin = (float(q) for q in vel)
    distance, azimuth, flight, short = _solve(
        config, launch, softest, x, y, z, yaw, vx, vy, target
    )
    # The turret trails a moving aim by `track_tau`, so it is sent where the aim will be by then;
    # not when that is further than the robot lets a ball go at, or it would never fire.
    lag = s.track_tau
    soon, later, *_ = _solve(
        config, launch, softest, x + vx * lag, y + vy * lag, z, yaw + spin * lag, vx, vy, target
    )
    swing = math.remainder(later - azimuth - spin * lag, math.tau)
    too_fast = abs(swing) > s.aim_tolerance
    # The wheels trail too, and the ball's speed with them: they are set for a range that makes up
    # for it. `gain`: the share of speed one more metre takes, next to nothing at the softest shot.
    trailing = (soon - distance) / lag * s.rpm_per_m * (s.spinup_tau - TICK_DT)
    rise = max(config.shooting.hub_opening_z - z - launch.turret_offset[2], LOWEST)
    gain = 1.0 / distance - _TAN / (2.0 * (distance * _TAN - rise))
    wheels = distance + trailing / (s.rpm_per_m * distance + s.rpm_intercept) / max(gain, 0.05)
    hardest = max((s.max_rpm - s.rpm_intercept) / s.rpm_per_m, distance)
    wheels = min(max(wheels, _topping_out(softest, rise)), hardest)
    flat = _opening_flats(config.field_file) if flats is None else flats
    at_hub = flat and target[2] > z + launch.turret_offset[2]
    why = ""
    if abs(short) > within:
        why = TOO_FAR if short > 0.0 else TOO_CLOSE
    elif at_hub and not _over_the_rim(
        flat, 0.5 * config.fuel.diameter, rise, math.sqrt(SOFTEST / softest), azimuth, distance,
        flight, short, vx, vy,
    ):  # fmt: skip
        why = TOO_CLOSE
    elif too_fast:
        why = TURNING
    elif trailing > s.spunup_band_rpm:
        why = WHEELS
    return Shot(
        ok=not why,
        why=why,
        miss=abs(short),
        turret=math.remainder(azimuth - yaw + (0.0 if too_fast else swing), math.tau),
        azimuth=math.remainder(azimuth - yaw, math.tau),
        distance=wheels,
        rpm=min(max(s.rpm_per_m * wheels + s.rpm_intercept, s.min_rpm), s.max_rpm),
        flight=flight,
    )
