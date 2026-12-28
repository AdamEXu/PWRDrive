"""Flywheel + turret dynamics — the physical state a shot is taken from.

Before this module the shooter did not exist: a shot's outcome was a pure function of
(bumper in zone) AND (plan-view ray clear) AND (0 <= d <= 8 m), and the turret was a
display joint that ``_update_visual_joints`` teleported to the robot->hub bearing every
tick. Nothing about wheel speed, aim or chassis motion could make a shot miss.

Everything here is seeded from ``docs/mechanism_parameters.md`` §3 (shooter) and §4
(turret), which grades each value MEASURED / DERIVED / ASSUMED. The ASSUMED ones carry
GUESS in their config comment, as that document's §0 requires.

**Flywheel.** Two independently-controlled SPARK Flex wheels (leader CAN 31, follower 32).
Command is the robot's own empirical distance model ``rpm = 135*d + 1928`` clamped to the
[25, 50] rps envelope, or the 25 rps idle base speed when the path is empty. The response
is a current-limited ramp (5 813 RPM/s, 75 measured spin-ups) into a first-order tail
(tau = 0.099 s); deceleration is bounded by the free-coast viscous decay (0.197 /s), since
both controllers idle in COAST. Each ball through the wheels costs 12.7% of speed —
measured identically at 1 500 and 2 500 RPM, so it is applied as a fraction, not an
inertia; the follower dips 18% deeper (318 vs 270 RPM), which is why the two wheels are
modelled separately: ``IsSpunUp`` needs BOTH inside 60 RPM, and a single-wheel model
under-predicts gate-closed time.

**Turret.** A slew, not a teleport. The commanded angle is that of ``aiming.shot``; when the
chassis yaws at omega the robot-frame target moves at -omega, so holding
a world-frame aim is a ramp-tracking problem. The measured residual is 1.66 deg per rad/s
of chassis yaw, which is exactly the steady-state error of a first-order tracker with
``tau_track = 1.66 deg / 1 rad/s = 0.02897 s`` — that is where the default comes from, and
it reproduces the model-free measured gate-open ladder (0.93 at 0-0.5 rad/s, 0.27-0.29 at
3.1-5.2, 0.08 at 7.3-9.1) without fitting to it. The slew is capped at the robot's
``kMaxVelocity`` of 4.0 rad/s, so a chassis at its 7.6 rad/s ceiling out-runs the turret
outright and the error winds up rather than settling. Our own robot turns its turret at the
30 rad/s and 170 rad/s^2 its logs show (``OurShooterConfig``), with the same lag.

The tracker integrates the AIM ERROR in closed form over the tick rather than stepping the
angle with an Euler rule. That matters here: the lag time constant (0.029 s) is smaller
than the 0.02 s control tick, so an Euler step's residual error depends on ``dt`` and would
land anywhere between 1.15 and 2.30 deg per rad/s depending on where in the tick it is
read. The closed form reproduces ``tau * omega`` exactly at any tick rate, and stays a
contraction at the contested-low end of the range (0.97 deg/rad/s => tau = 0.0169 s).

Purity: numpy + config only. No mujoco, no renderer, no GL.
"""

from __future__ import annotations

import numpy as np

from pwrdrive.config.models import OurShooterConfig, ShooterConfig, SpinupCheck
from pwrdrive.core import ballistics

BY_BALL, STOWED, READIED = range(3)  # readied while the robot holds a ball, never, always
SPREAD = (0.06, 0.03)  # rad, and of the speed: one sigma of the shots at `scatter` 1


def wrap_pi(a):
    return (a + np.pi) % (2.0 * np.pi) - np.pi


class ShooterSystem:
    """Per-Sim flywheel + turret state, vectorised over the N robots.

    ShootingSystem drives it once per control tick with each robot's turret->hub distance,
    robot-frame hub bearing and "is a ball on the way" flag. It owns no clock and no RNG:
    the shot-accuracy draw stays with the caller so the documented RNG call order lives in
    one place (shooting.py).
    """

    def __init__(
        self, config: ShooterConfig, n: int, dt: float, ours: OurShooterConfig | None = None
    ):
        self._c = config
        self._n = n
        self._dt = dt
        self.rpm = np.zeros((n, 2), dtype=np.float64)  # leader, follower
        self.setpoint = np.zeros(n, dtype=np.float64)
        self.turret = np.zeros(n, dtype=np.float64)  # robot-frame azimuth, rad
        self.turret_target = np.zeros(n, dtype=np.float64)
        self.turret_rate = np.zeros(n, dtype=np.float64)
        self._max_rate = np.full(n, config.max_rate)
        self._loss = np.full(n, config.ball_speed_loss)
        self._max_accel = np.full(n, np.inf)
        self._checks_once = np.zeros(n, dtype=bool)
        self._feeding = np.zeros(n, dtype=bool)
        for i in range(n):
            if ours is None or not ours.on(i):
                continue
            self._max_rate[i], self._max_accel[i] = ours.max_rate, ours.max_accel
            self._loss[i] = ours.ball_speed_loss
            self._checks_once[i] = ours.spinup_check is SpinupCheck.BURST
        self.reset()

    def reset(self) -> None:
        """Idle state: both wheels at the base speed, turret parked forward."""
        self.rpm[:] = self._c.base_rpm
        self.setpoint[:] = self._c.base_rpm
        self.turret[:] = 0.0
        self.turret_target[:] = 0.0
        self.turret_rate[:] = 0.0
        self._feeding[:] = False

    def snap_to(self, distance: np.ndarray, bearing: np.ndarray, armed: np.ndarray) -> None:
        """Jump to the steady state for the given pose — the shooter as it would be after
        the driver has been holding the arm switch, which is how a match starts. Called at
        ``Sim.reset``; ``shooter.start_ready=False`` skips it so an episode begins with the
        wheels at rest and the first shot has to wait out a full spin-up."""
        self.setpoint[:] = self._command_rpm(distance, armed)
        self.rpm[:] = self.setpoint[:, None]
        self.turret_target[:] = self._aim_target(bearing, armed)
        self.turret[:] = self.turret_target
        self.turret_rate[:] = 0.0

    def spin_down(self) -> None:
        self.rpm[:] = 0.0

    # -- per-tick advance ---------------------------------------------------------------

    def update(self, distance: np.ndarray, bearing: np.ndarray, armed: np.ndarray) -> None:
        """Advance both mechanisms one control tick.

        Both inputs are ``aiming.shot``'s: ``distance`` the range handed to
        DistanceFromTargetToVelocity, ``bearing`` the robot-frame azimuth the turret is
        commanded to. ``armed`` is whether the robot has fuel in its path (the
        shooter runs the distance setpoint) or not (idle base speed). The chassis yaw rate
        is not an argument: a yawing chassis enters through ``bearing``, which is recomputed
        from the just-rotated pose and therefore arrives as a moving target.
        """
        self.setpoint[:] = self._command_rpm(distance, armed)
        self._feeding &= np.asarray(armed, dtype=bool)
        self._advance_flywheel()
        self._advance_turret(self._aim_target(bearing, armed))

    def _command_rpm(self, distance: np.ndarray, armed: np.ndarray) -> np.ndarray:
        c = self._c
        aimed = np.clip(c.rpm_per_m * np.asarray(distance) + c.rpm_intercept, c.min_rpm, c.max_rpm)
        return np.where(np.asarray(armed, dtype=bool), aimed, c.base_rpm)

    def _advance_flywheel(self) -> None:
        c = self._c
        err = self.setpoint[:, None] - self.rpm
        # Current-limited ramp up, first-order tail near the setpoint, coast-limited down:
        # both controllers idle in COAST, so nothing brakes the wheels but viscous drag.
        rate = np.clip(err / c.spinup_tau, -c.coast_decay * self.rpm, c.ramp_rpm_per_s)
        self.rpm += rate * self._dt
        np.maximum(self.rpm, 0.0, out=self.rpm)

    def _aim_target(self, bearing: np.ndarray, armed: np.ndarray) -> np.ndarray:
        if not self._c.park_when_empty:
            return wrap_pi(np.asarray(bearing, dtype=float))
        return np.where(np.asarray(armed, dtype=bool), wrap_pi(np.asarray(bearing, float)), 0.0)

    def _advance_turret(self, target: np.ndarray) -> None:
        """Closed-form first-order tracking of a target that ramps across the tick, then the
        clamps on speed and, where there is one, on acceleration. Solving
        e(t) = tau*Tdot + (e0 - tau*Tdot)*exp(-t/tau) instead of Euler-stepping the angle is
        what makes the residual exactly ``tau * omega`` at any tick rate: see the module doc."""
        c = self._c
        tau = c.track_tau
        target_rate = wrap_pi(target - self.turret_target) / self._dt
        err = wrap_pi(self.turret_target - self.turret)
        decay = np.exp(-self._dt / tau)
        err_end = tau * target_rate + (err - tau * target_rate) * decay
        want = wrap_pi(target - err_end - self.turret) / self._dt
        for i in np.flatnonzero(np.isfinite(self._max_accel)):
            a, dt = self._max_accel[i], self._dt
            # What it can still brake from over the angle that is left.
            left = err[i] - tau * target_rate[i]
            fastest = a * (np.sqrt(dt * dt + 2.0 * abs(left) / a) - dt)
            want[i] = target_rate[i] + np.clip(want[i] - target_rate[i], -fastest, fastest)
            step = a * dt
            want[i] = np.clip(want[i], self.turret_rate[i] - step, self.turret_rate[i] + step)
        rate = np.clip(want, -self._max_rate, self._max_rate)
        self.turret_rate[:] = rate
        self.turret[:] = wrap_pi(self.turret + rate * self._dt)
        self.turret_target[:] = target

    def on_shot(self, robot: int) -> None:
        """A ball just went through the wheels: knock both down by their measured fraction."""
        loss = self._loss[robot]
        self.rpm[robot, 0] *= 1.0 - loss
        self.rpm[robot, 1] *= 1.0 - loss * self._c.follower_loss_ratio
        self._feeding[robot] = True

    # -- readouts -----------------------------------------------------------------------

    def rpm_error(self) -> np.ndarray:
        """(N,) worst of the two wheels' |velocity error| — what ``IsSpunUp`` gates on."""
        return np.abs(self.setpoint[:, None] - self.rpm).max(axis=1)

    def spun_up(self) -> np.ndarray:
        """(N,) bool: BOTH wheels inside the 60 RPM band (ShooterSubsystem.java:147-168)."""
        return self.rpm_error() <= self._c.spunup_band_rpm

    def wheels_ready(self) -> np.ndarray:
        """(N,) bool: the wheels do not hold a ball back, see ``SpinupCheck``."""
        return self.spun_up() | (self._checks_once & self._feeding)

    def turret_error(self) -> np.ndarray:
        """(N,) signed shortest-path turret azimuth error (rad)."""
        return wrap_pi(self.turret_target - self.turret)

    def aim_ready(self) -> np.ndarray:
        """(N,) bool: aim-time-left <= 20 ms, i.e. |error| within ``aim_tolerance``."""
        return np.abs(self.turret_error()) <= self._c.aim_tolerance

    def exit_speed(self, robot: int, rise: float) -> float:
        """Ball exit speed (m/s) for this robot's CURRENT wheel state — see
        ``ballistics.muzzle_speed``. ``rise`` is the hub opening's height above the muzzle.

        The ball leaves on the mean of the two wheels: they are commanded together, and the
        follower's deeper per-ball dip is exactly why a burst walks its shots short."""
        c = self._c
        setpoint = float(self.setpoint[robot])
        d_cal = (setpoint - c.rpm_intercept) / c.rpm_per_m
        return float(ballistics.muzzle_speed(float(self.rpm[robot].mean()), setpoint, d_cal, rise))
