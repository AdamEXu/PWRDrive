"""Fake-robot wheel-odometry integrator (deliverable 3).

A real RIO does not know its ground-truth field pose. It integrates wheel-encoder deltas
(robot-relative) rotated by the gyro heading into a running field-pose estimate. That
estimate DRIFTS from truth over a match — encoder scale error, wheel slip, and gyro bias
accumulate — which is exactly why the real robot fuses AprilTag corrections in its
pos-extrapolator (robot_code.md §2). This module reproduces that honest drift so the two
pose channels the NT server publishes (``Odometry/Pose`` = this estimate,
``Global/TruePose`` = sim ground truth) visibly diverge in AdvantageScope — proving the
odometry pose is NOT ground truth while still tracking well short-term.

Model. Once per 50 Hz control tick we take the sim's world-frame chassis velocity
(``vx``, ``vy`` field-relative m/s and ``omega`` rad/s — the same quantity a real robot
recovers from its swerve module states + gyro). We corrupt it with:

  * ``scale``      — a fixed multiplicative gain error on the translation delta
    (encoder/wheel-radius miscalibration). ``drift_per_m`` sets it as a fraction: the
    estimate accumulates ``drift_per_m`` metres of error per metre travelled. Default
    1 %/m is a realistic uncorrected-odometry figure.
  * ``noise_xy``   — zero-mean Gaussian metres added to each per-tick translation delta
    (wheel slip / quantization). Std is per-tick.
  * ``gyro_bias``  — a constant rad/s heading-rate bias (gyro drift). Small by default.
  * ``noise_theta``— zero-mean Gaussian rad added per-tick to the heading delta.

Determinism: the integrator owns its OWN ``numpy.Generator`` seeded from ``config.seed``
and the robot index, so a given (seed, config) reproduces the same drift bit-for-bit and
the fake-robot layer never perturbs the sim's RNG streams (DESIGN §3.1). With all noise
and drift params at zero the integrator is an exact integrator (tracks truth to numeric
precision) — the tests exercise both regimes.

Purity: numpy + stdlib only. No NT, no wpimath, no mujoco.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

TICK_DT = 0.02  # 50 Hz control tick (matches core.match.TICK_DT).


@dataclass(frozen=True)
class OdometryConfig:
    """Drift/noise knobs for the fake-robot odometry integrator.

    All default to a small, realistic *uncorrected* wheel-odometry error so the estimate
    tracks short-term but visibly drifts over a full match. Set every field to 0 for an
    exact integrator (used by the "tracks truth" leg of the tests)."""

    drift_per_m: float = 0.01
    """Translation scale error as a fraction of distance travelled (1 %/m default). The
    integrated translation delta is multiplied by ``1 + drift_per_m`` so error grows with
    path length — the signature of real dead-reckoning drift."""

    noise_xy: float = 0.002
    """Per-tick zero-mean Gaussian std (metres) added to the translation delta (slip)."""

    gyro_bias: float = 0.0015
    """Constant heading-rate bias (rad/s) — gyro drift. Over 160 s of enabled time a
    0.0015 rad/s bias accumulates ~0.24 rad (~14 deg), a plausible ungyro-corrected drift."""

    noise_theta: float = 0.0005
    """Per-tick zero-mean Gaussian std (rad) added to the heading delta."""

    def enabled(self) -> bool:
        """Whether any drift/noise source is active (else this is an exact integrator)."""
        return bool(self.drift_per_m or self.noise_xy or self.gyro_bias or self.noise_theta)


class OdometryIntegrator:
    """Per-robot field-pose estimate from integrated chassis velocities (deliverable 3).

    One instance tracks ONE robot. ``reset(pose)`` initializes the estimate to a known
    starting pose (a real robot seeds odometry from its known start pose / first AprilTag
    fix); ``update(vx, vy, omega)`` advances it one 50 Hz tick from the field-relative
    chassis velocity and returns the new ``(x, y, yaw)`` estimate.
    """

    def __init__(self, config: OdometryConfig, seed: int = 0, robot_index: int = 0) -> None:
        self._cfg = config
        # Own RNG stream, deterministic per (seed, robot) — never touches sim RNG.
        self._rng = np.random.default_rng((int(seed) & 0xFFFFFFFF, int(robot_index) & 0xFFFF))
        self._x = 0.0
        self._y = 0.0
        self._yaw = 0.0
        self._dist = 0.0  # cumulative distance travelled (for reporting / drift context).

    def reset(self, pose: tuple[float, float, float] | np.ndarray = (0.0, 0.0, 0.0)) -> None:
        """Seed the estimate to a known start pose ``(x, y, yaw)`` and clear odometry.

        Re-seeds the noise stream so a fresh run (sim reset) reproduces the same drift for a
        fixed (seed, robot) — the estimate is a deterministic function of the run."""
        self._x = float(pose[0])
        self._y = float(pose[1])
        self._yaw = float(pose[2])
        self._dist = 0.0

    def update(
        self, vx: float, vy: float, omega: float, dt: float = TICK_DT
    ) -> tuple[float, float, float]:
        """Advance the estimate one tick from field-relative chassis velocity.

        ``vx``/``vy`` are field-relative m/s and ``omega`` is rad/s — the world-frame
        chassis twist the sim exposes (``State.robot_vel`` world linear/angular). We
        integrate the corrupted delta. Returns the new ``(x, y, yaw)`` estimate."""
        cfg = self._cfg
        dx = vx * dt
        dy = vy * dt
        dyaw = omega * dt

        # Distance this tick (pre-corruption), for the cumulative odometer.
        step = float(np.hypot(dx, dy))
        self._dist += step

        if cfg.drift_per_m:
            gain = 1.0 + cfg.drift_per_m
            dx *= gain
            dy *= gain
        if cfg.noise_xy:
            dx += float(self._rng.normal(0.0, cfg.noise_xy))
            dy += float(self._rng.normal(0.0, cfg.noise_xy))
        if cfg.gyro_bias:
            dyaw += cfg.gyro_bias * dt
        if cfg.noise_theta:
            dyaw += float(self._rng.normal(0.0, cfg.noise_theta))

        self._x += dx
        self._y += dy
        self._yaw = _wrap_pi(self._yaw + dyaw)
        return (self._x, self._y, self._yaw)

    @property
    def pose(self) -> tuple[float, float, float]:
        """The current ``(x, y, yaw)`` odometry estimate."""
        return (self._x, self._y, self._yaw)

    @property
    def distance_travelled(self) -> float:
        """Cumulative ground-truth-ish path length integrated so far (metres)."""
        return self._dist


def _wrap_pi(angle: float) -> float:
    """Wrap a radian angle into [-pi, pi)."""
    return (angle + np.pi) % (2.0 * np.pi) - np.pi
