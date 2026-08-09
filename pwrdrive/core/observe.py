"""The sensor model a policy sees (DESIGN §3.5).

``State`` is ground truth: it is the recording row, the renderer's input and the scoring
surface, and it must stay exact. This module is the separate, deliberately imperfect view
of the same instant that ``Sim.observation()`` returns — what the robot's own estimator
would report.

Three error classes, because they fail a policy in three different ways:

  * yaw is a GYRO: a bias that random-walks, white noise, and a slow sample-and-hold. It
    accumulates into the reported heading (the estimate integrates the biased rate rather
    than being handed the true one), which is what makes a long match different from a
    short one.
  * position is ODOMETRY: the travelled path is scaled (wheel scrub) and the reported
    point is noisy. Scale error compounds with distance; noise does not.
  * everything arrives LATE, whole ticks at a time.

Advanced exactly once per control tick from ``Sim.step``, never lazily on read, so calling
``observation()`` twice cannot change the answer and a recording can be re-simulated.

Pure: numpy + config only.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import numpy as np

from pwrdrive.core.randomize import DomainSample


@dataclass(frozen=True)
class Observation:
    """What robot i believes about itself this tick. Field frame, same units as ``State``.

    ``pose`` is the ESTIMATE (odometry + gyro heading), not the truth: it drifts, and the
    gap between it and ``State.robot_pose`` is the whole point of this class."""

    pose: np.ndarray  # (N, 3) x, y, yaw
    vel: np.ndarray  # (N, 3) vx, vy, yaw rate

    def copy(self) -> Observation:
        return Observation(pose=self.pose.copy(), vel=self.vel.copy())


class ObservationModel:
    """Per-Sim sensor model. Identity (and free) unless the sample says otherwise."""

    def __init__(self, n: int, dt: float):
        self._n = n
        self._dt = dt
        self._sample: DomainSample | None = None
        self._rng: np.random.Generator | None = None
        self._active = False
        self._bias = np.zeros(n)
        self._est_pose = np.zeros((n, 3))
        self._prev_pose = np.zeros((n, 3))
        self._held_rate = np.zeros(n)
        self._hold_period = np.zeros(n, dtype=np.int64)  # ticks between rate samples
        self._hold_left = np.zeros(n, dtype=np.int64)
        self._queue: deque[Observation] = deque()
        self._latest = Observation(pose=np.zeros((n, 3)), vel=np.zeros((n, 3)))

    def set_domain(self, sample: DomainSample, rng: np.random.Generator | None) -> None:
        self._sample = sample
        self._rng = rng
        self._active = not sample.sensors_are_identity
        if self._active and rng is None:
            raise ValueError("a non-identity sensor model needs its own RNG stream")

    def reset(self, pose: np.ndarray, vel: np.ndarray) -> None:
        """Start the estimator on truth. A real robot's odometry is zeroed at the start of a
        match, so the error is zero at t=0 by construction and grows from there."""
        s = self._sample
        self._bias[:] = s.gyro_bias if s is not None else 0.0
        self._est_pose[:] = pose
        self._prev_pose[:] = pose
        self._held_rate[:] = vel[:, 2]
        if s is not None:
            hz = np.maximum(s.gyro_hold_hz, 1e-9)
            period = np.where(s.gyro_hold_hz > 0.0, np.round(1.0 / hz / self._dt), 1.0)
            self._hold_period = np.maximum(period, 1.0).astype(np.int64)
        else:
            self._hold_period = np.ones(self._n, dtype=np.int64)
        self._hold_left[:] = 0
        self._queue.clear()
        self._latest = Observation(pose=pose.copy(), vel=vel.copy())
        if self._active:
            depth = int(self._sample.obs_latency_ticks.max())
            for _ in range(depth):
                self._queue.append(self._latest.copy())

    def tick(self, pose: np.ndarray, vel: np.ndarray) -> None:
        """Advance the sensor state one control tick against this tick's truth."""
        if not self._active:
            self._latest = Observation(pose=pose.copy(), vel=vel.copy())
            self._prev_pose[:] = pose
            return
        s = self._sample
        rng = self._rng
        dt = self._dt

        # Gyro: the bias random-walks, then the rate is read through white noise and a
        # sample-and-hold. The heading INTEGRATES that rate, so bias becomes drift.
        self._bias += s.gyro_drift * math.sqrt(dt) * rng.standard_normal(self._n)
        rate = vel[:, 2] + self._bias + s.gyro_noise * rng.standard_normal(self._n)
        due = self._hold_left <= 0
        self._held_rate = np.where(due, rate, self._held_rate)
        self._hold_left = np.where(due, self._hold_period - 1, self._hold_left - 1)

        # Odometry: the travelled displacement is scaled AND rotated by the heading error
        # the gyro has accumulated so far. The rotation is the part that matters — real
        # odometry projects wheel displacement through the gyro's heading, so a drifting
        # gyro walks the position estimate sideways at a rate proportional to speed. A
        # model that scaled the true displacement without rotating it would let a policy
        # trust its position while distrusting its heading, which no real robot can do.
        self._est_pose[:, 2] += self._held_rate * dt
        yaw_err = self._est_pose[:, 2] - pose[:, 2]
        d = pose[:, :2] - self._prev_pose[:, :2]
        c, sn = np.cos(yaw_err), np.sin(yaw_err)
        self._est_pose[:, 0] += s.pose_scale * (c * d[:, 0] - sn * d[:, 1])
        self._est_pose[:, 1] += s.pose_scale * (sn * d[:, 0] + c * d[:, 1])
        self._prev_pose[:] = pose

        obs = Observation(
            pose=np.column_stack(
                [
                    self._est_pose[:, 0] + s.pose_noise * rng.standard_normal(self._n),
                    self._est_pose[:, 1] + s.pose_noise * rng.standard_normal(self._n),
                    # Wrapped on report, integrated free: the estimator needs a continuous
                    # heading, but ``State.robot_pose`` yaw is wrapped and a policy that
                    # differenced the two would see a 2*pi step every time the robot spun
                    # past pi.
                    (self._est_pose[:, 2] + np.pi) % (2.0 * np.pi) - np.pi,
                ]
            ),
            vel=np.column_stack(
                [
                    vel[:, 0] + s.vel_noise * rng.standard_normal(self._n),
                    vel[:, 1] + s.vel_noise * rng.standard_normal(self._n),
                    self._held_rate,
                ]
            ),
        )
        if self._queue:
            # Per-robot delay: robot i reads the row that is obs_latency_ticks[i] old, so
            # one queue serves every depth in the draw.
            out = obs.copy()
            for i in range(self._n):
                k = int(s.obs_latency_ticks[i])
                if k > 0:
                    old = self._queue[len(self._queue) - k]
                    out.pose[i] = old.pose[i]
                    out.vel[i] = old.vel[i]
            self._queue.append(obs)
            while len(self._queue) > int(s.obs_latency_ticks.max()):
                self._queue.popleft()
            self._latest = out
        else:
            self._latest = obs

    def observation(self) -> Observation:
        return self._latest.copy()
