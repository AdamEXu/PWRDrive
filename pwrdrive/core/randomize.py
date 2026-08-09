"""Per-episode domain randomization (DESIGN §3.5).

One draw per ``Sim.reset``, from the RNG child stream spawned LAST so every pre-existing
stream keeps its bytes. The draw is a plain value object: nothing here touches the sim, the
model or the drivetrain — ``Sim.reset`` hands the sample to whoever owns each parameter.
That separation is what makes ``dr.enabled = False`` provably free: it builds the same
object from the nominal config and no consumer has a second code path.

Every range and its provenance live on ``DomainRandomization`` in config/models.py.

Pure: numpy + config only.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from pwrdrive.config.models import DomainRandomization, ObservationConfig, RobotParams


@dataclass(frozen=True)
class DomainSample:
    """One episode's plant + sensor parameters. Robot-indexed ``(N,)``, module-indexed
    ``(N, 4)``; identical rows when randomization is off."""

    mass: np.ndarray  # (N,) kg
    moi: np.ndarray  # (N,) kg*m^2 about z
    wheel_cof: np.ndarray  # (N,)
    drive_efficiency: np.ndarray  # (N, 4)
    battery_v_oc: np.ndarray  # (N,) V
    battery_r_pack: np.ndarray  # (N,) ohm
    steer_k: np.ndarray  # (N, 4) 1/s
    module_angle_offset: np.ndarray  # (N, 4) rad, azimuth zero error
    latency_ticks: np.ndarray  # (N,) int, command transport delay
    tick_overrun_p: float
    tick_overrun_mean: float
    tick_overrun_max: int
    # Sensor model, per robot.
    gyro_bias: np.ndarray  # (N,) rad/s
    gyro_drift: np.ndarray  # (N,) rad/s per sqrt(s)
    gyro_noise: np.ndarray  # (N,) rad/s
    gyro_hold_hz: np.ndarray  # (N,) Hz, 0 = every tick
    vel_noise: np.ndarray  # (N,) m/s
    pose_noise: np.ndarray  # (N,) m
    pose_scale: np.ndarray  # (N,)
    obs_latency_ticks: np.ndarray  # (N,) int

    @property
    def sensors_are_identity(self) -> bool:
        """True when the sensor model reports ground truth, so it can be skipped whole."""
        return (
            not self.gyro_bias.any()
            and not self.gyro_drift.any()
            and not self.gyro_noise.any()
            and not self.gyro_hold_hz.any()
            and not self.vel_noise.any()
            and not self.pose_noise.any()
            and bool(np.all(self.pose_scale == 1.0))
            and not self.obs_latency_ticks.any()
        )

    def as_dict(self) -> dict[str, list]:
        """JSON-able view for a recording header / a harness report."""
        return {
            f.name: (
                getattr(self, f.name).tolist()
                if isinstance(getattr(self, f.name), np.ndarray)
                else getattr(self, f.name)
            )
            for f in self.__dataclass_fields__.values()
        }


def _full(n: int, v: float) -> np.ndarray:
    return np.full(n, float(v))


def nominal(rp: RobotParams, obs: ObservationConfig, n: int) -> DomainSample:
    """The sample that reproduces the checked-in configuration exactly."""
    return DomainSample(
        mass=_full(n, rp.mass),
        moi=_full(n, rp.moi),
        wheel_cof=_full(n, rp.wheel_cof),
        drive_efficiency=np.full((n, 4), rp.drive_efficiency),
        battery_v_oc=_full(n, rp.battery_v_oc),
        battery_r_pack=_full(n, rp.battery_r_pack),
        steer_k=np.full((n, 4), rp.steer_k),
        module_angle_offset=np.zeros((n, 4)),
        latency_ticks=np.full(n, max(rp.command_latency_ticks, 0), dtype=np.int64),
        tick_overrun_p=0.0,
        tick_overrun_mean=1.0,
        tick_overrun_max=1,
        gyro_bias=_full(n, obs.gyro_bias),
        gyro_drift=_full(n, obs.gyro_drift),
        gyro_noise=_full(n, obs.gyro_noise),
        gyro_hold_hz=_full(n, obs.gyro_hold_hz),
        vel_noise=_full(n, obs.vel_noise),
        pose_noise=_full(n, obs.pose_noise),
        pose_scale=_full(n, obs.pose_scale),
        obs_latency_ticks=np.full(n, max(obs.obs_latency_ticks, 0), dtype=np.int64),
    )


def sample(
    rp: RobotParams,
    dr: DomainRandomization,
    obs: ObservationConfig,
    rng: np.random.Generator,
    n: int,
) -> DomainSample:
    """Draw one episode's parameters. Uniform over every range: these are ignorance
    intervals, not measurement distributions — for most of them the "measurement" is two
    or three sessions that disagree, and a normal centred on the shipped value would claim
    a confidence the data does not support."""

    def u(rng_range: tuple[float, float], size) -> np.ndarray:
        lo, hi = rng_range
        return rng.uniform(lo, hi, size=size)

    eff = u(dr.drive_efficiency, n)[:, None] + rng.uniform(
        -dr.drive_efficiency_module_spread, dr.drive_efficiency_module_spread, size=(n, 4)
    )
    return DomainSample(
        mass=u(dr.mass, n),
        moi=u(dr.moi, n),
        wheel_cof=u(dr.wheel_cof, n),
        drive_efficiency=np.maximum(eff, 0.05),
        battery_v_oc=u(dr.battery_v_oc, n),
        battery_r_pack=u(dr.battery_r_pack, n),
        steer_k=u(dr.steer_k, (n, 4)),
        module_angle_offset=np.deg2rad(
            rng.uniform(-dr.module_angle_deg, dr.module_angle_deg, size=(n, 4))
        ),
        latency_ticks=rng.integers(
            dr.latency_ticks[0], dr.latency_ticks[1] + 1, size=n, dtype=np.int64
        ),
        tick_overrun_p=dr.tick_overrun_p,
        tick_overrun_mean=dr.tick_overrun_mean,
        tick_overrun_max=dr.tick_overrun_max,
        gyro_bias=rng.uniform(-dr.obs_gyro_bias, dr.obs_gyro_bias, size=n),
        gyro_drift=u(dr.obs_gyro_drift, n),
        gyro_noise=u(dr.obs_gyro_noise, n),
        gyro_hold_hz=np.asarray(dr.obs_gyro_hold_hz, dtype=float)[
            rng.integers(0, len(dr.obs_gyro_hold_hz), size=n)
        ],
        vel_noise=u(dr.obs_vel_noise, n),
        pose_noise=u(dr.obs_pose_noise, n),
        pose_scale=u(dr.obs_pose_scale, n),
        obs_latency_ticks=rng.integers(
            dr.obs_latency_ticks[0], dr.obs_latency_ticks[1] + 1, size=n, dtype=np.int64
        ),
    )
