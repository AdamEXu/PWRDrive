"""Replay a real driver-input stream through the PWRDrive sim and score the mismatch.

This is the validation instrument: it reconstructs the chassis velocity COMMAND the
2026Rebuilt teleop code produced from the logged joystick axes, feeds that command to
``pwrdrive.core.sim.Sim`` at the log's 50 Hz control tick, and compares the simulated
chassis response against the response the real robot actually produced.

Command reconstruction (every step cited; 2026Rebuilt paths are relative to
``src/main/java/frc/robot``):

  1. Sticks.  ``RobotContainer.java:53-54`` binds ``m_leftFlightStick = FlightStick(2)``
     and ``m_rightFlightStick = FlightStick(3)``; ``:99-101`` makes ``SwerveMoveTeleop``
     the swerve default command.  BOTH sticks drive: translation comes from Joystick3,
     rotation from Joystick2 (``command/SwerveMoveTeleop.java:61-74``).
  2. Axes.  ``FlightStick.java:67-69`` (PWRUPCore) fixes the axis indices
     JOYSTICKY=0, JOYSTICKX=1, JOYSTICKROTATION=2, and ``:254/:263/:267`` negate the two
     translation axes: ``x = -axis[1]`` (+forward), ``y = -axis[0]`` (+left), ``r = axis[2]``.
  3. Alliance flip.  ``SwerveMoveTeleop.java:60`` multiplies BOTH translation axes (not
     rotation) by -1 on Red.  Determined from the log, not assumed -- see ``alliance_sign``.
  4. Deadband.  ``ControllerConstants.java:4-9`` gives 0.05 / minValue 0 on all three axes;
     ``util/LocalMath.java:93`` rescales the surviving range back to full scale.
  5. Percent -> velocity.  ``SwerveSubsystem.java:257-270`` clamps each component to +-1
     and scales by ``SwerveConstants.kRobotMaxSpeed`` = 3.5 m/s and
     ``kRobotMaxTurnSpeed`` = pi rad/s (``constant/swerve/SwerveConstants.java:24-25``).
     vx and vy are clamped INDEPENDENTLY, so a full diagonal commands 4.95 m/s, not 3.5.
     The GPS-assist shooting branch (``SwerveMoveTeleop.java:78-86``) is a no-op:
     ``kShootingSpeedMultiplier = 1.0`` (``SwerveConstants.java:29``).
  6. Field-relative.  ``SwerveSubsystem.java:200-201`` -> ``SwerveDrive.driveWithGyro``,
     which rotates the linear part by ``-gyro`` (``SwerveDrive.java:60``).  The command
     therefore lives in the FIELD frame already, which is exactly the frame
     ``Controls.chassis`` uses -- no rotation is applied here.

  7. Omega is NOT a yaw rate in this robot code.  ``SwerveDrive.java:78-81`` builds each
     module's rotation contribution as ``wheel.normal.scaleToModulo(omega)``, i.e. a vector
     of magnitude |omega| (m/s of wheel surface speed) rather than ``omega x r``; and
     ``Wheel.java:16`` defines ``normal = (pos.y, -pos.x)``, which points the WRONG WAY
     round for a CCW rotation.  The executed yaw rate is therefore
     ``-omega_code / MODULE_LEVER``.  Measured on 2026-08-08_16-55-54 the regression of
     the logged yaw rate on the reconstructed ``omega_code`` gives gain -2.406 (r = -0.988,
     at 80 ms lag) against the -1/0.41309 = -2.421 the geometry predicts.  ``--omega-model``
     selects which of the two is fed to the sim; ``effective`` (the default) is the one
     that matches hardware.

Response channels: ``Odometry/Velocity`` and ``SwerveSubsystem/swerve/velocity`` are the
same quantity (``OdometrySubsystem.java:173`` / ``SwerveSubsystem.java:224``: kinematics
over the module states, ROBOT frame); ``Global/velocity`` is the GlobalPosition estimate.
All are rotated into the field frame with ``PigeonGyro/Rotation/rotation2d`` -- the gyro
``SwerveSubsystem.getFieldRelativeRotation()`` reads (one Pigeon, id 40, selected
``RobotMainGyro.One``: ``constant/HardwareConstants.java``).

Everything resampled onto the 50 Hz grid uses a ZERO-ORDER HOLD.  NT is change-triggered,
so ZOH is the faithful reconstruction; ``Logs/labeled/*.bundle.json`` linearly interpolates
and is not used here.

Usage::

    uv run python scripts/sim/replay.py <file.wpilog>
    uv run python scripts/sim/replay.py <file.wpilog> --include-brownout
    uv run python scripts/sim/replay.py <file.wpilog> --self-check      # harness validation only
    uv run python scripts/sim/replay.py <file.wpilog> --max-segments 5 --json-out /tmp/r.json
"""

from __future__ import annotations

import argparse
import functools
import json
import math
import struct
import subprocess
import sys
import warnings
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO / "scripts" / "logs"))

from wpilog import decode_value, parse_start, read_records  # noqa: E402

HZ = 50.0
DT = 1.0 / HZ

# --- 2026Rebuilt teleop constants (see module docstring for the citation of each) ---
DEADBAND = 0.05
DEADBAND_MIN = 0.0
MAX_SPEED = 3.5  # SwerveConstants.java:25  kRobotMaxSpeed
MAX_TURN = math.pi  # SwerveConstants.java:24  kRobotMaxTurnSpeed
# ABot/TalonFX drive base is square, 0.5842 m across (SwerveConstantsTalonFX.java:18), so
# every module sits at this radius. It is the divisor that turns the robot code's
# "omega" (a wheel surface speed) into an actual yaw rate.
MODULE_LEVER = 0.5842 / 2.0 * math.sqrt(2.0)

AX_Y, AX_X, AX_ROT = 0, 1, 2

CH_J2 = "NT:/AdvantageKit/DriverStation/Joystick2/AxisValues"
CH_J3 = "NT:/AdvantageKit/DriverStation/Joystick3/AxisValues"
CH_ENABLED = "NT:/AdvantageKit/DriverStation/Enabled"
CH_STATION = "NT:/AdvantageKit/DriverStation/AllianceStation"
CH_YAW = "NT:/AdvantageKit/RealOutputs/PigeonGyro/Rotation/rotation2d"
CH_ODOM_VEL = "NT:/AdvantageKit/RealOutputs/Odometry/Velocity"
CH_SWERVE_VEL = "NT:/AdvantageKit/RealOutputs/SwerveSubsystem/swerve/velocity"
CH_GLOBAL_VEL = "NT:/AdvantageKit/RealOutputs/Global/velocity"
CH_ODOM_POS = "NT:/AdvantageKit/RealOutputs/Odometry/Position"
CH_GLOBAL_POS = "NT:/AdvantageKit/RealOutputs/Global/pose"
CH_BATTERY = "NT:/AdvantageKit/SystemStats/BatteryVoltage"
# The Pigeon's own rate gyro: PigeonGyro.java:48-50 builds this ChassisSpeeds as
# (0, 0, pigeon.getAngularVelocityZWorld()), so component 2 is a yaw rate in rad/s
# measured by the IMU and NOTHING else. Every other velocity channel in the log is
# kinematics.toChassisSpeeds(moduleStates) (OdometrySubsystem.java:173,
# SwerveSubsystem.java:224), i.e. the same four wheel encoders the sim is being asked to
# reproduce -- scoring yaw against those is circular. This channel is the way out.
# It updates at 100.0 ms (measured, both logs, and 100.0 ms while |omega| > 0.3 too --
# it is the Phoenix status-signal rate, not NT dedup), so it is a slow but honest
# reference; ``ref.wheel_minus_gyro`` below is the floor any model is scored against.
CH_GYRO_VEL = "NT:/AdvantageKit/RealOutputs/PigeonGyro/velocity"
# Module azimuth, degrees, chassis-relative (WheelMoverTalonFX.java:235 logs
# getAngle().in(Degrees), and getAngle() wraps to [-180, 180]). Ports in the sim's module
# order FL, FR, RL, RR: the slot mapping FL=7, FR=13, RL=9, RR=11 was established by
# matching each SwerveModuleState slot angle to its Wheels/<port>/currentAngle (0.000 deg
# median). This is a genuinely independent stream -- nothing in the command reconstruction
# or in any other scored channel touches it.
CH_AZ = tuple(f"NT:/AdvantageKit/RealOutputs/Wheels/{p}/currentAngle" for p in (7, 13, 9, 11))

CHANNELS = (
    CH_J2,
    CH_J3,
    CH_ENABLED,
    CH_STATION,
    CH_YAW,
    CH_GYRO_VEL,
    CH_ODOM_VEL,
    CH_SWERVE_VEL,
    CH_GLOBAL_VEL,
    CH_ODOM_POS,
    CH_GLOBAL_POS,
    CH_BATTERY,
    *CH_AZ,
)

# Largest rectangle of the 2026 REBUILT field whose interior is clear of collision geometry
# for a robot-sized bumper box, found by sweeping Sim.reset() start poses on a 0.5 m grid
# (open corridor x 6.0-10.5, y 1.0-7.5; margins trimmed). Replay windows are placed and
# rotated to fit inside it, and truncated if the sim leaves it, so a wall never
# contaminates a velocity-tracking metric.
SAFE_BOX = (6.25, 1.25, 10.25, 7.25)


# --------------------------------------------------------------------------- log reading


def _decode(data: bytes, typ: str):
    if typ == "float[]":
        n = len(data) // 4
        return list(struct.unpack(f"<{n}f", data[: n * 4]))
    if typ in ("struct:ChassisSpeeds", "struct:Pose2d"):
        return list(struct.unpack("<3d", data[:24]))
    if typ == "struct:Rotation2d":
        return struct.unpack("<d", data[:8])[0]
    return decode_value(data, typ)


def read_channels(path: Path, names) -> dict[str, list[tuple[float, object]]]:
    """One pass over the raw wpilog; returns {name: [(t_seconds, value), ...]}."""
    wanted = set(names)
    entries: dict[int, tuple[str, str]] = {}
    out: dict[str, list[tuple[float, object]]] = {n: [] for n in wanted}
    for rec in read_records(path):
        if rec.is_control:
            start = parse_start(rec.data)
            if start is not None and start.name in wanted:
                entries[start.entry_id] = (start.name, start.type)
            continue
        ent = entries.get(rec.entry_id)
        if ent is not None:
            out[ent[0]].append((rec.timestamp_us / 1e6, _decode(rec.data, ent[1])))
    return out


def zoh(samples: list[tuple[float, object]], grid: np.ndarray, pick=lambda v: v):
    """Zero-order hold onto ``grid``. Returns (values, valid) where valid is False for grid
    points that precede the channel's first record."""
    if not samples:
        return np.full(len(grid), np.nan), np.zeros(len(grid), dtype=bool)
    ts = np.fromiter((s[0] for s in samples), dtype=float, count=len(samples))
    idx = np.searchsorted(ts, grid, side="right") - 1
    valid = idx >= 0
    vals = np.full(len(grid), np.nan)
    for i in np.nonzero(valid)[0]:
        vals[i] = float(pick(samples[idx[i]][1]))
    return vals, valid


# ------------------------------------------------------------------ command reconstruction


def deadband(x: np.ndarray, band: float = DEADBAND, min_value: float = DEADBAND_MIN):
    """Port of LocalMath.deadband (util/LocalMath.java:93)."""
    m = (1.0 - min_value) / (1.0 - band)
    return np.where(
        np.abs(x) < band,
        0.0,
        np.where(x > 0, m * (x - band) + min_value, m * (x + band) - min_value),
    )


@dataclass
class LogGrid:
    """A whole log resampled (ZOH) onto one 50 Hz grid, plus the reconstructed command."""

    t: np.ndarray
    cmd_vx: np.ndarray  # field frame, m/s
    cmd_vy: np.ndarray
    cmd_omega: np.ndarray  # rad/s, per --omega-model
    cmd_omega_code: np.ndarray  # the literal ChassisSpeeds.omega the Java built
    real_vx: np.ndarray  # field frame, m/s
    real_vy: np.ndarray
    real_omega: np.ndarray  # rad/s, WHEEL KINEMATICS (Odometry/Velocity)
    real_omega_gyro: np.ndarray  # rad/s, Pigeon rate gyro -- independent of the encoders
    gyro_tick: np.ndarray  # grid index at which the gyro sample in effect at i was taken
    global_vx: np.ndarray
    global_vy: np.ndarray
    yaw: np.ndarray
    pose_x: np.ndarray  # Odometry/Position -- wheel encoders + gyro
    pose_y: np.ndarray
    gpose_x: np.ndarray  # Global/pose -- off-robot localizer (GlobalPosition.java:159)
    gpose_y: np.ndarray
    azimuth: np.ndarray  # (T, 4) rad, chassis-relative, module order FL/FR/RL/RR
    enabled: np.ndarray
    battery: np.ndarray
    valid: np.ndarray
    alliance_sign: int
    alliance_evidence: dict


def _alliance_sign(j3_x, j3_y, yaw, odom_vx, odom_vy, mask) -> tuple[int, dict]:
    """Decide the ``multi`` of SwerveMoveTeleop.java:60 from the data rather than from the
    AllianceStation code, whose HAL/enum numbering is ambiguous across WPILib versions.

    Correlates the reconstructed field-frame translation command against the achieved
    field-frame velocity for each sign and returns the winner."""
    c, s = np.cos(yaw), np.sin(yaw)
    f_vx = odom_vx * c - odom_vy * s
    f_vy = odom_vx * s + odom_vy * c
    scores = {}
    for sign in (1, -1):
        cx = np.clip(deadband(-j3_x * sign), -1, 1) * MAX_SPEED
        cy = np.clip(deadband(-j3_y * sign), -1, 1) * MAX_SPEED
        m = mask & np.isfinite(cx) & np.isfinite(f_vx) & (np.hypot(cx, cy) > 0.2)
        if m.sum() < 200:
            scores[sign] = float("nan")
            continue
        # 120 ms is the ballpark command->response lag; the sign is unambiguous well
        # before the lag is nailed down, so a fixed shift is enough here.
        lag = 6
        mm = m[: len(cx) - lag]
        r = 0.5 * (
            np.corrcoef(cx[: len(cx) - lag][mm], f_vx[lag:][mm])[0, 1]
            + np.corrcoef(cy[: len(cy) - lag][mm], f_vy[lag:][mm])[0, 1]
        )
        scores[sign] = float(r)
    best = max(scores, key=lambda k: (scores[k] if np.isfinite(scores[k]) else -9))
    return best, {"r_blue_multi_plus1": scores[1], "r_red_multi_minus1": scores[-1]}


def build_grid(path: Path, t0: float, t1: float, omega_model: str) -> LogGrid:
    raw = read_channels(path, CHANNELS)
    grid = np.arange(t0, t1, DT)

    j3_y, v_j3 = zoh(raw[CH_J3], grid, lambda v: v[AX_Y])
    j3_x, _ = zoh(raw[CH_J3], grid, lambda v: v[AX_X])
    j2_r, v_j2 = zoh(raw[CH_J2], grid, lambda v: v[AX_ROT])
    yaw, v_yaw = zoh(raw[CH_YAW], grid)
    o_vx, v_ov = zoh(raw[CH_ODOM_VEL], grid, lambda v: v[0])
    o_vy, _ = zoh(raw[CH_ODOM_VEL], grid, lambda v: v[1])
    o_w, _ = zoh(raw[CH_ODOM_VEL], grid, lambda v: v[2])
    g_vx, _ = zoh(raw[CH_GLOBAL_VEL], grid, lambda v: v[0])
    g_vy, _ = zoh(raw[CH_GLOBAL_VEL], grid, lambda v: v[1])
    px, _ = zoh(raw[CH_ODOM_POS], grid, lambda v: v[0])
    py, _ = zoh(raw[CH_ODOM_POS], grid, lambda v: v[1])
    gpx, _ = zoh(raw[CH_GLOBAL_POS], grid, lambda v: v[0])
    gpy, _ = zoh(raw[CH_GLOBAL_POS], grid, lambda v: v[1])
    gw, v_gw = zoh(raw[CH_GYRO_VEL], grid, lambda v: v[2])
    # Grid index of the gyro record in effect at each tick. The reference is 10 Hz, so a
    # 50 Hz sim trace scored against it is penalised for being fast rather than for being
    # wrong; ``score`` uses this to hold the SIM through the same sampler before comparing.
    g_ts = np.fromiter((t for t, _ in raw[CH_GYRO_VEL]), float, len(raw[CH_GYRO_VEL]))
    src = np.searchsorted(g_ts, grid, "right") - 1
    ticks = np.arange(len(grid))
    gyro_tick = np.maximum.accumulate(np.where(np.diff(src, prepend=src[0] - 1) != 0, ticks, 0))
    en, _ = zoh(raw[CH_ENABLED], grid, lambda v: 1.0 if v else 0.0)
    batt, _ = zoh(raw[CH_BATTERY], grid)
    az = np.deg2rad(np.stack([zoh(raw[ch], grid)[0] for ch in CH_AZ], axis=1))

    valid = v_j3 & v_j2 & v_yaw & v_ov & v_gw

    sign, evidence = _alliance_sign(j3_x, j3_y, yaw, o_vx, o_vy, valid)

    raw_x = deadband(-j3_x * sign)
    raw_y = deadband(-j3_y * sign)
    raw_r = deadband(j2_r)
    cmd_vx = np.clip(raw_x, -1, 1) * MAX_SPEED
    cmd_vy = np.clip(raw_y, -1, 1) * MAX_SPEED
    omega_code = np.clip(raw_r, -1, 1) * MAX_TURN
    omega_eff = -omega_code / MODULE_LEVER
    cmd_omega = omega_eff if omega_model == "effective" else omega_code

    c, s = np.cos(yaw), np.sin(yaw)
    return LogGrid(
        t=grid,
        cmd_vx=cmd_vx,
        cmd_vy=cmd_vy,
        cmd_omega=cmd_omega,
        cmd_omega_code=omega_code,
        real_vx=o_vx * c - o_vy * s,
        real_vy=o_vx * s + o_vy * c,
        real_omega=o_w,
        real_omega_gyro=gw,
        gyro_tick=gyro_tick,
        global_vx=g_vx * c - g_vy * s,
        global_vy=g_vx * s + g_vy * c,
        yaw=yaw,
        pose_x=px,
        pose_y=py,
        gpose_x=gpx,
        gpose_y=gpy,
        azimuth=az,
        enabled=en > 0.5,
        battery=batt,
        valid=valid,
        alliance_sign=sign,
        alliance_evidence=evidence,
    )


# ------------------------------------------------------------------------------- metrics


@functools.cache
def _sim_envelope() -> tuple[float, float]:
    """The sim's own command envelope, read from the shipped config so the clip-fraction
    metric tracks RobotParams instead of the robot-code constants used for reconstruction
    (they were the same number until the envelope fix; they are not any more)."""
    from pwrdrive.config import load_config

    rp = load_config(None).robot_params
    return float(rp.max_vel), float(rp.max_omega)


def sim_max_vel() -> float:
    return _sim_envelope()[0]


def sim_max_omega() -> float:
    return _sim_envelope()[1]


def ls_slope(v: np.ndarray, window: int) -> np.ndarray:
    """Sliding least-squares dv/dt over ``window`` grid samples, written to the window
    centre. Raw 50 Hz differencing of NT velocity is unusable noise; this is the estimator
    the swerve envelope numbers were measured with."""
    n = len(v)
    out = np.full(n, np.nan)
    if n < window:
        return out
    t = np.arange(window) * DT
    tc = t - t.mean()
    den = float(tc @ tc)
    for i in range(n - window + 1):
        seg = v[i : i + window]
        if not np.isfinite(seg).all():
            continue
        out[i + window // 2] = float(tc @ (seg - seg.mean()) / den)
    return out


def accel_p95(speed: np.ndarray, window_s: float) -> tuple[float, float]:
    """(p95 accel, p95 decel) in m/s^2 from the sliding-LS slope of |v|."""
    w = max(2, int(round(window_s * HZ)))
    a = ls_slope(speed, w)
    a = a[np.isfinite(a)]
    if a.size == 0:
        return float("nan"), float("nan")
    pos, neg = a[a > 0], a[a < 0]
    return (
        float(np.percentile(pos, 95)) if pos.size else float("nan"),
        float(np.percentile(-neg, 95)) if neg.size else float("nan"),
    )


ALPHA_GATE = 1.0  # rad/s of |omega| before a gyro record counts as "rotating"


def alpha_records(omega: np.ndarray, sample_tick: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(spin-up |alpha|, spin-down |alpha|) samples in rad/s^2, differenced between
    consecutive RAW gyro records rather than over the 50 Hz grid.

    This is the estimator that produced RobotParams.max_alpha / max_alpha_decel from
    hardware (docs/swerve_envelope_calibration.md: "raw-record 100 ms differencing"), and it
    is the only one that can see yaw authority at all. A sliding-LS slope over the grid sees
    the Pigeon's 10 Hz zero-order hold as a staircase -- four flat ticks out of five -- and
    reports a p95 attenuated by ~5x on BOTH sides, which hides a 2x error in the model.

    ``sample_tick[i]`` is the grid index the sample in effect at i was taken at, so its
    unique values ARE the record instants; the sim is read at those same instants. The
    |omega| > ALPHA_GATE restriction is the same one the doc applied -- without it the
    statistic is diluted by ticks that are not rotating, which is exactly how the superseded
    7.8 / 9.3 were produced.
    """
    empty = np.zeros(0)
    ok = np.flatnonzero(np.isfinite(omega))
    if ok.size < 3:
        return empty, empty
    idx = np.unique(sample_tick[ok])
    idx = idx[np.isfinite(omega[idx])]
    if idx.size < 3:
        return empty, empty
    w = omega[idx]
    dt = np.diff(idx) * DT
    # Records more than ~2 nominal periods apart span a dropout or a segment boundary.
    rotating = np.maximum(np.abs(w[1:]), np.abs(w[:-1])) > ALPHA_GATE
    good = (dt > 0.5 * DT) & (dt <= 0.25) & rotating
    a = np.abs(np.diff(w)[good] / dt[good])
    rising = np.abs(w[1:])[good] > np.abs(w[:-1])[good]
    return a[rising], a[~rising]


def _p95(a: np.ndarray) -> float:
    return float(np.percentile(a, 95)) if a.size else float("nan")


ACCEL_BINS = ((0.0, 1.0), (1.0, 2.0), (2.0, 3.0))
ACCEL_WINDOW_S = 0.14
ACCEL_DEMAND = 0.6  # m/s of unmet command before a window counts as "asking for more"


def binned_accel(
    cmd_vx: np.ndarray,
    cmd_vy: np.ndarray,
    ref_vx: np.ndarray,
    ref_vy: np.ndarray,
    vx: np.ndarray,
    vy: np.ndarray,
) -> dict:
    """Median acceleration and braking by speed bin, DEMAND-GATED — the statistic the drive
    torque law is calibrated and gated on, computed by this one function for both the real
    robot and the sim so the two sides are never estimated differently.

    Chassis velocity is projected on the command's own direction and differentiated by a
    sliding least-squares fit over ``ACCEL_WINDOW_S``; a window counts only when the driver
    is actually asking for the change, i.e. the command leads (accel) or trails (braking)
    the achieved speed by ``ACCEL_DEMAND``.

    The gate and the speed bin are always taken from ``ref`` — the REAL trace — for both
    sides. That is load-bearing, not tidiness: gate each side on its own response and a
    stronger model closes the error faster, fails the demand gate sooner, and is scored on a
    strictly harder subset of windows than the robot it is being compared to. On
    2026-08-08_16-55-54 self-gating moved the bin populations from 170/178/121 to 141/109/83
    and inflated the sim's own medians by ~10%.

    The MEDIAN is reported, not a percentile: a 140 ms window over a step that completes in
    ~150 ms returns the mean slope across the ramp rather than the peak, so this is not an
    instantaneous ceiling and must never be compared against one — only against itself on
    the other side.
    """
    w = max(2, int(round(ACCEL_WINDOW_S * HZ)))
    cm = np.hypot(cmd_vx, cmd_vy)
    ux = np.where(cm > 1e-6, cmd_vx / np.maximum(cm, 1e-9), 1.0)
    uy = np.where(cm > 1e-6, cmd_vy / np.maximum(cm, 1e-9), 0.0)
    ref_proj = ref_vx * ux + ref_vy * uy
    a = ls_slope(vx * ux + vy * uy, w)
    dem = cm - ref_proj
    ok = np.isfinite(a) & np.isfinite(dem) & (cm > 0.5)
    out: dict[str, dict] = {}
    for lo, hi in ACCEL_BINS:
        band = ok & (ref_proj >= lo) & (ref_proj < hi)
        for key, sel, sign in (
            ("a", band & (dem > ACCEL_DEMAND), 1.0),
            ("d", band & (dem < -ACCEL_DEMAND), -1.0),
        ):
            vals = sign * a[sel]
            out[f"{key}{lo:g}_{hi:g}"] = {
                "median": float(np.median(vals)) if vals.size else float("nan"),
                "n": int(vals.size),
            }
    return out


BUS_PHASE_WINDOW_S = 0.14
BUS_MOVING = 0.5  # m/s of chassis speed before a tick counts as driving
BUS_ACCEL = 1.5  # m/s^2 separating accelerating/braking from cruising
BUS_CRUISE = 0.5


def bus_phases(ref_vx: np.ndarray, ref_vy: np.ndarray) -> dict[str, np.ndarray]:
    """Boolean masks splitting a window into idle / accelerating / cruising / braking.

    Always derived from the REAL chassis trace, for the same reason ``binned_accel`` takes
    its gate from the real side: the phases must select the identical ticks on both sides
    or the two bus medians are not measuring the same thing.

    The split exists because the pack's sag is dominated by the phase, not by the speed.
    On 2026-08-08_16-55-54 at 1.5-2.5 m/s of module speed the measured bus median is
    8.48 V accelerating, 11.35 V cruising and 11.87 V braking against an 11.61 V idle --
    a 3.4 V spread that a speed-binned statistic averages away entirely.
    """
    speed = np.hypot(ref_vx, ref_vy)
    a = ls_slope(speed, max(2, int(round(BUS_PHASE_WINDOW_S * HZ))))
    moving = np.isfinite(a) & (speed >= BUS_MOVING)
    return {
        "idle": speed < 0.1,
        "accel": moving & (a > BUS_ACCEL),
        "cruise": moving & (np.abs(a) < BUS_CRUISE),
        "brake": moving & (a < -BUS_ACCEL),
    }


def bus_stats(sim_v: np.ndarray, real_v: np.ndarray, phases: dict[str, np.ndarray]) -> dict:
    """Bus-voltage agreement, absolute and sag-referenced.

    Two numbers, and the second is the one that scores the MODEL. ``rmse`` compares the
    volts outright, so it also charges the sim for the pack's state of charge -- an initial
    condition, not physics, and one that differs by 0.37 V between two logs 21 minutes
    apart on the same pack. ``sag`` re-references each side to its own idle median first,
    which cancels the state of charge and leaves exactly the coupling this model is for:
    how far the bus falls when the drivetrain draws.
    """
    out: dict = {}
    ok = np.isfinite(sim_v) & np.isfinite(real_v)
    d = (sim_v - real_v)[ok]
    out["rmse"] = float(np.sqrt(np.mean(d**2))) if d.size else float("nan")
    out["bias"] = float(np.mean(d)) if d.size else float("nan")
    out["sim_min"] = float(np.min(sim_v[ok])) if d.size else float("nan")
    out["real_min"] = float(np.min(real_v[ok])) if d.size else float("nan")
    med = {}
    for name, mask in phases.items():
        m = mask & ok
        med[name] = {
            "sim": float(np.median(sim_v[m])) if m.sum() > 10 else float("nan"),
            "real": float(np.median(real_v[m])) if m.sum() > 10 else float("nan"),
            "n": int(m.sum()),
        }
    out["phase"] = med
    base_s, base_r = med.get("idle", {}).get("sim"), med.get("idle", {}).get("real")
    out["sag"] = {
        name: {
            "sim": base_s - med[name]["sim"],
            "real": base_r - med[name]["real"],
            "n": med[name]["n"],
        }
        for name in ("accel", "cruise", "brake")
        if name in med
    }
    return out


def xcorr_lag(cmd: np.ndarray, resp: np.ndarray, max_lag: int = 30) -> tuple[int, float]:
    """Best (lag_ticks, r) of resp shifted back onto cmd. Lag > 0 means resp trails cmd."""
    best = (-1, float("nan"))
    n = len(cmd)
    for lag in range(min(max_lag, max(n - 20, 0)) + 1):
        a, b = cmd[: n - lag], resp[lag:]
        m = np.isfinite(a) & np.isfinite(b)
        if m.sum() < 20 or np.std(a[m]) < 1e-9 or np.std(b[m]) < 1e-9:
            continue
        r = float(np.corrcoef(a[m], b[m])[0, 1])
        if not np.isfinite(best[1]) or r > best[1]:
            best = (lag, r)
    return best


def _err_stats(sim: np.ndarray, real: np.ndarray) -> dict:
    d = sim - real
    m = np.isfinite(d)
    if not m.any():
        return {"rmse": float("nan"), "max_err": float("nan"), "bias": float("nan")}
    return {
        "rmse": float(np.sqrt(np.mean(d[m] ** 2))),
        "max_err": float(np.max(np.abs(d[m]))),
        "bias": float(np.mean(d[m])),
    }


def _frac(hit: np.ndarray, valid: np.ndarray) -> float:
    return float(hit[valid].mean()) if valid.any() else float("nan")


def _chords(x: np.ndarray, y: np.ndarray, win: int) -> np.ndarray:
    """Straight-line displacement over every ``win``-sample window (stride 1)."""
    if len(x) <= win:
        return np.empty(0)
    return np.hypot(x[win:] - x[:-win], y[win:] - y[:-win])


def displacement_ratio(
    sim_x, sim_y, real_x, real_y, win_s: float, min_move: float
) -> dict:
    """How far the sim travels versus a real POSITION channel, over sliding windows.

    Displacement, not a differentiated pose: double-differentiating either logged pose
    channel gives |a| well past 20 m/s^2, so pose is only usable as a distance reference.
    The chord length over a window is invariant to the harness's window rotation, so the
    sim path needs no un-rotation. Windows where the real robot barely moved are dropped
    (a ratio of two small numbers is noise, not signal)."""
    win = max(1, int(round(win_s * HZ)))
    ds = _chords(np.asarray(sim_x, float), np.asarray(sim_y, float), win)
    dr = _chords(np.asarray(real_x, float), np.asarray(real_y, float), win)
    n = min(len(ds), len(dr))
    ds, dr = ds[:n], dr[:n]
    m = np.isfinite(ds) & np.isfinite(dr) & (dr > min_move)
    return {
        "n": int(m.sum()),
        "sum_sim": float(ds[m].sum()),
        "sum_real": float(dr[m].sum()),
        "ratio_sum": float(ds[m].sum() / dr[m].sum()) if m.sum() >= 5 else float("nan"),
        "ratio_median": float(np.median(ds[m] / dr[m])) if m.sum() >= 5 else float("nan"),
    }


def merge_displacement(parts: list[dict]) -> dict:
    """Aggregate per-segment displacement stats. Windows are never allowed to straddle a
    segment boundary (the two ends sit in different places on the field), so this sums the
    per-segment totals instead of concatenating the position traces."""
    n = sum(p["n"] for p in parts)
    ss = sum(p["sum_sim"] for p in parts)
    sr = sum(p["sum_real"] for p in parts)
    return {
        "n": n,
        "sum_sim": ss,
        "sum_real": sr,
        "ratio_sum": float(ss / sr) if sr > 0 else float("nan"),
        "ratio_median": float("nan"),
    }


def score(cmd: dict, real: dict, sim: dict) -> dict:
    """All per-segment metrics for one aligned (command, real, sim) triple.

    ``err.omega`` scores yaw against the WHEEL KINEMATICS channel and is kept only for
    continuity with earlier baselines; ``err.omega_gyro`` is the metric to read, because
    its reference is the Pigeon rate gyro rather than the same encoders the sim is being
    asked to reproduce. ``ref.wheel_minus_gyro`` is the disagreement between the two real
    references and is the floor below which ``err.omega_gyro`` cannot mean anything."""
    real_speed = np.hypot(real["vx"], real["vy"])
    sim_speed = np.hypot(sim["vx"], sim["vy"])
    cmd_speed = np.hypot(cmd["vx"], cmd["vy"])
    out = {
        "n": int(len(real["vx"])),
        "duration_s": float(len(real["vx"]) * DT),
        "err": {
            "vx": _err_stats(sim["vx"], real["vx"]),
            "vy": _err_stats(sim["vy"], real["vy"]),
            "speed": _err_stats(sim_speed, real_speed),
            "omega": _err_stats(sim["omega"], real["omega"]),
        },
        "top_speed": {
            "cmd": float(np.nanmax(cmd_speed)) if len(cmd_speed) else float("nan"),
            "real": float(np.nanmax(real_speed)) if len(real_speed) else float("nan"),
            "sim": float(np.nanmax(sim_speed)) if len(sim_speed) else float("nan"),
        },
        "top_omega": {
            "cmd": float(np.nanmax(np.abs(cmd["omega"]))) if len(cmd["omega"]) else float("nan"),
            "real": float(np.nanmax(np.abs(real["omega"]))) if len(real["omega"]) else float("nan"),
            "sim": float(np.nanmax(np.abs(sim["omega"]))) if len(sim["omega"]) else float("nan"),
        },
        # Fraction of ticks whose command the sim's own envelope truncates before the
        # physics ever sees it. The sim's envelope is a per-axis square, so this is a
        # per-axis test, not a speed test.
        "clip_linear_frac": _frac(
            np.maximum(np.abs(cmd["vx"]), np.abs(cmd["vy"])) > sim_max_vel() + 1e-9,
            np.isfinite(cmd_speed),
        ),
        "clip_omega_frac": _frac(
            np.abs(cmd["omega"]) > sim_max_omega() + 1e-9, np.isfinite(cmd["omega"])
        ),
    }
    if "omega_gyro" in real:
        # Hold the sim (and, for the floor, the wheel channel) through the gyro's own
        # 10 Hz sampler first. Scoring a 50 Hz trace against a 10 Hz zero-order hold
        # charges the model for the reference's staleness: a model with the RIGHT yaw
        # dynamics scores worse than an over-damped one, which is the opposite of what
        # the metric is for.
        hold = real["gyro_hold"]
        out["err"]["omega_gyro"] = _err_stats(sim["omega"][hold], real["omega_gyro"])
        out["ref"] = {
            "wheel_minus_gyro": _err_stats(real["omega"][hold], real["omega_gyro"])
        }
        out["alpha"] = {}
        gyro_om = real["omega_gyro"]
        out["top_omega"]["real_gyro"] = (
            float(np.nanmax(np.abs(gyro_om))) if len(gyro_om) else float("nan")
        )
        # Yaw ACCELERATION against the encoder-independent reference, sampled at the gyro's
        # own record instants on both sides.
        for who, om in (("gyro", gyro_om), ("sim", sim["omega"])):
            up, dn = alpha_records(om, hold)
            out["alpha"][who] = {"up_p95": _p95(up), "down_p95": _p95(dn), "n": int(up.size + dn.size)}
    if "x" in sim and "px" in real:
        out["disp"] = {}
        for src in ("p", "g"):  # p = Odometry/Position, g = Global/pose
            for win_s, min_move in ((0.5, 0.2), (2.0, 1.0)):
                out["disp"][f"{src}_{win_s:g}s"] = displacement_ratio(
                    sim["x"], sim["y"], real[f"{src}x"], real[f"{src}y"], win_s, min_move
                )
    for who, sp, om in (("real", real_speed, real["omega"]), ("sim", sim_speed, sim["omega"])):
        lag_x = xcorr_lag(cmd["vx"], real["vx"] if who == "real" else sim["vx"])
        lag_y = xcorr_lag(cmd["vy"], real["vy"] if who == "real" else sim["vy"])
        lag_w = xcorr_lag(cmd["omega"], om)
        a100, d100 = accel_p95(sp, 0.1)
        a200, d200 = accel_p95(sp, 0.2)
        out[who] = {
            "lag_vx_ms": lag_x[0] * 1000.0 * DT,
            "lag_vx_r": lag_x[1],
            "lag_vy_ms": lag_y[0] * 1000.0 * DT,
            "lag_vy_r": lag_y[1],
            "lag_omega_ms": lag_w[0] * 1000.0 * DT,
            "lag_omega_r": lag_w[1],
            "accel_p95_100ms": a100,
            "decel_p95_100ms": d100,
            "accel_p95_200ms": a200,
            "decel_p95_200ms": d200,
            "accel_bins": binned_accel(
                cmd["vx"],
                cmd["vy"],
                real["vx"],
                real["vy"],
                real["vx"] if who == "real" else sim["vx"],
                real["vy"] if who == "real" else sim["vy"],
            ),
        }
    return out


# ------------------------------------------------------------------------------ segments


@dataclass
class Segment:
    index: int
    t_start: float
    t_end: float
    i0: int
    i1: int  # exclusive
    note: str = ""
    dropped: str | None = None
    sim_truncated_at: int | None = None
    frame_rotation_rad: float = 0.0
    start_pose: tuple[float, float, float] = (0.0, 0.0, 0.0)
    metrics: dict = field(default_factory=dict)


def load_labels(stem: str, labels_dir: Path) -> dict:
    p = labels_dir / f"{stem}.labels.json"
    if not p.exists():
        raise SystemExit(f"no labels for {stem}: {p} not found")
    return json.loads(p.read_text())


def select_segments(
    labels: dict,
    grid: LogGrid,
    *,
    exclude_brownout: bool,
    min_duration: float,
    require_enabled: bool,
) -> list[Segment]:
    events = labels["events"]
    brownouts = [(e["t"], e.get("t_end", e["t"])) for e in events if e["kind"] == "brownout"]
    t = grid.t
    segs: list[Segment] = []
    for k, e in enumerate(ev for ev in events if ev["kind"] == "drive"):
        i0 = int(np.searchsorted(t, e["t"], side="left"))
        i1 = int(np.searchsorted(t, e.get("t_end", e["t"]), side="right"))
        seg = Segment(k, float(e["t"]), float(e.get("t_end", e["t"])), i0, i1, e.get("note", ""))
        if i1 - i0 < int(round(min_duration * HZ)):
            seg.dropped = f"shorter than {min_duration:g}s"
        elif exclude_brownout and any(b0 < seg.t_end and b1 > seg.t_start for b0, b1 in brownouts):
            seg.dropped = "overlaps a brownout span"
        elif not grid.valid[i0:i1].all():
            seg.dropped = "a source channel has no value yet"
        elif require_enabled and not grid.enabled[i0:i1].all():
            seg.dropped = "robot not enabled for the whole span"
        segs.append(seg)
    return segs


# ------------------------------------------------------------------------------ sim drive


# Set from --drive-model so a single run produces an A/B number against the shipped
# default without editing the checked-in config.
DRIVE_MODEL_OVERRIDE: str | None = None
# Set from --rp NAME=VALUE. A sweep instrument: the drive torque law's one free scale
# (drive_efficiency) and the unmeasured mass properties are calibrated by running this
# harness across a grid, so they must be settable without editing the checked-in config.
RP_OVERRIDES: dict[str, float] = {}
# Set from --dr SEED: run the whole replay with domain randomization on, at that seed. The
# metric it produces is not a fidelity number -- the DR robot is deliberately not this
# robot -- it is a COVERAGE number. Sweeping the seed and checking that the real robot's
# score sits inside the spread is how a randomization range is falsified: a range that
# never reproduces the hardware is too narrow, and one whose spread dwarfs the residual is
# randomizing something the model already knows.
DR_SEED: int | None = None


def _make_config(start_pose):
    from pwrdrive.config import load_config

    base = load_config(None)
    updates: dict[str, object] = dict(RP_OVERRIDES)
    if DRIVE_MODEL_OVERRIDE is not None:
        updates["drive_model"] = DRIVE_MODEL_OVERRIDE
    if updates:
        base = base.model_copy(
            update={"robot_params": base.robot_params.model_copy(update=updates)}
        )
    robot = base.robots[0].model_copy(
        update={
            "control": "idle",
            "auton": "idle",
            "cameras": False,
            "start_pose": tuple(float(v) for v in start_pose),
        }
    )
    # An empty fuel pool: 500 balls are ~30x the physics cost and cannot affect a chassis
    # velocity trace. pool_size must be 0, not 1 -- the single leftover ball spawns at
    # (8.27, 3.47), inside SAFE_BOX and 0.78 m from the placement centre, so the robot
    # bumps it. That is what made the window-rotation self-check inexact: the four
    # placements meet the ball differently (2.3e-3 m/s of speed divergence on
    # 2026-08-08_17-17-19). The drivetrain model is untouched.
    top: dict[str, object] = {
        "robots": (robot,),
        "fuel": base.fuel.model_copy(
            update={"pool_size": 0, "depot_count": 0, "chute_count": 0, "preload": 0}
        ),
    }
    if DR_SEED is not None:
        top["dr"] = base.dr.model_copy(update={"enabled": True})
        top["seed"] = int(DR_SEED)
    return base.model_copy(update=top)


# The command envelope (RobotParams.max_vel) is a field-aligned SQUARE, so the drivetrain
# is no longer isotropic: only rotations that map the square onto itself leave the motion
# unchanged up to that rotation. Placement therefore searches the square's symmetry group
# instead of a fine sweep. (Before the envelope fix this was a 48-step sweep; a finer
# rotation would silently re-clip a command the real robot actually issued -- a
# (3.5, 3.5) diagonal rotated 45 deg is (4.95, 0), which the per-axis clamp truncates.)
# Held as exact integer (cos, sin) pairs, not cos(k*pi/2): the 6.1e-17 that math.cos
# returns for pi/2 is enough for the contact solver to amplify into a visible trajectory
# difference over a few seconds, which would make the losslessness check unfalsifiable.
PLACEMENT_ROTATIONS = ((1, 0), (0, 1), (-1, 0), (0, -1))


def _place_window(cmd_vx: np.ndarray, cmd_vy: np.ndarray, yaw0: float):
    """Choose a command-frame rotation and a start pose that keep the window inside
    SAFE_BOX.

    Rotating the whole command stream and the initial yaw by the same angle yields the
    same motion, rotated, for any rotation in ``PLACEMENT_ROTATIONS``; ``--self-check``
    verifies that numerically. Rotating buys us the long axis of the free rectangle for
    windows that would otherwise not fit."""
    x0, y0, x1, y1 = SAFE_BOX
    box_w, box_h = x1 - x0, y1 - y0
    # Integrating the COMMAND over-estimates travel (the robot lags it), so a window that
    # fits by this measure fits in the sim.
    dx = np.cumsum(cmd_vx) * DT
    dy = np.cumsum(cmd_vy) * DT
    best = None
    for rot in PLACEMENT_ROTATIONS:
        c, s = rot
        rx, ry = dx * c - dy * s, dx * s + dy * c
        w, h = float(rx.max() - rx.min()), float(ry.max() - ry.min())
        cost = max(w / box_w, h / box_h)
        if best is None or cost < best[0]:
            best = (cost, rot, float(rx.min()), float(ry.min()), w, h)
    _, rot, rxmin, rymin, w, h = best
    sx = x0 + max(0.0, (box_w - w)) / 2.0 - rxmin
    sy = y0 + max(0.0, (box_h - h)) / 2.0 - rymin
    sx = min(max(sx, x0), x1)
    sy = min(max(sy, y0), y1)
    return rot, (sx, sy, float(yaw0 + math.atan2(rot[1], rot[0])))


def run_sim_window(cmd_vx, cmd_vy, cmd_omega, yaw0, start_xy=None):
    """Drive the sim with one command window. Returns (sim_dict, truncated_at, placement).

    ``start_xy`` pins the start position instead of letting ``_place_window`` choose one;
    the losslessness self-check needs it, because the placement search also TRANSLATES and
    the field is not translation-invariant (the scored region is clear, but the one fuel
    ball the replay config keeps is not)."""
    from pwrdrive.core.sim import Controls, Sim

    rot, start_pose = _place_window(cmd_vx, cmd_vy, yaw0)
    if start_xy is not None:
        start_pose = (float(start_xy[0]), float(start_xy[1]), start_pose[2])
    c, s = rot
    with warnings.catch_warnings():
        # start poses are chosen for collision clearance, not for legal-shot geometry
        warnings.filterwarnings("ignore", message=".*ALLIANCE ZONE.*")
        cfg = _make_config(start_pose)
        sim = Sim(cfg)
        sim.reset(cfg.seed)

    n = len(cmd_vx)
    out = {k: np.full(n, np.nan) for k in ("vx", "vy", "omega", "x", "y", "yaw")}
    # Module azimuth is CHASSIS-relative, so the placement rotation leaves it invariant --
    # unlike every other trace here it needs no un-rotation.
    out["az"] = np.full((n, 4), np.nan)
    out["vbus"] = np.full(n, np.nan)
    controls = Controls.zeros(1)
    x0, y0, x1, y1 = SAFE_BOX
    truncated_at = None
    for i in range(n):
        controls.chassis[0, 0] = cmd_vx[i] * c - cmd_vy[i] * s
        controls.chassis[0, 1] = cmd_vx[i] * s + cmd_vy[i] * c
        controls.chassis[0, 2] = cmd_omega[i]
        st = sim.step(controls)
        vx, vy = float(st.robot_vel[0, 0]), float(st.robot_vel[0, 1])
        px, py = float(st.robot_pose[0, 0]), float(st.robot_pose[0, 1])
        # rotate the response back into the log's field frame
        out["vx"][i] = vx * c + vy * s
        out["vy"][i] = -vx * s + vy * c
        out["omega"][i] = float(st.robot_vel[0, 5])
        out["x"][i], out["y"][i] = px, py
        out["yaw"][i] = float(st.robot_pose[0, 2]) - math.atan2(s, c)
        out["az"][i] = sim.module_state()[0][0]
        out["vbus"][i] = sim.module_drive_state()[2][0]
        if not (x0 <= px <= x1 and y0 <= py <= y1):
            truncated_at = i
            for k in out:
                out[k] = out[k][: i + 1]
            break
    return out, truncated_at, (rot, start_pose)


# -------------------------------------------------------------------------- self-checks


def self_checks(path: Path, grid: LogGrid, labels: dict, log_stem: str) -> list[dict]:
    """Known-answer tests. A harness that has not passed these is not evidence."""
    checks: list[dict] = []

    def add(name, ok, detail):
        checks.append({"name": name, "pass": bool(ok), "detail": detail})

    # 1. Identity: feed the LOGGED response in as if it were the sim output.
    m = grid.valid & np.isfinite(grid.real_vx)
    cmd = {"vx": grid.cmd_vx[m], "vy": grid.cmd_vy[m], "omega": grid.cmd_omega[m]}
    real = {"vx": grid.real_vx[m], "vy": grid.real_vy[m], "omega": grid.real_omega[m]}
    ident = score(cmd, real, {k: v.copy() for k, v in real.items()})
    worst = max(abs(ident["err"][k]["rmse"]) for k in ("vx", "vy", "speed", "omega"))
    worst_max = max(abs(ident["err"][k]["max_err"]) for k in ("vx", "vy", "speed", "omega"))
    add(
        "identity: logged response scored against itself",
        worst == 0.0 and worst_max == 0.0,
        f"worst RMSE {worst:.3e}, worst max-error {worst_max:.3e} over {int(m.sum())} ticks "
        "(must be exactly 0)",
    )

    # 2. ZOH: every resampled value must be a value that literally appears in the raw
    # stream. Linear interpolation of a change-triggered NT signal cannot satisfy this.
    raw = read_channels(path, {CH_YAW, CH_ODOM_VEL})
    yaw_vals = {v for _, v in raw[CH_YAW]}
    on_grid = set(grid.yaw[grid.valid].tolist())
    missing = on_grid - yaw_vals
    add(
        "ZOH resampling: no interpolated values",
        len(missing) == 0,
        f"{len(missing)} of {len(on_grid)} distinct gyro values on the 50 Hz grid are not "
        "present in the raw record stream",
    )
    bundle = _REPO / "Logs" / "labeled" / f"{log_stem}.bundle.json"
    if bundle.exists():
        b = json.loads(bundle.read_text())
        bs = b["series"].get("omega") or []
        logged = {r[2] for _, r in raw[CH_ODOM_VEL]}
        bad = sum(1 for v in bs if v is not None and float(v) not in logged)
        checks.append(
            {
                "name": "reference: bundle.json omega is interpolated (informational)",
                "pass": True,
                "detail": f"{bad}/{len(bs)} bundle omega samples are values that never appear "
                "in the raw log -- this is why the bundle is not used here",
            }
        )

    # 3a. Time alignment against the log's known peak speed.
    speed = np.hypot(grid.real_vx, grid.real_vy)
    i_peak = int(np.nanargmax(speed))
    raw_speed = [(t, math.hypot(v[0], v[1])) for t, v in raw[CH_ODOM_VEL]]
    t_raw, v_raw = max(raw_speed, key=lambda r: r[1])
    dt_align = abs(grid.t[i_peak] - t_raw)
    add(
        "time alignment: grid peak speed vs raw-stream peak speed",
        abs(speed[i_peak] - v_raw) < 1e-9 and dt_align <= DT,
        f"grid {speed[i_peak]:.4f} m/s at t={grid.t[i_peak]:.4f}s vs raw {v_raw:.4f} m/s at "
        f"t={t_raw:.4f}s (dt {dt_align * 1000:.1f} ms, must be <= one 20 ms tick)",
    )

    # 3b. Time alignment against the DriverStation/Enabled edges, which the `disabled`
    # labels are derived from: the grid must reproduce the raw edge instants, and the
    # labels must sit within one tick of them.
    dis = [e for e in labels["events"] if e["kind"] == "disabled"]
    edges = read_channels(path, {CH_ENABLED})[CH_ENABLED]
    falling = [t for i, (t, v) in enumerate(edges) if i and not v and edges[i - 1][1]]
    rising = [t for i, (t, v) in enumerate(edges) if i and v and not edges[i - 1][1]]
    if dis and falling:
        t_off = falling[0]
        after = [t for t in rising if t > t_off]
        t_on = after[0] if after else float(grid.t[-1] + DT)
        i0 = int(np.searchsorted(grid.t, t_off, side="left"))
        i1 = int(np.searchsorted(grid.t, t_on, side="left"))
        inside = grid.enabled[i0:i1]
        label = min(dis, key=lambda e: abs(e["t"] - t_off))
        d_start = abs(label["t"] - t_off)
        d_end = abs(label["t_end"] - t_on) if after else 0.0
        add(
            "time alignment: 'disabled' label vs DriverStation/Enabled edges",
            inside.size > 0 and not inside.any() and d_start <= DT and d_end <= DT,
            f"raw edges [{t_off:.4f}, {t_on:.4f}]s; all {inside.size} grid ticks inside read "
            f"Enabled=false ({int((~inside).sum())}); label offset {d_start * 1000:.1f}/"
            f"{d_end * 1000:.1f} ms (must be <= one 20 ms tick)",
        )

    # 4. The window-placement rotation must be lossless. It is only lossless for the
    # rotations that map the square command envelope onto itself, so this checks every
    # rotation the placement search is allowed to use — and checks that an arbitrary
    # rotation is NOT lossless, which is what makes the restriction necessary rather than
    # cosmetic.
    seg = slice(i_peak - 100, i_peak + 100)
    cvx, cvy, cw = grid.cmd_vx[seg], grid.cmd_vy[seg], grid.cmd_omega[seg]
    centre = ((SAFE_BOX[0] + SAFE_BOX[2]) / 2, (SAFE_BOX[1] + SAFE_BOX[3]) / 2)
    if len(cvx) > 50 and np.isfinite(cvx).all():
        a, _, _ = run_sim_window(cvx, cvy, cw, 0.0, start_xy=centre)

        def _speed_delta(c: float, s: float) -> float:
            b, _, _ = run_sim_window(
                cvx * c - cvy * s, cvx * s + cvy * c, cw, math.atan2(s, c), start_xy=centre
            )
            n = min(len(a["vx"]), len(b["vx"]))
            return abs(
                np.nanmax(np.hypot(a["vx"][:n], a["vy"][:n]) - np.hypot(b["vx"][:n], b["vy"][:n]))
            )

        worst = max(_speed_delta(c, s) for c, s in PLACEMENT_ROTATIONS)
        # A saturating diagonal is the probe that proves the restriction is load-bearing:
        # (max_vel, max_vel) is legal, and the same command rotated off-axis is not.
        # 60 ticks -> 120, and the start is left to the placement search rather than pinned
        # to the centre: with the drive torque law the robot needs ~1.8 s to reach the
        # square's 4.95 m/s corner, and a 1.2 s run from the middle of SAFE_BOX truncates on
        # exit at 3.82 m/s, so the probe was measuring the difference in ACCELERATION over a
        # short run (0.226 m/s) rather than the difference in the ENVELOPE it is written to
        # prove. From the placement search's corner start the two runs get 1.84 s / 2.18 s
        # and separate by 0.794 m/s. The invariance half of this check above is unaffected
        # (it is still pinned, because the placement search also translates).
        v = sim_max_vel()
        hold = np.full(120, v)
        zero = np.zeros(120)
        d0, _, _ = run_sim_window(hold, hold, zero, 0.0)
        rot = math.radians(37.0)
        c37, s37 = math.cos(rot), math.sin(rot)
        d1, _, _ = run_sim_window(hold * c37 - hold * s37, hold * s37 + hold * c37, zero, rot)
        n = min(len(d0["vx"]), len(d1["vx"]))
        diag = float(
            np.nanmax(np.hypot(d0["vx"][:n], d0["vy"][:n]))
            - np.nanmax(np.hypot(d1["vx"][:n], d1["vy"][:n]))
        )
        add(
            "window rotation is lossless over the envelope's symmetry group",
            worst < 1e-6 and diag > 0.5,
            f"max |speed| difference over the 4 allowed rotations: {worst:.3e} m/s. A held "
            f"({v}, {v}) diagonal reaches {diag:.3f} m/s more at 0 deg than at 37 deg — the "
            "envelope is a field-aligned square, so a finer rotation sweep would re-clip "
            "commands the real robot actually issued",
        )

    # 5. Command reconstruction fidelity, the assumption the whole harness rests on.
    m2 = grid.valid & (np.hypot(grid.cmd_vx, grid.cmd_vy) > 0.2)
    lx = xcorr_lag(grid.cmd_vx[m2], grid.real_vx[m2])
    ly = xcorr_lag(grid.cmd_vy[m2], grid.real_vy[m2])
    add(
        "reconstructed command tracks the logged response",
        lx[1] > 0.85 and ly[1] > 0.85,
        f"vx r={lx[1]:.3f}, vy r={ly[1]:.3f} (alliance sign {grid.alliance_sign:+d}; "
        f"evidence {grid.alliance_evidence})",
    )

    # 6. The independent yaw reference measures the same physical quantity as the wheel
    # kinematics it replaces: same sign, same scale, high correlation. A sign or
    # units error in the new channel would be invisible in an RMSE improvement.
    gyro_raw = read_channels(path, {CH_GYRO_VEL})[CH_GYRO_VEL]
    m3 = grid.valid & np.isfinite(grid.real_omega_gyro) & (np.abs(grid.real_omega_gyro) > 0.5)
    r_g = float(np.corrcoef(grid.real_omega[m3], grid.real_omega_gyro[m3])[0, 1])
    slope = float(np.polyfit(grid.real_omega_gyro[m3], grid.real_omega[m3], 1)[0])
    ts = np.diff([t for t, _ in gyro_raw])
    add(
        # The band is wide on purpose: this catches a sign flip (r would go to -0.87) or a
        # units error (the two candidate scale errors are the 0.41309 lever and its
        # inverse, i.e. slope 0.41 or 2.42), not data quality. Genuine disagreement is
        # scrub, and it is reported as a number rather than gated.
        "independent yaw reference (Pigeon rate gyro) agrees with wheel kinematics",
        r_g > 0.80 and 0.8 < slope < 1.3,
        f"r={r_g:.4f}, wheel/gyro slope {slope:.4f} over {int(m3.sum())} moving ticks; "
        f"channel period median {np.median(ts) * 1000:.1f} ms over {len(gyro_raw)} records "
        f"(the reference is 10 Hz, so it carries its own floor)",
    )

    # 7. Independence of the translation references, stated rather than assumed:
    # Odometry/Position is SwerveDriveOdometry (the same encoders), Global/pose is the
    # off-robot localizer. Their disagreement bounds what a path-length gate can mean.
    win = int(round(2.0 * HZ))
    dp = _chords(grid.pose_x, grid.pose_y, win)
    dg = _chords(grid.gpose_x, grid.gpose_y, win)
    mm = np.isfinite(dp) & np.isfinite(dg) & (dp > 1.0)
    ratio = float(dg[mm].sum() / dp[mm].sum()) if mm.sum() > 5 else float("nan")
    checks.append(
        {
            "name": "reference: Global/pose vs Odometry/Position path length (informational)",
            "pass": True,
            "detail": f"Global/pose travels {ratio:.4f}x the odometry path over 2 s windows "
            f"(n={int(mm.sum())}). Odometry/Position is NOT encoder-independent "
            "(OdometrySubsystem.java:10,25,54 -> SwerveDriveOdometry); only Global/pose is. "
            "Any path-length gate must be at least this wide.",
        }
    )
    return checks


# ---------------------------------------------------------------------------- reporting


def git_revision(repo: Path) -> dict:
    def run(*args):
        return subprocess.run(
            ["git", "-C", str(repo), *args], capture_output=True, text=True
        ).stdout.strip()

    sha = run("rev-parse", "HEAD")
    dirty = bool(run("status", "--porcelain"))
    describe = f"{sha[:12] if sha else '?'}{'-dirty' if dirty else ''}"
    return {"sha": sha or None, "dirty": dirty, "describe": describe}


def _fmt(v, nd=3):
    return "  n/a" if v is None or not np.isfinite(v) else f"{v:.{nd}f}"


def print_report(doc: dict) -> None:
    print(f"replay {doc['log']}")
    print(
        f"  code {doc['git']['describe']}   omega-model {doc['omega_model']}   "
        f"alliance multi {doc['alliance_sign']:+d}"
    )
    print()
    print("SELF-CHECKS")
    for c in doc["self_checks"]:
        print(f"  [{'PASS' if c['pass'] else 'FAIL'}] {c['name']}")
        print(f"         {c['detail']}")
    print()
    kept = [s for s in doc["segments"] if s["metrics"]]
    print(
        f"SEGMENTS  {len(kept)} scored / {len(doc['segments'])} labelled 'drive'  "
        f"({doc['totals']['scored_seconds']:.1f}s scored)"
    )
    print(
        f"  {'#':>3} {'t0':>8} {'dur':>5} {'rmse vx':>8} {'rmse vy':>8} {'rmse |v|':>9} "
        f"{'rmse w':>8} {'|v| real':>8} {'|v| sim':>8} {'clip%':>10} {'trunc':>6}"
    )
    for s in kept:
        m = s["metrics"]
        clip = f"{m['clip_linear_frac'] * 100:.0f}/{m['clip_omega_frac'] * 100:.0f}"
        print(
            f"  {s['index']:>3} {s['t_start']:>8.2f} {m['duration_s']:>5.2f} "
            f"{_fmt(m['err']['vx']['rmse']):>8} {_fmt(m['err']['vy']['rmse']):>8} "
            f"{_fmt(m['err']['speed']['rmse']):>9} {_fmt(m['err']['omega']['rmse']):>8} "
            f"{_fmt(m['top_speed']['real']):>8} {_fmt(m['top_speed']['sim']):>8} "
            f"{clip:>10} {'yes' if s['sim_truncated_at'] is not None else '':>6}"
        )
    dropped = [s for s in doc["segments"] if not s["metrics"]]
    if dropped:
        reasons: dict[str, int] = {}
        for s in dropped:
            reasons[s["dropped"]] = reasons.get(s["dropped"], 0) + 1
        print("  dropped: " + ", ".join(f"{v}x {k}" for k, v in sorted(reasons.items())))
    print()
    p = doc["pooled"]
    print("POOLED (all scored ticks)")
    for k, unit in (("vx", "m/s"), ("vy", "m/s"), ("speed", "m/s"), ("omega", "rad/s")):
        e = p["err"][k]
        print(
            f"  {k:<6} rmse {_fmt(e['rmse']):>8} {unit:<5} max {_fmt(e['max_err']):>8} "
            f"bias {_fmt(e['bias']):>8}"
        )
    if "omega_gyro" in p["err"]:
        e = p["err"]["omega_gyro"]
        r = p["ref"]["wheel_minus_gyro"]
        print(
            f"  {'omega*':<6} rmse {_fmt(e['rmse']):>8} {'rad/s':<5} max {_fmt(e['max_err']):>8} "
            f"bias {_fmt(e['bias']):>8}   <- vs PIGEON GYRO (encoder-independent)"
        )
        print(
            f"         reference floor: logged wheel-kinematics omega vs the same gyro is "
            f"rmse {_fmt(r['rmse'])} rad/s (bias {_fmt(r['bias'])})"
        )
    if p.get("alpha"):
        a = p["alpha"]
        print(
            f"  yaw alpha p95 sim/gyro, differenced between raw gyro records (the estimator "
            f"max_alpha came from):  spin-up {_fmt(a['sim']['up_p95'], 2)}/"
            f"{_fmt(a['gyro']['up_p95'], 2)}   spin-down {_fmt(a['sim']['down_p95'], 2)}/"
            f"{_fmt(a['gyro']['down_p95'], 2)} rad/s^2 (n {a['gyro']['n']})"
        )
    print(
        f"  top speed   cmd {_fmt(p['top_speed']['cmd'])}  real {_fmt(p['top_speed']['real'])}  "
        f"sim {_fmt(p['top_speed']['sim'])} m/s"
    )
    print(
        f"  top |omega| cmd {_fmt(p['top_omega']['cmd'])}  real {_fmt(p['top_omega']['real'])}  "
        f"(gyro {_fmt(p['top_omega'].get('real_gyro'))})  sim {_fmt(p['top_omega']['sim'])} rad/s"
    )
    if p.get("azimuth_deg"):
        a = p["azimuth_deg"]
        per = "/".join(f"{v:.1f}" for v in a["rmse_per_module"])
        print(
            f"  module azimuth rmse mod180 {a['rmse_mod180']:.2f} deg vs Wheels/*/currentAngle "
            f"(n {a['n']}; field-frame {a['rmse_mod180_field']:.2f}, sim chassis-yaw error "
            f"{a['chassis_yaw_rmse']:.1f} deg rmse)"
        )
        print(
            f"         mod360 {a['rmse']:.2f} deg (FL/FR/RL/RR {per}) -- mod360 counts the "
            "optimizer's 180 deg/reverse-drive choice, which is not a physical difference"
        )
    if p.get("disp"):
        print("  path length sim/real over sliding windows (position channels, not differentiated)")
        for src, label in (("p", "Odometry/Position (wheel+gyro)"), ("g", "Global/pose (vision)")):
            row = "  ".join(
                f"{w}s {_fmt(p['disp'][f'{src}_{w}s']['ratio_sum']):>6} "
                f"(n {p['disp'][f'{src}_{w}s']['n']})"
                for w in ("0.5", "2")
                if f"{src}_{w}s" in p["disp"]
            )
            print(f"    {label:<32} {row}")
    if p.get("bus"):
        b = p["bus"]
        print(
            f"  bus voltage vs SystemStats/BatteryVoltage: rmse {_fmt(b['rmse'])} V  "
            f"bias {_fmt(b['bias'])}  min sim {_fmt(b['sim_min'])} / real {_fmt(b['real_min'])}"
        )
        cells = "  ".join(
            f"{k} {_fmt(v['sim'])}/{_fmt(v['real'])} (n {v['n']})"
            for k, v in b["phase"].items()
        )
        print(f"    median V by phase, sim/real:  {cells}")
        cells = "  ".join(f"{k} {_fmt(v['sim'])}/{_fmt(v['real'])}" for k, v in b["sag"].items())
        print(f"    SAG below own idle, sim/real: {cells}   <- state-of-charge free")
        print(
            "      read the phase medians above as the primary number: the real idle "
            "baseline is measured INSIDE drive spans, where the mechanisms are loaded, so\n"
            "      it sits below the log's true resting bus and understates every real sag "
            "by that offset. The sim has no accessory load, so its idle is exactly V_oc."
        )
    for who in ("real", "sim"):
        w = p[who]
        print(
            f"  {who:<4} lag vx {w['lag_vx_ms']:>5.0f} ms (r {w['lag_vx_r']:.3f})  "
            f"vy {w['lag_vy_ms']:>5.0f} ms (r {w['lag_vy_r']:.3f})  "
            f"omega {w['lag_omega_ms']:>5.0f} ms (r {w['lag_omega_r']:.3f})"
        )
        print(
            f"       accel p95 {_fmt(w['accel_p95_100ms'], 2)}/{_fmt(w['accel_p95_200ms'], 2)}  "
            f"decel p95 {_fmt(w['decel_p95_100ms'], 2)}/{_fmt(w['decel_p95_200ms'], 2)}  "
            "m/s^2 @100ms/200ms (over scored drive spans only, not the whole log)"
        )
        if w.get("accel_bins"):
            b = w["accel_bins"]
            for key, label in (("a", "accel"), ("d", "brake")):
                cells = "  ".join(
                    f"{lo:g}-{hi:g}: {_fmt(b[f'{key}{lo:g}_{hi:g}']['median'], 2)} "
                    f"(n {b[f'{key}{lo:g}_{hi:g}']['n']})"
                    for lo, hi in ACCEL_BINS
                )
                print(f"       {label} median by |v| bin, demand-gated LS(140ms):  {cells}")
    c = doc["totals"]
    print(
        f"  sim envelope clipped {c['clip_linear_frac'] * 100:.1f}% of ticks on |vx|,|vy| "
        f"(> {sim_max_vel()} m/s per axis) and {c['clip_omega_frac'] * 100:.1f}% on |omega| "
        f"(> {sim_max_omega():.4f} rad/s)"
    )


# --------------------------------------------------------------------------------- main


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("log", type=Path, help="raw .wpilog")
    ap.add_argument("--labels-dir", type=Path, default=_REPO / "Logs" / "labeled")
    ap.add_argument("--out-dir", type=Path, default=_REPO / "Logs" / "replay")
    ap.add_argument("--json-out", type=Path, default=None, help="override the JSON artifact path")
    ap.add_argument(
        "--include-brownout", action="store_true", help="keep drive spans overlapping a brownout"
    )
    ap.add_argument(
        "--allow-disabled", action="store_true", help="keep drive spans where the robot is disabled"
    )
    ap.add_argument(
        "--min-duration", type=float, default=0.5, help="drop drive spans shorter than this (s)"
    )
    ap.add_argument("--max-segments", type=int, default=None)
    ap.add_argument(
        "--omega-model",
        choices=("effective", "code"),
        default="effective",
        help="'effective' converts the robot code's omega (a wheel surface speed with an "
        "inverted sign) into the yaw rate hardware actually executes; 'code' feeds the "
        "literal ChassisSpeeds.omega",
    )
    ap.add_argument(
        "--drive-model",
        choices=("chassis", "module"),
        default=None,
        help="override RobotParams.drive_model for this run (A/B the module azimuth model "
        "against the holonomic tracker without editing the config)",
    )
    ap.add_argument(
        "--rp",
        action="append",
        default=[],
        metavar="NAME=VALUE",
        help="override one numeric RobotParams field for this run (repeatable), e.g. "
        "--rp drive_efficiency=0.8 --rp moi=6.5",
    )
    ap.add_argument(
        "--dr",
        type=int,
        default=None,
        metavar="SEED",
        help="run with domain randomization enabled at this seed. Sweep it to measure how "
        "much of the sim-to-real gap the randomization ranges span (coverage, not fidelity)",
    )
    ap.add_argument("--self-check", action="store_true", help="run the self-checks and stop")
    args = ap.parse_args(argv)

    if args.drive_model is not None:
        globals()["DRIVE_MODEL_OVERRIDE"] = args.drive_model
    for item in args.rp:
        name, _, value = item.partition("=")
        RP_OVERRIDES[name] = float(value)
    if args.dr is not None:
        globals()["DR_SEED"] = args.dr

    stem = args.log.stem
    labels = load_labels(stem, args.labels_dir)
    grid = build_grid(args.log, float(labels["t0"]), float(labels["t1"]), args.omega_model)

    checks = self_checks(args.log, grid, labels, stem)

    segments = select_segments(
        labels,
        grid,
        exclude_brownout=not args.include_brownout,
        min_duration=args.min_duration,
        require_enabled=not args.allow_disabled,
    )
    keep = [s for s in segments if s.dropped is None]
    if args.max_segments is not None:
        for s in keep[args.max_segments :]:
            s.dropped = "beyond --max-segments"
        keep = keep[: args.max_segments]

    keys = (
        "cvx", "cvy", "cw", "rvx", "rvy", "rw", "rwg", "rwh", "swh",
        "svx", "svy", "sw", "rbus", "sbus",
    )
    pool: dict[str, list[np.ndarray]] = {k: [] for k in keys}
    az_pool: list[tuple[np.ndarray, np.ndarray]] = []
    disp_parts: dict[str, list[dict]] = {}
    alpha_parts: dict[str, tuple[list, list]] = {}
    if not args.self_check:
        for seg in keep:
            sl = slice(seg.i0, seg.i1)
            cvx, cvy, cw = grid.cmd_vx[sl], grid.cmd_vy[sl], grid.cmd_omega[sl]
            sim, trunc, (rot, pose) = run_sim_window(cvx, cvy, cw, float(grid.yaw[seg.i0]))
            n = len(sim["vx"])
            seg.sim_truncated_at = trunc
            seg.frame_rotation_rad = float(math.atan2(rot[1], rot[0]))
            seg.start_pose = tuple(float(v) for v in pose)
            cmd = {"vx": cvx[:n], "vy": cvy[:n], "omega": cw[:n]}
            real = {
                "vx": grid.real_vx[sl][:n],
                "vy": grid.real_vy[sl][:n],
                "omega": grid.real_omega[sl][:n],
                "omega_gyro": grid.real_omega_gyro[sl][:n],
                # Sample instants relative to this window, so the sim can be held through
                # the same 10 Hz sampler the reference went through.
                "gyro_hold": np.clip(grid.gyro_tick[sl][:n] - seg.i0, 0, n - 1),
                "px": grid.pose_x[sl][:n],
                "py": grid.pose_y[sl][:n],
                "gx": grid.gpose_x[sl][:n],
                "gy": grid.gpose_y[sl][:n],
            }
            seg.metrics = score(cmd, real, sim)
            for key, part in seg.metrics.get("disp", {}).items():
                disp_parts.setdefault(key, []).append(part)
            for who, om in (("gyro", real["omega_gyro"]), ("sim", sim["omega"])):
                up, dn = alpha_records(om, real["gyro_hold"])
                alpha_parts.setdefault(who, ([], []))[0].append(up)
                alpha_parts[who][1].append(dn)
            for key, arr in (
                ("cvx", cmd["vx"]), ("cvy", cmd["vy"]), ("cw", cmd["omega"]),
                ("rvx", real["vx"]), ("rvy", real["vy"]), ("rw", real["omega"]),
                ("rwg", real["omega_gyro"]),
                ("rwh", real["omega"][real["gyro_hold"]]),
                ("swh", sim["omega"][real["gyro_hold"]]),
                ("svx", sim["vx"]), ("svy", sim["vy"]), ("sw", sim["omega"]),
                ("rbus", grid.battery[sl][:n]), ("sbus", sim["vbus"]),
            ):
                pool[key].append(arr)
            az_pool.append((sim["az"], grid.azimuth[sl][:n], sim["yaw"], grid.yaw[sl][:n]))

    if pool["cvx"]:
        # NaN spacers wider than any lag shift or LS window keep the pooled cross-correlation
        # and sliding-LS estimates from pairing samples across a segment boundary.
        gap = np.full(31, np.nan)
        cat = {
            k: np.concatenate([a for arr in v for a in (arr, gap)][:-1]) for k, v in pool.items()
        }
        pooled = score(
            {"vx": cat["cvx"], "vy": cat["cvy"], "omega": cat["cw"]},
            {"vx": cat["rvx"], "vy": cat["rvy"], "omega": cat["rw"]},
            {"vx": cat["svx"], "vy": cat["svy"], "omega": cat["sw"]},
        )
        # The gyro-referenced rows are pooled from the already-held traces, so the hold
        # indices (which are per-window) never have to survive concatenation.
        pooled["err"]["omega_gyro"] = _err_stats(cat["swh"], cat["rwg"])
        pooled["ref"] = {"wheel_minus_gyro": _err_stats(cat["rwh"], cat["rwg"])}
        pooled["top_omega"]["real_gyro"] = float(np.nanmax(np.abs(cat["rwg"])))
        pooled["alpha"] = {}
        for who, (ups, dns) in alpha_parts.items():
            up, dn = np.concatenate(ups), np.concatenate(dns)
            pooled["alpha"][who] = {
                "up_p95": _p95(up),
                "down_p95": _p95(dn),
                "n": int(up.size + dn.size),
            }
        pooled["disp"] = {k: merge_displacement(v) for k, v in disp_parts.items()}
        pooled["bus"] = bus_stats(
            cat["sbus"], cat["rbus"], bus_phases(cat["rvx"], cat["rvy"])
        )
        if az_pool:
            wrap = lambda a: (a + np.pi) % (2 * np.pi) - np.pi  # noqa: E731
            sa = np.concatenate([a for a, _, _, _ in az_pool])
            ra = np.concatenate([b for _, b, _, _ in az_pool])
            dyaw = np.concatenate([wrap(sy - ry) for _, _, sy, ry in az_pool])
            d = np.rad2deg(np.abs(wrap(sa - ra)))
            # The sim's chassis yaw drifts from the real one, and a module that is tracking
            # the SAME field-relative command from a chassis that is yawed differently must
            # sit at a different chassis-relative angle -- by exactly the yaw error. Adding
            # it back scores the module heading in the FIELD frame, which is the part the
            # steer model is actually responsible for.
            df = np.rad2deg(np.abs(wrap(sa - ra + dyaw[:, None])))
            # A module at theta and one at theta+180 with the drive reversed are the SAME
            # physical state and produce the same force, and optimizeVector picks between
            # them from the instantaneous measured angle -- so sim and log can sit a
            # persistent 180 deg apart while behaving identically. Folding to [0, 90] is
            # the error that means something.
            d180 = np.rad2deg(np.abs(wrap(2.0 * (sa - ra)) / 2.0))
            d180f = np.rad2deg(np.abs(wrap(2.0 * (sa - ra + dyaw[:, None])) / 2.0))
            ok = np.isfinite(d)
            pooled["azimuth_deg"] = {
                "rmse_per_module": [
                    float(np.sqrt(np.nanmean(d[:, k] ** 2))) if ok[:, k].any() else float("nan")
                    for k in range(4)
                ],
                "rmse": float(np.sqrt(np.nanmean(d**2))) if ok.any() else float("nan"),
                "rmse_field_frame": float(np.sqrt(np.nanmean(df**2))) if ok.any() else float("nan"),
                "rmse_mod180": float(np.sqrt(np.nanmean(d180**2))) if ok.any() else float("nan"),
                "rmse_mod180_field": (
                    float(np.sqrt(np.nanmean(d180f**2))) if ok.any() else float("nan")
                ),
                "chassis_yaw_rmse": float(np.sqrt(np.nanmean(np.rad2deg(dyaw) ** 2))),
                "n": int(ok[:, 0].sum()),
            }
        n_real = sum(len(a) for a in pool["cvx"])
        scored_s = float(n_real * DT)
        pooled["n"], pooled["duration_s"] = n_real, scored_s
        clip_lin, clip_om = pooled["clip_linear_frac"], pooled["clip_omega_frac"]
    else:
        pooled, clip_lin, clip_om, scored_s = {}, float("nan"), float("nan"), 0.0

    doc = {
        "tool": "scripts/sim/replay.py",
        "generated_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "log": str(args.log),
        "log_stem": stem,
        "git": git_revision(_REPO),
        "hz": HZ,
        "omega_model": args.omega_model,
        "module_lever_m": MODULE_LEVER,
        "alliance_sign": grid.alliance_sign,
        "alliance_evidence": grid.alliance_evidence,
        "safe_box": SAFE_BOX,
        "options": {
            "exclude_brownout": not args.include_brownout,
            "require_enabled": not args.allow_disabled,
            "min_duration_s": args.min_duration,
            "max_segments": args.max_segments,
            "drive_model": DRIVE_MODEL_OVERRIDE,
            "rp_overrides": dict(RP_OVERRIDES),
        },
        "self_checks": checks,
        "segments": [
            {
                "index": s.index,
                "t_start": s.t_start,
                "t_end": s.t_end,
                "note": s.note,
                "dropped": s.dropped,
                "sim_truncated_at": s.sim_truncated_at,
                "frame_rotation_rad": s.frame_rotation_rad,
                "start_pose": list(s.start_pose),
                "metrics": s.metrics,
            }
            for s in segments
        ],
        "pooled": pooled,
        "totals": {
            "scored_seconds": scored_s,
            "clip_linear_frac": clip_lin,
            "clip_omega_frac": clip_om,
        },
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = args.json_out or (
        args.out_dir / f"{stem}_{doc['generated_utc'].replace(':', '').replace('-', '')}.json"
    )
    out.write_text(json.dumps(doc, indent=2, default=float))

    if args.self_check:
        print(f"replay self-check {args.log}")
        for c in checks:
            print(f"  [{'PASS' if c['pass'] else 'FAIL'}] {c['name']}")
            print(f"         {c['detail']}")
    else:
        print_report(doc)
    print(f"\nwrote {out}")
    return 0 if all(c["pass"] for c in checks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
