"""Measure the real map from commanded ChassisSpeeds.omega to actual chassis yaw rate.

`org.pwrup.SwerveDrive.drive0` scales each wheel's normal vector to modulo `omega` instead
of `omega * r`, so the value handed to ChassisSpeeds is consumed as a module tangential
speed in m/s. That predicts an effective gain of 1/r = 1/0.41309 = 2.4208 rad/s per unit
commanded, and `Wheel.normal = (y, -x)` (the negative of the CCW tangent) predicts the sign
is inverted too. Both are checked here against the joystick axis that produced the command.

Usage: uv run python scripts/mechanism/yaw_command_map.py <wpilog> [<wpilog> ...]
"""

from __future__ import annotations

import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "logs"))
from wpilog import parse_start, read_records  # noqa: E402

ROT_AXIS = 2  # FlightStick.AxisEnum.JOYSTICKROTATION
ROT_DEADBAND = 0.05  # ControllerConstants.kRotDeadband
MAX_TURN = np.pi  # SwerveConstants.kRobotMaxTurnSpeed
MODULE_RADIUS = 0.5842 / 2 * np.sqrt(2)

LEFT_STICK = "NT:/AdvantageKit/DriverStation/Joystick2/AxisValues"
FK_VEL = "NT:/AdvantageKit/RealOutputs/SwerveSubsystem/swerve/velocity"
ODOM_VEL = "NT:/AdvantageKit/RealOutputs/Odometry/Velocity"
ENABLED = "NT:/AdvantageKit/DriverStation/Enabled"


def _load(path: str) -> dict[str, tuple[np.ndarray, list]]:
    wanted = {LEFT_STICK, FK_VEL, ODOM_VEL, ENABLED}
    ids: dict[int, tuple[str, str]] = {}
    out: dict[str, list[tuple[float, object]]] = {n: [] for n in wanted}
    for rec in read_records(path):
        if rec.is_control:
            st = parse_start(rec.data)
            if st and st.name in wanted:
                ids[st.entry_id] = (st.name, st.type)
            continue
        hit = ids.get(rec.entry_id)
        if hit is None:
            continue
        name, typ = hit
        d = rec.data
        if typ == "float[]":
            n = len(d) // 4
            val = list(struct.unpack(f"<{n}f", d[: n * 4]))
        elif typ.startswith("struct:ChassisSpeeds"):
            val = list(struct.unpack("<3d", d[:24]))
        elif typ == "boolean":
            val = bool(d[0]) if d else False
        else:
            continue
        out[name].append((rec.timestamp_us * 1e-6, val))
    res = {}
    for name, pts in out.items():
        pts.sort(key=lambda p: p[0])
        res[name] = (np.array([p[0] for p in pts]), [p[1] for p in pts])
    return res


def _hold_idx(t_src: np.ndarray, t_q: np.ndarray) -> np.ndarray:
    return np.searchsorted(t_src, t_q, side="right") - 1


def _deadband(v: float) -> float:
    """LocalMath.deadband(input, kRotDeadband, kRotMinValue=0) — rescales, not just clips."""
    if abs(v) < ROT_DEADBAND:
        return 0.0
    m = 1.0 / (1.0 - ROT_DEADBAND)
    return m * (v - ROT_DEADBAND) if v > 0 else m * (v + ROT_DEADBAND)


def analyse(path: str) -> None:
    s = _load(path)
    t_stick, v_stick = s[LEFT_STICK]
    if len(t_stick) == 0:
        print(f"{Path(path).name}: no left-stick axis records")
        return
    raw_r = np.array([v[ROT_AXIS] if len(v) > ROT_AXIS else 0.0 for v in v_stick])

    t_en, v_en = s[ENABLED]
    print(f"\n=== {Path(path).name} ===")
    print(f"left-stick records {len(t_stick)}, rawR range [{raw_r.min():.3f}, {raw_r.max():.3f}]")

    for label, key in (("module-FK", FK_VEL), ("odometry", ODOM_VEL)):
        t_v, v_v = s[key]
        if len(t_v) == 0:
            continue
        omega_meas = np.array([v[2] for v in v_v])

        i_stick = _hold_idx(t_stick, t_v)
        i_en = _hold_idx(t_en, t_v) if len(t_en) else np.zeros(len(t_v), dtype=int)
        ok = i_stick >= 0
        if len(t_en):
            enabled = np.array([v_en[max(i, 0)] for i in i_en], dtype=bool)
            ok &= enabled
        r_at = np.where(ok, raw_r[np.clip(i_stick, 0, None)], 0.0)
        r_db = np.array([_deadband(x) for x in r_at])

        # Only fit where the stick is actually deflected; the mass of zeros otherwise
        # dominates and hides the sign.
        m = ok & (np.abs(r_db) > 0.15) & np.isfinite(omega_meas)
        if m.sum() < 50:
            print(f"  {label}: only {m.sum()} deflected samples, skipping")
            continue
        # Yaw lags the command by ~tau, so a fit over every deflected sample is biased
        # toward zero. Settled = the stick has held this value for >=0.4 s.
        held_since = t_stick[np.clip(i_stick, 0, None)]
        settled = m & ((t_v - held_since) > 0.4)
        for tag, sel in (("all", m), ("settled", settled)):
            if sel.sum() < 20:
                print(f"  {label} [{tag}]: only {sel.sum()} samples, skipping")
                continue
            slope = float(np.sum(r_db[sel] * omega_meas[sel]) / np.sum(r_db[sel] ** 2))
            corr = float(np.corrcoef(r_db[sel], omega_meas[sel])[0, 1])
            agree = float(np.mean(np.sign(omega_meas[sel]) == np.sign(r_db[sel])))
            print(
                f"  {label} [{tag:>7}]: n={sel.sum():5d}  slope={slope:+7.3f} rad/s per "
                f"unit stick  corr={corr:+.3f}  sign-agreement={agree:.3f}"
            )
        print(
            f"           nominal (documented)  = {MAX_TURN:+.3f}   "
            f"drive0-magnitude-bug = {MAX_TURN / MODULE_RADIUS:+.3f}   "
            f"drive0-with-sign-flip = {-MAX_TURN / MODULE_RADIUS:+.3f}"
        )


if __name__ == "__main__":
    for p in sys.argv[1:]:
        analyse(p)
