"""Second-pass detail on the regimes ``regime_audit.py`` flags as thin.

Reconstructs the commanded ChassisSpeeds from the four logged module commands (the robot
never logs its own drive input), then measures how the commands sit against the software
caps, the battery SOC envelope, real shooting windows, and trench transits.

Usage::

    uv run python scripts/mechanism/regime_deepdive.py <file.wpilog> [...]
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from regime_audit import GRID_HZ, MODULES, ZOH, _stats, load  # noqa: E402

# kDriveBaseWidth/2 per corner; module radius 0.41309 m => half-width 0.29210 m.
HALF = 0.41309 / math.sqrt(2)
XY = {7: (+HALF, +HALF), 9: (-HALF, +HALF), 11: (-HALF, -HALF), 13: (+HALF, -HALF)}
CAP_V = 3.5          # SwerveConstants.kRobotMaxSpeed (per axis, no desaturation)
CAP_W = math.pi      # SwerveConstants.kRobotMaxTurnSpeed
TRENCH_X = (4.6256, 11.9154)
TRENCH_HALF_X = 1.1938 / 2
TRENCH_ARMS = ((0.7504, 1.6661), (7.3873, 1.8034))


def forward_kinematics(mods: dict[int, tuple[float, float]]) -> tuple[float, float, float]:
    """Least-squares chassis (vx, vy, omega) from per-module (speed, angle_deg)."""
    sxx = sxy = sw = 0.0
    vx = vy = 0.0
    num = den = 0.0
    for m, (s, a) in mods.items():
        th = math.radians(a)
        mvx, mvy = s * math.cos(th), s * math.sin(th)
        vx += mvx
        vy += mvy
        x, y = XY[m]
        num += -y * mvx + x * mvy
        den += x * x + y * y
    n = len(mods)
    _ = (sxx, sxy, sw)
    return vx / n, vy / n, (num / den if den else 0.0)


def deep(path: Path) -> None:
    P = "NT:/AdvantageKit/RealOutputs/"
    wanted = {
        "NT:/AdvantageKit/DriverStation/Enabled",
        "NT:/AdvantageKit/SystemStats/BatteryVoltage",
        f"{P}Odometry/Velocity",
        f"{P}Odometry/Position",
        f"{P}IntakeSubsystem/WristPosition",
        f"{P}Turret/DistanceToTarget",
        f"{P}MatchStatus/isShooting",
        f"{P}Shooter/VelocityRPM",
    }
    for m in MODULES:
        wanted |= {f"{P}Wheels/{m}/requestedMps", f"{P}Wheels/{m}/requestedAngle",
                   f"{P}Wheels/{m}/currentSpeed", f"{P}Wheels/{m}/currentAngle"}
    ch = {k: ZOH(v) for k, v in load(path, wanted).items()}
    g = lambda k: ch.get(k, ZOH([]))  # noqa: E731

    print(f"\n{'='*90}\n{path.name}\n{'='*90}")
    span = g(f"{P}Wheels/7/requestedMps").span
    grid = [span[0] + i / GRID_HZ for i in range(int((span[1] - span[0]) * GRID_HZ))]
    vel, pose, batV = g(f"{P}Odometry/Velocity"), g(f"{P}Odometry/Position"), \
        g("NT:/AdvantageKit/SystemStats/BatteryVoltage")

    cmd, meas = [], []
    for t in grid:
        rq = {m: (g(f"{P}Wheels/{m}/requestedMps").at(t),
                  g(f"{P}Wheels/{m}/requestedAngle").at(t)) for m in MODULES}
        cu = {m: (g(f"{P}Wheels/{m}/currentSpeed").at(t),
                  g(f"{P}Wheels/{m}/currentAngle").at(t)) for m in MODULES}
        if any(v is None for p in rq.values() for v in p):
            continue
        cmd.append((t,) + forward_kinematics(rq))
        if not any(v is None for p in cu.values() for v in p):
            meas.append((t,) + forward_kinematics(cu))

    print(f"\n--- COMMANDED CHASSIS SPEEDS (reconstructed, n={len(cmd)}) ---")
    print(f"  caps in robot code: |vx|,|vy| <= {CAP_V} m/s each, |w| <= {CAP_W:.3f} rad/s")
    print(f"  |v_cmd|   {_stats([math.hypot(c[1], c[2]) for c in cmd])}")
    print(f"  |vx_cmd|  {_stats([abs(c[1]) for c in cmd])}")
    print(f"  |vy_cmd|  {_stats([abs(c[2]) for c in cmd])}")
    print(f"  |w_cmd|   {_stats([abs(c[3]) for c in cmd])}")
    for thr, lab in ((CAP_V * 0.98, "vx or vy at cap 3.5"), (4.5, "|v_cmd| > 4.5"),
                     (5.0, "|v_cmd| > 5.0")):
        if "cap" in lab:
            k = sum(1 for c in cmd if abs(c[1]) > thr or abs(c[2]) > thr)
        else:
            k = sum(1 for c in cmd if math.hypot(c[1], c[2]) > thr)
        print(f"  {lab}: {k} samples ({k/GRID_HZ:.2f}s)")
    k = sum(1 for c in cmd if abs(c[3]) > CAP_W * 0.98)
    print(f"  |w_cmd| at cap pi: {k} samples ({k/GRID_HZ:.2f}s)")
    k = sum(1 for c in cmd if abs(c[3]) > CAP_W * 1.05)
    print(f"  |w_cmd| ABOVE cap: {k} samples (should be 0 if teleop is the only driver)")
    both = sum(1 for c in cmd if math.hypot(c[1], c[2]) > 2.0 and abs(c[3]) > 1.5)
    print(f"  commanded translate>2 m/s AND rotate>1.5 rad/s: {both} ({both/GRID_HZ:.2f}s)")
    both = sum(1 for c in cmd if math.hypot(c[1], c[2]) > 3.0 and abs(c[3]) > 2.0)
    print(f"  commanded translate>3 m/s AND rotate>2.0 rad/s: {both} ({both/GRID_HZ:.2f}s)")

    if meas:
        print(f"\n  measured |w| from module FK: "
              f"{_stats([abs(m[3]) for m in meas])}")
        print(f"  measured |v| from module FK: "
              f"{_stats([math.hypot(m[1], m[2]) for m in meas])}")
        odo = [abs((vel.at(t) or [0, 0, 0])[2]) for t in grid[::5]]
        print(f"  Odometry/Velocity |w| for comparison: {_stats(odo)}")

    print("\n--- BATTERY SOC ENVELOPE (30 s max voltage = open-circuit proxy) ---")
    if batV.t:
        b0 = batV.t[0]
        buckets: dict[int, list[float]] = {}
        for t, v in zip(batV.t, batV.v):
            buckets.setdefault(int((t - b0) // 30), []).append(v)
        line = "  " + " ".join(f"{max(vs):.2f}" for _, vs in sorted(buckets.items()))
        print(f"  per-30s max V: {line}")
        peaks = [max(vs) for _, vs in sorted(buckets.items())]
        print(f"  envelope range {min(peaks):.2f}..{max(peaks):.2f} V "
              f"(a full pack rests ~12.6-13.0 V)")

    print("\n--- SHOOTING WINDOWS ---")
    sh = g(f"{P}MatchStatus/isShooting")
    dist = g(f"{P}Turret/DistanceToTarget")
    wins, start = [], None
    for t, v in zip(sh.t, sh.v):
        if v and start is None:
            start = t
        elif not v and start is not None:
            wins.append((start, t))
            start = None
    print(f"  isShooting true-windows: {len(wins)}, total "
          f"{sum(b-a for a, b in wins):.2f}s, longest "
          f"{max((b-a for a, b in wins), default=0):.2f}s")
    ds, vs_ = [], []
    for a, b in wins:
        d = dist.at((a + b) / 2)
        v = vel.at((a + b) / 2)
        if d:
            ds.append(d)
        if v:
            vs_.append(math.hypot(v[0], v[1]))
    print(f"  distance-to-target at shot: {_stats(ds)}")
    print(f"  chassis speed at shot:      {_stats(vs_)}")
    if ds:
        for lo in (0, 2, 3, 4, 5, 6):
            k = sum(1 for d in ds if lo <= d < lo + 1)
            print(f"    shots with d in [{lo},{lo+1}) m: {k}")
    if vs_:
        for thr in (0.25, 0.5, 1.0, 2.0):
            print(f"    shots with chassis speed > {thr} m/s: "
                  f"{sum(1 for s in vs_ if s > thr)}/{len(vs_)}")

    print("\n--- TRENCH TRANSITS ---")
    wr = g(f"{P}IntakeSubsystem/WristPosition")
    unwrap = lambda v: v - 1.0 if v > 0.5 else v  # noqa: E731
    inside, prev_in, transits = 0, False, 0
    wrist_in = []
    ptimes = pose.t
    for t, p in zip(ptimes, pose.v):
        x, y = p[0], p[1]
        hit = any(abs(x - tx) <= TRENCH_HALF_X and abs(y - ty) <= sy / 2
                  for tx in TRENCH_X for ty, sy in TRENCH_ARMS)
        if hit:
            inside += 1
            w = wr.at(t)
            if w is not None:
                wrist_in.append(unwrap(w))
            if not prev_in:
                transits += 1
        prev_in = hit
    print(f"  pose records inside a trench footprint: {inside} / {len(ptimes)}")
    print(f"  distinct entries into a trench footprint: {transits}")
    if wrist_in:
        print(f"  wrist (unwrapped) while inside: {_stats(wrist_in)}")
        raised = sum(1 for u in wrist_in if u > 0.22)
        print(f"    records with wrist above MID (would hit ceiling): {raised}")
    # how much of the field was even visited
    xs = [p[0] for p in pose.v]
    ys = [p[1] for p in pose.v]
    print(f"  pose bbox x {min(xs):.2f}..{max(xs):.2f}  y {min(ys):.2f}..{max(ys):.2f} "
          f"(field is 16.54 x 8.07)")
    frac = (max(xs) - min(xs)) * (max(ys) - min(ys)) / (16.541 * 8.069)
    print(f"  bounding box covers {100*frac:.1f}% of field area")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("paths", nargs="+", type=Path)
    for p in ap.parse_args().paths:
        deep(p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
