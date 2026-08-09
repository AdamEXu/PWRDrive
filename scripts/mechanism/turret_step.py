"""Turret closed-loop identification from the August NT logs.

The turret has no motion profile (SparkClosedLoopController kPosition, P=6/D=2, wrapping
on [0,1) rotations), so the loop is identified from its error decay: after a step in
DesiredWrappedOutputRot the wrapped error should fall exponentially with time constant tau
until the SPARK's 100 A smart-current limit clips the duty, above which the turret is
slew-rate limited instead.

Usage: uv run python scripts/mechanism/turret_step.py <log.wpilog> [...]
"""

from __future__ import annotations

import sys

import numpy as np

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from load_nt import hold, load  # noqa: E402

P = "NT:/AdvantageKit/RealOutputs/Turret/"
CH = [P + c for c in ["PositionRot", "DesiredWrappedOutputRot", "AppliedOutput",
                      "AppliedOutputWant", "YawRateRadPerSec", "TimeTillGoal"]]
DT = 0.02
GATE_DEG = 20.0 / 1000.0 * (4.0 / (2 * np.pi)) * 360.0  # kTurretOffByMs against kTurretMaxVelocity


def wrap(x):
    return x - np.floor(x + 0.5)


def steps(path, min_step=8.0):
    s = load(path, CH)
    tp = s[P + "PositionRot"][0]
    g = np.arange(tp[0], tp[-1], DT)
    pos = hold(*s[P + "PositionRot"], g)
    des = hold(*s[P + "DesiredWrappedOutputRot"], g)
    yaw = hold(*s[P + "YawRateRadPerSec"], g) * 180 / np.pi
    err = wrap(des - pos) * 360.0
    dsp = np.abs(wrap(np.diff(des, prepend=des[0]))) * 360.0

    out = []
    i = 5
    while i < len(g) - 100:
        if dsp[i] < min_step or abs(err[i]) < min_step:
            i += 1
            continue
        e0 = err[i]
        seg = err[i:i + 60] * np.sign(e0)
        # exponential fit on the decay while error keeps the same sign and is shrinking
        k = 1
        while k < len(seg) and seg[k] > 0.12 * abs(e0) and seg[k] < seg[k - 1] * 1.3:
            k += 1
        if k >= 6:
            tt = np.arange(k) * DT
            y = np.log(np.clip(seg[:k], 1e-3, None))
            sl = np.polyfit(tt, y, 1)[0]
            tau = -1.0 / sl if sl < 0 else np.nan
            t_settle = np.nan
            for j in range(i, min(len(g), i + 150)):
                if abs(err[j]) <= GATE_DEG:
                    t_settle = (j - i) * DT
                    break
            out.append(dict(t=g[i], e0=abs(e0), tau=tau, t_settle=t_settle,
                            peak_rate=np.abs(np.diff(seg[:k])).max() / DT,
                            yaw=abs(yaw[i]) if np.isfinite(yaw[i]) else np.nan))
        i += 25
    return out, g, err, yaw


def _st(name, a, u=""):
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    if not len(a):
        return
    print(f"    {name:16s} n={len(a):4d} p10={np.percentile(a,10):8.3f} p50={np.median(a):8.3f} "
          f"p90={np.percentile(a,90):8.3f} {u}")


if __name__ == "__main__":
    print(f"aim gate: |err| <= {GATE_DEG:.3f} deg  (TimeTillGoal <= kTurretOffByMs = 20 ms)")
    allsteps = []
    for path in sys.argv[1:]:
        ev, g, err, yaw = steps(path)
        allsteps += ev
        print(f"\n{path.split('/')[-1]}: {len(ev)} steps >= 8 deg")
        for k, u in [("e0", "deg"), ("tau", "s"), ("t_settle", "s"), ("peak_rate", "deg/s")]:
            _st(k, [e[k] for e in ev], u)
        for lo, hi in [(8, 15), (15, 30), (30, 60), (60, 180)]:
            sel = [e for e in ev if lo <= e["e0"] < hi]
            if len(sel) >= 5:
                tau = np.array([e["tau"] for e in sel], float)
                ts_ = np.array([e["t_settle"] for e in sel], float)
                print(f"      step {lo:3d}-{hi:3d} deg: n={len(sel):3d} tau p50={np.nanmedian(tau):.3f}s "
                      f"settle-to-gate p50={np.nanmedian(ts_):.3f}s p90={np.nanpercentile(ts_,90):.3f}s")
        # gate-open probability vs chassis yaw
        m = np.isfinite(err) & np.isfinite(yaw)
        print("      P(aim gate open) by |chassis yaw|:")
        for lo, hi in [(0, 30), (30, 90), (90, 180), (180, 300), (300, 420), (420, 520)]:
            sel = m & (np.abs(yaw) >= lo) & (np.abs(yaw) < hi)
            if sel.sum() > 30:
                print(f"        |yaw| {lo:4d}-{hi:4d} deg/s ({lo*np.pi/180:4.1f}-{hi*np.pi/180:4.1f} rad/s): "
                      f"n={sel.sum():6d}  P={np.mean(np.abs(err[sel]) <= GATE_DEG):.3f}  "
                      f"|err| p50={np.median(np.abs(err[sel])):6.2f} p90={np.percentile(np.abs(err[sel]),90):6.2f} deg")
