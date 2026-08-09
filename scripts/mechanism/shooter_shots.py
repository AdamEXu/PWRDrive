"""Detect ball-through-flywheel events in a wpilog and measure the RPM dip and recovery.

A shot is identified by the flywheel velocity dropping below its setpoint faster than the
closed loop ever drives it on its own: the SPARK velocity loop only ever *raises* speed, so
a sustained negative (vel - setpoint) with a simultaneous rise in applied output is a load,
not a tracking artefact. Setpoint step-ups and brownouts are rejected separately because
both also produce a negative error.

Usage: uv run python scripts/mechanism/shooter_shots.py <log.wpilog> [--dump N]
"""

from __future__ import annotations

import sys

import numpy as np

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from load_nt import hold, load  # noqa: E402

P = "NT:/AdvantageKit/RealOutputs/"
CH = [P + c for c in [
    "Shooter/RequestedVelocityRPM", "Shooter/VelocityRPM", "Shooter/LeaderVelocityRPM",
    "Shooter/FollowerVelocityRPM", "Shooter/LeaderAppliedOutput", "Shooter/FollowerAppliedOutput",
    "Shooter/IsSpunUp", "MatchStatus/isShooting", "Turret/BusVoltage",
]]
DT = 0.02
SPUNUP_TOL = 60.0  # kShooterVelocityTolerance = 1 rot/s


def detect(path: str, err_on: float = -40.0):
    s = load(path, CH)
    tv = s[P + "Shooter/VelocityRPM"][0]
    g = np.arange(tv[0], tv[-1], DT)
    R = {k.split("/")[-1]: hold(*s[k], g) for k in CH}
    req, vel = R["RequestedVelocityRPM"], R["VelocityRPM"]
    ao, vb = R["LeaderAppliedOutput"], R["BusVoltage"]
    err = vel - req
    live = req > 1000

    onsets = np.where(live & (err < err_on) & (np.roll(err, 1) >= err_on))[0]
    events = []
    last_end = -99
    for i0 in onsets:
        if i0 <= last_end:
            continue
        w = slice(i0, min(len(g), i0 + 40))
        imin = i0 + int(np.argmin(err[w]))
        depth = -err[imin]
        if depth < 80:
            continue
        pre = int(max(0, i0 - 6))
        # reject setpoint step-ups and brownout-driven sag
        if req[min(len(req) - 1, imin + 6)] - req[pre] > 100:
            continue
        if vb[i0:imin + 1].min() < 8.0:
            continue
        if ao[imin] - ao[pre] < 0.05:      # loop must be fighting, not coasting
            continue
        rec60 = rec10 = np.nan
        for k in range(imin, min(len(g), imin + 200)):
            if np.isnan(rec60) and abs(err[k]) <= SPUNUP_TOL:
                rec60 = (k - i0) * DT
            if abs(err[k]) <= 10:
                rec10 = (k - i0) * DT
                break
        last_end = imin + 10
        events.append(dict(
            t=g[i0], sp=req[i0], pre_rpm=vel[pre], depth=depth, drop=vel[pre] - vel[imin],
            t_min=(imin - i0) * DT, t_rec60=rec60, t_rec10=rec10,
            ao_pre=ao[pre], ao_peak=ao[i0:imin + 1].max(),
            vb_pre=vb[pre], vb_min=vb[i0:imin + 1].min(),
        ))
    return g, R, events


def spunup_reacq(path: str, events: list[dict]):
    """Time from dip onset until IsSpunUp goes true again (the gate on the next shot)."""
    s = load(path, [P + "Shooter/IsSpunUp"])
    t, v = s[P + "Shooter/IsSpunUp"]
    out = []
    for e in events:
        j = np.searchsorted(t, e["t"])
        k = j
        while k < len(t) and v[k] < 0.5:
            k += 1
        if k < len(t) and k > j - 1:
            fall = t[j - 1] if j > 0 and v[j - 1] < 0.5 else (t[j] if j < len(t) else np.nan)
            out.append(t[k] - e["t"])
    return np.array(out)


def _stats(name, c, unit=""):
    c = np.asarray(c, float)
    c = c[np.isfinite(c)]
    if not len(c):
        return
    print(f"    {name:26s} n={len(c):3d}  p10={np.percentile(c,10):8.3f} p50={np.median(c):8.3f} "
          f"p90={np.percentile(c,90):8.3f}  min={c.min():8.3f} max={c.max():8.3f} {unit}")


if __name__ == "__main__":
    path = sys.argv[1]
    dump = int(sys.argv[sys.argv.index("--dump") + 1]) if "--dump" in sys.argv else 0
    g, R, ev = detect(path)
    print(f"{path.split('/')[-1]}: {len(ev)} shot events")
    if not ev:
        sys.exit()
    for k, u in [("sp", "RPM"), ("pre_rpm", "RPM"), ("depth", "RPM"), ("drop", "RPM"),
                 ("t_min", "s"), ("t_rec60", "s"), ("t_rec10", "s"),
                 ("ao_pre", ""), ("ao_peak", ""), ("vb_pre", "V"), ("vb_min", "V")]:
        _stats(k, [e[k] for e in ev], u)
    frac = np.array([e["depth"] / e["sp"] for e in ev])
    _stats("depth/setpoint", frac, "-")
    reacq = spunup_reacq(path, ev)
    _stats("IsSpunUp reacquire", reacq, "s (from dip onset)")
    dts = np.diff([e["t"] for e in ev])
    _stats("inter-shot dt", dts[dts < 5], "s")
    for e in ev[:dump]:
        print("   ", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in e.items()})
