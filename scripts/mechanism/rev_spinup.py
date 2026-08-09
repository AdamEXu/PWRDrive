"""Flywheel spin-up and coast-down from the REV SPARK logs (CAN 31, 100 Hz).

Spin-up separates into a current-limited constant-acceleration ramp (the 60 A smart limit
binds below roughly 80% of setpoint) and a first-order approach once back-EMF has eaten the
headroom. Coast-down with the motor off gives the drag torque per unit inertia directly.

Usage: uv run python scripts/mechanism/rev_spinup.py [extracted_dir ...]
"""

from __future__ import annotations

import glob
import sys

import numpy as np
import pyarrow.parquet as pq


def series(d: str):
    try:
        t = pq.read_table(f"{d}/shooter_leader.parquet").to_pydict()
    except Exception:
        return None
    a = {k: np.asarray(v, float) for k, v in t.items()}
    v = np.abs(a["primary_vel"])
    v[(v > 8000) | ~np.isfinite(v)] = np.nan
    return a["t_s"], v, a["current_a"], a["applied_output"]


def spinups(d: str):
    r = series(d)
    if r is None:
        return [], []
    t, v, c, ao = r
    dt = np.median(np.diff(t))
    up, down = [], []
    i = 5
    while i < len(v) - int(3.0 / dt):
        if not (np.isfinite(v[i]) and v[i] < 100 and np.isfinite(v[i + 1])):
            i += 1
            continue
        w = slice(i, i + int(3.0 / dt))
        seg, tt = v[w], t[w] - t[i]
        if not np.isfinite(seg).all() or np.nanmax(seg) < 1200:
            i += 1
            continue
        tgt = np.median(seg[int(2.0 / dt):])
        if not np.isfinite(tgt) or tgt < 1200 or np.std(seg[int(2.0 / dt):]) > 40:
            i += 1
            continue

        # zero the clock at first motion; the idle window before the command is arbitrary
        mv = np.where(seg > 0.02 * tgt)[0]
        if not len(mv):
            i += 1
            continue
        tt = tt - tt[mv[0]]

        def tto(f):
            k = np.where(seg >= f * tgt)[0]
            return tt[k[0]] if len(k) else np.nan
        i20, i80 = np.where(seg >= 0.2 * tgt)[0], np.where(seg >= 0.8 * tgt)[0]
        ramp = np.nan
        if len(i20) and len(i80) and i80[0] > i20[0]:
            ramp = (seg[i80[0]] - seg[i20[0]]) / (tt[i80[0]] - tt[i20[0]])
        # first-order tau from the last 20% of the approach
        k0 = i80[0] if len(i80) else 0
        e = tgt - seg[k0:k0 + int(0.6 / dt)]
        m = e > 0.01 * tgt
        tau = np.nan
        if m.sum() >= 8:
            tau = -1.0 / np.polyfit(tt[k0:k0 + len(e)][m], np.log(e[m]), 1)[0]
        up.append(dict(t=t[i], tgt=tgt, t20=tto(0.2), t63=tto(0.632), t90=tto(0.9),
                       t95=tto(0.95), t99=tto(0.99), ramp=ramp, tau=tau,
                       i_pk=np.nanmax(c[w]), ao_pk=np.nanmax(ao[w])))
        i += int(3.0 / dt)

    # coast-down: applied output zero, speed high and falling
    off = (np.abs(ao) < 0.01) & (v > 600) & np.isfinite(v)
    j = 0
    while j < len(v) - int(1.0 / dt):
        if off[j] and off[j + int(0.5 / dt)]:
            w = slice(j, j + int(1.0 / dt))
            if np.isfinite(v[w]).all() and (np.abs(ao[w]) < 0.01).all():
                sl = np.polyfit(t[w] - t[j], v[w], 1)[0]
                if sl < -5:
                    down.append(dict(t=t[j], v0=v[j], decel=-sl, frac=-sl / v[j]))
                j += int(1.0 / dt)
                continue
        j += 1
    return up, down


def _st(name, a, u=""):
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    if not len(a):
        return
    print(f"    {name:8s} n={len(a):4d} p10={np.percentile(a,10):8.3f} p50={np.median(a):8.3f} "
          f"p90={np.percentile(a,90):8.3f} min={a.min():8.3f} max={a.max():8.3f} {u}")


if __name__ == "__main__":
    dirs = sys.argv[1:] or sorted(glob.glob("Logs/extracted/*"))
    U, D = [], []
    for d in dirs:
        u, dn = spinups(d)
        U += u
        D += dn
    print(f"spin-ups from rest: {len(U)}")
    for k, u in [("tgt", "RPM"), ("t20", "s"), ("t63", "s"), ("t90", "s"), ("t95", "s"),
                 ("t99", "s"), ("ramp", "RPM/s (20->80%)"), ("tau", "s (tail)"),
                 ("i_pk", "A"), ("ao_pk", "")]:
        _st(k, [e[k] for e in U], u)
    print(f"\ncoast-down samples (applied output == 0): {len(D)}")
    for k, u in [("v0", "RPM"), ("decel", "RPM/s"), ("frac", "1/s")]:
        _st(k, [e[k] for e in D], u)
