"""Turret gearing and slew envelope from the REV SPARK logs (CAN 30).

`duty_pos` is the SPARK duty-cycle absolute encoder (rotations of the turret axis, the
sensor the position loop closes on); `primary_pos`/`primary_vel` are the motor's internal
relative encoder. Their ratio is the reduction, measured here over whole matches rather
than from a differentiated 50 Hz NT stream.

Usage: uv run python scripts/mechanism/rev_turret.py [extracted_dir ...]
"""

from __future__ import annotations

import glob
import sys

import numpy as np
import pyarrow.parquet as pq


def wrap(x):
    return x - np.floor(x + 0.5)


def analyse(d: str):
    try:
        t = pq.read_table(f"{d}/turret.parquet").to_pydict()
    except Exception:
        return None
    a = {k: np.asarray(v, float) for k, v in t.items()}
    ts, dp, pp = a["t_s"], a["duty_pos"], a["primary_pos"]
    ok = np.isfinite(dp) & np.isfinite(pp) & (np.abs(pp) < 1e6)
    ts, dp, pp = ts[ok], dp[ok], pp[ok]
    if len(ts) < 1000:
        return None
    turret = np.cumsum(np.concatenate([[0.0], wrap(np.diff(dp))]))     # unwrapped turret rot
    motor = pp - pp[0]
    # per-10 s window slope, only windows with real travel
    dt = np.median(np.diff(ts))
    W = int(round(10.0 / dt))
    ks = []
    for i in range(0, len(ts) - W, W):
        dturret = turret[i + W] - turret[i]
        if abs(dturret) > 0.25:
            ks.append((motor[i + W] - motor[i]) / dturret)
    # slew envelope from the absolute encoder over several averaging windows
    env = {}
    for sec in (0.05, 0.1, 0.2, 0.5):
        w = max(1, int(round(sec / dt)))
        r = (turret[w:] - turret[:-w]) / (ts[w:] - ts[:-w]) * 360.0
        r = r[np.isfinite(r)]
        env[sec] = (np.percentile(np.abs(r), 99), np.percentile(np.abs(r), 99.9), np.abs(r).max())
    cur = a["current_a"][np.isfinite(a["current_a"])]
    ao = np.abs(a["applied_output"][np.isfinite(a["applied_output"])])
    return dict(n=len(ts), ks=np.array(ks), env=env, span=dp.max() - dp.min(),
                cur=cur, ao=ao, dp=dp)


if __name__ == "__main__":
    dirs = sys.argv[1:] or sorted(glob.glob("Logs/extracted/*"))
    ks, envs, curs, aos, dps = [], {s: [] for s in (0.05, 0.1, 0.2, 0.5)}, [], [], []
    n_ok = 0
    for d in dirs:
        r = analyse(d)
        if r is None:
            continue
        n_ok += 1
        ks += list(r["ks"])
        for s, v in r["env"].items():
            envs[s].append(v)
        curs.append(r["cur"]); aos.append(r["ao"]); dps.append(r["dp"])
    ks = np.array(ks)
    print(f"{n_ok} logs with usable turret data")
    print(f"  reduction (motor rot per turret rot): n={len(ks)} p10={np.percentile(ks,10):.3f} "
          f"p50={np.median(ks):.3f} p90={np.percentile(ks,90):.3f}")
    for s in (0.05, 0.1, 0.2, 0.5):
        e = np.array(envs[s])
        print(f"  slew over {s*1000:4.0f} ms window: p99 median-of-logs={np.median(e[:,0]):7.1f}  "
              f"p99.9={np.median(e[:,1]):7.1f}  max-across-logs={e[:,2].max():7.1f} deg/s")
    cur = np.concatenate(curs); ao = np.concatenate(aos); dp = np.concatenate(dps)
    print(f"  turret current A: p50={np.median(cur):.1f} p95={np.percentile(cur,95):.1f} "
          f"p99={np.percentile(cur,99):.1f} p99.9={np.percentile(cur,99.9):.1f} max={cur.max():.1f}")
    print(f"  |applied output|: p50={np.median(ao):.3f} p95={np.percentile(ao,95):.3f} "
          f"p99.9={np.percentile(ao,99.9):.3f} max={ao.max():.3f}  frac>0.9={(ao>0.9).mean():.5f}")
    h, _ = np.histogram(dp, bins=12, range=(0, 1))
    print(f"  duty_pos occupancy over [0,1) in 12 bins (fraction): {np.round(h/h.sum(),3)}")
