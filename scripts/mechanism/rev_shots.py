"""Ball-through-flywheel events from the REV SPARK logs (100 Hz current + 50 Hz velocity).

The Aug wpilogs only carry the AdvantageKit 50 Hz view and contain a handful of shots; the
March competition revlogs carry every real match. A shot shows as a velocity notch on
CAN 31/32 with a coincident current spike, while CAN 35 (index) is running.

Usage: uv run python scripts/mechanism/rev_shots.py <extracted_dir> [...]
"""

from __future__ import annotations

import glob
import sys

import numpy as np
import pyarrow.parquet as pq


def _load(d: str, name: str) -> dict[str, np.ndarray] | None:
    try:
        t = pq.read_table(f"{d}/{name}.parquet").to_pydict()
    except Exception:
        return None
    return {k: np.asarray(v, float) for k, v in t.items()}


def shots(d: str, min_rpm: float = 800.0):
    sl = _load(d, "shooter_leader")
    if sl is None:
        return None
    t, v, c = sl["t_s"], np.abs(sl["primary_vel"]), sl["current_a"]
    v[v > 8000] = np.nan  # decode glitches in a few files
    ix = _load(d, "index")
    dt = np.median(np.diff(t))

    # plateau baseline: rolling max over 250 ms is the pre-dip speed
    W = max(1, int(round(0.25 / dt)))
    pad = np.concatenate([np.full(W, np.nan), v])
    base = np.array([np.nanmax(pad[i:i + W + 1]) for i in range(len(v))])
    dip = base - v
    live = (base > min_rpm) & np.isfinite(dip)

    on = live & (dip > 0.05 * base)
    idx = np.where(on & ~np.roll(on, 1))[0]
    ev = []
    last = -99
    for i0 in idx:
        if i0 <= last:
            continue
        w = slice(i0, min(len(v), i0 + int(0.4 / dt)))
        imin = i0 + int(np.nanargmin(v[w]))
        pre = base[i0]
        depth = pre - v[imin]
        if depth < 0.06 * pre:
            continue
        rec = np.nan
        for k in range(imin, min(len(v), imin + int(1.0 / dt))):
            if v[k] >= pre - 60:
                rec = t[k] - t[i0]
                break
        last = imin + int(0.08 / dt)
        ev.append(dict(t=t[i0], pre=pre, depth=depth, frac=depth / pre,
                       t_min=t[imin] - t[i0], t_rec=rec,
                       i_peak=np.nanmax(c[i0:imin + int(0.1 / dt) + 1])))
    return ev


def summarize(evs, label):
    if not evs:
        print(f"{label}: no events")
        return
    def col(k):
        a = np.array([e[k] for e in evs], float)
        return a[np.isfinite(a)]
    print(f"{label}: {len(evs)} shot events")
    for k, u in [("pre", "RPM"), ("depth", "RPM"), ("frac", "-"), ("t_min", "s"),
                 ("t_rec", "s"), ("i_peak", "A")]:
        a = col(k)
        if not len(a):
            continue
        print(f"    {k:7s} n={len(a):5d} p10={np.percentile(a,10):8.3f} p50={np.median(a):8.3f} "
              f"p90={np.percentile(a,90):8.3f} p99={np.percentile(a,99):8.3f}")
    ts = np.array([e["t"] for e in evs])
    gaps = np.diff(ts)
    g = gaps[(gaps > 0.08) & (gaps < 4.0)]
    if len(g):
        print(f"    inter-shot gap (0.08-4 s): n={len(g)} p05={np.percentile(g,5):.3f} "
              f"p10={np.percentile(g,10):.3f} p25={np.percentile(g,25):.3f} p50={np.median(g):.3f}s"
              f"  -> peak rate {1/np.percentile(g,10):.2f}/s, typical {1/np.median(g):.2f}/s")


if __name__ == "__main__":
    dirs = sys.argv[1:] or sorted(glob.glob("Logs/extracted/*"))
    allev = []
    for d in dirs:
        ev = shots(d)
        if ev is None:
            continue
        allev += ev
        if len(dirs) <= 4:
            summarize(ev, d.split("/")[-1])
    summarize(allev, f"ALL ({len(dirs)} logs)")
