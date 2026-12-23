"""Per-file / per-subsystem stats over the extracted dataset.

Reads ``Logs/extracted/<stem>/`` and reports, for each subsystem: time span, whether it was
active (``|applied_output|`` above a threshold), number and total duration of activity
windows, current peak / 95th percentile, motor-temperature range, and fault/warning event
counts (sticky bits called out separately). Writes a tidy ``Logs/extracted/summary.csv``
(one row per file x subsystem) plus a rolled-up ``Logs/extracted/summary.json``.

Run (from repo root)::

    uv run python scripts/logs/summarize.py
    uv run python scripts/logs/summarize.py --glob 'REV_20260327_*' --verbose
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

import subsystems as S

REPO = Path(__file__).resolve().parents[2]
EXTRACTED_DIR = REPO / "Logs" / "extracted"

ACTIVE_THRESH = 0.02  # |applied_output| above this counts as "driving"
GRID_DT = 0.01  # s (100 Hz grid, see extract.py)
MIN_WINDOW_S = 0.1  # ignore sub-100 ms blips when counting windows


def _windows(active: np.ndarray) -> list[tuple[int, int]]:
    """Contiguous [start, end) index runs where ``active`` (bool array) is True."""
    if not active.any():
        return []
    d = np.diff(active.astype(np.int8))
    starts = list(np.where(d == 1)[0] + 1)
    ends = list(np.where(d == -1)[0] + 1)
    if active[0]:
        starts = [0, *starts]
    if active[-1]:
        ends = [*ends, active.size]
    return list(zip(starts, ends))


def summarize_subsystem(pq_path: Path) -> dict:
    """Compute stats for one subsystem parquet."""
    tbl = pq.read_table(pq_path)
    cols = {name: tbl.column(name).to_numpy() for name in tbl.column_names}
    n = len(cols["t_s"])
    out: dict = {"rows": n}

    ao = cols.get("applied_output")
    if ao is not None:
        finite = np.nan_to_num(ao, nan=0.0)
        active = np.abs(finite) > ACTIVE_THRESH
        wins = [(a, b) for a, b in _windows(active) if (b - a) * GRID_DT >= MIN_WINDOW_S]
        out["active"] = bool(active.any())
        out["n_windows"] = len(wins)
        out["active_s"] = round(float(active.sum()) * GRID_DT, 2)
        out["ao_absmax"] = round(float(np.abs(finite).max()), 4)

    cur = cols.get("current_a")
    if cur is not None:
        c = cur[np.isfinite(cur)]
        if c.size:
            out["current_peak_a"] = round(float(np.abs(c).max()), 2)
            out["current_p95_a"] = round(float(np.percentile(np.abs(c), 95)), 2)

    temp = cols.get("motor_temp_c")
    if temp is not None:
        tp = temp[np.isfinite(temp)]
        if tp.size:
            out["temp_min_c"] = round(float(tp.min()), 1)
            out["temp_max_c"] = round(float(tp.max()), 1)

    vel = cols.get("primary_vel")
    if vel is not None:
        vv = np.abs(vel[np.isfinite(vel)])
        if vv.size:
            # p99.5, not max: the encoder velocity stream carries rare corrupt single
            # samples (physically impossible 6-figure RPMs) that make max meaningless.
            out["vel_p995_rpm"] = round(float(np.percentile(vv, 99.5)), 1)
            out["vel_absmax_rpm"] = round(float(vv.max()), 1)

    return out


def summarize_events(ev_path: Path) -> dict:
    """Fault/warning event tallies from an events parquet, per subsystem."""
    tbl = pq.read_table(ev_path)
    sub = tbl.column("subsystem").to_pylist()
    chan = tbl.column("channel").to_pylist()
    val = tbl.column("value").to_pylist()
    faults: Counter = Counter()
    warns: Counter = Counter()
    sticky: Counter = Counter()
    for s, ch, v in zip(sub, chan, val):
        if not v:  # only count rising edges (bit going True)
            continue
        is_sticky = "STICKY" in ch
        if ch.startswith("FAULT/"):
            (sticky if is_sticky else faults)[s] += 1
        elif ch.startswith("WARNING/"):
            (sticky if is_sticky else warns)[s] += 1
    return {"faults": faults, "warns": warns, "sticky": sticky}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--glob", default="*", help="stem glob under Logs/extracted")
    ap.add_argument("--verbose", action="store_true", help="print per-subsystem detail")
    args = ap.parse_args()

    dirs = sorted(p for p in EXTRACTED_DIR.glob(args.glob) if (p / "meta.json").exists())
    if not dirs:
        raise SystemExit(f"no extracted dirs matched {args.glob} in {EXTRACTED_DIR}")

    rows: list[dict] = []
    per_file_json: list[dict] = []
    for d in dirs:
        meta = json.loads((d / "meta.json").read_text())
        ev = summarize_events(d / "events.parquet") if (d / "events.parquet").exists() else {
            "faults": Counter(), "warns": Counter(), "sticky": Counter()
        }
        file_rec = {"file": d.name, "span_s": meta["span_s"], "subsystems": []}
        print(f"\n=== {d.name}  span={meta['span_s']:.1f}s  events={meta.get('n_events', 0)} ===")
        for sm in meta["subsystems"]:
            key = sm["subsystem"]
            stats = summarize_subsystem(d / f"{key}.parquet")
            stats.update(
                {
                    "file": d.name,
                    "can_id": sm["can_id"],
                    "subsystem": key,
                    "faults": ev["faults"].get(key, 0),
                    "warns": ev["warns"].get(key, 0),
                    "sticky": ev["sticky"].get(key, 0),
                }
            )
            rows.append(stats)
            file_rec["subsystems"].append(stats)
            if args.verbose or stats.get("active"):
                print(
                    f"  {key:16s} act={str(stats.get('active', False)):5s} "
                    f"win={stats.get('n_windows', 0):3d} act_s={stats.get('active_s', 0):6.1f} "
                    f"Ipk={stats.get('current_peak_a', 0):6.1f}A "
                    f"I95={stats.get('current_p95_a', 0):5.1f}A "
                    f"vp995={stats.get('vel_p995_rpm', 0):7.0f}rpm "
                    f"T={stats.get('temp_min_c', 0):.0f}-{stats.get('temp_max_c', 0):.0f}C "
                    f"F={stats['faults']} W={stats['warns']}"
                )
        per_file_json.append(file_rec)

    # tidy CSV
    fields = [
        "file", "can_id", "subsystem", "rows", "active", "n_windows", "active_s",
        "ao_absmax", "current_peak_a", "current_p95_a", "vel_p995_rpm", "vel_absmax_rpm",
        "temp_min_c", "temp_max_c", "faults", "warns", "sticky",
    ]
    csv_path = EXTRACTED_DIR / "summary.csv"
    with csv_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    (EXTRACTED_DIR / "summary.json").write_text(json.dumps(per_file_json, indent=2))
    print(f"\nwrote {csv_path}  ({len(rows)} rows across {len(dirs)} files)")


if __name__ == "__main__":
    main()
