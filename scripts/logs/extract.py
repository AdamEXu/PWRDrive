"""Parse converted ``.wpilog`` files into a tidy, calibration-ready dataset.

For each WPILOG in ``Logs/converted/`` this writes, under ``Logs/extracted/<stem>/``:

  ``<subsystem>.parquet`` -- one per active subsystem. Wide table on a uniform 100 Hz
      time grid (``t_s`` seconds from log start), one column per numeric channel
      (applied_output, current_a, voltage_v, motor_temp_c, primary_pos/vel, duty_pos/vel).
      Slower channels are zero-order-held onto the grid (the CAN values are themselves
      sample-and-hold, so ZOH is the faithful reconstruction). Leading gaps before a
      channel's first sample are NaN.

  ``events.parquet`` -- every FAULT/*, WARNING/* and limit-switch transition across all
      subsystems: (t_s, can_id, subsystem, channel, value). Edges only (plus each
      channel's first observed sample as a baseline).

  ``meta.json`` -- per-file provenance: time span, grid rate, per-subsystem row counts and
      column lists, and channel/rate notes.

Native rates in these logs: 100 Hz for output/current/voltage/temperature, 50 Hz for the
encoders, ~4 Hz for fault/warning bits. See docs/robot_logs.md.

Run (from repo root)::

    uv run python scripts/logs/extract.py                # all converted files
    uv run python scripts/logs/extract.py --glob 'REV_20260327_*'
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

import subsystems as S
import wpilog

REPO = Path(__file__).resolve().parents[2]
CONVERTED_DIR = REPO / "Logs" / "converted"
EXTRACTED_DIR = REPO / "Logs" / "extracted"

GRID_HZ = 100.0
GRID_DT_US = int(1e6 / GRID_HZ)  # 10_000 us


def _zoh(grid_us: np.ndarray, t_us: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Zero-order-hold ``v`` (sampled at ``t_us``) onto ``grid_us``; pre-first-sample -> NaN."""
    idx = np.searchsorted(t_us, grid_us, side="right") - 1
    out = np.full(grid_us.shape, np.nan, dtype=np.float64)
    valid = idx >= 0
    out[valid] = v[idx[valid]]
    return out


def extract_file(wpi: Path, out_dir: Path) -> dict:
    """Extract one WPILOG into ``out_dir``. Returns a meta dict (also written as meta.json)."""
    # Pass 1: collect timestamps + values per (can_id, leaf).
    entries: dict[int, wpilog.StartRecord] = {}
    num_t: dict[tuple[int, str], list[int]] = {}
    num_v: dict[tuple[int, str], list[float]] = {}
    bool_events: list[tuple[int, int, str, bool]] = []  # (t_us, can_id, leaf, value)
    bool_last: dict[tuple[int, str], bool] = {}

    for rec in wpilog.read_records(wpi):
        if rec.is_control:
            st = wpilog.parse_start(rec.data)
            if st:
                entries[st.entry_id] = st
            continue
        e = entries.get(rec.entry_id)
        if not e:
            continue
        parsed = S.parse_channel(e.name)
        if not parsed:
            continue
        can_id, leaf = parsed
        if leaf.startswith(S.IGNORE_LEAF_PREFIXES):
            continue
        col = S.NUMERIC_CHANNELS.get(leaf)
        if col is not None:
            key = (can_id, col)
            num_t.setdefault(key, []).append(rec.timestamp_us)
            num_v.setdefault(key, []).append(float(wpilog.decode_value(rec.data, e.type)))
            continue
        is_bool = (
            leaf.startswith(("FAULT/", "WARNING/")) or leaf in S.BOOL_EVENT_LEAVES
        )
        if is_bool and e.type == "boolean":
            val = bool(wpilog.decode_value(rec.data, "boolean"))
            k = (can_id, leaf)
            if k not in bool_last or bool_last[k] != val:
                bool_events.append((rec.timestamp_us, can_id, leaf, val))
                bool_last[k] = val

    # Global span.
    all_first = [t[0] for t in num_t.values() if t] + [ev[0] for ev in bool_events]
    all_last = [t[-1] for t in num_t.values() if t] + [ev[0] for ev in bool_events]
    if not all_first:
        return {"source": wpi.name, "empty": True}
    t0_us, t1_us = min(all_first), max(all_last)

    out_dir.mkdir(parents=True, exist_ok=True)

    # Per-subsystem wide parquet on the uniform grid.
    can_ids = sorted({cid for cid, _ in num_t})
    subs_meta = []
    for cid in can_ids:
        cols: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for (c_id, colname), tl in num_t.items():
            if c_id == cid:
                cols[colname] = (np.asarray(tl, dtype=np.int64),
                                 np.asarray(num_v[(c_id, colname)], dtype=np.float64))
        c_first = min(t[0] for t, _ in cols.values())
        c_last = max(t[-1] for t, _ in cols.values())
        grid = np.arange(c_first, c_last + 1, GRID_DT_US, dtype=np.int64)
        table = {"t_s": (grid - t0_us) / 1e6}
        for colname in S.NUMERIC_CHANNELS.values():  # stable column order
            if colname in cols:
                t_us, v = cols[colname]
                table[colname] = _zoh(grid, t_us, v)
        pq.write_table(pa.table(table), out_dir / f"{S.subsystem_key(cid)}.parquet")
        subs_meta.append(
            {
                "can_id": cid,
                "subsystem": S.subsystem_key(cid),
                "label": S.CAN_ID_TO_SUBSYSTEM.get(cid, (None, S.subsystem_key(cid)))[1],
                "rows": int(grid.size),
                "columns": [c for c in S.NUMERIC_CHANNELS.values() if c in cols],
                "span_s": round((c_last - c_first) / 1e6, 3),
            }
        )

    # Events parquet (all subsystems).
    bool_events.sort()
    if bool_events:
        ev_t = np.array([(t - t0_us) / 1e6 for t, _, _, _ in bool_events], dtype=np.float64)
        ev_cid = np.array([cid for _, cid, _, _ in bool_events], dtype=np.int32)
        ev_sub = [S.subsystem_key(cid) for _, cid, _, _ in bool_events]
        ev_chan = [leaf for _, _, leaf, _ in bool_events]
        ev_val = np.array([v for _, _, _, v in bool_events], dtype=bool)
        pq.write_table(
            pa.table(
                {"t_s": ev_t, "can_id": ev_cid, "subsystem": ev_sub,
                 "channel": ev_chan, "value": ev_val}
            ),
            out_dir / "events.parquet",
        )

    meta = {
        "source": wpi.name,
        "span_s": round((t1_us - t0_us) / 1e6, 3),
        "grid_hz": GRID_HZ,
        "n_subsystems": len(subs_meta),
        "subsystems": subs_meta,
        "n_events": len(bool_events),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    return meta


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--glob", default="*", help="stem glob under Logs/converted (no extension)")
    ap.add_argument("--force", action="store_true", help="re-extract even if meta.json exists")
    args = ap.parse_args()

    pat = args.glob if args.glob.endswith(".wpilog") else f"{args.glob}.wpilog"
    files = sorted(CONVERTED_DIR.glob(pat))
    if not files:
        raise SystemExit(f"no .wpilog files matched {pat} in {CONVERTED_DIR}")

    EXTRACTED_DIR.mkdir(parents=True, exist_ok=True)
    print(f"extracting {len(files)} file(s) -> {EXTRACTED_DIR}")
    t0 = time.time()
    n_ok = 0
    for i, wpi in enumerate(files, 1):
        out_dir = EXTRACTED_DIR / wpi.stem
        if (out_dir / "meta.json").exists() and not args.force:
            print(f"[{i}/{len(files)}] HAVE {wpi.stem}")
            n_ok += 1
            continue
        try:
            meta = extract_file(wpi, out_dir)
        except Exception as exc:  # noqa: BLE001 -- log and continue over a bad file
            print(f"[{i}/{len(files)}] FAIL {wpi.stem}: {exc}")
            continue
        if meta.get("empty"):
            print(f"[{i}/{len(files)}] EMPTY {wpi.stem} (no channel data)")
            continue
        n_ok += 1
        print(
            f"[{i}/{len(files)}] OK   {wpi.stem}: {meta['span_s']:.1f}s "
            f"{meta['n_subsystems']} subsys {meta['n_events']} events"
        )
    print(f"\ndone in {time.time()-t0:.1f}s: {n_ok}/{len(files)} extracted")


if __name__ == "__main__":
    main()
