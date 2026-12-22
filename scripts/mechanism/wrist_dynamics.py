"""Characterise the intake wrist (SPARK CAN 34) from the March REV logs.

Reconstructs the commanded setpoint from the logged applied output by inverting the
SPARK's on-board loop (P=3 duty/rot, arbitrary feedforward 0.2*cos(theta) in VOLTS),
then segments every setpoint change into a move and measures transit time, velocity,
current and the steady-state sag that the P-only loop leaves behind.

    uv run python scripts/mechanism/wrist_dynamics.py [--glob 'REV_2026032*']
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

REPO = Path(__file__).resolve().parents[2]
EXTRACTED = REPO / "Logs" / "extracted"

KP = 3.0            # IntakeConstants.intakeWristP, duty per rotation of error
KFF_V = 0.2         # intakeWristFeedForwardK, volts (REVLib arbFF defaults to kVoltage)
DT = 0.01           # extract.py grid


def load(stem: str, sub: str) -> dict[str, np.ndarray] | None:
    p = EXTRACTED / stem / f"{sub}.parquet"
    if not p.exists():
        return None
    t = pq.read_table(p).to_pydict()
    return {k: np.asarray(v, dtype=np.float64) for k, v in t.items()}


def unwrap(pos: np.ndarray) -> np.ndarray:
    return np.where(pos > 0.5, pos - 1.0, pos)


def infer_setpoint(u: np.ndarray, ao: np.ndarray, volt: np.ndarray) -> np.ndarray:
    ff = KFF_V * np.cos(2 * np.pi * u) / np.maximum(volt, 6.0)
    return u + (ao - ff) / KP


def plateaus(vel: np.ndarray, thr: float = 1.0, min_len: int = 50) -> list[tuple[int, int]]:
    still = np.abs(vel) < thr
    out, i, n = [], 0, len(still)
    while i < n:
        if still[i]:
            j = i
            while j < n and still[j]:
                j += 1
            if j - i >= min_len:
                out.append((i, j))
            i = j
        else:
            i += 1
    return out



def moves_from_motion(ts, u, vel, ao, cur, volt, sp):
    """Segment on actual carriage motion, not on the reconstructed command."""
    moving = np.abs(vel) > 1.5
    segs, i, n = [], 0, len(moving)
    while i < n:
        if moving[i]:
            j = i
            gap = 0
            while j < n and gap < 25:
                j += 1
                if j < n and moving[j]:
                    gap = 0
                else:
                    gap += 1
            segs.append((i, min(j, n - 1)))
            i = j
        else:
            i += 1
    out = []
    for a, b in segs:
        if b - a < 8:
            continue
        pre = slice(max(0, a - 40), a)
        post = slice(b, min(n, b + 60))
        if len(u[pre]) < 10 or len(u[post]) < 10:
            continue
        start, end = float(np.nanmedian(u[pre])), float(np.nanmedian(u[post]))
        if abs(end - start) < 0.02:
            continue
        s = slice(a, b)
        mv = np.abs(vel[s]) > 1.2
        last = a + int(len(mv) - 1 - np.argmax(mv[::-1]))
        out.append({
            "t0": float(ts[a]), "dur": float(ts[last] - ts[a]), "dur_pad": float(ts[b] - ts[a]),
            "pos_from": start, "pos_to": end, "travel": end - start,
            "sp_from": float(np.nanmedian(sp[pre])), "sp_to": float(np.nanmedian(sp[post])),
            "vel_peak_rpm": float(vel[s][np.nanargmax(np.abs(vel[s]))]),
            "vel_med_rpm": float(np.nanmedian(np.abs(vel[s]))),
            "cur_peak": float(np.nanmax(cur[s])), "cur_med": float(np.nanmedian(cur[s])),
            "ao_peak": float(ao[s][np.nanargmax(np.abs(ao[s]))]),
            "ao_med": float(np.nanmedian(ao[s])),
            "frac_at_limit": float(np.mean(cur[s] > 17.0)),
            "volt": float(np.nanmedian(volt[s])),
        })
    return out

def analyse(stem: str) -> dict | None:
    w = load(stem, "intake_wrist")
    if w is None or "duty_pos" not in w:
        return None
    ts, ao, cur, volt = w["t_s"], w["applied_output"], w["current_a"], w["voltage_v"]
    u = unwrap(w["duty_pos"])
    vel = w["duty_vel"]
    ok = np.isfinite(u) & np.isfinite(ao) & np.isfinite(volt)
    if ok.sum() < 500:
        return None
    sp = np.full_like(u, np.nan)
    sp[ok] = infer_setpoint(u[ok], ao[ok], volt[ok])

    enabled = np.abs(ao) > 1e-6
    res = {"stem": stem, "span_s": float(ts[-1] - ts[0]), "plateaus": [], "moves": []}

    for a, b in plateaus(vel):
        seg = slice(a + 20, b)
        if not enabled[seg].mean() > 0.9:
            continue
        pm = np.nanmedian(u[seg])
        res["plateaus"].append({
            "t0": float(ts[a]), "dur": float(ts[b - 1] - ts[a]),
            "pos": float(pm), "pos_sd": float(np.nanstd(u[seg])),
            "pos_p2p": float(np.nanmax(u[seg]) - np.nanmin(u[seg])),
            "sp": float(np.nanmedian(sp[seg])),
            "ao": float(np.nanmedian(ao[seg])),
            "cur_med": float(np.nanmedian(cur[seg])),
            "cur_p95": float(np.nanpercentile(cur[seg], 95)),
            "volt": float(np.nanmedian(volt[seg])),
        })

    res["moves"] = moves_from_motion(ts, u, vel, ao, cur, volt, sp)

    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--glob", default="REV_*")
    ap.add_argument("--out", default="/tmp/wristwork/wrist_moves.json")
    args = ap.parse_args()
    stems = sorted(p.name for p in EXTRACTED.glob(args.glob) if p.is_dir())
    allres = []
    for s in stems:
        r = analyse(s)
        if r:
            allres.append(r)
            print(f"{s}: {len(r['moves'])} moves, {len(r['plateaus'])} plateaus")
    Path(args.out).write_text(json.dumps(allres))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
