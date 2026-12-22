"""Measure real intake-wrist transit timing against the trench-clearance threshold.

Reads the SPARK duty-cycle absolute encoder (rotations, [0,1)) and its setpoint from a
NT-recording .wpilog with a zero-order hold, unwraps the [0,1) boundary (which sits
inside the BOTTOM plateau), and for every commanded move reports the time from the
setpoint change to (a) crossing the trench-safe wrist threshold and (b) arrival.

    uv run python scripts/mechanism/wrist_transit.py <log.wpilog> [--u-safe 0.175]

The default --u-safe 0.175 rot is where the CAD wrist AABB top crosses the 0.5652 m
trench ceiling (scripts/mechanism/wrist_envelope.py).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from logs.wpilog import decode_value, parse_start, read_records  # noqa: E402

POS = "NT:/AdvantageKit/RealOutputs/IntakeSubsystem/WristPosition"
SET = "NT:/AdvantageKit/RealOutputs/IntakeSubsystem/WristSetpoint"
NAMED = {0.0: "BOTTOM", 0.100: "MID", 0.338: "TOP"}


def unwrap(v: float) -> float:
    return v - 1.0 if v > 0.5 else v


def series(path: Path, names: set[str]) -> dict[str, list[tuple[float, float]]]:
    ids: dict[int, str] = {}
    out: dict[str, list[tuple[float, float]]] = {n: [] for n in names}
    for rec in read_records(path):
        if rec.is_control:
            st = parse_start(rec.data)
            if st is not None and st.name in names:
                ids[st.entry_id] = st.name
            continue
        nm = ids.get(rec.entry_id)
        if nm is None:
            continue
        out[nm].append((rec.timestamp_us / 1e6, float(decode_value(rec.data, "double"))))
    return out


def label(u: float) -> str:
    return min(NAMED.items(), key=lambda kv: abs(kv[0] - u))[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("log", type=Path)
    ap.add_argument("--u-safe", type=float, default=0.175)
    ap.add_argument("--settle", type=float, default=0.01, help="rot, arrival tolerance")
    args = ap.parse_args()

    s = series(args.log, {POS, SET})
    pos = [(t, unwrap(v)) for t, v in s[POS]]
    setp = [(t, unwrap(v)) for t, v in s[SET]]
    if not pos or not setp:
        raise SystemExit(f"missing channels in {args.log}")

    # Setpoint edges = commanded moves.
    edges = [(t, v) for i, (t, v) in enumerate(setp) if i == 0 or abs(v - setp[i - 1][1]) > 1e-6]
    print(f"# {args.log.name}: {len(pos)} pos samples, {len(edges)} setpoint edges, "
          f"u_safe={args.u_safe}")
    print("t0      from    to      cross_safe  arrive  dir")
    stats: dict[str, list[tuple[float, float]]] = {}
    for k, (t0, target) in enumerate(edges):
        t_end = edges[k + 1][0] if k + 1 < len(edges) else pos[-1][0]
        seg = [(t, v) for t, v in pos if t0 <= t <= t_end]
        if len(seg) < 3:
            continue
        u0 = seg[0][1]
        if abs(target - u0) < 0.02:
            continue
        rising = target > u0
        t_cross = None
        for (ta, va), (tb, vb) in zip(seg, seg[1:]):
            if (rising and va < args.u_safe <= vb) or (not rising and va > args.u_safe >= vb):
                t_cross = ta + (tb - ta) * (args.u_safe - va) / (vb - va)
                break
        t_arr = next((t for t, v in seg if abs(v - target) <= args.settle), None)
        key = f"{label(u0)}->{label(target)}"
        cs = None if t_cross is None else t_cross - t0
        ar = None if t_arr is None else t_arr - t0
        stats.setdefault(key, []).append((cs if cs is not None else float("nan"),
                                          ar if ar is not None else float("nan")))
        print(f"{t0:8.2f} {u0:+.3f} {target:+.3f} "
              f"{'--' if cs is None else f'{cs:9.3f}'}  "
              f"{'--' if ar is None else f'{ar:6.3f}'}  {'UP' if rising else 'DOWN'}")

    print("\n# summary (s): n, cross_safe min/med/max, arrive min/med/max")
    for key, rows in sorted(stats.items()):
        cs = sorted(r[0] for r in rows if r[0] == r[0])
        ar = sorted(r[1] for r in rows if r[1] == r[1])
        def q(a: list[float]) -> str:
            return "--" if not a else f"{a[0]:.3f}/{a[len(a)//2]:.3f}/{a[-1]:.3f}"
        print(f"{key:16s} n={len(rows):3d}  cross {q(cs):22s}  arrive {q(ar)}")


if __name__ == "__main__":
    main()
