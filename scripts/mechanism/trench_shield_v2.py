"""Trench raise-mask keep-out, braking-supervisor form (docs/intake_damage_and_trench.md §4).

Supersedes `trench_shield.py`, which assumed the robot keeps accelerating at `a(v)` for the
whole of `T_down`. That assumption puts 93% of the field under the mask once `T_down` is
raised to its measured value, which is not a shippable action space. Here the on-robot
supervisor brakes toward the slab at `--brake` while it lowers, so the reachable travel is
`v*T - 0.5*b*T^2` (or the full stopping distance if the robot stops first).

    uv run python scripts/mechanism/trench_shield_v2.py [--t-eff 0.81] [--margin 0.65]
"""

from __future__ import annotations

import argparse
import math
import tomllib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
FIELD = ROOT / "assets" / "field" / "rebuilt_2026_v2.toml"


def slabs(raw: dict) -> list[tuple[str, float, float, float, float]]:
    out = []
    for t in raw["trenches"]:
        cy = t["center"][1]
        hy = t["clear_span"] / 2.0
        roof = [b for b in raw["solids"]["boxes"]
                if b["name"].startswith(t["name"]) and b["name"].endswith("_ceiling")]
        lo = min(b["at"][0] - b["half"][0] for b in roof)
        hi = max(b["at"][0] + b["half"][0] for b in roof)
        out.append((t["name"], lo, cy - hy, hi, cy + hy))
    return out


def travel(v: np.ndarray, t: float, b: float) -> np.ndarray:
    """Worst-case closing travel over `t` seconds while braking at `b` m/s^2."""
    if b <= 0:
        return v * t
    stop_t = v / b
    full = v * t - 0.5 * b * t * t
    return np.where(stop_t <= t, v * v / (2.0 * b), full)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--t-eff", type=float, default=0.81,
                    help="s, T_down (0.75) + mask/actuation latency (0.06)")
    ap.add_argument("--margin", type=float, default=0.65,
                    help="m, fixed margin = 0.30 base + 0.35 pose-jump p99.9")
    ap.add_argument("--brake", type=float, default=4.0,
                    help="m/s^2 the supervisor is guaranteed to remove from the closing speed")
    ap.add_argument("--inflate", type=float, default=0.6466,
                    help="m, footprint inflation (bumper half-diagonal 0.6466, intake-at-TOP "
                         "circumradius 0.462)")
    ap.add_argument("--grid", type=float, default=0.02)
    args = ap.parse_args()

    raw = tomllib.loads(FIELD.read_text())
    L, W = raw["field"]["length"], raw["field"]["width"]
    S = slabs(raw)

    print(f"# field {L} x {W} m; inflation {args.inflate:.4f} m; "
          f"T_eff {args.t_eff:.3f} s; brake {args.brake:.2f} m/s^2; margin {args.margin:.3f} m")

    xs = np.arange(0.0, L, args.grid) + args.grid / 2
    ys = np.arange(0.0, W, args.grid) + args.grid / 2
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    D, U = [], []
    for s in S:
        cx, cy = np.clip(X, s[1], s[3]), np.clip(Y, s[2], s[4])
        vx, vy = cx - X, cy - Y
        n = np.hypot(vx, vy)
        D.append(np.maximum(n - args.inflate, 0.0))
        with np.errstate(invalid="ignore", divide="ignore"):
            U.append((np.where(n > 0, vx / n, 0.0), np.where(n > 0, vy / n, 0.0)))

    print("\n# R(v_k) = travel(v_k, T_eff, brake) + margin, per slab, on the closing component.")
    print("speed   R head-on   masked %field: min / median / max over 72 headings")
    thetas = np.linspace(0.0, 2 * np.pi, 72, endpoint=False)
    for v in (0.0, 1.0, 2.0, 3.0, 4.0, 4.41):
        fr = []
        for th in thetas:
            vx, vy = v * math.cos(th), v * math.sin(th)
            masked = np.zeros(X.shape, dtype=bool)
            for d, (ux, uy) in zip(D, U):
                vt = np.maximum(vx * ux + vy * uy, 0.0)
                masked |= d <= travel(vt, args.t_eff, args.brake) + args.margin
            fr.append(100.0 * masked.mean())
        r0 = float(travel(np.array([v]), args.t_eff, args.brake)[0]) + args.margin
        print(f"{v:5.2f}   {r0:8.3f}   {min(fr):5.1f} / {float(np.median(fr)):5.1f} / {max(fr):5.1f}")


if __name__ == "__main__":
    main()
