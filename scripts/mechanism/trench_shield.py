"""Trench keep-out geometry for the intake raise-mask (docs/intake_damage_and_trench.md).

Reads the four trench ceiling slabs from assets/field/rebuilt_2026_v2.toml, inflates each by
the robot's bumper half-diagonal plus the lower-and-clear stopping distance, and reports
the resulting keep-out footprint at a range of closing speeds.

    uv run python scripts/mechanism/trench_shield.py [--t-down 0.513] [--margin 0.30]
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
    """Ceiling-slab footprints as (name, x_lo, y_lo, x_hi, y_hi)."""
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


def dist_to_slab(px: np.ndarray, py: np.ndarray, s) -> np.ndarray:
    dx = np.maximum(np.maximum(s[1] - px, px - s[3]), 0.0)
    dy = np.maximum(np.maximum(s[2] - py, py - s[4]), 0.0)
    return np.hypot(dx, dy)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--t-down", type=float, default=0.513, help="s, worst-case lower-to-safe")
    ap.add_argument("--margin", type=float, default=0.30, help="m, fixed safety margin")
    ap.add_argument("--a-max", type=float, default=7.34, help="m/s^2, zero-speed accel")
    ap.add_argument("--a-droop", type=float, default=1.36, help="(m/s^2)/(m/s)")
    ap.add_argument("--bumper", type=float, default=0.9144)
    ap.add_argument("--grid", type=float, default=0.02)
    args = ap.parse_args()

    raw = tomllib.loads(FIELD.read_text())
    L, W = raw["field"]["length"], raw["field"]["width"]
    S = slabs(raw)
    half_diag = args.bumper / 2.0 * math.sqrt(2.0)

    print(f"# field {L} x {W} m, bumper half-diagonal {half_diag:.4f} m")
    print("# ceiling slabs (clear opening under the ceiling), x_lo y_lo x_hi y_hi:")
    for s in S:
        print(f"    {s[0]:18s} x[{s[1]:.4f},{s[3]:.4f}]  y[{s[2]:.4f},{s[4]:.4f}]  "
              f"({s[3]-s[1]:.4f} x {s[4]-s[2]:.4f})")
    print(f"# lateral clearance for a yaw-aligned bumper: "
          f"{S[0][4]-S[0][2]-args.bumper:.4f} m (low arms), "
          f"{S[1][4]-S[1][2]-args.bumper:.4f} m (high arms)")
    print(f"# bumper diagonal {args.bumper*math.sqrt(2):.4f} m vs narrowest opening "
          f"{min(s[4]-s[2] for s in S):.4f} m")

    xs = np.arange(0.0, L, args.grid) + args.grid / 2
    ys = np.arange(0.0, W, args.grid) + args.grid / 2
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    # Per-slab distance (footprint to slab) and the unit vector toward each slab.
    D, U = [], []
    for s in S:
        cx = np.clip(X, s[1], s[3])
        cy = np.clip(Y, s[2], s[4])
        vx, vy = cx - X, cy - Y
        n = np.hypot(vx, vy)
        D.append(np.maximum(n - half_diag, 0.0))
        with np.errstate(invalid="ignore", divide="ignore"):
            U.append((np.where(n > 0, vx / n, 0.0), np.where(n > 0, vy / n, 0.0)))

    print("\n# R(v_toward) = v_toward*T_down + 0.5*a(v_toward)*T_down^2 + margin.")
    print("# Masked-area fraction over headings (v_toward = the component of v toward each")
    print("# slab, so a heading away from a trench is unconstrained by it).")
    print("speed   R(0)   R(v)    masked %field: min / median / max over 72 headings")
    thetas = np.linspace(0.0, 2 * np.pi, 72, endpoint=False)
    for v in (0.0, 1.0, 2.0, 3.0, 4.0, 4.41):
        fr = []
        for th in thetas:
            vx, vy = v * math.cos(th), v * math.sin(th)
            masked = np.zeros(X.shape, dtype=bool)
            for d, (ux, uy) in zip(D, U):
                vt = np.maximum(vx * ux + vy * uy, 0.0)
                a = np.maximum(args.a_max - args.a_droop * vt, 0.0)
                masked |= d <= vt * args.t_down + 0.5 * a * args.t_down**2 + args.margin
            fr.append(100.0 * masked.mean())
        a0 = max(args.a_max - args.a_droop * v, 0.0)
        print(f"{v:5.2f}  {0.5*args.a_max*args.t_down**2 + args.margin:5.3f}  "
              f"{v*args.t_down + 0.5*a0*args.t_down**2 + args.margin:5.3f}   "
              f"{min(fr):5.1f} / {float(np.median(fr)):5.1f} / {max(fr):5.1f}")

    band = [s for s in S if s[2] < W / 2]
    print(f"\n# trench-free y corridor (no slab at any x): "
          f"y in [{max(s[4] for s in band):.4f}, {min(s[2] for s in S if s[2] > W/2):.4f}] "
          f"= {min(s[2] for s in S if s[2] > W/2) - max(s[4] for s in band):.4f} m of the "
          f"{W} m width")


if __name__ == "__main__":
    main()
