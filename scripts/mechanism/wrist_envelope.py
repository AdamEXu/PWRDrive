"""Sweep the intake-wrist mesh through its joint range and report, per angle, the
subtree's AABB in the SIM robot frame (x forward, y left, z above carpet) plus the
worst-case top height against the 0.5652 m trench ceiling.

Source of truth is the converted robot GLB (assets/build/robot/index_wrist.obj, vertices
in the joint-local frame) plus the rig metadata in manifest.json. The mesh root carries
MESH_YAW = +90 deg about Z (pwrdrive/core/model.py:97) so the CAD -Y intake face becomes
sim +X; robot_root_zup z is already height above carpet.

    uv run python scripts/mechanism/wrist_envelope.py [--n 91] [--ceiling 0.5652]
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
ROBOT_BUILD = ROOT / "assets" / "build" / "robot"
GROUP = "index_wrist"
MESH_YAW = math.pi / 2.0


def load_obj_vertices(path: Path) -> np.ndarray:
    xyz = []
    with path.open() as fh:
        for line in fh:
            if line.startswith("v "):
                p = line.split()
                xyz.append((float(p[1]), float(p[2]), float(p[3])))
    return np.asarray(xyz, dtype=np.float64)


def rot_about_axis(axis: np.ndarray, q: float) -> np.ndarray:
    a = axis / np.linalg.norm(axis)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(q) * K + (1 - math.cos(q)) * (K @ K)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=91)
    ap.add_argument("--ceiling", type=float, default=0.5652)
    ap.add_argument("--decimated", action="store_true")
    args = ap.parse_args()

    man = json.loads((ROBOT_BUILD / "manifest.json").read_text())
    g = man["groups"][GROUP]
    att = np.asarray(g["attachment_transform_zup"], dtype=np.float64)
    R_att, t_att = att[:3, :3], att[:3, 3]
    axis = np.asarray(g["joint"]["axis_local"], dtype=np.float64)
    lo, hi = g["joint"]["limits"]["min"], g["joint"]["limits"]["max"]

    src = ROBOT_BUILD / ("decimated" if args.decimated else "") / g["file"]
    V = load_obj_vertices(src)

    # Sim frame: mesh root is yawed +90 deg about Z on top of the attachment transform.
    c, s = math.cos(MESH_YAW), math.sin(MESH_YAW)
    R_yaw = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])

    print(f"# {src.relative_to(ROOT)}  {len(V)} vertices")
    print(f"# joint limits [{lo}, {hi}] rad, axis_local {axis.tolist()}")
    print("q_rad   q_deg    x_lo    x_hi    y_lo    y_hi    z_lo    z_hi   over_ceiling")
    rows = []
    for q in np.linspace(lo, hi, args.n):
        P = (R_yaw @ (R_att @ (rot_about_axis(axis, q) @ V.T) + t_att[:, None])).T
        mn, mx = P.min(axis=0), P.max(axis=0)
        rows.append((q, mn, mx))
        print(
            f"{q:+.4f} {math.degrees(q):+7.2f} "
            f"{mn[0]:7.4f} {mx[0]:7.4f} {mn[1]:7.4f} {mx[1]:7.4f} "
            f"{mn[2]:7.4f} {mx[2]:7.4f}  {mx[2] - args.ceiling:+.4f}"
        )

    qs = np.array([r[0] for r in rows])
    tops = np.array([r[2][2] for r in rows])
    fronts = np.array([r[2][0] for r in rows])
    bots = np.array([r[1][2] for r in rows])
    print()
    print(f"top z: min {tops.min():.4f} @ q={qs[tops.argmin()]:+.4f}, "
          f"max {tops.max():.4f} @ q={qs[tops.argmax()]:+.4f}")
    safe = qs[tops <= args.ceiling]
    if safe.size:
        print(f"q with top <= {args.ceiling}: [{safe.min():+.4f}, {safe.max():+.4f}] rad "
              f"({math.degrees(safe.min()):+.1f}..{math.degrees(safe.max()):+.1f} deg)")
    else:
        print(f"NO q keeps top <= {args.ceiling}")
    print(f"front reach x_hi: min {fronts.min():.4f} @ q={qs[fronts.argmin()]:+.4f}, "
          f"max {fronts.max():.4f} @ q={qs[fronts.argmax()]:+.4f}")
    print(f"lowest point z_lo: min {bots.min():.4f} @ q={qs[bots.argmin()]:+.4f}")


if __name__ == "__main__":
    main()
