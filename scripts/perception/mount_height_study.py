"""How much of the field's low geometry stops occluding an opponent as the mount rises.

Pure line-of-sight: ray-casts from a camera at height ``z`` on the ego robot to points
on an opponent's BUMPER BAND (0.0635-0.14605 m, RobotParams.bumper_z_lo/hi) and to its
chassis, against the real field MJCF. No frustum, no detector — this isolates the one
question the mount height can answer. Frustum coverage is
``scripts/perception/camera_hw_coverage.py``; occlusion by OTHER ROBOTS is a different
problem and is deliberately excluded here (all robot bodies are moved out of the world).

    uv run python scripts/perception/mount_height_study.py
"""

from __future__ import annotations

import math
import tomllib
from collections import Counter
from pathlib import Path

import mujoco
import numpy as np

from pwrdrive.assets.scene import build_visual_assets
from pwrdrive.config.models import Config
from pwrdrive.core.model import build_mjcf

BUMPER_LO, BUMPER_HI = 0.0635, 0.14605
CHASSIS_Z = 0.35
HEIGHTS = (0.2527, 0.30, 0.35, 0.40, 0.4747, 0.55, 0.70, 0.90, 1.10)
RANGE_BINS = ((0.75, 1.5), (1.5, 2.5), (2.5, 4.0), (4.0, 6.0), (6.0, 9.0))
GEOMGROUP = np.array([1, 1, 1, 0, 0, 0], dtype=np.uint8)
FIELD_TOML = Path(__file__).resolve().parents[2] / "assets/field/rebuilt_2026_v2.toml"


def load():
    m = mujoco.MjModel.from_xml_string(build_mjcf(Config(), visual=build_visual_assets()))
    d = mujoco.MjData(m)
    for i in range(m.nbody):
        name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, i) or ""
        if name.startswith("robot") and m.body_jntadr[i] >= 0:
            adr = m.jnt_qposadr[m.body_jntadr[i]]
            d.qpos[adr:adr + 3] = [0.0, 0.0, -50.0]
    mujoco.mj_forward(m, d)
    return m, d


def clear(m, d, src, dst, gid):
    """True if nothing blocks the segment src->dst."""
    vec = dst - src
    L = float(np.linalg.norm(vec))
    t = mujoco.mj_ray(m, d, src, vec / L, GEOMGROUP, 1, -1, gid)
    if t < 0 or t >= L - 1e-3:
        return True, None
    return False, mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, int(gid[0])) or "?"


def sample_pairs(step=0.75, margin=0.6, rng_max=9.0):
    xs = np.arange(margin, 16.541 - margin + 1e-9, step)
    ys = np.arange(margin, 8.069 - margin + 1e-9, step)
    pts = [(x, y) for x in xs for y in ys]
    pairs = []
    for i, a in enumerate(pts):
        for b in pts[i + 1:]:
            r = math.hypot(a[0] - b[0], a[1] - b[1])
            if 0.75 <= r <= rng_max:
                pairs.append((a, b, r))
                pairs.append((b, a, r))
    return pairs


def analytic_bump():
    """The BUMP alone, closed form: how far past the crest can a target be and still
    have its bumper band seen over the crest, per camera height."""
    raw = tomllib.loads(FIELD_TOML.read_text())
    b = raw["bumps"][0]
    z_b = b["height"]
    run = z_b / math.tan(math.radians(b["ramp_angle_deg"]))
    print(f"BUMP: crest z = {z_b:.5f} m, ramp run {run:.3f} m/side, "
          f"modelled footprint {2 * run + 0.10:.3f} m (core.model._build_bumps)")
    print(f"  the crest is {1000 * (z_b - BUMPER_HI):.1f} mm ABOVE the top of the "
          f"bumper zone ({BUMPER_HI:.5f} m): a grazing sightline hides the WHOLE band.")
    print(f"  {'cam z':>7} {'d1/d2 max, band TOP':>22} {'d1/d2 max, band BOTTOM':>24}")
    for h in HEIGHTS:
        ratios = []
        for z_t in (BUMPER_HI, BUMPER_LO):
            f = (h - z_b) / (h - z_t)
            ratios.append(f / (1 - f) if f < 1 else float("inf"))
        print(f"  {h:7.4f} {ratios[0]:22.2f} {ratios[1]:24.2f}")
    print("  (d1 = camera-to-crest, d2 = crest-to-target; visible while d1/d2 is below.)")


def main():
    analytic_bump()
    m, d = load()
    gid = np.zeros(1, dtype=np.int32)
    pairs = sample_pairs()
    print()
    print(f"{len(pairs)} ordered (ego, opponent) placements, "
          f"{len(HEIGHTS)} heights, field geometry only")
    print()
    header = ("  cam z  " + "".join(f"|{lo:>4.1f}-{hi:<4.1f}m"
                                    for lo, hi in RANGE_BINS))
    for label, targets in (
        ("BUMPER BAND FULLY VISIBLE (both edges)", (BUMPER_LO, BUMPER_HI)),
        ("BUMPER BAND PARTLY VISIBLE (either edge)", (BUMPER_LO, BUMPER_HI)),
        ("CHASSIS z=0.35 VISIBLE", (CHASSIS_Z,)),
    ):
        want_all = label.startswith("BUMPER BAND FULLY")
        print("=" * 78)
        print(label + "  (% of placements)")
        print("=" * 78)
        print(header)
        for h in HEIGHTS:
            cells = []
            for lo, hi in RANGE_BINS:
                ok = tot = 0
                for a, b, r in pairs:
                    if not (lo <= r < hi):
                        continue
                    tot += 1
                    src = np.array([a[0], a[1], h])
                    vis = [clear(m, d, src, np.array([b[0], b[1], z]), gid)[0]
                           for z in targets]
                    if (all(vis) if want_all else any(vis)):
                        ok += 1
                cells.append(f"|{100 * ok / max(tot, 1):9.1f}")
            print(f"  {h:5.3f}  " + "".join(cells))
        print()

    print("=" * 78)
    print("WHAT BLOCKS THE BUMPER TOP EDGE (first-hit geom, 1.5-4.0 m placements)")
    print("=" * 78)
    for h in (0.2527, 0.4747, 0.70, 1.10):
        c: Counter = Counter()
        tot = 0
        for a, b, r in pairs:
            if not (1.5 <= r < 4.0):
                continue
            tot += 1
            ok, who = clear(m, d, np.array([a[0], a[1], h]),
                            np.array([b[0], b[1], BUMPER_HI]), gid)
            if not ok:
                c[who.split("_ramp")[0].split("_leg")[0].rsplit("_", 1)[0]] += 1
        top = ", ".join(f"{k}={100 * v / tot:.1f}%" for k, v in c.most_common(5))
        print(f"  z={h:.4f}: blocked {100 * sum(c.values()) / tot:5.1f}%  ({top})")


if __name__ == "__main__":
    main()
