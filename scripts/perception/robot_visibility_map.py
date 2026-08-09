"""Per-frame detection probability for an OPPONENT ROBOT vs (range, azimuth).

The published blind-wedge number is for FUEL (ball at 0.075 m). A robot is a 0.35 m-tall
target at 0.45 m occluder radius, so its frustum test is a different one, and the policy's
"other robots" channel lives or dies on this map, not on the fuel map.

    uv run python scripts/perception/robot_visibility_map.py
"""

from __future__ import annotations

import math

import numpy as np

from pwrdrive.belief.config import SensorConfig
from pwrdrive.belief.sensor import CameraSensorModel, default_mounts, proposed_mounts


def p_seen(model: CameraSensorModel, xy: np.ndarray) -> np.ndarray:
    """P(at least one camera detects a robot at these ego-frame offsets) in ONE frame,
    ignoring the per-camera schedule (all cameras assumed serviced)."""
    c = model._c
    n = xy.shape[0]
    ego_pose = np.zeros((1, 3))
    z = np.array([0.10])
    p_miss = np.ones(n)
    occ = np.zeros((0, 2))
    for mount in model._mounts:
        cam, yaw = model._camera_pose(mount, ego_pose[0], float(z[0]), np.zeros(3))
        in_fov, blocked, rng_h, _ = model._frustum(
            cam, yaw, mount, xy, np.full(n, 0.10 + 0.25), occ, 0.45
        )
        p = c.p_detect_robot * model._range_falloff(rng_h)
        p = np.where(in_fov & ~blocked, p, 0.0)
        p_miss *= 1.0 - p
    return 1.0 - p_miss


def sweep(model: CameraSensorModel, label: str) -> None:
    az = np.arange(-180, 180, 2.0)
    print(f"\n== {label}: P(detect opponent robot) per frame, all cameras serviced ==")
    print("  range   mean     blind azimuth (p<0.05)      worst contiguous gap")
    for r in (0.75, 1.0, 1.5, 2.0, 3.0, 4.5, 6.0):
        xy = np.column_stack([r * np.cos(np.radians(az)), r * np.sin(np.radians(az))])
        p = p_seen(model, xy)
        blind = p < 0.05
        frac = blind.mean()
        # Longest run of blind azimuth, wrapping.
        d = np.concatenate([blind, blind])
        best = run = 0
        for v in d:
            run = run + 1 if v else 0
            best = max(best, run)
        best = min(best, blind.size)
        # Blind wedge straddling dead ahead (azimuth 0).
        i0 = int(np.argmin(np.abs(az)))
        fwd = 0
        if blind[i0]:
            k = i0
            while blind[k % blind.size]:
                fwd += 1
                k += 1
            k = i0 - 1
            while blind[k % blind.size]:
                fwd += 1
                k -= 1
        print(f"  {r:4.2f} m  {p.mean():.3f}   {frac*100:5.1f}% of the ring"
              f"   {best*2.0:5.0f} deg   ahead-wedge {fwd*2.0:3.0f} deg")


def main() -> None:
    cfg = SensorConfig()
    for label, mounts in (
        ("as-built 4x OV2311, pitch 0 (default_mounts)", default_mounts()),
        ("as-built 4 re-aimed, 20 deg down", default_mounts(pitch_deg=20.0)),
        ("proposed 5x B0610", proposed_mounts(5)),
    ):
        m = CameraSensorModel(ego=0, config=cfg, mounts=mounts)
        sweep(m, label)
    print(f"\n  (max_range={cfg.max_range} m, full_range={cfg.full_range} m, "
          f"p_detect_robot={cfg.p_detect_robot}; falloff is linear between them)")
    print(f"  vertical FOV of camera 0: {math.degrees(default_mounts()[0].vfov):.1f} deg, "
          f"horizontal {math.degrees(default_mounts()[0].hfov):.1f} deg")


if __name__ == "__main__":
    main()
