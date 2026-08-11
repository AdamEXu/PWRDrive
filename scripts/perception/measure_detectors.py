"""Measure what the two real detectors deliver, against rendered frames + sim truth.

Reports per-detector throughput and position accuracy so the readiness inventory quotes
numbers produced here rather than numbers copied out of a docstring.

    uv run python scripts/perception/measure_detectors.py
"""

from __future__ import annotations

import math
import time
import warnings

import numpy as np

from pwrdrive.perception.calibration import CAMERA_CALIB
from pwrdrive.perception.fuel_detect import detect_fuel
from pwrdrive.perception.robot_detect import (
    SIM_BAND,
    RobotDetectorConfig,
    detect_robots,
    field_static_boxes,
)

warnings.filterwarnings("ignore")

FUEL_POSES = [(8.2, 2.0, 0.6), (4.0, 4.0, 1.2), (12.0, 6.0, -2.0), (2.5, 1.5, 0.4)]

# `--lighting headlight` re-runs the whole protocol under the pre-2026-08 camera-attached
# headlight, so a lighting change can be attributed rather than guessed at.
LIGHTING = None


def _sim(poses, seed=7):
    from pwrdrive.assets.scene import build_visual_assets
    from pwrdrive.config.models import Config, Lighting, RenderConfig, RobotEntry
    from pwrdrive.core.sim import Sim

    visual = build_visual_assets()
    robots = tuple(
        RobotEntry(name=f"r{i}", start_pose=p, cameras=(i == 0)) for i, p in enumerate(poses)
    )
    from pwrdrive.perception.calibration import CALIB_RES

    render = RenderConfig(meshes=True, width=CALIB_RES[0], height=CALIB_RES[1],
                          **({"lighting": Lighting(mode=LIGHTING)} if LIGHTING else {}))
    cfg = Config(seed=seed, robots=robots, render=render)
    sim = Sim(cfg, visual=visual)
    return sim, sim.reset(seed)


def _cam_world(pose, m):
    c, s = math.cos(pose[2]), math.sin(pose[2])
    return np.array([pose[0] + c * m.x - s * m.y, pose[1] + s * m.x + c * m.y, m.z])


def fuel_pass() -> None:
    from pwrdrive.core.fuel import FuelState
    from pwrdrive.render.cameras import CAMERA_ORDER, FeedRenderer, reconciled_mounts

    mounts = reconciled_mounts()
    errs, ranges, n_frames, det_ms = [], [], 0, []
    recalls = []
    for start in FUEL_POSES:
        sim, st = _sim([start])
        fr = FeedRenderer(sim, 0)
        try:
            pose = st.robot_pose[0]
            fp = st.fuel_pos[st.fuel_state == FuelState.IN_PLAY][:, :2]
            dets = []
            for cam in CAMERA_ORDER:
                img = fr.render(cam)
                m = mounts[cam]
                cxyz = _cam_world(pose, m)
                t0 = time.perf_counter()
                d = detect_fuel(img, CAMERA_CALIB[cam], cxyz, pose[2] + m.yaw, m.pitch)
                det_ms.append((time.perf_counter() - t0) * 1e3)
                n_frames += 1
                dets += d
        finally:
            fr.close()
        if not dets:
            continue
        P = np.stack([d.field_xy for d in dets])
        e = np.linalg.norm(P[:, None, :] - fp[None, :, :], axis=2).min(axis=1)
        errs.append(e)
        ranges.append(np.array([d.range_m for d in dets]))
        near = fp[np.linalg.norm(fp - pose[:2], axis=1) < 3.0]
        if near.size:
            recalls.append(
                float(
                    (np.linalg.norm(near[:, None, :] - P[None, :, :], axis=2).min(axis=1) < 0.5)
                    .mean()
                )
            )

    e = np.concatenate(errs)
    r = np.concatenate(ranges)
    print(f"fuel_detect over {n_frames} rendered 800x600 frames, {e.size} detections")
    print(
        f"  detect cost      p50 {np.median(det_ms):6.1f} ms"
        f"   p90 {np.percentile(det_ms, 90):6.1f} ms"
    )
    print(f"  pos err (m)      p50 {np.median(e):6.3f}      p90 {np.percentile(e, 90):6.3f}")
    print(f"  ghost rate (>1 m) {(e > 1.0).mean():.1%}")
    print(f"  recall <3 m       {np.mean(recalls):.1%} (per-pose mean over {len(recalls)} poses)")
    for lo, hi in ((0, 1.5), (1.5, 3.0), (3.0, 4.5), (4.5, 6.0)):
        m = (r >= lo) & (r < hi)
        if m.sum():
            print(
                f"  range {lo:.1f}-{hi:.1f} m   n={m.sum():4d}  p50 {np.median(e[m]):.3f}  "
                f"p90 {np.percentile(e[m], 90):.3f}"
            )


def robot_pass() -> None:
    """The 17-placement head-to-head that set the bar.

    Deliberately unchanged in protocol — same placements, same generous BEST-of-N metric
    (min error over every detection in every camera: oracle association, no
    false-positive penalty) — so the number is comparable to the 1.48 m / 0-of-17 the
    floor-interruption detector scored here. ``robot_detect_eval.py`` is the honest
    evaluation; this one exists to be compared against a recorded past.

    The band model is SIM_BAND because the sim's alliance mesh is not at the rule
    height (docs/robot_detection.md §9.1).
    """
    from pwrdrive.render.cameras import CAMERA_ORDER, FeedRenderer, reconciled_mounts

    mounts = reconciled_mounts()
    boxes = field_static_boxes()
    cfg = RobotDetectorConfig(band=SIM_BAND)
    ego = (8.0, 4.0, 0.0)
    placements = [
        (8.0 + d * math.cos(math.radians(b)), 4.0 + d * math.sin(math.radians(b)), 0.0)
        for d in (2.0, 3.0, 4.0)
        for b in (0, 25, 45, 70, 135, 180)
    ]
    errs, n_det, n_frames, det_ms = [], 0, 0, []
    used = 0
    in_fov_errs, n_in_fov = [], 0
    for opp in placements:
        try:
            sim, st = _sim([ego, opp])
        except Exception:
            continue  # placement lands inside field geometry
        used += 1
        fr = FeedRenderer(sim, 0)
        try:
            pose = st.robot_pose[0]
            truth = st.robot_pose[1][:2]
            best, best_fov = None, None
            for cam in CAMERA_ORDER:
                img = fr.render(cam)
                m = mounts[cam]
                cxyz = _cam_world(pose, m)
                calib = CAMERA_CALIB[cam]
                tv = truth - cxyz[:2]
                bear = (math.atan2(tv[1], tv[0]) - (pose[2] + m.yaw) + math.pi) % (
                    2 * math.pi
                ) - math.pi
                half = math.atan2(
                    max(float(calib.K[0, 2]), calib.width - float(calib.K[0, 2]))
                    / float(calib.K[0, 0]), 1.0
                )
                seen = abs(bear) <= half
                t0 = time.perf_counter()
                d = detect_robots(
                    img, CAMERA_CALIB[cam], cxyz, pose[2] + m.yaw, m.pitch, cfg,
                    ego_pose=tuple(pose), camera=cam, bumps=boxes,
                )
                det_ms.append((time.perf_counter() - t0) * 1e3)
                n_frames += 1
                for x in d:
                    err = float(np.linalg.norm(x.field_xy - truth))
                    best = err if best is None else min(best, err)
                    if seen:
                        best_fov = err if best_fov is None else min(best_fov, err)
                n_in_fov += int(seen)
                n_det += len(d)
        finally:
            fr.close()
        if best is not None:
            errs.append(best)
        if best_fov is not None:
            in_fov_errs.append(best_fov)

    from pwrdrive.perception.calibration import ACTIVE_RIG, CALIB_RES

    print(f"\nrobot_detect over {n_frames} rendered {CALIB_RES[0]}x{CALIB_RES[1]} frames "
          f"({ACTIVE_RIG}), {used} opponent placements")
    print(
        f"  detect cost      p50 {np.median(det_ms):6.1f} ms"
        f"   p90 {np.percentile(det_ms, 90):6.1f} ms"
    )
    print(f"  raw detections   {n_det}")
    if errs:
        a = np.array(errs)
        print(
            f"  BEST-of-4-cam err to the true opponent (m):"
            f" p50 {np.median(a):.2f}  p90 {np.percentile(a, 90):.2f}"
        )
        print(f"  placements with a detection within 0.5 m: {(a < 0.5).sum()}/{used}")
    else:
        print("  no detections at all")
    # The unrestricted line above is dominated by COVERAGE, not by detection: on the
    # as-built 4-camera ring most placements sit in the 42.9 deg dead-ahead wedge, and
    # a best-of-N-cameras metric then scores whatever else happened to be detected.
    print(f"  (placement, camera) pairs with the opponent inside a frustum: "
          f"{n_in_fov}/{n_frames}")
    if in_fov_errs:
        b = np.array(in_fov_errs)
        print(f"  restricted to those: p50 {np.median(b):.2f}  "
              f"p90 {np.percentile(b, 90):.2f}  "
              f"within 0.5 m {(b < 0.5).sum()}/{len(b)}")


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--lighting", choices=("overhead", "headlight"))
    args = ap.parse_args()
    LIGHTING = args.lighting
    print(f"lighting: {LIGHTING or 'config default'}")
    fuel_pass()
    robot_pass()
