"""Where does a bumper-band fragment die? Per-stage attrition, on rendered frames.

    uv run python scripts/perception/robot_detect_diag.py [--band sim|rule]

The accuracy number lives in ``robot_detect_eval.py``; this answers the other question —
when a target IS in frame and nothing is reported, which gate ate it. Stages, in order:

    row window -> alliance chroma -> column runs -> fragments (>= min_cols)
      -> span elevation gate -> range/width gates -> confidence

Every stage is counted for the camera-frames that actually contain the opponent, and
the surviving detections are decomposed into a bearing residual and a range residual
against the true opponent pose, so a systematic is visible as a bias rather than as a
larger error bar.

The floor-interruption detector this replaced is decomposed in docs/robot_detection.md
§1 (no carpet model, constant reported range, both estimates biased +3 to +4 m); those
numbers are recorded there because the code that produced them no longer exists.
"""

from __future__ import annotations

import argparse
import math

import numpy as np

from pwrdrive.perception.calibration import CAMERA_CALIB
from pwrdrive.perception.robot_detect import (
    RULE_BAND,
    SIM_BAND,
    RobotDetectorConfig,
    _group_fragments,
    _resolve,
    alliance_mask,
    band_row_window,
    column_runs,
    detect_robots,
    field_static_boxes,
)

EGO = (8.0, 4.0, 0.0)
PLACEMENTS = [
    (8.0 + d * math.cos(math.radians(b)), 4.0 + d * math.sin(math.radians(b)), 0.0)
    for d in (2.0, 3.0, 4.0)
    for b in (0, 25, 45, 70, 135, 180)
]


def _sim(poses, seed=7):
    from pwrdrive.assets.scene import build_visual_assets
    from pwrdrive.config.models import Alliance, Config, RenderConfig, RobotEntry
    from pwrdrive.core.sim import Sim

    robots = tuple(
        RobotEntry(
            name=f"r{i}",
            alliance=Alliance.BLUE if i == 0 else Alliance.RED,
            start_pose=p,
            cameras=(i == 0),
        )
        for i, p in enumerate(poses)
    )
    from pwrdrive.perception.calibration import CALIB_RES

    cfg = Config(seed=seed, robots=robots,
                 render=RenderConfig(meshes=True, width=CALIB_RES[0], height=CALIB_RES[1]))
    sim = Sim(cfg, visual=build_visual_assets())
    return sim, sim.reset(seed)


def _cam_world(pose, m):
    c, s = math.cos(pose[2]), math.sin(pose[2])
    return np.array([pose[0] + c * m.x - s * m.y, pose[1] + s * m.x + c * m.y, m.z])


def _stages(img, calib, cam_h, pitch, cfg) -> dict[str, int]:
    v0, v1 = band_row_window(calib, cam_h, pitch, cfg)
    win = img[v0:v1]
    out = {"window_rows": v1 - v0, "chroma_px": 0, "runs": 0, "fragments": 0,
           "resolved": 0, "confident": 0}
    for name in ("red", "blue"):
        mask = alliance_mask(win, name, cfg.chroma_soft, cfg.value_min)
        out["chroma_px"] += int(mask.sum())
        active = np.flatnonzero(mask.any(axis=0))
        if active.size < cfg.min_cols:
            continue
        cols, tops, bots = column_runs(mask[:, active])
        keep = (bots - tops + 1) >= cfg.min_run_px
        out["runs"] += int(keep.sum())
        frags = _group_fragments(
            active[cols[keep]], tops[keep], bots[keep], cfg, mask.shape[0], img.shape[1]
        )
        out["fragments"] += len(frags)
        for f in frags:
            # _resolve returns one detection per feasible ELEVATION hypothesis, so a
            # fragment over a BUMP legitimately yields two.
            for d in _resolve(f, calib, cam_h, pitch, v0, cfg, name, ""):
                out["resolved"] += 1
                out["confident"] += int(d.confidence >= cfg.min_confidence)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--band", choices=("sim", "rule"), default="sim")
    args = ap.parse_args()

    from pwrdrive.render.cameras import CAMERA_ORDER, FeedRenderer, reconciled_mounts

    mounts = reconciled_mounts()
    boxes = field_static_boxes()
    cfg = RobotDetectorConfig(band=SIM_BAND if args.band == "sim" else RULE_BAND)

    tot = {k: 0 for k in ("window_rows", "chroma_px", "runs", "fragments", "resolved",
                          "confident")}
    n_pairs = n_infov = 0
    d_bearing, d_range = [], []
    for opp in PLACEMENTS:
        try:
            sim, st = _sim([EGO, opp])
        except Exception:
            continue
        fr = FeedRenderer(sim, 0)
        try:
            pose = st.robot_pose[0]
            truth = st.robot_pose[1][:2]
            for cam in CAMERA_ORDER:
                m = mounts[cam]
                cxyz = _cam_world(pose, m)
                tv = truth - cxyz[:2]
                r_true = float(np.hypot(*tv))
                b_true = (math.atan2(tv[1], tv[0]) - (pose[2] + m.yaw) + math.pi) % (
                    2 * math.pi
                ) - math.pi
                n_pairs += 1
                half_h = math.atan2(calib_half(CAMERA_CALIB[cam]), 1.0)
                if abs(b_true) > half_h + 0.15 or r_true > cfg.max_range:
                    continue
                n_infov += 1
                img = fr.render(cam)
                for k, v in _stages(img, CAMERA_CALIB[cam], m.z, m.pitch, cfg).items():
                    tot[k] += v
                for d in detect_robots(
                    img, CAMERA_CALIB[cam], cxyz, pose[2] + m.yaw, m.pitch, cfg,
                    ego_pose=tuple(pose), camera=cam, bumps=boxes,
                ):
                    if abs(d.bearing_rad - b_true) < 0.10:
                        d_bearing.append(d.bearing_rad - b_true)
                        d_range.append(d.range_m - r_true)
        finally:
            fr.close()

    print(f"placements {len(PLACEMENTS)}  (placement, camera) pairs {n_pairs}  "
          f"opponent in frustum and inside max_range: {n_infov}")
    print(f"  mean row window            {tot['window_rows'] / max(n_infov, 1):8.0f} rows")
    print(f"  alliance chroma px / frame {tot['chroma_px'] / max(n_infov, 1):8.0f}")
    print(f"  column runs / frame        {tot['runs'] / max(n_infov, 1):8.1f}")
    print(f"  fragments >= min_cols      {tot['fragments']:8d}")
    print(f"  survived the gates         {tot['resolved']:8d}"
          f"   ({tot['fragments'] - tot['resolved']} rejected: elevation, width, range)")
    print(f"  above min_confidence       {tot['confident']:8d}")
    if d_range:
        r, b = np.array(d_range), np.array(d_bearing)
        print(f"\n  detections near the true bearing: {r.size}")
        print(f"  range residual   bias {np.median(r):+7.3f} m  "
              f"|err| p50 {np.median(abs(r)):.3f}  p90 {np.percentile(abs(r), 90):.3f}")
        print(f"  bearing residual bias {math.degrees(np.median(b)):+7.3f} deg "
              f"|err| p50 {math.degrees(np.median(abs(b))):.3f} deg")


def calib_half(calib) -> float:
    return max(float(calib.K[0, 2]), calib.width - float(calib.K[0, 2])) / float(
        calib.K[0, 0]
    )


if __name__ == "__main__":
    main()
