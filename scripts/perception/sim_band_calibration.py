"""What height is the sim's alliance-coloured band ACTUALLY at, as rendered?

    uv run python scripts/perception/sim_band_calibration.py

``robot_detect.SIM_BAND`` comes from here, and so does the strongest form of the
prerequisite in docs/robot_detection.md §9.1. The mesh bounding box says the bumper
spans z in [-0.0437, +0.0833]; that is not the question. The question is where the
CHROMA BOUNDARY sits in a rendered frame, because that is the only thing a detector
sees, and the two differ.

Method: place one opponent at a known range and aspect in front of one camera, render,
extract the alliance-chroma column runs, and for the first and last lit pixel of each
sampled column cast that pixel's own ray with ``mujoco.mj_ray`` and read the z of the
3-D point it hits. No assumption about the target's depth, footprint or aspect enters —
the boundary heights are measured, not inferred.

The result that matters: the TOP boundary is a real constant height and the BOTTOM
boundary is not one at all. It is wherever the robot's own climber and chassis meshes
stop covering its bumper, so it moves with aspect and range. That is why the detector
ranges off the top edge and uses the span only as a shape gate.
"""

from __future__ import annotations

import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

RANGES = (2.5, 3.5, 5.0)
ASPECTS = (0, 30, 60)  # deg of target yaw away from face-on
CAMERAS = ("front_left", "front_right", "rear_left")
N_COLS = 15


def main() -> None:
    os.environ.setdefault("PWRDRIVE_CAMERA_RIG", "ar0234_5cam")
    import mujoco
    from robot_detect_eval import _cam_world, _sim

    from pwrdrive.perception.calibration import CALIB_RES, CAMERA_CALIB
    from pwrdrive.perception.robot_detect import (
        SIM_BAND,
        RobotDetectorConfig,
        alliance_mask,
        band_row_window,
    )
    from pwrdrive.render.cameras import FeedRenderer, reconciled_mounts

    sim = _sim(2, 5, CALIB_RES)
    model, data = sim.model, sim._data  # noqa: SLF001
    adr = sim._qpos_adr  # noqa: SLF001
    fr = FeedRenderer(sim, 0)
    mounts = reconciled_mounts()
    cfg = RobotDetectorConfig(band=SIM_BAND)
    groups = np.array([1, 1, 1, 0, 0, 0], dtype=np.uint8)
    gid = np.zeros(1, dtype=np.int32)
    ego = (8.0, 4.0, 0.0)

    def hit_z(org, cyaw, pitch, calib, u, v):
        xn = (u - calib.K[0, 2]) / calib.K[0, 0]
        yn = (v - calib.K[1, 2]) / calib.K[1, 1]
        cp, sp = math.cos(pitch), math.sin(pitch)
        d_cam = np.array([-yn * sp + cp, -xn, -(yn * cp + sp)])
        d_cam /= np.linalg.norm(d_cam)
        c, s = math.cos(cyaw), math.sin(cyaw)
        d = np.array([c * d_cam[0] - s * d_cam[1], s * d_cam[0] + c * d_cam[1], d_cam[2]])
        dist = mujoco.mj_ray(model, data, np.asarray(org, float), d, groups, 1, -1, gid)
        return None if dist < 0 else float(org[2] + d[2] * dist)

    tops, bots = [], []
    print(f"{'camera':<12}{'r':>5}{'aspect':>8}{'cols':>7}{'z_top':>18}{'z_bot':>18}"
          f"{'height':>9}")
    for cam in CAMERAS:
        m = mounts[cam]
        calib = CAMERA_CALIB[cam]
        v0, v1 = band_row_window(calib, m.z, m.pitch, cfg)
        org = _cam_world(ego, m)
        cyaw = ego[2] + m.yaw
        for r in RANGES:
            for da in ASPECTS:
                tx, ty = org[0] + r * math.cos(cyaw), org[1] + r * math.sin(cyaw)
                for i, (x, y, yaw) in enumerate(
                    [(8.0, 4.0, 0.0), (tx, ty, cyaw + math.pi + math.radians(da))]
                ):
                    q = adr[i]
                    data.qpos[q], data.qpos[q + 1] = x, y
                    data.qpos[q + 3 : q + 7] = (
                        math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)
                    )
                mujoco.mj_forward(model, data)
                mask = alliance_mask(
                    fr.render(cam)[v0:v1], "red", cfg.chroma_min, cfg.value_min
                )
                cols = np.flatnonzero(mask.any(axis=0))
                if cols.size < N_COLS:
                    continue
                zt, zb = [], []
                for uc in cols[:: max(cols.size // N_COLS, 1)]:
                    ys = np.flatnonzero(mask[:, uc])
                    a = hit_z(org, cyaw, m.pitch, calib, uc, ys.min() + v0)
                    b = hit_z(org, cyaw, m.pitch, calib, uc, ys.max() + v0)
                    if a is not None:
                        zt.append(a)
                    if b is not None:
                        zb.append(b)
                tops.append(np.median(zt))
                bots.append(np.median(zb))
                print(f"{cam:<12}{r:5.1f}{da:8d}{cols.size:7d}"
                      f"{np.median(zt):11.4f} +-{np.std(zt):.4f}"
                      f"{np.median(zb):11.4f} +-{np.std(zb):.4f}"
                      f"{np.median(zt) - np.median(zb):9.4f}")
    fr.close()

    t, b = np.array(tops), np.array(bots)
    print(f"\nz_hi = {t.mean():.4f}  sd {t.std():.4f}   (mesh top face: a real height)")
    print(f"z_lo = {b.mean():.4f}  sd {b.std():.4f}   (climber/chassis occlusion: not one)")
    print(f"height = {t.mean() - b.mean():.4f} m against the rule band's 0.08255")
    print(f"\nSIM_BAND currently declares z_hi={SIM_BAND.z_hi} +-{SIM_BAND.z_hi_sigma}, "
          f"z_lo={SIM_BAND.z_lo} +-{SIM_BAND.z_lo_sigma}")
    print("The bottom sigma is 7.5x the top's. The span estimator's elevation channel "
          "amplifies\nboth by r/height (36x at 3 m), so against this asset it cannot "
          "tell carpet from a BUMP\nand the detector must not let it try — see "
          "robot_detect._resolve.")


if __name__ == "__main__":
    main()
