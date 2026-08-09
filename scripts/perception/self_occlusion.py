"""Self-occlusion of the four camera views by the robot's own CAD geometry.

Ray-casts from each real camera mount to floor-ball positions inside that camera's nominal
frustum and reports where the first hit is the robot's own mesh (chassis / bumper / turret /
intake wrist / climber). Swept over the intake-wrist and turret joint ranges.

    uv run python scripts/perception/self_occlusion.py
"""

from __future__ import annotations

import math

import mujoco
import numpy as np

from pwrdrive.assets.scene import build_visual_assets
from pwrdrive.config.models import Config
from pwrdrive.core.model import build_mjcf
from pwrdrive.render.cameras import CAMERA_ORDER, camera_name, reconciled_mounts
from scripts.perception.coverage_geometry import BALL_R, Cam, real_extents

# Visual groups 0-2 only: group 3 is the invisible collider box, group 4 the top-down
# driver aids. This is exactly the geom set the perception renderers draw.
GEOMGROUP = np.array([1, 1, 1, 0, 0, 0], dtype=np.uint8)


def load():
    m = mujoco.MjModel.from_xml_string(build_mjcf(Config(), visual=build_visual_assets()))
    return m, mujoco.MjData(m)


def scan(m, d, n_az=720, n_r=30, rmax=5.0):
    bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "robot0")
    ox, oy = d.xpos[bid][:2]
    az = np.linspace(-np.pi, np.pi, n_az, endpoint=False)
    rs = np.linspace(0.4, rmax, n_r)
    gid = np.zeros(1, dtype=np.int32)
    rows = []
    for cam in CAMERA_ORDER:
        cid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, camera_name(0, cam))
        cpos = d.cam_xpos[cid].copy()
        mount = reconciled_mounts()[cam]
        frustum = Cam(cam, mount, real_extents(cam), mount.z)
        total = self_blocked = field_blocked = 0
        by = {}
        for r in rs:
            for a in az:
                if not frustum.sees(r * math.cos(a), r * math.sin(a), BALL_R):
                    continue
                total += 1
                tgt = np.array([ox + r * math.cos(a), oy + r * math.sin(a), BALL_R])
                vec = tgt - cpos
                L = float(np.linalg.norm(vec))
                t = mujoco.mj_ray(m, d, cpos, vec / L, GEOMGROUP, 1, -1, gid)
                if t < 0 or t >= L - BALL_R:
                    continue
                nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, int(gid[0])) or "?"
                by[nm] = by.get(nm, 0) + 1
                if nm.startswith("robot0"):
                    self_blocked += 1
                else:
                    field_blocked += 1
        rows.append((cam, total, self_blocked, field_blocked, by))
    return rows


def main():
    m, d = load()
    wj = m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "robot0_index_wrist_joint")]
    tj = m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "robot0_turret_joint")]
    fj = m.jnt_qposadr[m.body_jntadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "robot0")]]
    # Field centre: the default spawn sits against the perimeter wall, which swamps the
    # measurement with wall hits that have nothing to do with the robot's own geometry.
    d.qpos[fj:fj + 3] = [8.27, 4.03, 0.25]
    # qpos 0 is DEPLOYED (wrist geom lands at x=+0.51, z=0.08 — the capture volume);
    # -2.22 rad is stowed up at z=0.50.
    for wrist, wlab in ((0.0, "wrist DEPLOYED"), (-2.22, "wrist STOWED")):
        for turret in (0.0, math.pi / 2, math.pi):
            d.qpos[wj] = wrist
            d.qpos[tj] = turret
            mujoco.mj_forward(m, d)
            print(f"--- {wlab}, turret {math.degrees(turret):+.0f} deg ---")
            for cam, tot, sb, fb, by in scan(m, d):
                top = ", ".join(f"{k}={v}" for k, v in
                                sorted(by.items(), key=lambda kv: -kv[1])[:3])
                print(f"  {cam:<13} in-frustum {tot:6d}  self {100 * sb / max(tot, 1):5.1f}%  "
                      f"field {100 * fb / max(tot, 1):5.1f}%   {top}")
            print()


if __name__ == "__main__":
    main()
