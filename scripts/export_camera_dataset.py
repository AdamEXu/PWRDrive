"""Dual-variant raw-camera dataset export: drive robot0 around the field and dump every
onboard mount TWICE per capture — once per candidate camera model — into
``current/`` and ``proposed/`` folders, then zip both together.

Variants (specs researched 2026-07-12; see the B0495 datasheet + the B0322 listing):
  current/   Arducam B0322 (OV2311, 1/2.9" mono global shutter): 1600x1200 GRAYSCALE.
             fovy = the team's measured calibration of these exact units (66.8 deg V,
             fy=455.17 @ 600 px — measured beats the datasheet's nominal 75 deg H).
  proposed/  Arducam B0495 (AR0234, 1/2.6" color global shutter, USB3): 1920x1200
             COLOR, datasheet lens 95(D)/82(H)/66(V) deg -> fovy 66.0.

Both are IDEAL PINHOLE feeds: no lens distortion, no sensor noise, no exposure model —
just the raw MuJoCo render at each camera's native resolution/FOV. Same sim state per
capture, so the two folders are pixel-aligned in time and pose (manifest.csv has the
robot pose per capture).

Driving is a seed-deterministic random-waypoint tour with a per-waypoint spin rate for
angular coverage; a stall watchdog skips waypoints blocked by field elements (the robot
is obstacle-blind on purpose — bumping into things is realistic footage).

Research/dataset tooling; not part of any runtime path.
Run: ``uv run python scripts/export_camera_dataset.py [--images 10000] [--out sessions]``
(--images counts PER VARIANT; the zip holds 2x that.)
"""

from __future__ import annotations

import argparse
import csv
import math
import time
import zipfile
from pathlib import Path

import cv2
import mujoco
import numpy as np

from pwrdrive.assets.meshes import DEFAULT_BUILD_DIR
from pwrdrive.assets.scene import build_visual_assets
from pwrdrive.config.models import Config, RenderConfig, RobotEntry
from pwrdrive.core.sim import Controls, Sim
from pwrdrive.render.cameras import CAMERA_ORDER, camera_name

_TAG_JSON = DEFAULT_BUILD_DIR.parent / "field" / "2026-rebuilt-welded.json"

# Camera-model variants: (folder, width, height, fovy_deg or None=keep model value,
# grayscale). fovy None keeps the MJCF value, which is the team-calibrated OV2311
# vertical FOV (66.8 deg); 66.0 is the B0495 datasheet vertical FOV.
_VARIANTS = (
    ("current", 1600, 1200, None, True),
    ("proposed", 1920, 1200, 66.0, False),
)

# Waypoint bounds: inside the walls with margin; obstacles (hub/towers/bumps/trenches)
# are handled by the stall watchdog, not avoided.
_XMIN, _XMAX = 1.2, 15.3
_YMIN, _YMAX = 1.0, 7.1
_TICKS_PER_CAPTURE = 25  # 4 ms physics tick -> one capture every 0.1 s sim time
_WAYPOINT_REACHED = 0.4  # m
_STALL_WINDOW = 500  # ticks (2 s) with < _STALL_PROGRESS improvement -> skip waypoint
_STALL_PROGRESS = 0.10  # m
_SPINS = (0.0, 0.8, -0.8, 1.5, -1.5)  # rad/s, cycled per waypoint for angular coverage


def _build_sim() -> Sim:
    visual = build_visual_assets(tag_json=_TAG_JSON)
    cfg = Config(
        seed=7,
        render=RenderConfig(meshes=True),
        robots=(
            RobotEntry(name="r0", start_pose=(3.0, 4.0, 0.0), cameras=True),
            # Parked opposition for visual variety (battleroom stagger lanes).
            RobotEntry(name="red1", alliance="red", start_pose=(14.141, 1.3, math.pi)),
            RobotEntry(name="red2", alliance="red", start_pose=(14.141, 6.769, math.pi)),
        ),
    )
    sim = Sim(cfg, visual=visual)
    sim.reset(7)
    return sim


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--images", type=int, default=10_000, help="images PER VARIANT")
    ap.add_argument("--out", type=Path, default=Path("sessions"), help="output parent dir")
    ap.add_argument("--jpeg-quality", type=int, default=95)
    args = ap.parse_args()

    stamp = time.strftime("%Y-%m-%d")
    out_dir = args.out / f"camera_dataset_{stamp}"
    captures = math.ceil(args.images / 4)

    sim = _build_sim()
    m = sim.model
    # The offscreen buffer must fit the largest variant (model default is 1600x900).
    m.vis.global_.offwidth = max(v[1] for v in _VARIANTS)
    m.vis.global_.offheight = max(v[2] for v in _VARIANTS)
    cam_ids = {
        cam: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, camera_name(0, cam))
        for cam in CAMERA_ORDER
    }
    assert all(cid >= 0 for cid in cam_ids.values()), "robot0 cameras missing from MJCF"
    base_fovy = {cam: float(m.cam_fovy[cid]) for cam, cid in cam_ids.items()}
    renderers = {
        folder: mujoco.Renderer(m, height=h, width=w) for folder, w, h, _, _ in _VARIANTS
    }
    for folder, *_ in _VARIANTS:
        (out_dir / folder).mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(0)
    wp = np.array([_XMIN + rng.random() * (_XMAX - _XMIN), _YMIN + rng.random() * (_YMAX - _YMIN)])
    wp_index = 0
    stall_ref, stall_tick = math.inf, 0
    c = Controls.zeros(3)
    manifest: list[tuple] = []
    pose = np.array([3.0, 4.0, 0.0])
    jpeg = [int(cv2.IMWRITE_JPEG_QUALITY), args.jpeg_quality]
    t0 = time.time()

    tick = 0
    for cap in range(captures):
        for _ in range(_TICKS_PER_CAPTURE):
            delta = wp - pose[:2]
            dist = float(np.linalg.norm(delta))
            new_wp = dist < _WAYPOINT_REACHED
            if tick - stall_tick >= _STALL_WINDOW:
                new_wp = new_wp or (stall_ref - dist) < _STALL_PROGRESS
                stall_ref, stall_tick = dist, tick
            if new_wp:
                wp = np.array(
                    [_XMIN + rng.random() * (_XMAX - _XMIN), _YMIN + rng.random() * (_YMAX - _YMIN)]
                )
                wp_index += 1
                stall_ref, stall_tick = math.inf, tick
                delta = wp - pose[:2]
                dist = float(np.linalg.norm(delta))
            stall_ref = min(stall_ref, dist)
            v = delta / max(dist, 1e-6) * 3.5
            c.chassis[0] = [v[0], v[1], _SPINS[wp_index % len(_SPINS)]]
            state = sim.step(c)
            pose = state.robot_pose[0]
            tick += 1
        for cam, cid in cam_ids.items():
            for folder, _w, _h, fovy, gray in _VARIANTS:
                m.cam_fovy[cid] = base_fovy[cam] if fovy is None else fovy
                r = renderers[folder]
                r.update_scene(sim._data, camera=cid)  # noqa: SLF001 (render-only consumer)
                rgb = r.render()
                img = (
                    cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
                    if gray
                    else cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                )
                fname = f"{cam}_{cap:05d}.jpg"
                cv2.imwrite(str(out_dir / folder / fname), img, jpeg)
            m.cam_fovy[cid] = base_fovy[cam]
            manifest.append(
                (cap, tick, cam, round(pose[0], 4), round(pose[1], 4), round(pose[2], 4))
            )
        if (cap + 1) % 125 == 0:
            done = (cap + 1) * 4 * len(_VARIANTS)
            rate = done / (time.time() - t0)
            print(f"{done}/{captures * 4 * len(_VARIANTS)} images ({rate:.0f} img/s)", flush=True)

    for r in renderers.values():
        r.close()
    with (out_dir / "manifest.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["capture", "sim_tick", "camera", "robot_x", "robot_y", "robot_yaw"])
        w.writerows(manifest)

    zip_path = args.out / f"pwrdrive_cams_current_vs_proposed_{stamp}.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_STORED) as z:  # JPEGs don't recompress
        z.write(out_dir / "manifest.csv", "manifest.csv")
        for folder, *_ in _VARIANTS:
            for p in sorted((out_dir / folder).iterdir()):
                z.write(p, f"{folder}/{p.name}")
    n = sum(1 for folder, *_ in _VARIANTS for _p in (out_dir / folder).iterdir())
    print(f"DONE {n} images -> {zip_path} ({zip_path.stat().st_size / 1e9:.2f} GB)")


if __name__ == "__main__":
    main()
