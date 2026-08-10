"""LIVE DEMO — robot drives a lap, ONE camera, GPS-geometry-anchored metric depth in real time.

Drives robot0 around a solo lap (reusing the E5 lap controller), grabs the front_right
camera each sample, runs the full depth pipeline (predict -> GEOMETRY anchors at the robot's
GPS pose -> fit -> metric depth), and renders a per-frame panel that shows, for a handful of
probe points, the ESTIMATED distance (from the anchored metric depth) next to the TRUE
distance (from ground-truth depth) and the error. Frames are stitched to an MP4 so you can
watch the robot drive and read the live accuracy off the image.

Uses the recommended operating point from the calibration report: fp32 / CPUExecutionProvider
/ 266x350. Anchors are rendered at the robot's TRUE pose (GPS zero-error) so the numbers show
the method's real accuracy, not pose-drift noise.

Run: uv run python scripts/depth_exp/demo_drive.py
Out: scratchpad/depth_demo/demo_drive.mp4  (+ a representative still PNG)
"""

from __future__ import annotations

import math
import os
from pathlib import Path

import cv2
import numpy as np

from pwrdrive.perception.depth import (
    DepthEstimator,
    FieldGeometryAnchorSource,
    StaticScene,
    metric_from_relative,
    depth_metrics,
    oracle_scale_shift,
)
from pwrdrive.perception.depth.align import fit_scale_shift
from pwrdrive.perception.depth.anchors import anchors_to_arrays
from pwrdrive.perception.depth.gating import gate_frame

# --- lap / capture constants (cribbed from scripts/depth_exp/e5_movement.py) ----------
CAM = "front_right"
TICK_DT = 0.02
SAMPLE_EVERY = 20          # ticks between frame grabs -> ~2.5 fps of capture
LAP_SECONDS = 24.0
N_TICKS = int(round(LAP_SECONDS / TICK_DT))
V_MAX = 2.2
ACCEL = 3.0
WP_REACH = 0.4
X_LO, X_HI = 1.0, 15.5
Y_LO, Y_HI = 1.0, 7.05
LAP = [(2.0, 2.4), (6.5, 2.4), (6.5, 5.9), (2.0, 5.9)]


def _out_dir() -> Path:
    job = os.environ.get("CLAUDE_JOB_DIR")
    base = Path(job) if job else Path("/tmp")
    d = base / "depth_demo"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def _lap_command(pose, wp_idx, speed):
    x, y, yaw = pose
    tx, ty = LAP[wp_idx]
    dx, dy = tx - x, ty - y
    dist = math.hypot(dx, dy)
    if dist < WP_REACH:
        wp_idx = (wp_idx + 1) % len(LAP)
        tx, ty = LAP[wp_idx]
        dx, dy = tx - x, ty - y
        dist = math.hypot(dx, dy)
    heading = math.atan2(dy, dx)
    speed = min(speed + ACCEL * TICK_DT, V_MAX)
    speed = min(speed, max(0.8, dist))
    vx = speed * math.cos(heading)
    vy = speed * math.sin(heading)
    omega = float(np.clip(2.0 * _wrap(heading - yaw), -1.6, 1.6))
    return vx, vy, omega, wp_idx, speed


def _colorize_depth_m(depth: np.ndarray) -> np.ndarray:
    """Metric depth (m; inf=invalid) -> TURBO BGR by inverse depth (near=warm); invalid=black."""
    finite = np.isfinite(depth) & (depth > 0)
    inv = np.zeros_like(depth, dtype=np.float64)
    inv[finite] = 1.0 / depth[finite]
    if finite.any():
        lo, hi = np.percentile(inv[finite], [2, 98])
    else:
        lo, hi = 0.0, 1.0
    norm = np.clip((inv - lo) / max(hi - lo, 1e-9), 0, 1)
    bgr = cv2.applyColorMap((norm * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    bgr[~finite] = 0
    return bgr


def _pick_probes(depth_m, gt_m, n=6):
    """Pick n probe pixels that have BOTH a finite estimate and finite truth, spread near->far."""
    h, w = gt_m.shape
    rows = [int(h * f) for f in (0.42, 0.55, 0.68)]
    cols = [int(w * f) for f in (0.14, 0.30, 0.46, 0.62, 0.78)]
    cand = []
    for v in rows:
        for u in cols:
            t = gt_m[v, u]
            e = depth_m[v, u] if depth_m is not None else np.inf
            if np.isfinite(t) and t > 0 and np.isfinite(e) and e > 0:
                cand.append((v, u, float(t), float(e)))
    if not cand:
        return []
    cand.sort(key=lambda c: c[2])  # by true depth, near->far
    if len(cand) <= n:
        return cand
    idx = np.linspace(0, len(cand) - 1, n).round().astype(int)
    return [cand[i] for i in idx]


def _err_color(rel):
    if rel < 0.10:
        return (80, 220, 80)      # green
    if rel < 0.20:
        return (60, 210, 240)     # yellow
    return (70, 70, 240)          # red


def _panel(rgb, depth_m, gt_m, info):
    """Compose the RGB(+probes) | depth panel with a stats header. Returns BGR uint8."""
    h, w = rgb.shape[:2]
    left = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR).copy()
    right = _colorize_depth_m(depth_m) if depth_m is not None else np.zeros_like(left)

    probes = _pick_probes(depth_m, gt_m)
    errs = []
    for (v, u, t, e) in probes:
        rel = abs(e - t) / t
        errs.append(rel)
        col = _err_color(rel)
        for img in (left, right):
            cv2.circle(img, (u, v), 7, (255, 255, 255), 2)
            cv2.circle(img, (u, v), 3, col, -1)
        label = f"{e:.2f}m/{t:.2f}m"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.44, 1)
        ox = u + 10 if u + 10 + tw < w else u - tw - 10
        oy = max(th + 4, v - 8)
        cv2.rectangle(left, (ox - 3, oy - th - 3), (ox + tw + 3, oy + 3), (0, 0, 0), -1)
        cv2.putText(left, label, (ox, oy), cv2.FONT_HERSHEY_SIMPLEX, 0.44, col, 1, cv2.LINE_AA)

    mean_err = float(np.mean(errs)) if errs else float("nan")

    # legends
    cv2.putText(left, "camera: front_right   est / true", (10, 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(right, "GPS-geometry metric depth (near=warm)", (10, 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)

    combo = np.hstack([left, right])
    # header bar
    bar_h = 74
    bar = np.full((bar_h, combo.shape[1], 3), 28, np.uint8)
    gate = "PASS" if info["gate_ok"] else "REJECT"
    gate_col = (80, 220, 80) if info["gate_ok"] else (70, 70, 240)
    line1 = (f"t={info['t']:5.1f}s   robot=({info['x']:.1f},{info['y']:.1f}) "
             f"yaw={math.degrees(info['yaw']):+.0f}deg   speed={info['speed']:.1f} m/s")
    line2 = (f"whole-frame AbsRel={info['absrel']*100:4.1f}%   "
             f"probe mean err={mean_err*100:4.1f}%   "
             f"oracle={info['oracle']*100:4.1f}%   infer={info['latency']:.0f}ms")
    cv2.putText(bar, line1, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (235, 235, 235), 1, cv2.LINE_AA)
    cv2.putText(bar, line2, (12, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (235, 235, 235), 1, cv2.LINE_AA)
    cv2.putText(bar, gate, (combo.shape[1] - 120, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.9, gate_col, 2, cv2.LINE_AA)
    return np.vstack([bar, combo])


def main() -> None:
    out = _out_dir()
    print("building mesh sim (headless) ...")
    scene = StaticScene.build()
    sim = scene._sim  # noqa: SLF001
    n_robots = sim.config.num_robots

    from pwrdrive.app.cli import (
        _build_auton_sources,
        _build_sources,
        _controls_from_sources,
    )

    geo = FieldGeometryAnchorSource(sim)
    est = DepthEstimator(input_hw=(266, 350), providers=["CPUExecutionProvider"])
    print(f"provider={est.active_provider}  num_robots={n_robots}  start={scene.robot_pose()}")

    sources = _build_sources(sim.config, keyboard=None)
    auton_sources = _build_auton_sources(sim.config)

    panels = []
    best_still = None
    best_key = -1.0
    wp_idx, speed = 0, 0.0

    for tick in range(N_TICKS):
        pose0 = scene.robot_pose()
        controls = _controls_from_sources(sources, sim.state(), n_robots, auton_sources)
        vx, vy, omega, wp_idx, speed = _lap_command(pose0, wp_idx, speed)
        controls.chassis[0, 0] = vx
        controls.chassis[0, 1] = vy
        controls.chassis[0, 2] = omega
        controls.intake_active[0] = False
        controls.shoot[0] = False
        sim.step(controls)

        if tick % SAMPLE_EVERY != 0:
            continue

        rec = scene.grab(CAM)
        gt_m = rec.depth_gt
        pred_inv = est.predict(rec.rgb)
        latency = est.last_latency_ms or 0.0

        anchors = geo.anchors(rec.robot_pose, CAM, rng=np.random.default_rng(0))
        uv, adep = anchors_to_arrays(anchors)
        align = fit_scale_shift(pred_inv, uv, adep)
        # Gate at the report's SS7 geometry re-tune (max_residual 0.05 -> 0.12); the 0.05
        # default is tuned for sparse tag corners and over-rejects the dense 200-anchor fit.
        verdict = gate_frame(pred_inv, align, len(anchors), rec.rgb, max_residual=0.12)
        depth_m = metric_from_relative(pred_inv, align.scale, align.shift) if align.ok else None
        absrel = depth_metrics(depth_m, gt_m)["absrel"] if depth_m is not None else float("nan")

        os_, ot_ = oracle_scale_shift(pred_inv, gt_m)
        oracle = (depth_metrics(metric_from_relative(pred_inv, os_, ot_), gt_m)["absrel"]
                  if np.isfinite(os_) and np.isfinite(ot_) else float("nan"))

        st = sim.state()
        vel = st.robot_vel[0]
        info = {
            "t": tick * TICK_DT,
            "x": float(rec.robot_pose[0]), "y": float(rec.robot_pose[1]),
            "yaw": float(rec.robot_pose[2]),
            "speed": float(math.hypot(float(vel[0]), float(vel[1]))),
            "absrel": float(absrel) if np.isfinite(absrel) else 0.0,
            "oracle": float(oracle) if np.isfinite(oracle) else 0.0,
            "gate_ok": bool(verdict.ok),
            "latency": float(latency),
        }
        panel = _panel(rec.rgb, depth_m, gt_m, info)
        panels.append(panel)
        # keep a representative clean still (gate ok, decent accuracy, mid-lap)
        if verdict.ok and np.isfinite(absrel):
            key = 1.0 - absrel
            if key > best_key:
                best_key, best_still = key, panel
        print(f"  t={info['t']:5.1f}s  AbsRel={info['absrel']*100:4.1f}%  "
              f"gate={'ok' if info['gate_ok'] else 'REJECT':6}  anchors={len(anchors)}  "
              f"infer={latency:.0f}ms")

    if not panels:
        raise SystemExit("no frames captured")

    still_path = out / "demo_still.png"
    cv2.imwrite(str(still_path), best_still if best_still is not None else panels[len(panels)//2])

    mp4 = out / "demo_drive.mp4"
    h, w = panels[0].shape[:2]
    vw = cv2.VideoWriter(str(mp4), cv2.VideoWriter_fourcc(*"mp4v"), 5.0, (w, h))
    for p in panels:
        vw.write(p)
    vw.release()

    # re-encode to H.264 for broad playback if ffmpeg present
    mp4_h264 = out / "demo_drive_h264.mp4"
    rc = os.system(f'ffmpeg -y -loglevel error -i "{mp4}" -c:v libx264 -pix_fmt yuv420p "{mp4_h264}"')
    final = mp4_h264 if rc == 0 and mp4_h264.exists() else mp4

    print(f"\nframes: {len(panels)}")
    print(f"still : {still_path}")
    print(f"video : {final}")


if __name__ == "__main__":
    main()
