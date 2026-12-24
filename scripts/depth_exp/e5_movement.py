"""EXPERIMENT E5 — GPS-delocalized GEOMETRY anchoring while DRIVING, with realistic GPS drift.

The pivot experiment. E1-E3 studied AprilTag anchoring and found it structurally fragile:
tags vanish 35-50% of a lap (blackouts up to 8.5 s), the gate is blind to partial occlusion,
and scale wanders (CV 0.49/0.75). E5 re-runs the E3 movement scenario with the team-design
PRIMARY method instead — :class:`FieldGeometryAnchorSource` (estimated global pose + known
static field CAD -> hundreds of dense metric anchors, ZERO tags required) — and asks whether
the failures E3 catalogued become non-events.

The honest part is the pose. Geometry anchoring is only as good as the "GPS" pose it renders
from, so we do NOT feed it the true pose. We emulate the pos-extrapolator EKF: a drifting
pose estimate that snaps back toward ~6 cm / 1 deg whenever a tag is visible (conservative
proxy: a tag in THE SAMPLED camera; the real robot has 4 cameras so this UNDER-counts tag
availability and over-states drift) and random-walks outward at ~5 cm/s and ~0.5 deg/s during
tag-blind stretches, capped at 34 cm / 5 deg (the E2E blind-traverse figure). Every frame is
scored THREE ways from the SAME cached network prediction:

  * geometry (drift)  — anchors rendered from the drifting EKF pose estimate (realistic).
  * geometry@true     — anchors rendered from the TRUE pose (control: isolates drift error
                        from network + anchor-geometry error).
  * apriltags         — the E1-E3 baseline, for a head-to-head on the same frames.

Two runs, cribbed from E3: SOLO (default config, empty field) and TRAFFIC (battleroom, with
idle robots teleported into the front_right frustum at each capture to force changing in-frame
occlusion — the documented E3 approximation, since natural battleroom traffic congregates at
the far alliance end). The geometry source's PRIVATE tableau parks every other robot below the
floor, so an occluder in the real RGB is UNKNOWN to the prediction and must show up as fit
outliers — the outlier_fraction that the tag gate structurally lacked.

Outputs to sessions/depth_calibration/E5_movement/:
  * results.json — {meta, runs:{solo,traffic}:[per-frame records, each carrying the logged
    instantaneous pose error + all three series' fit/gate/accuracy], analysis:{...}}.
  * PNGs at the deepest tag-blackout, the worst-drift frame, and a traffic-occlusion frame.

Run:  uv run python scripts/depth_exp/e5_movement.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np

from pwrdrive.perception.depth import (
    DepthEstimator,
    FieldGeometryAnchorSource,
    StaticScene,
    anchors_from_apriltags,
    anchors_to_arrays,
    depth_metrics,
    fit_scale_shift,
    gate_frame,
    metric_from_relative,
    oracle_scale_shift,
)

# -------------------------------------------------------------------------------------
# constants (movement scenario cribbed from scripts/depth_exp/e3_movement.py)
# -------------------------------------------------------------------------------------
CAM = "front_right"
TICK_DT = 0.02  # 50 Hz control tick (pwrdrive.core.match.TICK_DT).
SAMPLE_EVERY = 25  # ticks between frame grabs.
SAMPLE_DT = SAMPLE_EVERY * TICK_DT  # 0.5 s between samples (drift integration step).
LAP_SECONDS = 20.0
N_TICKS = int(round(LAP_SECONDS / TICK_DT))  # ~1000 ticks -> ~40 samples.
V_MAX = 2.5
ACCEL = 3.0
WP_REACH = 0.4
NEAR_M = 5.0
FRONT_RIGHT_YAW_OFF = math.radians(-52.904)
DRIFT_SEED = 20260712  # reproducible EKF-drift emulation.

# EKF-drift emulation parameters (from the campaign brief / E2E baseline).
POSE_TAG_POS_M = 0.06  # snap-back position error with a tag visible (~6 cm).
POSE_TAG_POS_SD = 0.015
POSE_TAG_YAW_DEG = 1.0  # snap-back heading error with a tag visible (~1 deg).
POSE_DRIFT_POS_MPS = 0.05  # blind-traverse position drift growth (~5 cm/s).
POSE_DRIFT_YAW_DPS = 0.5  # blind-traverse heading drift growth (~0.5 deg/s).
POSE_CAP_POS_M = 0.34  # blind-traverse position cap (E2E figure).
POSE_CAP_YAW_DEG = 5.0  # blind-traverse heading cap.

OUT_DIR = Path("/Users/adam/Developer/FIR/src/PWRDrive/sessions/depth_calibration/E5_movement")

X_LO, X_HI = 1.0, 15.5
Y_LO, Y_HI = 1.0, 7.05
LAP_SOLO = [(2.0, 2.4), (6.5, 2.4), (6.5, 5.9), (2.0, 5.9)]
LAP_TRAFFIC = [(14.5, 2.4), (10.0, 2.4), (10.0, 5.9), (14.5, 5.9)]
OCCLUDER_ROBOTS = (2, 5)
OCCLUDER_PARK = [(8.27, 1.7), (8.27, 6.5)]


def _wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


# -------------------------------------------------------------------------------------
# lap controller (identical shape to E3)
# -------------------------------------------------------------------------------------
def _lap_command(pose, waypoints, wp_idx, speed):
    x, y, yaw = pose
    tx, ty = waypoints[wp_idx]
    dx, dy = tx - x, ty - y
    dist = math.hypot(dx, dy)
    if dist < WP_REACH:
        wp_idx = (wp_idx + 1) % len(waypoints)
        tx, ty = waypoints[wp_idx]
        dx, dy = tx - x, ty - y
        dist = math.hypot(dx, dy)
    heading = math.atan2(dy, dx)
    speed = min(speed + ACCEL * TICK_DT, V_MAX)
    speed = min(speed, max(0.8, dist))
    vx = speed * math.cos(heading)
    vy = speed * math.sin(heading)
    yaw_err = _wrap(heading - yaw)
    omega = float(np.clip(2.0 * yaw_err, -1.6, 1.6))
    return vx, vy, omega, wp_idx, speed


def _clamp_legal(x, y):
    return float(np.clip(x, X_LO, X_HI)), float(np.clip(y, Y_LO, Y_HI))


def _occluder_poses(pose0, n_robots, phase):
    x0, y0, yaw0 = pose0
    bear = yaw0 + FRONT_RIGHT_YAW_OFF
    poses = []
    specs = [(3.0, -0.18), (4.2, 0.22)]
    for k, rng_i in enumerate(OCCLUDER_ROBOTS):
        if rng_i >= n_robots:
            continue
        dist, dj = specs[k % len(specs)]
        dist += 0.6 * math.sin(phase + k)
        b = bear + dj + 0.18 * math.cos(phase + 2 * k)
        ox, oy = _clamp_legal(x0 + dist * math.cos(b), y0 + dist * math.sin(b))
        poses.append((rng_i, ox, oy, _wrap(b + math.pi)))
    return poses


def _park_poses(n_robots):
    out = []
    for k, rng_i in enumerate(OCCLUDER_ROBOTS):
        if rng_i >= n_robots:
            continue
        px, py = OCCLUDER_PARK[k % len(OCCLUDER_PARK)]
        out.append((rng_i, px, py, 0.0))
    return out


# -------------------------------------------------------------------------------------
# EKF-drift emulation of the "GPS" pose estimate
# -------------------------------------------------------------------------------------
class PoseDrift:
    """Instantaneous pose-estimate error, tag-gated snap-back + blind random walk.

    Position error is stored as (magnitude, direction); heading error as a signed angle whose
    magnitude grows while blind. With a tag visible we resample a fresh ~6 cm / 1 deg error;
    blind, the magnitudes grow linearly at ~5 cm/s / ~0.5 deg/s (direction random-walks) up to
    the 34 cm / 5 deg E2E cap. ``offset(true_pose)`` returns the est_pose and logs the error."""

    def __init__(self, rng: np.random.Generator):
        self.rng = rng
        self.pos_mag = POSE_TAG_POS_M
        self.pos_dir = float(rng.uniform(0.0, 2 * math.pi))
        self.yaw = float(rng.normal(0.0, math.radians(POSE_TAG_YAW_DEG)))
        self.blind_s = 0.0

    def step(self, tag_visible: bool):
        if tag_visible:
            self.pos_mag = abs(float(self.rng.normal(POSE_TAG_POS_M, POSE_TAG_POS_SD)))
            self.pos_dir = float(self.rng.uniform(0.0, 2 * math.pi))
            self.yaw = float(self.rng.normal(0.0, math.radians(POSE_TAG_YAW_DEG)))
            self.blind_s = 0.0
        else:
            self.blind_s += SAMPLE_DT
            self.pos_mag = min(self.pos_mag + POSE_DRIFT_POS_MPS * SAMPLE_DT, POSE_CAP_POS_M)
            self.pos_dir += float(self.rng.normal(0.0, 0.6))  # heading of the drift wanders
            sign = 1.0 if self.yaw >= 0 else -1.0
            ymag = min(abs(self.yaw) + math.radians(POSE_DRIFT_YAW_DPS) * SAMPLE_DT,
                       math.radians(POSE_CAP_YAW_DEG))
            self.yaw = sign * ymag

    def est_pose(self, true_pose):
        x, y, yaw = true_pose
        ex = self.pos_mag * math.cos(self.pos_dir)
        ey = self.pos_mag * math.sin(self.pos_dir)
        return (x + ex, y + ey, yaw + self.yaw)

    @property
    def pos_err_m(self):
        return float(self.pos_mag)

    @property
    def yaw_err_deg(self):
        return float(abs(math.degrees(self.yaw)))


# -------------------------------------------------------------------------------------
# per-series evaluation from a SINGLE cached prediction
# -------------------------------------------------------------------------------------
def _near_absrel(depth_m, gt_m):
    if depth_m is None:
        return float("nan"), 0
    mask = np.isfinite(gt_m) & (gt_m > 0) & (gt_m < NEAR_M)
    if not mask.any():
        return float("nan"), 0
    m = depth_metrics(depth_m, gt_m, mask=mask)
    return float(m["absrel"]), int(m["n_valid"])


def _evaluate(pred_inv, anchors, rgb, gt_m, *, want_depth=False):
    """Fit + gate + score one anchor set against a cached ``pred_inv``. Returns a flat dict
    (and, when ``want_depth``, the aligned metric depth map for PNGs)."""
    uv, depth = anchors_to_arrays(anchors)
    align = fit_scale_shift(pred_inv, uv, depth)  # robust=True default (rejects occluders)
    verdict = gate_frame(pred_inv, align, len(anchors), rgb)
    depth_m = metric_from_relative(pred_inv, align.scale, align.shift) if align.ok else None

    if depth_m is not None:
        m = depth_metrics(depth_m, gt_m)
        absrel = float(m["absrel"])
        delta1 = float(m["delta1"])
    else:
        absrel, delta1 = float("nan"), 0.0
    absrel_near, n_near = _near_absrel(depth_m, gt_m)

    n_a = int(len(anchors))
    outlier_fraction = (1.0 - align.n_inliers / n_a) if n_a > 0 else float("nan")
    rec = {
        "n_anchors": n_a,
        "n_inliers": int(align.n_inliers),
        "outlier_fraction": float(outlier_fraction),
        "gate_ok": bool(verdict.ok),
        "gate_reasons": list(verdict.reasons),
        "align_ok": bool(align.ok),
        "scale": float(align.scale),
        "shift": float(align.shift),
        "condition": float(align.condition),
        "residual_rms": float(align.residual_rms),
        "absrel": absrel,
        "absrel_near": absrel_near,
        "n_near": n_near,
        "delta1": delta1,
    }
    return (rec, depth_m) if want_depth else (rec, None)


# -------------------------------------------------------------------------------------
# one run
# -------------------------------------------------------------------------------------
def run_one(name, config, waypoints, est, traffic=False):
    from pwrdrive.app.cli import (
        _build_auton_sources,
        _build_sources,
        _controls_from_sources,
    )

    print(f"\n=== E5 run: {name} (config={config}) — building mesh sim ...")
    scene = StaticScene.build(config=config)
    sim = scene._sim  # noqa: SLF001
    n_robots = sim.config.num_robots
    print(f"    num_robots={n_robots}, start pose robot0={scene.robot_pose()}")

    # ONE geometry anchor source per run (own GL context, reused). Built in this thread.
    geo = FieldGeometryAnchorSource(sim)

    sources = _build_sources(sim.config, keyboard=None)
    auton_sources = _build_auton_sources(sim.config)
    if traffic:
        scene.place_robots(_park_poses(n_robots))

    drift = PoseDrift(np.random.default_rng(DRIFT_SEED))
    frames = []
    wp_idx = 0
    speed = 0.0
    occ_phase = 0.0

    for tick in range(N_TICKS):
        pose0 = scene.robot_pose()
        controls = _controls_from_sources(sources, sim.state(), n_robots, auton_sources)
        vx, vy, omega, wp_idx, speed = _lap_command(pose0, waypoints, wp_idx, speed)
        controls.chassis[0, 0] = vx
        controls.chassis[0, 1] = vy
        controls.chassis[0, 2] = omega
        controls.intake_active[0] = False
        controls.shoot[0] = False
        sim.step(controls)

        if tick % SAMPLE_EVERY != 0:
            continue

        # traffic: pop occluders into the frustum for the capture instant only.
        if traffic:
            occ_phase += 0.7
            placements = _occluder_poses(scene.robot_pose(), n_robots, occ_phase)
            if placements:
                scene.place_robots(placements)

        rec = scene.grab(CAM)
        if traffic:
            scene.place_robots(_park_poses(n_robots))

        true_pose = rec.robot_pose
        gt_m = rec.depth_gt

        # ONE network prediction, cached across all three series.
        pred_inv = est.predict(rec.rgb)
        latency_ms = est.last_latency_ms

        # tag visibility proxy (conservative: sampled camera only).
        tag_anchors = anchors_from_apriltags(rec.rgb, CAM)
        n_tags = len(tag_anchors) // 4
        tag_visible = n_tags >= 1

        # advance the EKF-drift state on THIS frame's tag visibility, then render est_pose.
        drift.step(tag_visible)
        est_pose = drift.est_pose(true_pose)

        geo_anchors_drift = geo.anchors(est_pose, CAM, rng=np.random.default_rng(0))
        geo_anchors_true = geo.anchors(true_pose, CAM, rng=np.random.default_rng(0))

        geo_rec, geo_depth = _evaluate(pred_inv, geo_anchors_drift, rec.rgb, gt_m, want_depth=True)
        geo_true_rec, _ = _evaluate(pred_inv, geo_anchors_true, rec.rgb, gt_m)
        tag_rec, _ = _evaluate(pred_inv, tag_anchors, rec.rgb, gt_m)

        # shared oracle ceiling (depends only on pred_inv + gt).
        os, ot = oracle_scale_shift(pred_inv, gt_m)
        if np.isfinite(os) and np.isfinite(ot):
            om = depth_metrics(metric_from_relative(pred_inv, os, ot), gt_m)
            oracle_absrel = float(om["absrel"])
        else:
            oracle_absrel = float("nan")

        st = sim.state()
        vel = st.robot_vel[0]
        speed_actual = float(math.hypot(float(vel[0]), float(vel[1])))

        frame = {
            "tick": tick,
            "t": tick * TICK_DT,
            "x": float(true_pose[0]),
            "y": float(true_pose[1]),
            "yaw": float(true_pose[2]),
            "speed_actual": speed_actual,
            "n_tags": int(n_tags),
            "tag_visible": bool(tag_visible),
            "pose_err_pos_m": drift.pos_err_m,
            "pose_err_yaw_deg": drift.yaw_err_deg,
            "blind_s": float(drift.blind_s),
            "oracle_absrel": oracle_absrel,
            "latency_ms": float(latency_ms) if latency_ms is not None else None,
            "geometry": geo_rec,
            "geometry_true": geo_true_rec,
            "apriltags": tag_rec,
            "_rgb": rec.rgb,
            "_pred_inv": pred_inv,
            "_gt": gt_m,
            "_geo_depth": geo_depth,
        }
        frames.append(frame)
        print(
            f"  [{name}] t={frame['t']:5.1f}s spd={speed_actual:4.2f} tags={n_tags} "
            f"blind={drift.blind_s:4.1f}s perr={drift.pos_err_m*100:4.1f}cm/{drift.yaw_err_deg:3.1f}deg "
            f"| GEO gate={'OK ' if geo_rec['gate_ok'] else 'REJ'} s={geo_rec['scale']:.3g} "
            f"absr={geo_rec['absrel']:.3f} near={geo_rec['absrel_near']:.3f} "
            f"outl={geo_rec['outlier_fraction']:.2f} "
            f"| TAG gate={'OK ' if tag_rec['gate_ok'] else 'REJ'} absr={tag_rec['absrel']:.3f} "
            f"| orc={oracle_absrel:.3f}"
        )

    geo.close()
    scene.close()
    return frames


# -------------------------------------------------------------------------------------
# analysis
# -------------------------------------------------------------------------------------
def _series(frames, key):
    return [f[key] for f in frames]


def _scale_stability(frames, key):
    ok = [f[key] for f in frames if f[key]["gate_ok"]]
    s = np.array([r["scale"] for r in ok], dtype=float)
    cv = float(np.std(s) / abs(np.mean(s))) if s.size >= 2 and np.mean(s) != 0 else float("nan")
    return {
        "n_gatedok": len(ok),
        "n_total": len(frames),
        "gate_ok_rate": round(len(ok) / max(len(frames), 1), 3),
        "scale_mean": float(np.mean(s)) if s.size else None,
        "scale_std": float(np.std(s)) if s.size else None,
        "scale_cv": cv,
        "scale_min": float(np.min(s)) if s.size else None,
        "scale_max": float(np.max(s)) if s.size else None,
    }


def _blackout_runs(frames):
    """Run-lengths of consecutive tag-blackout frames (n_tags==0), and how geometry fared."""
    runs = []
    cur, start = 0, None
    for i, f in enumerate(frames):
        if f["n_tags"] == 0:
            if cur == 0:
                start = i
            cur += 1
        elif cur > 0:
            runs.append((start, cur))
            cur = 0
    if cur > 0:
        runs.append((start, cur))
    detail = []
    for start, ln in runs:
        window = frames[start:start + ln]
        geo_ok = sum(1 for f in window if f["geometry"]["gate_ok"])
        geo_absr = [f["geometry"]["absrel"] for f in window if np.isfinite(f["geometry"]["absrel"])]
        detail.append({
            "start_t": round(window[0]["t"], 2),
            "seconds": round(ln * SAMPLE_DT, 2),
            "n_frames": ln,
            "geometry_gate_ok": geo_ok,
            "geometry_gate_ok_rate": round(geo_ok / ln, 3),
            "geometry_mean_absrel": round(float(np.mean(geo_absr)), 4) if geo_absr else None,
        })
    return {
        "n_blackouts": len(runs),
        "longest_blackout_seconds": round(max((ln for _, ln in runs), default=0) * SAMPLE_DT, 2),
        "blackout_detail": detail,
    }


def _during_tag_blackout(frames):
    """Head-to-head over frames where apriltag anchoring had NOTHING (n_tags==0)."""
    blk = [f for f in frames if f["n_tags"] == 0]
    if not blk:
        return {"n_blackout_frames": 0}
    geo_ok = sum(1 for f in blk if f["geometry"]["gate_ok"])
    tag_ok = sum(1 for f in blk if f["apriltags"]["gate_ok"])
    geo_absr = [f["geometry"]["absrel"] for f in blk if np.isfinite(f["geometry"]["absrel"])]
    geo_near = [f["geometry"]["absrel_near"] for f in blk if np.isfinite(f["geometry"]["absrel_near"])]
    return {
        "n_blackout_frames": len(blk),
        "geometry_gate_ok_rate": round(geo_ok / len(blk), 3),
        "apriltags_gate_ok_rate": round(tag_ok / len(blk), 3),
        "geometry_mean_absrel": round(float(np.mean(geo_absr)), 4) if geo_absr else None,
        "geometry_mean_absrel_near": round(float(np.mean(geo_near)), 4) if geo_near else None,
    }


def _corr(xs, ys):
    x = np.asarray(xs, dtype=float)
    y = np.asarray(ys, dtype=float)
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 3:
        return None
    if np.std(x[m]) == 0 or np.std(y[m]) == 0:
        return None
    return round(float(np.corrcoef(x[m], y[m])[0, 1]), 3)


def _error_attribution(frames):
    """Q3: absrel vs logged pose error. Q4: does residual/outlier_fraction rise with drift,
    and would a residual gate have caught the worst-drifted frames?"""
    perr = _series_flat(frames, "pose_err_pos_m")
    yerr = _series_flat(frames, "pose_err_yaw_deg")
    g_absr = [f["geometry"]["absrel"] for f in frames]
    g_near = [f["geometry"]["absrel_near"] for f in frames]
    g_resid = [f["geometry"]["residual_rms"] for f in frames]
    g_outl = [f["geometry"]["outlier_fraction"] for f in frames]
    gt_absr = [f["geometry_true"]["absrel"] for f in frames]

    # Q4 residual-gate: can residual separate the worst-accuracy frames? Define "bad" as
    # near-field absrel above 0.30 (clearly degraded relative to the ~0.2 oracle floor).
    bad = [np.isfinite(a) and a > 0.30 for a in g_near]
    resid = np.asarray(g_resid, dtype=float)
    bad_arr = np.asarray(bad, dtype=bool)
    finite_resid = np.isfinite(resid)
    sweep = []
    for X in (0.02, 0.03, 0.05, 0.08, 0.12):
        flagged = finite_resid & (resid > X)
        tp = int((flagged & bad_arr).sum())
        fp = int((flagged & ~bad_arr).sum())
        n_bad = int(bad_arr.sum())
        sweep.append({
            "residual_thr": X,
            "recall_of_bad": round(tp / n_bad, 3) if n_bad else None,
            "n_flagged": int(flagged.sum()),
            "false_positives": fp,
        })
    return {
        "corr_absrel_vs_pos_err": _corr(g_absr, perr),
        "corr_absrel_near_vs_pos_err": _corr(g_near, perr),
        "corr_absrel_vs_yaw_err": _corr(g_absr, yerr),
        "corr_residual_vs_pos_err": _corr(g_resid, perr),
        "corr_outlier_fraction_vs_pos_err": _corr(g_outl, perr),
        "corr_residual_vs_absrel_near": _corr(g_resid, g_near),
        "mean_absrel_geometry_drift": _nanmean(g_absr),
        "mean_absrel_geometry_true": _nanmean(gt_absr),
        "mean_absrel_near_geometry_drift": _nanmean(g_near),
        "mean_absrel_near_geometry_true": _nanmean([f["geometry_true"]["absrel_near"] for f in frames]),
        "n_bad_near_frames": int(bad_arr.sum()),
        "residual_gate_sweep": sweep,
    }


def _series_flat(frames, key):
    return [f[key] for f in frames]


def _nanmean(xs):
    a = np.asarray(xs, dtype=float)
    a = a[np.isfinite(a)]
    return round(float(np.mean(a)), 4) if a.size else None


def _analyze(frames):
    return {
        "scale_stability": {
            "geometry_drift": _scale_stability(frames, "geometry"),
            "geometry_true": _scale_stability(frames, "geometry_true"),
            "apriltags": _scale_stability(frames, "apriltags"),
        },
        "blackouts": _blackout_runs(frames),
        "during_tag_blackout": _during_tag_blackout(frames),
        "error_attribution": _error_attribution(frames),
        "gate_ok_rate": {
            "geometry_drift": round(sum(f["geometry"]["gate_ok"] for f in frames) / max(len(frames), 1), 3),
            "geometry_true": round(sum(f["geometry_true"]["gate_ok"] for f in frames) / max(len(frames), 1), 3),
            "apriltags": round(sum(f["apriltags"]["gate_ok"] for f in frames) / max(len(frames), 1), 3),
        },
        "mean_oracle_absrel": _nanmean([f["oracle_absrel"] for f in frames]),
    }


# -------------------------------------------------------------------------------------
# PNGs
# -------------------------------------------------------------------------------------
def _colorize_inv(inv):
    finite = np.isfinite(inv)
    lo, hi = np.percentile(inv[finite], [2, 98]) if finite.any() else (0.0, 1.0)
    norm = np.clip((inv - lo) / max(hi - lo, 1e-9), 0, 1)
    return cv2.applyColorMap((norm * 255).astype(np.uint8), cv2.COLORMAP_TURBO)


def _colorize_depth_m(depth):
    finite = np.isfinite(depth) & (depth > 0)
    inv = np.zeros_like(depth, dtype=np.float64)
    inv[finite] = 1.0 / depth[finite]
    lo, hi = np.percentile(inv[finite], [2, 98]) if finite.any() else (0.0, 1.0)
    norm = np.clip((inv - lo) / max(hi - lo, 1e-9), 0, 1)
    bgr = cv2.applyColorMap((norm * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    bgr[~finite] = 0
    return bgr


def _label(img, text):
    img = img.copy()
    cv2.rectangle(img, (0, 0), (img.shape[1], 26), (0, 0, 0), -1)
    cv2.putText(img, text, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def _save_panel(path, frame, caption):
    geo_depth = frame["_geo_depth"]
    geo_bgr = _colorize_depth_m(geo_depth) if geo_depth is not None else np.zeros_like(frame["_rgb"])
    panel = np.hstack([
        _label(cv2.cvtColor(frame["_rgb"], cv2.COLOR_RGB2BGR), f"RGB {caption}"),
        _label(_colorize_inv(frame["_pred_inv"]), "pred inv-depth"),
        _label(geo_bgr, "geometry metric depth"),
        _label(_colorize_depth_m(frame["_gt"]), "gt depth (z,m)"),
    ])
    cv2.imwrite(str(path), panel)


def _pick_pngs(runs):
    """Deepest tag-blackout (geometry working where tags had nothing), worst-drift, traffic
    occlusion (max geometry outlier_fraction in the traffic run)."""
    saved = []
    all_frames = [(nm, f) for nm, fs in runs.items() for f in fs]

    # deepest blackout: middle frame of the longest n_tags==0 run across both runs.
    best_run = None
    for nm, fs in runs.items():
        cur, start = 0, None
        for i, f in enumerate(fs):
            if f["n_tags"] == 0:
                if cur == 0:
                    start = i
                cur += 1
            elif cur > 0:
                if best_run is None or cur > best_run[2]:
                    best_run = (nm, start, cur)
                cur = 0
        if cur > 0 and (best_run is None or cur > best_run[2]):
            best_run = (nm, start, cur)
    if best_run is not None:
        nm, start, ln = best_run
        f = runs[nm][start + ln // 2]
        p = OUT_DIR / f"blackout_{nm}_t{f['t']:.1f}_run{ln}f.png"
        _save_panel(p, f, f"BLACKOUT {nm} t={f['t']:.1f}s tags=0 "
                        f"GEOgate={'OK' if f['geometry']['gate_ok'] else 'REJ'} "
                        f"absr={f['geometry']['absrel']:.2f}")
        saved.append(str(p))

    # worst drift: max pose_err_pos_m across both runs.
    nm, f = max(all_frames, key=lambda t: t[1]["pose_err_pos_m"])
    p = OUT_DIR / f"worstdrift_{nm}_t{f['t']:.1f}_{f['pose_err_pos_m']*100:.0f}cm.png"
    _save_panel(p, f, f"WORST-DRIFT {nm} t={f['t']:.1f}s "
                    f"perr={f['pose_err_pos_m']*100:.0f}cm/{f['pose_err_yaw_deg']:.1f}deg "
                    f"GEOabsr={f['geometry']['absrel']:.2f} outl={f['geometry']['outlier_fraction']:.2f}")
    saved.append(str(p))

    # traffic occlusion: max geometry outlier_fraction in the traffic run.
    tf = runs.get("traffic", [])
    if tf:
        f = max(tf, key=lambda r: (r["geometry"]["outlier_fraction"]
                                   if np.isfinite(r["geometry"]["outlier_fraction"]) else -1))
        p = OUT_DIR / f"occlusion_traffic_t{f['t']:.1f}_outl{f['geometry']['outlier_fraction']:.2f}.png"
        _save_panel(p, f, f"OCCLUSION traffic t={f['t']:.1f}s "
                        f"outl={f['geometry']['outlier_fraction']:.2f} "
                        f"GEOabsr={f['geometry']['absrel']:.2f} "
                        f"GEOgate={'OK' if f['geometry']['gate_ok'] else 'REJ'}")
        saved.append(str(p))
    return saved


def _strip(frames):
    return [{k: v for k, v in f.items() if not k.startswith("_")} for f in frames]


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("loading ONNX depth estimator (E0 operating point: fp32 model.onnx, CoreML, 392x518) ...")
    est = DepthEstimator()

    solo = run_one("solo", None, LAP_SOLO, est, traffic=False)
    traffic = run_one("traffic", "configs/battleroom.toml", LAP_TRAFFIC, est, traffic=True)
    runs = {"solo": solo, "traffic": traffic}

    pngs = _pick_pngs(runs)
    analysis = {"solo": _analyze(solo), "traffic": _analyze(traffic)}

    out = {
        "meta": {
            "experiment": "E5_movement_geometry_anchoring_with_gps_drift",
            "camera": CAM,
            "operating_point": {
                "model": "model.onnx(fp32)", "provider": est.active_provider,
                "input_hw": [392, 518],
                "series": ["geometry(drift)", "geometry@true", "apriltags"],
                "gate": "default thresholds",
            },
            "tick_dt_s": TICK_DT, "sample_every_ticks": SAMPLE_EVERY, "sample_dt_s": SAMPLE_DT,
            "lap_seconds": LAP_SECONDS, "v_max_mps": V_MAX, "near_field_m": NEAR_M,
            "drift_model": {
                "tag_visible_proxy": "n_tags>=1 in the SAMPLED camera (conservative: 1 of 4 cams)",
                "tag_snap_pos_m": POSE_TAG_POS_M, "tag_snap_yaw_deg": POSE_TAG_YAW_DEG,
                "blind_pos_growth_mps": POSE_DRIFT_POS_MPS, "blind_yaw_growth_dps": POSE_DRIFT_YAW_DPS,
                "cap_pos_m": POSE_CAP_POS_M, "cap_yaw_deg": POSE_CAP_YAW_DEG,
                "seed": DRIFT_SEED,
            },
            "e3_comparison": {"scale_cv_solo": 0.49, "scale_cv_traffic": 0.75,
                              "note": "E3 tag-anchored, front_right, same lap shape"},
            "traffic_note": (
                "battleroom scripted robots seek fuel naturally; idle robots 2 and 5 are "
                "teleported into robot0's front_right frustum at each capture instant to force "
                "changing in-frame occlusion (E3 approximation). Geometry's private tableau "
                "parks all other robots below the floor, so occluders are UNKNOWN to the "
                "prediction and surface as fit outliers."
            ),
        },
        "runs": {"solo": _strip(solo), "traffic": _strip(traffic)},
        "analysis": analysis,
        "pngs": pngs,
    }
    with open(OUT_DIR / "results.json", "w") as fh:
        json.dump(out, fh, indent=2)

    print("\n==== E5 SUMMARY ====")
    for nm in ("solo", "traffic"):
        a = analysis[nm]
        gk = a["gate_ok_rate"]
        ss = a["scale_stability"]
        blk = a["during_tag_blackout"]
        ea = a["error_attribution"]
        print(f"[{nm}] gate_ok: geo={gk['geometry_drift']} geo@true={gk['geometry_true']} "
              f"tags={gk['apriltags']}")
        print(f"       scale_cv: geo={ss['geometry_drift']['scale_cv']:.3f} "
              f"geo@true={ss['geometry_true']['scale_cv']:.3f} "
              f"tags={ss['apriltags']['scale_cv']} (E3 tag CV solo0.49/traffic0.75)")
        print(f"       during {blk.get('n_blackout_frames',0)} tag-blackout frames: "
              f"geo gate_ok={blk.get('geometry_gate_ok_rate')} absrel={blk.get('geometry_mean_absrel')} "
              f"vs tag gate_ok={blk.get('apriltags_gate_ok_rate')}")
        print(f"       absrel geo(drift)={ea['mean_absrel_geometry_drift']} "
              f"geo@true={ea['mean_absrel_geometry_true']} | "
              f"corr(absrel,pos_err)={ea['corr_absrel_vs_pos_err']} "
              f"corr(resid,pos_err)={ea['corr_residual_vs_pos_err']} "
              f"corr(outl,pos_err)={ea['corr_outlier_fraction_vs_pos_err']}")
        print(f"       longest tag-blackout={a['blackouts']['longest_blackout_seconds']}s")
    print("PNGs:", *pngs, sep="\n  ")
    print("results:", OUT_DIR / "results.json")


if __name__ == "__main__":
    main()
