"""EXPERIMENT E3 — movement / temporal stability of metric-depth calibration (ONE camera).

Drives robot0 a gentle closed lap (straights + turns, up to ~2.5 m/s) while sampling the
``front_right`` camera every ~0.5 s and running the CANONICAL depth pipeline (AprilTag
anchors, E0 operating point: fp32 model.onnx / CoreML / input_hw=(392,518), default gate)
plus the oracle affine ceiling. Two runs:

  (a) SOLO    — default config, one robot, empty field.
  (b) TRAFFIC — battleroom config, robot0 (red, human) drives the same-shaped lap while the
                scripted robots run their teleop policy naturally (fuel-seeking) AND two idle
                robots are teleported into robot0's front_right frustum every ~2 s to force
                changing occlusion in-frame (documented approximation — natural traffic in
                battleroom mostly congregates at the far alliance end).

The harness (StaticScene) is static-only, so this script drives physics itself: it builds the
mesh-enabled sim exactly the way StaticScene.build does, polls the app's control sources each
tick (pwrdrive.app.cli helpers), OVERRIDES robot0's chassis with the scripted lap, and steps
the sim at 50 Hz (TICK_DT=0.02 s). Every 25 ticks (~0.5 s) it grabs the paired pinhole-RGB +
GT-depth frame and runs the pipeline. Physics/GL are single-threaded in the main thread.

Outputs (per run) to sessions/depth_calibration/E3/:
  * results.json — flat, plottable: {meta, runs:{solo:[...frames], traffic:[...frames]},
    analysis:{...}} where each frame record carries every knob + every metric + robot speed.
  * PNGs at interesting moments (tag loss, recovery, worst frame): rgb | pred inv | gt.

Run:  uv run python scripts/depth_exp/e3_movement.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np

from pwrdrive.perception.depth import DepthEstimator, StaticScene, run_frame
from pwrdrive.perception.depth.align import metric_from_relative
from pwrdrive.perception.depth.metrics import depth_metrics

# -------------------------------------------------------------------------------------
# constants
# -------------------------------------------------------------------------------------
CAM = "front_right"
TICK_DT = 0.02  # 50 Hz control tick (pwrdrive.core.match.TICK_DT).
SAMPLE_EVERY = 25  # ticks between frame grabs (~0.5 s).
LAP_SECONDS = 20.0
N_TICKS = int(round(LAP_SECONDS / TICK_DT))  # ~1000 ticks -> ~40 samples.
V_MAX = 2.5  # m/s cap on the lap.
ACCEL = 3.0  # m/s^2 gentle ramp.
WP_REACH = 0.4  # m: within this of a waypoint, advance to the next.
NEAR_M = 5.0  # near-field depth threshold (m) for near-field AbsRel.
FRONT_RIGHT_YAW_OFF = math.radians(-52.904)  # camera bearing offset from robot forward.

OUT_DIR = Path("/Users/adam/Developer/FIR/src/PWRDrive/sessions/depth_calibration/E3")

# Legal-region clamps (field ~16.5 x 8.07 m; keep >=1 m from walls).
X_LO, X_HI = 1.0, 15.5
Y_LO, Y_HI = 1.0, 7.05

# Closed rectangular laps (legal, ~4.5x3.5 m). Robot0 default spawns near the blue end
# (solo) and the red end (traffic), so each lap loops around its own start region. The
# horizontal rails sit at y=2.4 / y=5.9 to stay clear of the TRENCH LEGS (which occupy
# y in [1.38,1.58] and [6.49,6.70] within the trench x-bands, blue x[4.03,5.22] / red
# x[11.32,12.51]); the lap crosses the trench x-band only at those safe y (driving UNDER
# the trench ceiling between the legs), so the robot never collides with field structure.
LAP_SOLO = [(2.0, 2.4), (6.5, 2.4), (6.5, 5.9), (2.0, 5.9)]
LAP_TRAFFIC = [(14.5, 2.4), (10.0, 2.4), (10.0, 5.9), (14.5, 5.9)]

# Idle robots used as moving occluders for the traffic run (both are control="idle" in
# battleroom: robot2 red-idle, robot5 blue-idle -> zero command). They are teleported INTO
# robot0's front_right frustum only at the capture instant (no physics step between place
# and grab), then PARKED at open center-field spots before the next sim.step, so they create
# changing in-frame occlusion WITHOUT ever colliding with the driving robot (no solver blowup).
OCCLUDER_ROBOTS = (2, 5)
OCCLUDER_PARK = [(8.27, 1.7), (8.27, 6.5)]  # open center-field, clear of both alliance laps.


def _wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


# -------------------------------------------------------------------------------------
# lap controller (field-relative swerve: translate toward waypoint, yaw faces travel)
# -------------------------------------------------------------------------------------
def _lap_command(pose, waypoints, wp_idx, speed):
    """Return (vx, vy, omega, wp_idx, speed) for a gentle waypoint lap.

    Field-relative velocity points at the current waypoint (capped, ramped); yaw tracks the
    travel heading so corners are real turns (camera sweeps) and straights hold heading."""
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
    # ease off approaching a corner so the turn is gentle
    speed = min(speed, max(0.8, dist))
    vx = speed * math.cos(heading)
    vy = speed * math.sin(heading)
    yaw_err = _wrap(heading - yaw)
    omega = float(np.clip(2.0 * yaw_err, -1.6, 1.6))
    return vx, vy, omega, wp_idx, speed


def _clamp_legal(x, y):
    return float(np.clip(x, X_LO, X_HI)), float(np.clip(y, Y_LO, Y_HI))


def _occluder_poses(pose0, n_robots, phase):
    """Two legal poses inside robot0's front_right frustum (world bearing = yaw0 + cam off),
    at staggered distances/bearings, jittered by `phase` so occlusion changes every move."""
    x0, y0, yaw0 = pose0
    bear = yaw0 + FRONT_RIGHT_YAW_OFF
    poses = []
    specs = [(3.0, -0.18), (4.2, 0.22)]  # (distance m, bearing jitter rad)
    for k, rng_i in enumerate(OCCLUDER_ROBOTS):
        if rng_i >= n_robots:
            continue
        dist, dj = specs[k % len(specs)]
        dist += 0.6 * math.sin(phase + k)  # wobble distance across samples
        b = bear + dj + 0.18 * math.cos(phase + 2 * k)
        ox, oy = _clamp_legal(x0 + dist * math.cos(b), y0 + dist * math.sin(b))
        poses.append((rng_i, ox, oy, _wrap(b + math.pi)))  # face back toward robot0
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
# colorizers + compositor (cribbed from scripts/depth_smoke.py)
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
    cv2.putText(img, text, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def _save_panel(path, rgb, pred_inv, gt_m, caption):
    panel = np.hstack([
        _label(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), f"RGB {caption}"),
        _label(_colorize_inv(pred_inv), "pred inv-depth"),
        _label(_colorize_depth_m(gt_m), "gt depth (z,m)"),
    ])
    cv2.imwrite(str(path), panel)


# -------------------------------------------------------------------------------------
# one run
# -------------------------------------------------------------------------------------
def _near_absrel(depth_m, gt_m):
    """Near-field AbsRel over pixels with valid GT depth < NEAR_M."""
    if depth_m is None:
        return float("nan"), 0
    mask = np.isfinite(gt_m) & (gt_m > 0) & (gt_m < NEAR_M)
    if not mask.any():
        return float("nan"), 0
    m = depth_metrics(depth_m, gt_m, mask=mask)
    return float(m["absrel"]), int(m["n_valid"])


def run_one(name, config, waypoints, est, traffic=False):
    from pwrdrive.app.cli import (
        _build_auton_sources,
        _build_sources,
        _controls_from_sources,
    )
    from pwrdrive.core.sim import Controls

    print(f"\n=== E3 run: {name} (config={config}) — building mesh sim ...")
    scene = StaticScene.build(config=config)
    sim = scene._sim  # noqa: SLF001 (this script owns driving the scene)
    n_robots = sim.config.num_robots
    print(f"    num_robots={n_robots}, start pose robot0={scene.robot_pose()}")

    sources = _build_sources(sim.config, keyboard=None)
    auton_sources = _build_auton_sources(sim.config)

    # traffic: park the two occluder robots out at open center-field to start.
    if traffic:
        scene.place_robots(_park_poses(n_robots))

    frames = []
    wp_idx = 0
    speed = 0.0
    occ_phase = 0.0

    for tick in range(N_TICKS):
        pose0 = scene.robot_pose()
        # poll app control sources (scripted robots seek fuel naturally), then override robot0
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

        # -- traffic: pop occluders INTO the front_right frustum for the capture instant
        # only (mj_forward, no physics step), grab, then park them off-path before the next
        # step so the driving robot never collides with them (no solver blowup). --
        if traffic:
            occ_phase += 0.7
            placements = _occluder_poses(scene.robot_pose(), n_robots, occ_phase)
            if placements:
                scene.place_robots(placements)

        # -- sample: grab + canonical pipeline + oracle --
        rec = scene.grab(CAM)
        if traffic:  # re-park occluders off-path before the next physics step
            scene.place_robots(_park_poses(n_robots))
        res = run_frame(rec.rgb, CAM, est, anchor_source="apriltags", depth_gt=rec.depth_gt)
        st = sim.state()
        vel = st.robot_vel[0]
        speed_actual = float(math.hypot(float(vel[0]), float(vel[1])))
        n_tags = len(res.anchors) // 4
        absrel_near, n_near = _near_absrel(res.depth_m, rec.depth_gt)

        rec_dict = {
            "tick": tick,
            "t": tick * TICK_DT,
            "x": float(rec.robot_pose[0]),
            "y": float(rec.robot_pose[1]),
            "yaw": float(rec.robot_pose[2]),
            "speed_cmd": float(math.hypot(vx, vy)),
            "speed_actual": speed_actual,
            "n_tags": int(n_tags),
            "n_anchors": int(len(res.anchors)),
            "gate_ok": bool(res.verdict.ok),
            "gate_reasons": list(res.verdict.reasons),
            "align_ok": bool(res.align.ok),
            "scale": float(res.align.scale),
            "shift": float(res.align.shift),
            "condition": float(res.align.condition),
            "residual_rms": float(res.align.residual_rms),
            "n_inliers": int(res.align.n_inliers),
            "absrel": float(res.metrics["absrel"]),
            "absrel_near": absrel_near,
            "n_near": n_near,
            "delta1": float(res.metrics["delta1"]),
            "oracle_scale": float(res.metrics["oracle_scale"]),
            "oracle_shift": float(res.metrics["oracle_shift"]),
            "oracle_absrel": float(res.metrics["oracle_absrel"]),
            "latency_ms": float(res.latency_ms) if res.latency_ms is not None else None,
            "_pred_inv": res.pred_inv,  # kept in-memory only for freeze-policy sim + PNGs
            "_rgb": rec.rgb,
            "_gt": rec.depth_gt,
        }
        frames.append(rec_dict)
        print(
            f"  [{name}] t={rec_dict['t']:5.1f}s spd={speed_actual:4.2f} "
            f"tags={n_tags} cond={rec_dict['condition']:.4f} "
            f"gate={'OK ' if res.verdict.ok else 'REJ'} s={rec_dict['scale']:.4g} "
            f"absrel={rec_dict['absrel']:.3f} near={absrel_near:.3f} "
            f"orc={rec_dict['oracle_absrel']:.3f}"
        )

    scene.close()
    return frames


# -------------------------------------------------------------------------------------
# analysis
# -------------------------------------------------------------------------------------
def _freeze_policy(frames):
    """Simulate 'freeze last-good (s,t) through gaps': for each frame, if the gate rejects,
    apply the most recent gated-OK (s,t) to THIS frame's pred_inv and score near-field AbsRel
    against THIS frame's GT. Returns per-frame frozen near AbsRel + summary over gap frames."""
    last_s = last_t = None
    per_frame = []
    gap_near_absrel = []
    live_near_absrel = []
    for f in frames:
        if f["gate_ok"]:
            last_s, last_t = f["scale"], f["shift"]
            per_frame.append(f["absrel_near"])
            if np.isfinite(f["absrel_near"]):
                live_near_absrel.append(f["absrel_near"])
        else:
            if last_s is None:
                per_frame.append(float("nan"))  # no good fit seen yet -> nothing to freeze
                continue
            frozen = metric_from_relative(f["_pred_inv"], last_s, last_t)
            ar, _ = _near_absrel(frozen, f["_gt"])
            per_frame.append(ar)
            if np.isfinite(ar):
                gap_near_absrel.append(ar)
    return {
        "per_frame_frozen_near_absrel": [None if not np.isfinite(v) else round(v, 4) for v in per_frame],
        "gap_frames_frozen_near_absrel_mean": float(np.mean(gap_near_absrel)) if gap_near_absrel else None,
        "gap_frames_frozen_near_absrel_max": float(np.max(gap_near_absrel)) if gap_near_absrel else None,
        "n_gap_frames_scored": len(gap_near_absrel),
        "live_gatedok_near_absrel_mean": float(np.mean(live_near_absrel)) if live_near_absrel else None,
    }


def _gap_runs(frames):
    """Run-lengths (in frames and seconds) of consecutive gate-REJECT frames."""
    runs = []
    cur = 0
    for f in frames:
        if not f["gate_ok"]:
            cur += 1
        elif cur > 0:
            runs.append(cur)
            cur = 0
    if cur > 0:
        runs.append(cur)
    return {
        "gap_run_lengths_frames": runs,
        "gap_run_lengths_seconds": [round(r * SAMPLE_EVERY * TICK_DT, 2) for r in runs],
        "longest_gap_seconds": round(max(runs) * SAMPLE_EVERY * TICK_DT, 2) if runs else 0.0,
        "n_gaps": len(runs),
    }


def _scale_stability(frames):
    ok = [f for f in frames if f["gate_ok"]]
    s = np.array([f["scale"] for f in ok], dtype=float)
    if s.size >= 2:
        cv = float(np.std(s) / abs(np.mean(s))) if np.mean(s) != 0 else float("nan")
    else:
        cv = float("nan")
    return {
        "n_gatedok": len(ok),
        "n_total": len(frames),
        "gate_reject_rate": round(1.0 - len(ok) / max(len(frames), 1), 3),
        "scale_mean": float(np.mean(s)) if s.size else None,
        "scale_std": float(np.std(s)) if s.size else None,
        "scale_cv": cv,  # std(s)/mean(s) over gated-ok frames
        "scale_min": float(np.min(s)) if s.size else None,
        "scale_max": float(np.max(s)) if s.size else None,
    }


def _analyze(name, frames):
    return {
        "scale_stability": _scale_stability(frames),
        "gaps": _gap_runs(frames),
        "freeze_policy": _freeze_policy(frames),
        "mean_absrel_near_all": float(np.nanmean([f["absrel_near"] for f in frames])),
        "mean_absrel_gatedok": float(
            np.nanmean([f["absrel"] for f in frames if f["gate_ok"]]) if any(f["gate_ok"] for f in frames) else float("nan")
        ),
    }


def _pick_and_save_pngs(name, frames):
    """Save PNGs at: first tag-loss, first recovery-after-loss, and worst-AbsRel frame."""
    saved = []
    # worst absrel (finite)
    fin = [f for f in frames if np.isfinite(f["absrel"])]
    if fin:
        worst = max(fin, key=lambda f: f["absrel"])
        p = OUT_DIR / f"{name}_worst_t{worst['t']:.1f}_absrel{worst['absrel']:.2f}.png"
        _save_panel(p, worst["_rgb"], worst["_pred_inv"], worst["_gt"],
                    f"{name} WORST t={worst['t']:.1f}s tags={worst['n_tags']} absrel={worst['absrel']:.2f}")
        saved.append(str(p))
    # tag loss (gate ok -> not ok transition)
    for i in range(1, len(frames)):
        if frames[i - 1]["gate_ok"] and not frames[i]["gate_ok"]:
            f = frames[i]
            p = OUT_DIR / f"{name}_tagloss_t{f['t']:.1f}.png"
            _save_panel(p, f["_rgb"], f["_pred_inv"], f["_gt"],
                        f"{name} TAG-LOSS t={f['t']:.1f}s tags={f['n_tags']} {';'.join(f['gate_reasons'])[:40]}")
            saved.append(str(p))
            break
    # recovery (not ok -> ok transition)
    for i in range(1, len(frames)):
        if not frames[i - 1]["gate_ok"] and frames[i]["gate_ok"]:
            f = frames[i]
            p = OUT_DIR / f"{name}_recovery_t{f['t']:.1f}.png"
            _save_panel(p, f["_rgb"], f["_pred_inv"], f["_gt"],
                        f"{name} RECOVERY t={f['t']:.1f}s tags={f['n_tags']}")
            saved.append(str(p))
            break
    return saved


def _strip_arrays(frames):
    return [{k: v for k, v in f.items() if not k.startswith("_")} for f in frames]


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("loading ONNX depth estimator (E0 operating point: fp32 model.onnx, CoreML, 392x518) ...")
    est = DepthEstimator()  # defaults: model.onnx fp32, CoreML->CPU, input_hw=(392,518)

    solo = run_one("solo", None, LAP_SOLO, est, traffic=False)
    traffic = run_one("traffic", "configs/battleroom.toml", LAP_TRAFFIC, est, traffic=True)

    pngs = []
    pngs += _pick_and_save_pngs("solo", solo)
    pngs += _pick_and_save_pngs("traffic", traffic)

    analysis = {
        "solo": _analyze("solo", solo),
        "traffic": _analyze("traffic", traffic),
    }

    out = {
        "meta": {
            "experiment": "E3_movement_temporal_stability",
            "camera": CAM,
            "operating_point": {
                "model": "model.onnx(fp32)", "provider": est.active_provider,
                "input_hw": [392, 518], "anchor_source": "apriltags",
                "gate": "default thresholds",
            },
            "tick_dt_s": TICK_DT, "sample_every_ticks": SAMPLE_EVERY,
            "lap_seconds": LAP_SECONDS, "v_max_mps": V_MAX, "near_field_m": NEAR_M,
            "traffic_note": (
                "battleroom scripted robots run their fuel-seeking teleop naturally; ADDITIONALLY "
                "idle robots 2 and 5 are teleported into robot0's front_right frustum every ~2 s to "
                "force changing in-frame occlusion (natural battleroom traffic congregates at the far "
                "alliance end, away from robot0's lap)."
            ),
        },
        "runs": {"solo": _strip_arrays(solo), "traffic": _strip_arrays(traffic)},
        "analysis": analysis,
        "pngs": pngs,
    }
    with open(OUT_DIR / "results.json", "w") as fh:
        json.dump(out, fh, indent=2)

    print("\n==== E3 SUMMARY ====")
    for nm in ("solo", "traffic"):
        a = analysis[nm]
        ss, g, fp = a["scale_stability"], a["gaps"], a["freeze_policy"]
        print(f"[{nm}] frames={ss['n_total']} gatedok={ss['n_gatedok']} "
              f"reject_rate={ss['gate_reject_rate']} scale_cv={ss['scale_cv']:.3f} "
              f"scale=[{ss['scale_min']:.4g}..{ss['scale_max']:.4g}]")
        print(f"       gaps={g['gap_run_lengths_seconds']}s longest={g['longest_gap_seconds']}s "
              f"| freeze gap near-absrel mean={fp['gap_frames_frozen_near_absrel_mean']} "
              f"max={fp['gap_frames_frozen_near_absrel_max']} vs live={fp['live_gatedok_near_absrel_mean']}")
    print("PNGs:", *pngs, sep="\n  ")
    print("results:", OUT_DIR / "results.json")


if __name__ == "__main__":
    main()
