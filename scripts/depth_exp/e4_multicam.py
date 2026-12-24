"""EXPERIMENT E4 — all four cameras: accuracy + throughput.

Operating point (E0 documented / DepthEstimator defaults): fp32 model.onnx / CoreML EP /
392x518 / apriltag anchors / default gate. This session runs ALONE, so the throughput
numbers here are the campaign's official ones.

Part A (accuracy). At ~10 static robot0 poses (reused from E1's spread), grab ALL FOUR
cameras and run the canonical pipeline per camera (apriltag anchors + oracle affine ceiling,
scored against GT depth). We answer:
  * per-camera error profile — do the rear cameras (lower mounts, 0.25m) differ from front?
  * cross-camera consistency at the SAME pose — spread of per-camera absrel and of the
    fitted scale s across the 4 cameras. Since all 4 cams share one robot pose, per-camera
    fits are independent; if their scales agree, a shared/global scale filter is justified.
    We report both the ANCHOR-fit s (what the robot actually recovers) and the ORACLE s
    (the network's true best-fit scale per view) so scale disagreement is attributed to
    anchoring vs the network/view.

Part B (throughput — the compute answer). With the E0 operating point:
  * B1: sustained 4-camera round-robin on ONE DepthEstimator (sequential), 60+ frames —
        mean/p90 per-frame latency, effective Hz per camera, process RSS.
  * B2: TWO instances — (a) both loaded, RSS cost; (b) two threads running concurrently,
        to see whether onnxruntime/CoreML actually parallelizes run() or serializes it.
  * B3: realistic end-to-end (grab -> predict -> anchor -> fit) per camera in the live sim
        loop — the true achievable per-camera Hz on this M3 Max.

PNGs: a 4-camera mosaic at a clean pose and one at a heavy-occlusion pose (blockers teleported
in front of robot0). Writes results.json (flat, plottable) to sessions/depth_calibration/E4/.
Run: uv run python scripts/depth_exp/e4_multicam.py
"""

from __future__ import annotations

import json
import os
import subprocess
import threading
import time
from pathlib import Path

import cv2
import mujoco
import numpy as np

from pwrdrive.perception.depth import (
    DepthEstimator,
    StaticScene,
    anchors_from_apriltags,
    run_frame,
    save_frames,
)
from pwrdrive.perception.depth.harness import FrameRecord
from pwrdrive.render.cameras import CAMERA_ORDER, camera_name

OUT = Path("/Users/adam/Developer/FIR/src/PWRDrive/sessions/depth_calibration/E4")
FRAMES_NPZ = OUT / "frames.npz"
INPUT_HW = (392, 518)  # E0 operating point
NEAR_M = 5.0

# 10 poses reused from E1's field-spread sweep (mix of tag visibilities).
POSES: list[tuple[float, float, float]] = [
    (1.914, 4.423, 0.572),
    (1.573, 6.535, 1.329),
    (5.096, 1.696, 2.683),
    (4.702, 6.604, -2.373),
    (8.566, 7.000, -0.079),
    (14.967, 1.555, 2.889),
    (14.692, 4.335, -2.376),
    (2.455, 7.000, 0.599),
    (6.560, 6.500, -2.922),
    (7.630, 2.487, -1.808),
]


def _rss_mb(pid: int | None = None) -> float:
    """Current resident set size (MB) via ps (macOS ps reports RSS in KB)."""
    pid = pid if pid is not None else os.getpid()
    try:
        out = subprocess.check_output(["/bin/ps", "-o", "rss=", "-p", str(pid)])
        return float(out.strip()) / 1024.0
    except Exception:
        return float("nan")


# ----------------------------------------------------------------- capture (GL thread)
def capture() -> list[FrameRecord]:
    """Grab all 4 cameras at each pose; returns 40 FrameRecords (pose-major, cam-minor)."""
    if FRAMES_NPZ.is_file():
        from pwrdrive.perception.depth import load_frames

        print(f"[capture] reusing {FRAMES_NPZ}")
        return load_frames(FRAMES_NPZ)

    print(f"[capture] building static scene for {len(POSES)} poses x 4 cams ...")
    scene = StaticScene.build()
    records: list[FrameRecord] = []
    try:
        for k, (x, y, yaw) in enumerate(POSES):
            scene.place_robots([(0, x, y, yaw)])
            for cam in CAMERA_ORDER:
                rec = scene.grab(cam)
                records.append(rec)
            geoms = [
                float(np.isfinite(r.depth_gt).mean()) for r in records[-4:]
            ]
            print(
                f"[capture] pose {k:2d} ({x:5.2f},{y:5.2f},{yaw:+.2f}) "
                f"geom(fl,fr,rl,rr)={[round(g, 2) for g in geoms]}"
            )
        save_frames(FRAMES_NPZ, records)
        print(f"[capture] saved {len(records)} frames -> {FRAMES_NPZ}")
    finally:
        scene.close()
    return records


# ----------------------------------------------------------------- Part A: accuracy
def near_metrics(pred_m, gt_m):
    """AbsRel over the near field (gt < NEAR_M) only."""
    from pwrdrive.perception.depth.metrics import depth_metrics

    mask = np.isfinite(gt_m) & (gt_m > 0) & (gt_m < NEAR_M)
    if mask.sum() < 100 or pred_m is None:
        return {"absrel": float("nan"), "n_valid": int(mask.sum())}
    return depth_metrics(pred_m, gt_m, mask=mask)


def part_a(records: list[FrameRecord], est: DepthEstimator) -> list[dict]:
    rows: list[dict] = []
    n_cam = len(CAMERA_ORDER)
    for pi, (px, py, pyaw) in enumerate(POSES):
        for ci, cam in enumerate(CAMERA_ORDER):
            rec = records[pi * n_cam + ci]
            n_tags = len(anchors_from_apriltags(rec.rgb, cam)) // 4
            res = run_frame(
                rec.rgb, cam, est, anchor_source="apriltags", depth_gt=rec.depth_gt
            )
            m = res.metrics
            near = near_metrics(res.depth_m, rec.depth_gt)
            rows.append(
                {
                    "pose_idx": pi,
                    "pose": [px, py, pyaw],
                    "cam": cam,
                    "cam_idx": ci,
                    "n_tags": n_tags,
                    "n_anchors": len(res.anchors),
                    "geom_frac": float(np.isfinite(rec.depth_gt).mean()),
                    "latency_ms": res.latency_ms,
                    "apr_scale": float(res.align.scale),
                    "apr_shift": float(res.align.shift),
                    "apr_condition": float(res.align.condition),
                    "apr_residual_rms": float(res.align.residual_rms),
                    "apr_align_ok": bool(res.align.ok),
                    "gate_ok": bool(res.verdict.ok),
                    "gate_reasons": list(res.verdict.reasons),
                    "apr_absrel": float(m["absrel"]),
                    "apr_rmse": float(m["rmse"]),
                    "apr_delta1": float(m["delta1"]),
                    "apr_absrel_near": float(near["absrel"]),
                    "oracle_scale": float(m["oracle_scale"]),
                    "oracle_shift": float(m["oracle_shift"]),
                    "oracle_absrel": float(m["oracle_absrel"]),
                    "oracle_delta1": float(m["oracle_delta1"]),
                }
            )
            print(
                f"[A] pose {pi} {cam:11s} tags={n_tags} gate={res.verdict.ok} "
                f"apr_absrel={m['absrel']:.3f} oracle={m['oracle_absrel']:.3f} "
                f"s={res.align.scale:.4f} os={m['oracle_scale']:.4f}"
            )
    return rows


def summarize_a(rows: list[dict]) -> dict:
    def finite(xs):
        return [x for x in xs if x is not None and np.isfinite(x)]

    per_cam = {}
    for cam in CAMERA_ORDER:
        cr = [r for r in rows if r["cam"] == cam]
        gated = [r for r in cr if r["gate_ok"]]
        anchored = [r for r in cr if r["apr_align_ok"]]
        per_cam[cam] = {
            "n_frames": len(cr),
            "n_tags_total": sum(r["n_tags"] for r in cr),
            "n_frames_with_tags": sum(1 for r in cr if r["n_tags"] > 0),
            "n_gate_pass": len(gated),
            "median_apr_absrel_anchored": float(
                np.median(finite([r["apr_absrel"] for r in anchored]))
            )
            if anchored
            else None,
            "median_apr_absrel_gated": float(
                np.median(finite([r["apr_absrel"] for r in gated]))
            )
            if gated
            else None,
            "median_apr_absrel_near_gated": float(
                np.median(finite([r["apr_absrel_near"] for r in gated]))
            )
            if gated
            else None,
            "median_oracle_absrel": float(
                np.median(finite([r["oracle_absrel"] for r in cr]))
            ),
            "median_oracle_scale": float(
                np.median(finite([r["oracle_scale"] for r in cr]))
            ),
        }

    # Cross-camera consistency at the same pose.
    per_pose = []
    for pi in range(len(POSES)):
        pr = [r for r in rows if r["pose_idx"] == pi]
        anchor_s = [r["apr_scale"] for r in pr if r["apr_align_ok"]]
        oracle_s = [r["oracle_scale"] for r in pr if np.isfinite(r["oracle_scale"])]
        gated_absrel = [r["apr_absrel"] for r in pr if r["gate_ok"]]

        def cv(xs):
            xs = [x for x in xs if np.isfinite(x)]
            if len(xs) < 2:
                return None
            return float(np.std(xs) / abs(np.mean(xs))) if np.mean(xs) != 0 else None

        per_pose.append(
            {
                "pose_idx": pi,
                "n_cams_gate_pass": sum(1 for r in pr if r["gate_ok"]),
                "n_cams_anchored": len(anchor_s),
                "anchor_s_values": [round(s, 4) for s in anchor_s],
                "anchor_s_cv": cv(anchor_s),
                "oracle_s_values": [round(s, 4) for s in oracle_s],
                "oracle_s_cv": cv(oracle_s),
                "gated_absrel_spread": (
                    float(max(gated_absrel) - min(gated_absrel))
                    if len(gated_absrel) >= 2
                    else None
                ),
            }
        )

    # Global consistency: pooled CV of oracle scale across all cams within poses.
    oracle_cvs = [p["oracle_s_cv"] for p in per_pose if p["oracle_s_cv"] is not None]
    anchor_cvs = [p["anchor_s_cv"] for p in per_pose if p["anchor_s_cv"] is not None]
    return {
        "per_cam": per_cam,
        "per_pose": per_pose,
        "median_oracle_s_cv_across_cams": float(np.median(oracle_cvs))
        if oracle_cvs
        else None,
        "median_anchor_s_cv_across_cams": float(np.median(anchor_cvs))
        if anchor_cvs
        else None,
    }


# ----------------------------------------------------------------- Part B: throughput
def b1_round_robin(records: list[FrameRecord], est: DepthEstimator, n_frames=64) -> dict:
    """Sequential 4-cam round-robin on ONE estimator; pure inference (pre-grabbed RGB)."""
    rgbs = [records[i].rgb for i in range(len(CAMERA_ORDER))]  # pose0, all 4 cams
    # warmup
    est.predict(rgbs[0])
    lat = []
    rss0 = _rss_mb()
    t0 = time.perf_counter()
    for k in range(n_frames):
        rgb = rgbs[k % 4]
        s = time.perf_counter()
        est.predict(rgb)
        lat.append((time.perf_counter() - s) * 1000.0)
    wall = time.perf_counter() - t0
    rss1 = _rss_mb()
    lat = np.array(lat)
    return {
        "n_frames": n_frames,
        "mean_ms": float(lat.mean()),
        "median_ms": float(np.median(lat)),
        "p90_ms": float(np.percentile(lat, 90)),
        "p99_ms": float(np.percentile(lat, 99)),
        "wall_s": float(wall),
        "throughput_fps_total": float(n_frames / wall),
        "hz_per_camera": float(n_frames / wall / 4.0),
        "rss_mb_before": rss0,
        "rss_mb_after": rss1,
    }


def b2_two_instances(records: list[FrameRecord], n_frames=48) -> dict:
    """Two estimators: (a) RSS with both loaded; (b) concurrent 2-thread throughput."""
    rgbs = [records[i].rgb for i in range(len(CAMERA_ORDER))]
    rss_1 = _rss_mb()
    est_a = DepthEstimator(input_hw=INPUT_HW)
    est_a.predict(rgbs[0])
    rss_after_a = _rss_mb()
    est_b = DepthEstimator(input_hw=INPUT_HW)
    est_b.predict(rgbs[0])
    rss_after_b = _rss_mb()

    # Concurrent: two threads, each its own estimator, each does n_frames predicts.
    results = {}

    def worker(name, est):
        t0 = time.perf_counter()
        for k in range(n_frames):
            est.predict(rgbs[k % 4])
        results[name] = time.perf_counter() - t0

    t0 = time.perf_counter()
    ta = threading.Thread(target=worker, args=("a", est_a))
    tb = threading.Thread(target=worker, args=("b", est_b))
    ta.start()
    tb.start()
    ta.join()
    tb.join()
    concurrent_wall = time.perf_counter() - t0
    rss_concurrent = _rss_mb()

    # Sequential baseline on one of them for comparison.
    t0 = time.perf_counter()
    for k in range(n_frames):
        est_a.predict(rgbs[k % 4])
    seq_wall_one = time.perf_counter() - t0

    total_frames = 2 * n_frames
    return {
        "n_frames_per_thread": n_frames,
        "rss_mb_one_instance": rss_after_a,
        "rss_mb_two_instances": rss_after_b,
        "rss_mb_delta_second_instance": rss_after_b - rss_after_a,
        "concurrent_wall_s": float(concurrent_wall),
        "concurrent_throughput_fps": float(total_frames / concurrent_wall),
        "sequential_one_thread_wall_s_for_n": float(seq_wall_one),
        "sequential_equiv_fps": float(n_frames / seq_wall_one),
        "parallel_speedup_vs_sequential": float(
            (2 * n_frames / concurrent_wall) / (n_frames / seq_wall_one)
        ),
        "rss_mb_during_concurrent": rss_concurrent,
    }


def b3_end_to_end(scene: StaticScene, est: DepthEstimator, n_rounds=16) -> dict:
    """Realistic loop in the live GL thread: grab->predict->anchor->fit, all 4 cams."""
    stages = {"grab": [], "predict": [], "anchor_fit": [], "total": []}
    # cycle robot0 through a few poses to vary the scene
    poses = POSES[:4]
    t0 = time.perf_counter()
    count = 0
    for rnd in range(n_rounds):
        scene.place_robots([(0, *poses[rnd % len(poses)])])
        for cam in CAMERA_ORDER:
            ts = time.perf_counter()
            rec = scene.grab(cam)
            tg = time.perf_counter()
            res = run_frame(rec.rgb, cam, est, anchor_source="apriltags")
            tp = time.perf_counter()
            stages["grab"].append((tg - ts) * 1000.0)
            stages["predict"].append((res.latency_ms or 0.0))
            stages["anchor_fit"].append((tp - tg) * 1000.0 - (res.latency_ms or 0.0))
            stages["total"].append((tp - ts) * 1000.0)
            count += 1
    wall = time.perf_counter() - t0
    out = {"n_frames": count, "wall_s": float(wall)}
    for k, v in stages.items():
        v = np.array(v)
        out[f"{k}_mean_ms"] = float(v.mean())
        out[f"{k}_p90_ms"] = float(np.percentile(v, 90))
    out["hz_per_camera_e2e"] = float(count / wall / 4.0)
    out["throughput_fps_e2e"] = float(count / wall)
    out["rss_mb"] = _rss_mb()
    return out


# ----------------------------------------------------------------- PNG mosaics
def _colorize_inv(inv: np.ndarray) -> np.ndarray:
    finite = np.isfinite(inv)
    lo, hi = np.percentile(inv[finite], [2, 98]) if finite.any() else (0.0, 1.0)
    norm = np.clip((inv - lo) / max(hi - lo, 1e-9), 0, 1)
    return cv2.applyColorMap((norm * 255).astype(np.uint8), cv2.COLORMAP_TURBO)


def _colorize_depth_m(depth: np.ndarray) -> np.ndarray:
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
    cv2.rectangle(img, (0, 0), (img.shape[1], 24), (0, 0, 0), -1)
    cv2.putText(
        img, text, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA
    )
    return img


def mosaic(scene: StaticScene, est: DepthEstimator, path: Path, title: str):
    """4 rows (one per camera) x 3 cols (RGB | pred inv | GT depth)."""
    rows = []
    for cam in CAMERA_ORDER:
        rec = scene.grab(cam)
        res = run_frame(rec.rgb, cam, est, anchor_source="apriltags", depth_gt=rec.depth_gt)
        rgb_bgr = cv2.cvtColor(rec.rgb, cv2.COLOR_RGB2BGR)
        # draw anchor dots
        for a in res.anchors:
            cv2.circle(rgb_bgr, (int(a.u), int(a.v)), 4, (0, 255, 0), -1)
        pred_bgr = _colorize_inv(res.pred_inv)
        gt_bgr = _colorize_depth_m(rec.depth_gt)
        ab = res.metrics["absrel"]
        lab = f"{cam} tags={len(res.anchors)//4} gate={res.verdict.ok} absrel={ab:.2f}"
        row = np.hstack(
            [_label(rgb_bgr, lab), _label(pred_bgr, "pred inv"), _label(gt_bgr, "GT z(m)")]
        )
        rows.append(row)
    panel = np.vstack(rows)
    banner = np.zeros((28, panel.shape[1], 3), np.uint8)
    cv2.putText(
        banner, title, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA
    )
    panel = np.vstack([banner, panel])
    cv2.imwrite(str(path), panel)
    print(f"[png] wrote {path}")


def occlude_scene(scene: StaticScene):
    """Teleport blockers ~1m in front of robot0's front cameras for the heavy-occ mosaic."""
    # robot0 at a central pose; read each camera's world bearing and drop a robot in front.
    scene.place_robots([(0, 8.0, 4.1, 0.0)])
    m, d = scene._sim.model, scene._sim._data
    blockers = [1, 2, 3, 4]
    for bi, cam in zip(blockers, CAMERA_ORDER):
        cid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, camera_name(0, cam))
        cpos = np.array(d.cam_xpos[cid], float)
        cmat = np.array(d.cam_xmat[cid], float).reshape(3, 3)
        fwd = -cmat[:, 2]  # camera looks down -z of its frame
        fwd[2] = 0.0
        n = np.linalg.norm(fwd)
        if n < 1e-6:
            continue
        fwd /= n
        tgt = cpos[:2] + fwd[:2] * 1.1
        qa = scene._qpos_adr[bi]
        d.qpos[qa + 0] = float(tgt[0])
        d.qpos[qa + 1] = float(tgt[1])
        yaw = np.arctan2(-fwd[1], -fwd[0])
        d.qpos[qa + 3 : qa + 7] = [np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]
    # park robot5 out of the way
    qa = scene._qpos_adr[5]
    d.qpos[qa + 0] = 1.3
    d.qpos[qa + 1] = 7.7
    mujoco.mj_forward(m, d)


# ----------------------------------------------------------------- main
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    records = capture()

    print("[main] loading DepthEstimator (fp32/CoreML/392x518) ...")
    est = DepthEstimator(input_hw=INPUT_HW)
    print(f"[main] provider={est.active_provider}")

    print("=== Part A: accuracy across 4 cameras ===")
    a_rows = part_a(records, est)
    a_summary = summarize_a(a_rows)

    print("=== Part B1: round-robin, one instance ===")
    b1 = b1_round_robin(records, est, n_frames=64)
    print(json.dumps(b1, indent=2))

    print("=== Part B2: two instances ===")
    b2 = b2_two_instances(records, n_frames=48)
    print(json.dumps(b2, indent=2))

    print("=== Part B3: end-to-end live loop ===")
    # Rebuild scene in THIS (main) thread for the live loop + mosaics.
    scene = StaticScene.build(config="configs/battleroom.toml")
    try:
        b3 = b3_end_to_end(scene, est, n_rounds=16)
        print(json.dumps(b3, indent=2))

        print("=== mosaics ===")
        # good pose: max total anchors across cams from Part A
        best_pose = max(
            range(len(POSES)),
            key=lambda pi: sum(
                r["n_anchors"] for r in a_rows if r["pose_idx"] == pi and r["gate_ok"]
            ),
        )
        scene.place_robots([(0, *POSES[best_pose])])
        # park other robots away for the clean mosaic
        for bi in range(1, 6):
            qa = scene._qpos_adr[bi]
            scene._sim._data.qpos[qa + 0] = 1.2 + 0.3 * bi
            scene._sim._data.qpos[qa + 1] = 7.7
        mujoco.mj_forward(scene._sim.model, scene._sim._data)
        mosaic(scene, est, OUT / "mosaic_clean.png", f"E4 clean pose {best_pose} {POSES[best_pose]}")

        occlude_scene(scene)
        mosaic(scene, est, OUT / "mosaic_occluded.png", "E4 heavy occlusion (blockers ~1.1m in front)")
    finally:
        scene.close()

    runtime = time.perf_counter() - t_start
    result = {
        "meta": {
            "experiment": "E4",
            "cameras": list(CAMERA_ORDER),
            "operating_point": {
                "precision": "fp32",
                "provider": est.active_provider,
                "input_hw": list(INPUT_HW),
                "anchor_source": "apriltags",
            },
            "n_poses": len(POSES),
            "poses": POSES,
            "runtime_s": runtime,
        },
        "part_a_per_frame": a_rows,
        "part_a_summary": a_summary,
        "part_b1_round_robin_one_instance": b1,
        "part_b2_two_instances": b2,
        "part_b3_end_to_end": b3,
    }
    with open(OUT / "results.json", "w") as f:
        json.dump(result, f, indent=2)
    print(f"[main] wrote {OUT / 'results.json'}  runtime={runtime:.1f}s")

    # console summary
    print("\n" + "=" * 70)
    print("E4 SUMMARY")
    print("=" * 70)
    for cam in CAMERA_ORDER:
        c = a_summary["per_cam"][cam]
        print(
            f"{cam:11s} tags={c['n_tags_total']:2d} gate_pass={c['n_gate_pass']}/10 "
            f"apr_absrel(gated)={c['median_apr_absrel_gated']} "
            f"oracle_absrel={c['median_oracle_absrel']:.3f}"
        )
    print(
        f"median oracle-scale CV across cams @same pose: "
        f"{a_summary['median_oracle_s_cv_across_cams']}"
    )
    print(
        f"B1 one-instance: {b1['median_ms']:.0f}ms median, p90 {b1['p90_ms']:.0f}ms, "
        f"{b1['hz_per_camera']:.2f} Hz/cam, RSS {b1['rss_mb_after']:.0f}MB"
    )
    print(
        f"B2 two-inst: +{b2['rss_mb_delta_second_instance']:.0f}MB, "
        f"parallel speedup {b2['parallel_speedup_vs_sequential']:.2f}x"
    )
    print(
        f"B3 e2e: {b3['hz_per_camera_e2e']:.2f} Hz/cam, "
        f"total {b3['total_mean_ms']:.0f}ms (grab {b3['grab_mean_ms']:.0f} + "
        f"predict {b3['predict_mean_ms']:.0f} + anchor/fit {b3['anchor_fit_mean_ms']:.0f})"
    )


if __name__ == "__main__":
    main()
