"""EXPERIMENT E4-REDO — multi-camera accuracy (geometry vs apriltags) + official throughput.

Runs ALONE, so the throughput numbers here are the campaign's official ones.

Operating point (E0-REDO conclusion): fp32 model.onnx / CPUExecutionProvider / input_hw
(266, 350). CoreML never beat CPU in E0-redo; CPU EP is the default here.

Part A (accuracy) — on the captured frames (sessions/.../E4/frames.npz, 10 poses x 4 cams,
default-config StaticScene) plus a rebuilt matching sim for FieldGeometryAnchorSource. Per
(pose, cam): predict ONCE (cache pred_inv), then anchor with BOTH sources at the SAME cached
prediction:
  * 'geometry' at the TRUE pose (GPS-delocalization; static field only, dynamics hidden)
  * 'apriltags' (detector corners)
We answer:
  * per-camera error profile (geometry vs apriltag absrel/rmse/delta1; front vs rear mounts)
  * the geometry-only observable: outlier_fraction = 1 - n_inliers/n_anchors (the disagreement
    between prediction and known static world — the occlusion signal the tag gate lacks)
  * cross-camera scale consistency at the SAME pose: spread (CV) of the fitted scale s across
    the 4 cams, for BOTH sources and the oracle. Geometry should be tighter. Answers whether a
    shared/global scale filter across cameras is justified.

Part B (throughput) at the operating point, ONE process:
  * B1: sustained 4-cam round-robin, ONE DepthEstimator, 64 frames — mean/p90 latency,
        effective Hz/camera, RSS.
  * B-geo: realistic full loop grab -> predict -> predicted_depth render -> anchors -> fit,
        per-stage cost, with the geometry MuJoCo-render sub-cost attributed separately.
  * B2: TWO DepthEstimator instances alternating (concurrent threads) — RSS delta + whether
        CPU-EP sessions actually parallelize.

Writes results.json + one 4-cam geometry-anchor mosaic (inliers green / outliers red).
Run: uv run python scripts/depth_exp/e4_redo.py
"""

from __future__ import annotations

import json
import os
import subprocess
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from pwrdrive.perception.depth import (
    DepthEstimator,
    FieldGeometryAnchorSource,
    StaticScene,
    anchors_from_apriltags,
    anchors_to_arrays,
    fit_scale_shift,
    load_frames,
    metric_from_relative,
)
from pwrdrive.perception.depth.metrics import depth_metrics, oracle_scale_shift
from pwrdrive.render.cameras import CAMERA_ORDER

OUT = Path("/Users/adam/Developer/FIR/src/PWRDrive/sessions/depth_calibration/E4")
FRAMES_NPZ = OUT / "frames.npz"

# E0-REDO operating point.
INPUT_HW = (266, 350)
PROVIDERS = ["CPUExecutionProvider"]
ANCHOR_SEED = 0  # matches pipeline._TRUTH_SEED for geometry sampling reproducibility


def _rss_mb(pid: int | None = None) -> float:
    pid = pid if pid is not None else os.getpid()
    try:
        out = subprocess.check_output(["/bin/ps", "-o", "rss=", "-p", str(pid)])
        return float(out.strip()) / 1024.0
    except Exception:
        return float("nan")


def _cv(xs: list[float]) -> float | None:
    xs = [x for x in xs if x is not None and np.isfinite(x)]
    if len(xs) < 2:
        return None
    m = float(np.mean(xs))
    return float(np.std(xs) / abs(m)) if m != 0 else None


def _median(xs) -> float | None:
    xs = [float(x) for x in xs if x is not None and np.isfinite(x)]
    return float(np.median(xs)) if xs else None


# --------------------------------------------------------------------- Part A: accuracy
def score_source(pred_inv, anchors, depth_gt):
    """Fit the cached prediction to the anchors, score metric depth against GT."""
    uv, d = anchors_to_arrays(anchors)
    align = fit_scale_shift(pred_inv, uv, d)
    out = {
        "n_anchors": int(align.n_anchors),
        "n_inliers": int(align.n_inliers),
        "outlier_fraction": (
            float(1.0 - align.n_inliers / align.n_anchors) if align.n_anchors > 0 else None
        ),
        "scale": float(align.scale),
        "shift": float(align.shift),
        "condition": float(align.condition),
        "residual_rms": float(align.residual_rms),
        "align_ok": bool(align.ok),
        "flags": list(align.flags),
        "absrel": float("nan"),
        "rmse": float("nan"),
        "delta1": 0.0,
    }
    if align.ok:
        depth_m = metric_from_relative(pred_inv, align.scale, align.shift)
        m = depth_metrics(depth_m, depth_gt)
        out.update(absrel=float(m["absrel"]), rmse=float(m["rmse"]), delta1=float(m["delta1"]))
    return out, align


def part_a(records, est, geo):
    rng = np.random.default_rng(ANCHOR_SEED)
    n_cam = len(CAMERA_ORDER)
    rows = []
    for pi in range(len(records) // n_cam):
        for ci, cam in enumerate(CAMERA_ORDER):
            rec = records[pi * n_cam + ci]
            true_pose = rec.robot_pose
            pred_inv = est.predict(rec.rgb)  # cache: one prediction, both sources

            g_anchors = geo.anchors(true_pose, cam, rng=np.random.default_rng(ANCHOR_SEED))
            g, _ = score_source(pred_inv, g_anchors, rec.depth_gt)

            a_anchors = anchors_from_apriltags(rec.rgb, cam)
            a, _ = score_source(pred_inv, a_anchors, rec.depth_gt)

            os_, ot_ = oracle_scale_shift(pred_inv, rec.depth_gt)
            oracle_absrel = float("nan")
            if np.isfinite(os_) and np.isfinite(ot_):
                om = depth_metrics(metric_from_relative(pred_inv, os_, ot_), rec.depth_gt)
                oracle_absrel = float(om["absrel"])

            rows.append(
                {
                    "pose_idx": pi,
                    "pose": list(true_pose),
                    "cam": cam,
                    "cam_idx": ci,
                    "geom_frac": float(np.isfinite(rec.depth_gt).mean()),
                    "n_tags": len(a_anchors) // 4,
                    "geometry": g,
                    "apriltags": a,
                    "oracle_scale": float(os_),
                    "oracle_shift": float(ot_),
                    "oracle_absrel": oracle_absrel,
                }
            )
            print(
                f"[A] p{pi} {cam:11s} tags={len(a_anchors)//4} | "
                f"GEO n={g['n_anchors']:3d} out={g['outlier_fraction']:.2f} "
                f"s={g['scale']:.4f} absrel={g['absrel']:.3f} ok={g['align_ok']} | "
                f"APR absrel={a['absrel']:.3f} s={a['scale']:.4f} ok={a['align_ok']} | "
                f"oracle={oracle_absrel:.3f}"
            )
    return rows


def summarize_a(rows):
    n_cam = len(CAMERA_ORDER)
    per_cam = {}
    for cam in CAMERA_ORDER:
        cr = [r for r in rows if r["cam"] == cam]
        g_ok = [r["geometry"] for r in cr if r["geometry"]["align_ok"]]
        a_ok = [r["apriltags"] for r in cr if r["apriltags"]["align_ok"]]
        per_cam[cam] = {
            "n_frames": len(cr),
            "geom_frac_median": _median([r["geom_frac"] for r in cr]),
            "n_frames_with_tags": sum(1 for r in cr if r["n_tags"] > 0),
            "geometry_align_ok": len(g_ok),
            "apriltags_align_ok": len(a_ok),
            "geometry_median_absrel": _median([g["absrel"] for g in g_ok]),
            "geometry_median_rmse": _median([g["rmse"] for g in g_ok]),
            "geometry_median_delta1": _median([g["delta1"] for g in g_ok]),
            "geometry_median_outlier_frac": _median([g["outlier_fraction"] for g in g_ok]),
            "geometry_median_n_anchors": _median([g["n_anchors"] for g in g_ok]),
            "apriltags_median_absrel": _median([a["absrel"] for a in a_ok]),
            "apriltags_median_rmse": _median([a["rmse"] for a in a_ok]),
            "apriltags_median_delta1": _median([a["delta1"] for a in a_ok]),
            "oracle_median_absrel": _median([r["oracle_absrel"] for r in cr]),
        }

    # Cross-camera scale consistency at the same pose.
    per_pose = []
    for pi in range(len(rows) // n_cam):
        pr = [r for r in rows if r["pose_idx"] == pi]
        g_s = [r["geometry"]["scale"] for r in pr if r["geometry"]["align_ok"]]
        a_s = [r["apriltags"]["scale"] for r in pr if r["apriltags"]["align_ok"]]
        o_s = [r["oracle_scale"] for r in pr if np.isfinite(r["oracle_scale"])]
        per_pose.append(
            {
                "pose_idx": pi,
                "n_cams_geometry_ok": len(g_s),
                "n_cams_apriltags_ok": len(a_s),
                "geometry_s_values": [round(s, 4) for s in g_s],
                "geometry_s_cv": _cv(g_s),
                "apriltags_s_values": [round(s, 4) for s in a_s],
                "apriltags_s_cv": _cv(a_s),
                "oracle_s_values": [round(s, 4) for s in o_s],
                "oracle_s_cv": _cv(o_s),
            }
        )

    return {
        "per_cam": per_cam,
        "per_pose": per_pose,
        "median_geometry_s_cv_across_cams": _median([p["geometry_s_cv"] for p in per_pose]),
        "median_apriltags_s_cv_across_cams": _median([p["apriltags_s_cv"] for p in per_pose]),
        "median_oracle_s_cv_across_cams": _median([p["oracle_s_cv"] for p in per_pose]),
        # pooled: full spread of every geometry-fitted scale over all poses+cams
        "geometry_scale_all_cv": _cv(
            [r["geometry"]["scale"] for r in rows if r["geometry"]["align_ok"]]
        ),
        "apriltags_scale_all_cv": _cv(
            [r["apriltags"]["scale"] for r in rows if r["apriltags"]["align_ok"]]
        ),
    }


# --------------------------------------------------------------------- Part B1: round-robin
def b1_round_robin(records, est, n_frames=64):
    """Sequential 4-cam round-robin, ONE estimator, pure inference on pre-grabbed RGB.

    Cameras cycled cam-minor across the first several poses so cache/content varies.
    """
    rgbs = [records[i].rgb for i in range(len(records))]
    est.predict(rgbs[0])  # warmup
    est.predict(rgbs[1])
    lat = []
    rss0 = _rss_mb()
    t0 = time.perf_counter()
    for k in range(n_frames):
        s = time.perf_counter()
        est.predict(rgbs[k % len(rgbs)])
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
        "hz_per_camera_4cam_roundrobin": float(n_frames / wall / 4.0),
        "rss_mb_before": rss0,
        "rss_mb_after": rss1,
    }


# --------------------------------------------------------------- B-geo: realistic full loop
def b_geometry_loop(scene, geo, est, poses, n_rounds=16):
    """grab -> predict -> predicted_depth render -> anchors -> fit, live GL thread.

    Wall-time throughput uses ONE render per frame (inside geo.anchors). The MuJoCo depth
    render sub-cost is attributed separately by timing predicted_depth() explicitly (a
    second render), so we can split 'geometry increment' into render vs sample+edge.
    """
    st = {"grab": [], "predict": [], "geo_render": [], "geo_anchors": [], "fit": [], "total": []}
    n_cam = len(CAMERA_ORDER)
    t0 = time.perf_counter()
    count = 0
    for rnd in range(n_rounds):
        pose = poses[rnd % len(poses)]
        scene.place_robots([(0, *pose)])
        for cam in CAMERA_ORDER:
            ta = time.perf_counter()
            rec = scene.grab(cam)
            tb = time.perf_counter()
            pred_inv = est.predict(rec.rgb)
            tc = time.perf_counter()
            # attribution render (separate, not in the realistic total)
            _ = geo.predicted_depth(pose, cam)
            td = time.perf_counter()
            anchors = geo.anchors(pose, cam, rng=np.random.default_rng(ANCHOR_SEED))
            te = time.perf_counter()
            uv, d = anchors_to_arrays(anchors)
            _ = fit_scale_shift(pred_inv, uv, d)
            tf = time.perf_counter()

            st["grab"].append((tb - ta) * 1000.0)
            st["predict"].append((tc - tb) * 1000.0)
            st["geo_render"].append((td - tc) * 1000.0)
            st["geo_anchors"].append((te - td) * 1000.0)  # render + sample+edge
            st["fit"].append((tf - te) * 1000.0)
            # realistic total: grab + predict + anchors(one render+sample) + fit
            st["total"].append(((tb - ta) + (tc - tb) + (te - td) + (tf - te)) * 1000.0)
            count += 1
    wall = time.perf_counter() - t0
    out = {"n_frames": count, "wall_s": float(wall)}
    for k, v in st.items():
        v = np.array(v)
        out[f"{k}_mean_ms"] = float(v.mean())
        out[f"{k}_p90_ms"] = float(np.percentile(v, 90))
    # sample+edge cost = anchors(render+sample) - render attribution
    out["geo_sample_edge_mean_ms"] = out["geo_anchors_mean_ms"] - out["geo_render_mean_ms"]
    out["geometry_increment_mean_ms"] = out["geo_anchors_mean_ms"] + out["fit_mean_ms"]
    tot_mean = out["total_mean_ms"]
    out["throughput_fps_e2e"] = float(1000.0 / tot_mean)
    out["hz_per_camera_4cam_e2e"] = float(1000.0 / tot_mean / 4.0)
    out["rss_mb"] = _rss_mb()
    return out


# --------------------------------------------------------------------- B2: two instances
def b2_two_instances(records, n_frames=48):
    rgbs = [records[i].rgb for i in range(len(CAMERA_ORDER))]
    est_a = DepthEstimator(input_hw=INPUT_HW, providers=PROVIDERS)
    est_a.predict(rgbs[0])
    rss_after_a = _rss_mb()
    est_b = DepthEstimator(input_hw=INPUT_HW, providers=PROVIDERS)
    est_b.predict(rgbs[0])
    rss_after_b = _rss_mb()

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
        "sequential_one_thread_fps": float(n_frames / seq_wall_one),
        "parallel_speedup_vs_sequential": float(
            (total_frames / concurrent_wall) / (n_frames / seq_wall_one)
        ),
        "rss_mb_during_concurrent": rss_concurrent,
    }


# --------------------------------------------------------------------- mosaic PNG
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
    cv2.rectangle(img, (0, 0), (img.shape[1], 24), (0, 0, 0), -1)
    cv2.putText(img, text, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def mosaic_geometry(records, est, geo, pose_idx, path, title):
    """4 rows (cameras) x 3 cols: RGB+geometry anchors (inlier green/outlier red) | pred inv | GT."""
    n_cam = len(CAMERA_ORDER)
    rows = []
    for ci, cam in enumerate(CAMERA_ORDER):
        rec = records[pose_idx * n_cam + ci]
        pred_inv = est.predict(rec.rgb)
        anchors = geo.anchors(rec.robot_pose, cam, rng=np.random.default_rng(ANCHOR_SEED))
        uv, d = anchors_to_arrays(anchors)
        align = fit_scale_shift(pred_inv, uv, d)
        mask = align.inlier_mask
        rgb_bgr = cv2.cvtColor(rec.rgb, cv2.COLOR_RGB2BGR)
        n_in = 0
        for i, a in enumerate(anchors):
            inlier = bool(mask[i]) if i < len(mask) else True
            n_in += int(inlier)
            color = (0, 220, 0) if inlier else (0, 0, 255)  # BGR: green / red
            cv2.circle(rgb_bgr, (int(a.u), int(a.v)), 4, color, -1)
        n_out = len(anchors) - n_in
        absrel = float("nan")
        if align.ok:
            m = depth_metrics(metric_from_relative(pred_inv, align.scale, align.shift), rec.depth_gt)
            absrel = float(m["absrel"])
        lab = (
            f"{cam} anc={len(anchors)} in={n_in} out={n_out} "
            f"s={align.scale:.3f} absrel={absrel:.2f} ok={align.ok}"
        )
        pred_bgr = _colorize_inv(pred_inv)
        gt_bgr = _colorize_depth_m(rec.depth_gt)
        row = np.hstack(
            [_label(rgb_bgr, lab), _label(pred_bgr, "pred inv"), _label(gt_bgr, "GT z(m)")]
        )
        rows.append(row)
    panel = np.vstack(rows)
    banner = np.zeros((28, panel.shape[1], 3), np.uint8)
    cv2.putText(banner, title, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    panel = np.vstack([banner, panel])
    cv2.imwrite(str(path), panel)
    print(f"[png] wrote {path}")


# --------------------------------------------------------------------- main
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    print("[main] loading captured frames ...")
    records = load_frames(FRAMES_NPZ)
    n_cam = len(CAMERA_ORDER)
    n_poses = len(records) // n_cam
    print(f"[main] {len(records)} frames = {n_poses} poses x {n_cam} cams")

    # Rebuild matching sim (default config, as captured) for the geometry anchor source,
    # and the estimator, in THIS (GL) thread.
    print("[main] building matching StaticScene (default config) + FieldGeometryAnchorSource ...")
    scene = StaticScene.build()
    geo = FieldGeometryAnchorSource(scene._sim)  # noqa: SLF001
    print(f"[main] loading DepthEstimator (fp32 / {PROVIDERS[0]} / {INPUT_HW}) ...")
    est = DepthEstimator(input_hw=INPUT_HW, providers=PROVIDERS)
    print(f"[main] active_provider={est.active_provider}")

    print("=== Part A: geometry vs apriltags accuracy across 4 cameras ===")
    a_rows = part_a(records, est, geo)
    a_summary = summarize_a(a_rows)

    print("=== Part B1: 4-cam round-robin, one instance ===")
    b1 = b1_round_robin(records, est, n_frames=64)
    print(json.dumps(b1, indent=2))

    print("=== Part B-geo: realistic grab->predict->render->anchors->fit ===")
    bgeo = b_geometry_loop(scene, geo, est, [r.robot_pose for r in records[::n_cam]], n_rounds=16)
    print(json.dumps(bgeo, indent=2))

    print("=== Part B2: two estimator instances (concurrent) ===")
    b2 = b2_two_instances(records, n_frames=48)
    print(json.dumps(b2, indent=2))

    print("=== mosaic ===")
    best_pose = max(
        range(n_poses),
        key=lambda pi: sum(
            r["geometry"]["n_inliers"] for r in a_rows if r["pose_idx"] == pi
        ),
    )
    mosaic_geometry(
        records, est, geo, best_pose, OUT / "mosaic_geometry_anchors.png",
        f"E4-REDO geometry anchors  pose {best_pose} "
        f"{tuple(round(x,2) for x in records[best_pose*n_cam].robot_pose)}  "
        f"(inlier=green outlier=red)",
    )

    scene.close()
    geo.close()

    runtime = time.perf_counter() - t_start
    result = {
        "meta": {
            "experiment": "E4-REDO",
            "cameras": list(CAMERA_ORDER),
            "operating_point": {
                "precision": "fp32",
                "provider": est.active_provider,
                "input_hw": list(INPUT_HW),
                "model": "model.onnx",
            },
            "n_poses": n_poses,
            "host": "M3 Max",
            "runtime_s": runtime,
            "notes": (
                "Part A anchors BOTH sources at ONE cached prediction per frame. "
                "Geometry uses TRUE pose. b_geometry_loop wall-total uses ONE render/frame "
                "(inside geo.anchors); geo_render_ms is a separate attribution render."
            ),
        },
        "part_a_per_frame": a_rows,
        "part_a_summary": a_summary,
        "part_b1_round_robin_one_instance": b1,
        "part_b_geometry_loop": bgeo,
        "part_b2_two_instances": b2,
    }
    with open(OUT / "results.json", "w") as f:
        json.dump(result, f, indent=2)
    print(f"[main] wrote {OUT / 'results.json'}  runtime={runtime:.1f}s")

    # console summary
    print("\n" + "=" * 74)
    print("E4-REDO SUMMARY")
    print("=" * 74)
    for cam in CAMERA_ORDER:
        c = a_summary["per_cam"][cam]
        print(
            f"{cam:11s} geoAbsRel={c['geometry_median_absrel']} "
            f"aprAbsRel={c['apriltags_median_absrel']} "
            f"oracle={c['oracle_median_absrel']} "
            f"geoOutFrac={c['geometry_median_outlier_frac']} "
            f"tags={c['n_frames_with_tags']}/{c['n_frames']}"
        )
    print(
        f"scale CV across cams @same pose: geometry={a_summary['median_geometry_s_cv_across_cams']} "
        f"apriltags={a_summary['median_apriltags_s_cv_across_cams']} "
        f"oracle={a_summary['median_oracle_s_cv_across_cams']}"
    )
    print(
        f"B1: {b1['median_ms']:.1f}ms median, p90 {b1['p90_ms']:.1f}ms, "
        f"{b1['throughput_fps_total']:.1f} fps total -> "
        f"{b1['hz_per_camera_4cam_roundrobin']:.2f} Hz/cam (4-cam RR), RSS {b1['rss_mb_after']:.0f}MB"
    )
    print(
        f"B-geo e2e: total {bgeo['total_mean_ms']:.1f}ms/frame "
        f"(grab {bgeo['grab_mean_ms']:.1f} + predict {bgeo['predict_mean_ms']:.1f} + "
        f"geoRender {bgeo['geo_render_mean_ms']:.1f} + sample {bgeo['geo_sample_edge_mean_ms']:.1f} + "
        f"fit {bgeo['fit_mean_ms']:.2f}) -> {bgeo['throughput_fps_e2e']:.1f} fps total, "
        f"{bgeo['hz_per_camera_4cam_e2e']:.2f} Hz/cam"
    )
    print(
        f"B2: +{b2['rss_mb_delta_second_instance']:.0f}MB for 2nd instance, "
        f"concurrent {b2['concurrent_throughput_fps']:.1f} fps, "
        f"speedup {b2['parallel_speedup_vs_sequential']:.2f}x vs sequential"
    )


if __name__ == "__main__":
    main()
