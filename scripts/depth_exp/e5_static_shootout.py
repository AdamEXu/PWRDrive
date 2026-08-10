"""EXPERIMENT E5 — anchor-source shootout + pose-error sensitivity (GPS-delocalization).

The pivot experiment. Denis's team design REJECTED AprilTag anchoring as primary in favor
of GPS-delocalization: anchor the network's relative depth to the KNOWN static field
geometry rendered from the estimated global ("GPS") pose. E1-E3 characterized the tag
baseline; E5 asks whether geometry anchoring beats it and how it degrades as the GPS pose
gets noisy.

Reuses E1's 25 captured static frames (front_right; rgb + gt depth + true pose stored in
frames.npz). It does NOT re-render them. It builds a matching sim ONLY to construct one
FieldGeometryAnchorSource, then per frame:

  * predicts relative inverse depth ONCE (the ~500 ms cost) and caches it, so every fit
    below reuses the same prediction (predict once, fit many);
  * scores THREE anchor sources at the operating point:
      - geometry @ TRUE pose  (est_pose = the stored true pose)   -- the primary method
      - apriltags             (detector corners, the E1 baseline)
      - oracle                (dense full-image affine fit, the ceiling)
  * runs the POSE-ERROR SWEEP on 'geometry' only: for noise levels
      {(0,0),(3cm,1deg),(6cm,1deg),(15cm,3deg),(34cm,5deg)} x 3 seeds, perturbs est_pose
    with gaussian noise (sigma = the level) and re-fits, recording how far scale and
    accuracy drift as the GPS pose degrades from tag-quality (~6 cm) to blind-drift (~34 cm).

Per (frame, source/noise, seed) it logs: absrel/rmse/delta1 (full + near-field gt<5 m),
the AlignResult (s, t, residual, condition, n_inliers, n_anchors, flags), outlier_fraction
(1 - n_inliers/n_anchors -- the tag pipeline's missing occlusion signal), gate verdict +
reasons, and n_tags for reference.

Writes results.json + 4-6 PNGs to sessions/depth_calibration/E5_static/.
Run: uv run python scripts/depth_exp/e5_static_shootout.py
"""

from __future__ import annotations

import json
import math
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
    depth_metrics,
    fit_scale_shift,
    gate_frame,
    load_frames,
    metric_from_relative,
    oracle_scale_shift,
)

CAM = "front_right"
E1 = Path("/Users/adam/Developer/FIR/src/PWRDrive/sessions/depth_calibration/E1")
OUT = Path("/Users/adam/Developer/FIR/src/PWRDrive/sessions/depth_calibration/E5_static")
FRAMES_NPZ = E1 / "frames.npz"

INPUT_HW = (392, 518)          # E0 operating point (fp32 / CoreML / 392x518)
NEAR_M = 5.0                    # near field = gt depth < 5 m
BAD_ABSREL = 0.3               # a fit is "bad" (unusable) if absrel > this
N_ANCHORS = 200                # geometry anchors per frame

# Pose-error sweep levels: (label, sigma_position_m, sigma_yaw_deg). The E2E baseline puts
# the real GPS at p50 ~6 cm with tags visible, drifting to ~34 cm during blind traverses.
LEVELS = [
    ("0cm_0deg", 0.00, 0.0),
    ("3cm_1deg", 0.03, 1.0),
    ("6cm_1deg", 0.06, 1.0),
    ("15cm_3deg", 0.15, 3.0),
    ("34cm_5deg", 0.34, 5.0),
]
SEEDS = [0, 1, 2]


# ------------------------------------------------------------------ scoring helpers
def _score(pred_inv, align, depth_gt, near_mask) -> dict:
    """Apply an affine fit to pred_inv and score full + near. nan when the fit is unusable."""
    if not (align.ok and np.isfinite(align.scale) and np.isfinite(align.shift)):
        return {"absrel": float("nan"), "rmse": float("nan"), "delta1": 0.0, "n_valid": 0,
                "near_absrel": float("nan"), "near_rmse": float("nan"),
                "near_delta1": 0.0, "near_n_valid": 0}
    depth_m = metric_from_relative(pred_inv, align.scale, align.shift)
    full = depth_metrics(depth_m, depth_gt)
    near = depth_metrics(depth_m, depth_gt, mask=near_mask)
    return {"absrel": full["absrel"], "rmse": full["rmse"], "delta1": full["delta1"],
            "n_valid": full["n_valid"], "near_absrel": near["absrel"],
            "near_rmse": near["rmse"], "near_delta1": near["delta1"],
            "near_n_valid": near["n_valid"]}


def _align_dict(align) -> dict:
    n = int(align.n_anchors)
    outlier = float(1.0 - align.n_inliers / n) if n > 0 else float("nan")
    return {"scale": float(align.scale), "shift": float(align.shift),
            "residual_rms": float(align.residual_rms), "condition": float(align.condition),
            "n_inliers": int(align.n_inliers), "n_anchors": n,
            "align_ok": bool(align.ok), "flags": list(align.flags),
            "outlier_fraction": outlier}


def _gate_dict(verdict) -> dict:
    return {"gate_ok": bool(verdict.ok), "gate_reasons": list(verdict.reasons),
            "gate_condition": float(verdict.stats.get("condition", float("nan"))),
            "gate_residual_rms": float(verdict.stats.get("residual_rms", float("nan"))),
            "gate_pred_dynamic_range": float(verdict.stats.get("pred_dynamic_range", float("nan"))),
            "gate_texture": float(verdict.stats.get("texture", float("nan"))),
            "gate_anchors_n": int(verdict.stats.get("anchors_n", 0))}


def _geom_fit(source, est_pose, pred_inv, rgb, depth_gt, near_mask, rng):
    """One geometry fit at est_pose: anchor -> fit -> gate -> score. Returns merged dict."""
    anchors = source.anchors(est_pose, CAM, n=N_ANCHORS, rng=rng)
    uv, depth = anchors_to_arrays(anchors)
    align = fit_scale_shift(pred_inv, uv, depth, robust=True)
    verdict = gate_frame(pred_inv, align, len(anchors), rgb)
    row = {}
    row.update(_score(pred_inv, align, depth_gt, near_mask))
    row.update(_align_dict(align))
    row.update(_gate_dict(verdict))
    return row, align


# ------------------------------------------------------------------ colorize (crib: E1)
def _colorize_depth_m(depth: np.ndarray) -> np.ndarray:
    finite = np.isfinite(depth) & (depth > 0)
    inv = np.zeros_like(depth, dtype=np.float64)
    inv[finite] = 1.0 / depth[finite]
    lo, hi = np.percentile(inv[finite], [2, 98]) if finite.any() else (0.0, 1.0)
    norm = np.clip((inv - lo) / max(hi - lo, 1e-9), 0, 1)
    bgr = cv2.applyColorMap((norm * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    bgr[~finite] = 0
    return bgr


def _colorize_inv(inv: np.ndarray) -> np.ndarray:
    finite = np.isfinite(inv)
    lo, hi = np.percentile(inv[finite], [2, 98]) if finite.any() else (0.0, 1.0)
    norm = np.clip((inv - lo) / max(hi - lo, 1e-9), 0, 1)
    return cv2.applyColorMap((norm * 255).astype(np.uint8), cv2.COLORMAP_TURBO)


def _label(img, text):
    img = img.copy()
    cv2.rectangle(img, (0, 0), (img.shape[1], 26), (0, 0, 0), -1)
    cv2.putText(img, text, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (255, 255, 255), 1, cv2.LINE_AA)
    return img


def _spearman(a, b) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 3:
        return float("nan")
    ra = np.argsort(np.argsort(a[m]))
    rb = np.argsort(np.argsort(b[m]))
    return float(np.corrcoef(ra, rb)[0, 1])


# ------------------------------------------------------------------ main
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    print(f"[main] loading E1 frames from {FRAMES_NPZ} ...")
    records = load_frames(FRAMES_NPZ)
    print(f"[main] {len(records)} frames")

    # Build a matching sim ONLY to construct the geometry anchor source (default config,
    # exactly what E1's capture() used). robot0's spawn is irrelevant: predicted_depth
    # teleports it to est_pose per call; all other robots + fuel are hidden in __init__.
    print("[main] building static scene (default config) for geometry source ...")
    scene = StaticScene.build()
    source = FieldGeometryAnchorSource(scene._sim)  # noqa: SLF001

    print("[main] loading depth estimator (fp32/CoreML/392x518) ...")
    est = DepthEstimator(input_hw=INPUT_HW)
    est.predict(records[0].rgb)  # warmup
    print(f"[main] provider={est.active_provider}\n")

    from pyapriltags import Detector
    detector = Detector(families="tag36h11")

    geom_true_rows: list[dict] = []   # geometry @ true pose (headline)
    apr_rows: list[dict] = []         # apriltags baseline
    oracle_rows: list[dict] = []      # oracle ceiling
    sweep_rows: list[dict] = []       # pose-error sweep (geometry only)
    kept_pred: dict[int, np.ndarray] = {}
    geom_true_scale: dict[int, float] = {}

    for fi, rec in enumerate(records):
        rgb, depth_gt = rec.rgb, rec.depth_gt
        true_pose = rec.robot_pose
        near_mask = np.isfinite(depth_gt) & (depth_gt > 0) & (depth_gt < NEAR_M)

        # --- predict ONCE, cache ---
        pred_inv = est.predict(rgb)
        kept_pred[fi] = pred_inv

        # --- apriltags baseline ---
        apr_anchors = anchors_from_apriltags(rgb, CAM, detector=detector)
        n_tags = len(apr_anchors) // 4
        tag_ids = sorted({a.tag_id for a in apr_anchors if a.tag_id is not None})
        a_uv, a_depth = anchors_to_arrays(apr_anchors)
        a_align = fit_scale_shift(pred_inv, a_uv, a_depth, robust=True)
        a_verdict = gate_frame(pred_inv, a_align, len(apr_anchors), rgb)
        a_row = {"frame": fi, "pose": [float(v) for v in true_pose], "n_tags": n_tags,
                 "tag_ids": [int(t) for t in tag_ids]}
        a_row.update(_score(pred_inv, a_align, depth_gt, near_mask))
        a_row.update(_align_dict(a_align))
        a_row.update(_gate_dict(a_verdict))
        apr_rows.append(a_row)

        # --- oracle ceiling ---
        os_, ot_ = oracle_scale_shift(pred_inv, depth_gt)
        if np.isfinite(os_) and np.isfinite(ot_):
            o_m = metric_from_relative(pred_inv, os_, ot_)
            o_full = depth_metrics(o_m, depth_gt)
            o_near = depth_metrics(o_m, depth_gt, mask=near_mask)
            o_row = {"frame": fi, "n_tags": n_tags, "scale": float(os_), "shift": float(ot_),
                     "absrel": o_full["absrel"], "rmse": o_full["rmse"], "delta1": o_full["delta1"],
                     "near_absrel": o_near["absrel"], "near_delta1": o_near["delta1"]}
        else:
            o_row = {"frame": fi, "n_tags": n_tags, "scale": float("nan"), "shift": float("nan"),
                     "absrel": float("nan"), "rmse": float("nan"), "delta1": 0.0,
                     "near_absrel": float("nan"), "near_delta1": 0.0}
        oracle_rows.append(o_row)

        # --- geometry @ TRUE pose (headline; deterministic rng like the pipeline) ---
        g_row, g_align = _geom_fit(source, true_pose, pred_inv, rgb, depth_gt, near_mask,
                                   np.random.default_rng(0))
        g_row = {"frame": fi, "pose": [float(v) for v in true_pose], "n_tags": n_tags, **g_row}
        geom_true_rows.append(g_row)
        geom_true_scale[fi] = g_align.scale if g_align.ok else float("nan")

        # --- pose-error sweep (geometry only) ---
        x0, y0, yaw0 = true_pose
        for li, (label, sig_p, sig_yaw_deg) in enumerate(LEVELS):
            for seed in SEEDS:
                rng = np.random.default_rng(10_000 * fi + 100 * li + seed)
                if sig_p == 0.0 and sig_yaw_deg == 0.0:
                    dx = dy = dyaw = 0.0
                else:
                    dx = float(rng.normal(0.0, sig_p))
                    dy = float(rng.normal(0.0, sig_p))
                    dyaw = float(rng.normal(0.0, math.radians(sig_yaw_deg)))
                est_pose = (x0 + dx, y0 + dy, yaw0 + dyaw)
                pos_err = float(math.hypot(dx, dy))
                yaw_err_deg = float(abs(math.degrees(dyaw)))
                s_row, s_align = _geom_fit(source, est_pose, pred_inv, rgb, depth_gt,
                                           near_mask, rng)
                s_true = geom_true_scale[fi]
                scale_relerr = (float(abs(s_align.scale - s_true) / abs(s_true))
                                if (s_align.ok and np.isfinite(s_true) and s_true != 0)
                                else float("nan"))
                sweep_rows.append({
                    "frame": fi, "n_tags": n_tags, "level": label, "level_idx": li,
                    "sigma_pos_m": sig_p, "sigma_yaw_deg": sig_yaw_deg, "seed": seed,
                    "pos_err_m": pos_err, "yaw_err_deg": yaw_err_deg,
                    "scale_relerr": scale_relerr, **s_row})

        print(f"[proc] f{fi:2d} tags={n_tags} "
              f"geom@true absrel={g_row['absrel'] if np.isfinite(g_row['absrel']) else float('nan'):.3f} "
              f"apr={a_row['absrel'] if np.isfinite(a_row['absrel']) else float('nan'):.3f} "
              f"oracle={o_row['absrel']:.3f} "
              f"geom_cond={g_row['condition']:.3f} geom_outlier={g_row['outlier_fraction']:.2f} "
              f"gate={g_row['gate_ok']}")

    # ================================================================ analyses
    def _mm(vals):
        v = [x for x in vals if np.isfinite(x)]
        return (float(np.mean(v)) if v else float("nan"),
                float(np.median(v)) if v else float("nan"), len(v))

    # (1) headline table overall + by n_tags bucket
    def bucket(nt):
        if nt == 0:
            return "0"
        if nt == 1:
            return "1"
        if nt == 2:
            return "2"
        return "3+"

    headline = {"overall": {}, "by_tag_bucket": {}}
    for name, rows in (("geometry_true", geom_true_rows), ("apriltags", apr_rows),
                       ("oracle", oracle_rows)):
        m, md, n = _mm([r["absrel"] for r in rows])
        nm, nmd, nn = _mm([r["near_absrel"] for r in rows])
        headline["overall"][name] = {"absrel_mean": m, "absrel_median": md, "n_with_fit": n,
                                     "n_total": len(rows), "near_absrel_mean": nm,
                                     "near_absrel_median": nmd}
    buckets = ["0", "1", "2", "3+"]
    for bk in buckets:
        headline["by_tag_bucket"][bk] = {}
        for name, rows in (("geometry_true", geom_true_rows), ("apriltags", apr_rows),
                           ("oracle", oracle_rows)):
            sel = [r for r in rows if bucket(r["n_tags"]) == bk]
            m, md, n = _mm([r["absrel"] for r in sel])
            headline["by_tag_bucket"][bk][name] = {
                "n_frames": len(sel), "n_with_fit": n,
                "absrel_mean": m, "absrel_median": md}

    # (2) pose-error curve: per level aggregate absrel + scale error
    pose_curve = []
    for li, (label, sig_p, sig_yaw_deg) in enumerate(LEVELS):
        sel = [r for r in sweep_rows if r["level_idx"] == li]
        am, amd, an = _mm([r["absrel"] for r in sel])
        nam, namd, _ = _mm([r["near_absrel"] for r in sel])
        sm, smd, _ = _mm([r["scale_relerr"] for r in sel])
        om, omd, _ = _mm([r["outlier_fraction"] for r in sel])
        rm, rmd, _ = _mm([r["residual_rms"] for r in sel])
        gate_pass = float(np.mean([r["gate_ok"] for r in sel])) if sel else float("nan")
        fit_ok = float(np.mean([r["align_ok"] for r in sel])) if sel else float("nan")
        # fraction of usable frames (absrel < BAD_ABSREL)
        usable = float(np.mean([np.isfinite(r["absrel"]) and r["absrel"] < BAD_ABSREL
                                for r in sel])) if sel else float("nan")
        pose_curve.append({
            "level": label, "sigma_pos_m": sig_p, "sigma_yaw_deg": sig_yaw_deg,
            "n": len(sel), "absrel_mean": am, "absrel_median": amd,
            "near_absrel_mean": nam, "near_absrel_median": namd,
            "scale_relerr_mean": sm, "scale_relerr_median": smd,
            "outlier_frac_mean": om, "outlier_frac_median": omd,
            "residual_rms_mean": rm, "residual_rms_median": rmd,
            "gate_pass_rate": gate_pass, "fit_ok_rate": fit_ok, "usable_rate": usable})

    # (3) geometry (dense) vs apriltags on 3+ tag frames (where tags are supposedly strong)
    dense_vs_tags = {}
    for bk in ["2", "3+"]:
        g = [r for r in geom_true_rows if bucket(r["n_tags"]) == bk]
        a = [r for r in apr_rows if bucket(r["n_tags"]) == bk]
        gm, gmd, gn = _mm([r["absrel"] for r in g])
        am, amd, an = _mm([r["absrel"] for r in a])
        dense_vs_tags[bk] = {
            "n_frames": len(g),
            "geometry_absrel_mean": gm, "geometry_absrel_median": gmd, "geometry_n_fit": gn,
            "apriltags_absrel_mean": am, "apriltags_absrel_median": amd, "apriltags_n_fit": an,
            "per_frame": [{"frame": r["frame"], "n_tags": r["n_tags"],
                           "geometry_absrel": r["absrel"],
                           "geometry_condition": r["condition"],
                           "geometry_outlier_fraction": r["outlier_fraction"],
                           "apriltags_absrel": next((x["absrel"] for x in apr_rows
                                                     if x["frame"] == r["frame"]), float("nan")),
                           "apriltags_condition": next((x["condition"] for x in apr_rows
                                                        if x["frame"] == r["frame"]), float("nan"))}
                          for r in g]}

    # (4) gate behavior + can the fit self-detect a bad pose?
    #     Correlate applied pose error with outlier_fraction / residual / resulting absrel,
    #     across ALL sweep rows (the informative regime for "does the fit KNOW it's bad").
    sw = sweep_rows
    pos_err = [r["pos_err_m"] for r in sw]
    outlier = [r["outlier_fraction"] for r in sw]
    residual = [r["residual_rms"] for r in sw]
    absrel_sw = [r["absrel"] for r in sw]
    condition_sw = [r["condition"] for r in sw]
    # false accept = gate passed but absrel > BAD_ABSREL; false reject = gate failed but absrel good
    def _label_bad(r):
        a = r["absrel"]
        return (not np.isfinite(a)) or (a > BAD_ABSREL)
    all_rows_gate = geom_true_rows + sw
    n_pass = sum(1 for r in all_rows_gate if r["gate_ok"])
    false_accept = sum(1 for r in all_rows_gate if r["gate_ok"] and _label_bad(r))
    false_reject = sum(1 for r in all_rows_gate if (not r["gate_ok"]) and not _label_bad(r))
    true_accept = sum(1 for r in all_rows_gate if r["gate_ok"] and not _label_bad(r))
    true_reject = sum(1 for r in all_rows_gate if (not r["gate_ok"]) and _label_bad(r))
    gate_analysis = {
        "n_rows": len(all_rows_gate), "n_gate_pass": n_pass,
        "true_accept": true_accept, "false_accept": false_accept,
        "true_reject": true_reject, "false_reject": false_reject,
        "geom_true_condition_mean": _mm([r["condition"] for r in geom_true_rows])[0],
        "apr_condition_mean": _mm([r["condition"] for r in apr_rows])[0],
        "spearman_poserr_outlier": _spearman(pos_err, outlier),
        "spearman_poserr_residual": _spearman(pos_err, residual),
        "spearman_poserr_absrel": _spearman(pos_err, absrel_sw),
        "spearman_outlier_absrel": _spearman(outlier, absrel_sw),
        "spearman_residual_absrel": _spearman(residual, absrel_sw),
        "spearman_condition_absrel": _spearman(condition_sw, absrel_sw),
    }

    results = {
        "meta": {
            "experiment": "E5_static",
            "cam": CAM,
            "operating_point": {"precision": "fp32", "provider": est.active_provider,
                                "input_hw": list(INPUT_HW)},
            "n_frames": len(records), "n_anchors": N_ANCHORS,
            "near_m": NEAR_M, "bad_absrel": BAD_ABSREL,
            "levels": [{"label": l, "sigma_pos_m": p, "sigma_yaw_deg": y} for l, p, y in LEVELS],
            "seeds": SEEDS,
            "tag_count_distribution": {str(k): int(sum(1 for r in apr_rows if r["n_tags"] == k))
                                       for k in sorted({r["n_tags"] for r in apr_rows})},
            "runtime_s": round(time.time() - t_start, 1),
        },
        "geometry_true": geom_true_rows,
        "apriltags": apr_rows,
        "oracle": oracle_rows,
        "pose_sweep": sweep_rows,
        "analysis_headline": headline,
        "analysis_pose_curve": pose_curve,
        "analysis_dense_vs_tags": dense_vs_tags,
        "analysis_gate": gate_analysis,
    }

    pngs = render_pngs(records, geom_true_rows, apr_rows, oracle_rows, sweep_rows,
                       kept_pred, source, pose_curve, gate_analysis)
    results["pngs"] = pngs

    results_path = OUT / "results.json"
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n[main] wrote {results_path} ({results_path.stat().st_size} bytes)")

    _print_summary(results)


# ------------------------------------------------------------------ PNGs
def render_pngs(records, geom_true, apr, oracle, sweep, kept_pred, source,
                pose_curve, gate_analysis):
    written = []

    def _panel_for(fi, est_pose, title):
        rec = records[fi]
        pred_inv = kept_pred[fi]
        anchors = source.anchors(est_pose, CAM, n=N_ANCHORS, rng=np.random.default_rng(0))
        uv, depth = anchors_to_arrays(anchors)
        align = fit_scale_shift(pred_inv, uv, depth, robust=True)
        if align.ok:
            pred_m = metric_from_relative(pred_inv, align.scale, align.shift)
            mid = _label(_colorize_depth_m(pred_m),
                         f"{title} absrel~ see title")
        else:
            mid = _label(_colorize_inv(pred_inv), f"{title} (no fit)")
        return rec, align, mid

    # -- PNG 1: 0-tag geometry WIN (apriltags produced nothing) --
    zero = [r for r in geom_true if r["n_tags"] == 0 and np.isfinite(r["absrel"])]
    if zero:
        r = min(zero, key=lambda z: z["absrel"])  # best geometry 0-tag frame
        fi = r["frame"]
        rec = records[fi]
        pred_inv = kept_pred[fi]
        pred_m = metric_from_relative(pred_inv, r["scale"], r["shift"])
        panel = np.hstack([
            _label(cv2.cvtColor(rec.rgb, cv2.COLOR_RGB2BGR), f"RGB f{fi} tags=0 (apriltags: NO FIT)"),
            _label(_colorize_depth_m(pred_m), f"geometry@true metric absrel={r['absrel']:.2f}"),
            _label(_colorize_depth_m(rec.depth_gt), "gt depth (z,m)"),
        ])
        p = OUT / f"zerotag_win_f{fi}.png"
        cv2.imwrite(str(p), panel)
        written.append(str(p))
        print(f"[png] zerotag_win f{fi}")

    # -- PNG 2: worst pose-noise case (34cm/5deg, highest absrel) --
    worst_lvl = [r for r in sweep if r["level"] == "34cm_5deg" and np.isfinite(r["absrel"])]
    if worst_lvl:
        r = max(worst_lvl, key=lambda z: z["absrel"])
        fi = r["frame"]
        rec = records[fi]
        pred_inv = kept_pred[fi]
        true_row = geom_true[fi]
        # true-pose metric
        if np.isfinite(true_row["scale"]):
            true_m = metric_from_relative(pred_inv, true_row["scale"], true_row["shift"])
            left_mid = _label(_colorize_depth_m(true_m),
                              f"geom@TRUE absrel={true_row['absrel']:.2f}")
        else:
            left_mid = _label(_colorize_inv(pred_inv), "geom@TRUE (no fit)")
        if np.isfinite(r["scale"]) and r["align_ok"]:
            bad_m = metric_from_relative(pred_inv, r["scale"], r["shift"])
            right_mid = _label(_colorize_depth_m(bad_m),
                               f"geom@34cm/5deg absrel={r['absrel']:.2f}")
        else:
            right_mid = _label(_colorize_inv(pred_inv), "geom@34cm/5deg (no fit)")
        panel = np.hstack([
            _label(cv2.cvtColor(rec.rgb, cv2.COLOR_RGB2BGR),
                   f"RGB f{fi} poserr={r['pos_err_m']*100:.0f}cm/{r['yaw_err_deg']:.1f}deg"),
            left_mid, right_mid,
            _label(_colorize_depth_m(rec.depth_gt), "gt depth"),
        ])
        p = OUT / f"posenoise_worst_f{fi}.png"
        cv2.imwrite(str(p), panel)
        written.append(str(p))
        print(f"[png] posenoise_worst f{fi}")

    # -- PNG 3: geometry vs apriltags on a 3+ tag frame --
    tagged = [r for r in geom_true if r["n_tags"] >= 3 and np.isfinite(r["absrel"])]
    if tagged:
        r = max(tagged, key=lambda z: z["n_tags"])
        fi = r["frame"]
        rec = records[fi]
        pred_inv = kept_pred[fi]
        a = apr[fi]
        g_m = metric_from_relative(pred_inv, r["scale"], r["shift"])
        if a["align_ok"] and np.isfinite(a["scale"]):
            a_m = metric_from_relative(pred_inv, a["scale"], a["shift"])
            a_mid = _label(_colorize_depth_m(a_m), f"apriltags absrel={a['absrel']:.2f}")
        else:
            a_mid = _label(_colorize_inv(pred_inv), "apriltags (no fit)")
        panel = np.hstack([
            _label(cv2.cvtColor(rec.rgb, cv2.COLOR_RGB2BGR), f"RGB f{fi} tags={r['n_tags']}"),
            _label(_colorize_depth_m(g_m), f"geometry absrel={r['absrel']:.2f}"),
            a_mid,
            _label(_colorize_depth_m(rec.depth_gt), "gt depth"),
        ])
        p = OUT / f"geom_vs_tags_f{fi}.png"
        cv2.imwrite(str(p), panel)
        written.append(str(p))
        print(f"[png] geom_vs_tags f{fi}")

    # -- PNG 4: pose-error curve (matplotlib) --
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        labels = [c["level"] for c in pose_curve]
        x = np.arange(len(labels))
        absrel_med = [c["absrel_median"] for c in pose_curve]
        absrel_mean = [c["absrel_mean"] for c in pose_curve]
        scale_med = [c["scale_relerr_median"] for c in pose_curve]
        usable = [c["usable_rate"] for c in pose_curve]

        fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
        ax[0].plot(x, absrel_mean, "o-", label="absrel mean", color="#d62728")
        ax[0].plot(x, absrel_med, "s--", label="absrel median", color="#1f77b4")
        ax[0].axhline(BAD_ABSREL, color="gray", ls=":", label=f"bad={BAD_ABSREL}")
        ax[0].set_xticks(x); ax[0].set_xticklabels(labels, rotation=20)
        ax[0].set_ylabel("absrel (full frame)"); ax[0].set_title("Accuracy vs GPS pose noise")
        ax[0].legend(); ax[0].grid(alpha=0.3)

        ax2 = ax[1]
        ax2.plot(x, scale_med, "o-", color="#2ca02c", label="scale rel-err (median)")
        ax2.set_xticks(x); ax2.set_xticklabels(labels, rotation=20)
        ax2.set_ylabel("scale rel-err |ds|/s", color="#2ca02c")
        ax2b = ax2.twinx()
        ax2b.plot(x, usable, "^--", color="#9467bd", label="usable rate (absrel<0.3)")
        ax2b.set_ylabel("usable frame rate", color="#9467bd"); ax2b.set_ylim(0, 1.05)
        ax2.set_title("Scale drift & usability vs pose noise"); ax2.grid(alpha=0.3)
        fig.tight_layout()
        p = OUT / "pose_error_curve.png"
        fig.savefig(str(p), dpi=110); plt.close(fig)
        written.append(str(p))
        print("[png] pose_error_curve")

        # -- PNG 5: does the fit self-detect a bad pose? outlier_frac vs pos_err scatter --
        fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
        pe = np.array([r["pos_err_m"] * 100 for r in sweep])
        of = np.array([r["outlier_fraction"] for r in sweep])
        ab = np.array([r["absrel"] for r in sweep])
        good = np.isfinite(ab)
        sc = ax[0].scatter(pe[good], of[good], c=np.clip(ab[good], 0, 1.0),
                           cmap="viridis", s=18, alpha=0.7)
        ax[0].set_xlabel("applied pose error (cm)"); ax[0].set_ylabel("outlier_fraction")
        ax[0].set_title(f"outlier_frac vs pose err (rho={gate_analysis['spearman_poserr_outlier']:.2f})")
        fig.colorbar(sc, ax=ax[0], label="absrel")
        ax[0].grid(alpha=0.3)

        sc2 = ax[1].scatter(of[good], ab[good], c=pe[good], cmap="plasma", s=18, alpha=0.7)
        ax[1].axhline(BAD_ABSREL, color="gray", ls=":")
        ax[1].set_xlabel("outlier_fraction"); ax[1].set_ylabel("absrel")
        ax[1].set_title(f"absrel vs outlier_frac (rho={gate_analysis['spearman_outlier_absrel']:.2f})")
        fig.colorbar(sc2, ax=ax[1], label="pose err (cm)")
        ax[1].grid(alpha=0.3)
        fig.tight_layout()
        p = OUT / "fit_selfdetect.png"
        fig.savefig(str(p), dpi=110); plt.close(fig)
        written.append(str(p))
        print("[png] fit_selfdetect")

        # -- PNG 6: headline absrel by n_tags bucket (geometry vs apriltags vs oracle) --
        from collections import OrderedDict
        buckets = ["0", "1", "2", "3+"]
        def _bk(nt):
            return "0" if nt == 0 else "1" if nt == 1 else "2" if nt == 2 else "3+"
        def _mean_absrel(rows, bk):
            v = [r["absrel"] for r in rows if _bk(r["n_tags"]) == bk and np.isfinite(r["absrel"])]
            return float(np.mean(v)) if v else np.nan
        gm = [_mean_absrel(geom_true, b) for b in buckets]
        am = [_mean_absrel(apr, b) for b in buckets]
        om = [_mean_absrel(oracle, b) for b in buckets]
        # count of frames where apriltags produced NO fit, per bucket
        n_nofit = [sum(1 for r in apr if _bk(r["n_tags"]) == b and not np.isfinite(r["absrel"]))
                   for b in buckets]
        fig, ax = plt.subplots(figsize=(9, 5))
        w = 0.25
        xb = np.arange(len(buckets))
        ax.bar(xb - w, gm, w, label="geometry@true", color="#1f77b4")
        ax.bar(xb, am, w, label="apriltags", color="#ff7f0e")
        ax.bar(xb + w, om, w, label="oracle", color="#2ca02c")
        for i, n in enumerate(n_nofit):
            if n:
                ax.text(xb[i], 0.01, f"tags:{n} no-fit", ha="center", va="bottom",
                        fontsize=8, color="#ff7f0e", rotation=90)
        ax.set_xticks(xb); ax.set_xticklabels([f"{b} tags" for b in buckets])
        ax.set_ylabel("mean absrel (full frame)")
        ax.set_title("Anchor-source shootout by AprilTag count (lower is better)")
        ax.legend(); ax.grid(alpha=0.3, axis="y")
        fig.tight_layout()
        p = OUT / "headline_by_tagbucket.png"
        fig.savefig(str(p), dpi=110); plt.close(fig)
        written.append(str(p))
        print("[png] headline_by_tagbucket")
    except Exception as e:  # plotting must never sink the run
        print(f"[png] matplotlib panels failed: {e}")

    return written


def _print_summary(results):
    m = results["meta"]
    h = results["analysis_headline"]
    print("\n" + "=" * 74)
    print(f"E5 SUMMARY  cam={m['cam']}  frames={m['n_frames']}  runtime={m['runtime_s']}s")
    print(f"tag distribution: {m['tag_count_distribution']}")
    print("-" * 74)
    print("(1) HEADLINE absrel (mean/median, n_with_fit/n_total):")
    for name in ("geometry_true", "apriltags", "oracle"):
        o = h["overall"][name]
        print(f"  {name:<14} mean={o['absrel_mean']:.3f} med={o['absrel_median']:.3f} "
              f"fit={o['n_with_fit']}/{o['n_total']} near_mean={o['near_absrel_mean']:.3f}")
    print("  by tag bucket (mean absrel  geom / apr / oracle,  n_fit):")
    for bk in ["0", "1", "2", "3+"]:
        b = h["by_tag_bucket"][bk]
        print(f"    {bk:<3} n={b['geometry_true']['n_frames']:<2} "
              f"geom={b['geometry_true']['absrel_mean']:.3f}({b['geometry_true']['n_with_fit']}) "
              f"apr={b['apriltags']['absrel_mean']:.3f}({b['apriltags']['n_with_fit']}) "
              f"oracle={b['oracle']['absrel_mean']:.3f}")
    print("-" * 74)
    print("(2) POSE-ERROR CURVE (geometry): absrel mean/med | scale relerr med | usable | gate:")
    for c in results["analysis_pose_curve"]:
        print(f"  {c['level']:<10} absrel={c['absrel_mean']:.3f}/{c['absrel_median']:.3f} "
              f"scale_relerr={c['scale_relerr_median']:.3f} usable={c['usable_rate']:.2f} "
              f"gate_pass={c['gate_pass_rate']:.2f} outlier={c['outlier_frac_median']:.2f}")
    print("-" * 74)
    print("(3) DENSE geometry vs apriltags on 2 & 3+ tag frames:")
    for bk in ["2", "3+"]:
        d = results["analysis_dense_vs_tags"][bk]
        print(f"  {bk:<3} n={d['n_frames']:<2} geom_mean={d['geometry_absrel_mean']:.3f} "
              f"apr_mean={d['apriltags_absrel_mean']:.3f} "
              f"(geom_fit={d['geometry_n_fit']} apr_fit={d['apriltags_n_fit']})")
    print("-" * 74)
    g = results["analysis_gate"]
    print("(4) GATE + self-detection:")
    print(f"  gate: pass={g['n_gate_pass']}/{g['n_rows']} "
          f"true_acc={g['true_accept']} false_acc={g['false_accept']} "
          f"true_rej={g['true_reject']} false_rej={g['false_reject']}")
    print(f"  geom condition mean={g['geom_true_condition_mean']:.3f} "
          f"(apr condition mean={g['apr_condition_mean']:.3f})")
    print(f"  spearman poserr->outlier={g['spearman_poserr_outlier']:.2f} "
          f"poserr->residual={g['spearman_poserr_residual']:.2f} "
          f"poserr->absrel={g['spearman_poserr_absrel']:.2f}")
    print(f"  spearman outlier->absrel={g['spearman_outlier_absrel']:.2f} "
          f"residual->absrel={g['spearman_residual_absrel']:.2f}")
    print("=" * 74)


if __name__ == "__main__":
    main()
