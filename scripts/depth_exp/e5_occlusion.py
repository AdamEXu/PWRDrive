"""EXPERIMENT E5 — does GPS-DELOCALIZED geometry anchoring + outlier_fraction fix the
occlusion blindness E2 proved for the AprilTag gate?

Re-stages E2's occlusion ladder EXACTLY (battleroom, robot0 fixed at (6.0,2.5,2.094),
front_left, blocker robot1 swept along the camera bearing incl. the tall-blocker trick,
robots 2-5 parked away). For each rung we predict ONCE (cached pred_inv) and run the
canonical fit/gate path twice: with 'geometry' anchors (est_pose = the TRUE robot0 pose:
GPS with zero error, the ceiling for the delocalization idea) and with 'apriltags' (the
E2 baseline re-check).

The geometry source hides every dynamic body (the blocker + parked robots + all fuel)
below the floor, so its predicted depth is the KNOWN STATIC WORLD from the estimated pose.
Where the real image contains the (unknown) intruder, the network reads "near" while the
geometry anchor reads "wall behind" -> the robust Huber fit rejects that anchor. The new
observable the tag pipeline lacks:

    outlier_fraction = 1 - align.n_inliers / align.n_anchors

Because est_pose is identical (robot0 fixed) and the geometry rng seed is fixed, the
geometry anchor PIXEL SET is the same every rung; only the network prediction under those
pixels changes as the blocker moves in. So outlier_fraction and its SPATIAL story (do the
flagged-outlier anchors actually sit on the true occluded pixels?) isolate exactly what the
intruder does to the fit.

Per rung records: true occ_frac (GT depth-drop vs unoccluded baseline, E2's method), both
sources' align+gate+region-metrics (occ / clean / whole / near variants), outlier_fraction,
and for geometry the anchor-level occlusion localization (precision/recall of the outlier
mask vs the true occluded region). Writes results.json + per-bucket PNGs (incl. an
outlier-anchor overlay: green inlier / red outlier dots on RGB) to
sessions/depth_calibration/E5_occlusion/.

Run: uv run python scripts/depth_exp/e5_occlusion.py
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import mujoco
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
from pwrdrive.perception.depth.gating import _laplacian_variance, _relative_dynamic_range
from pwrdrive.render.cameras import camera_name

CAM = "front_left"
R0 = (6.0, 2.5, 2.094)                                   # robot0 fixed (E2's pose)
PARK = [(i, 1.2 + 0.6 * i, 7.6, 0.0) for i in range(2, 6)]
BLOCKER = 1
BLOCKER_PARK = (BLOCKER, 2.4, 7.6, 0.0)
OUT = Path("/Users/adam/Developer/FIR/src/PWRDrive/sessions/depth_calibration/E5_occlusion")
OCC_TOL_M = 0.15
NEAR_M = 5.0
ABSREL_BAD = 0.30
GEO_SEED = 0                                             # matches pipeline._TRUTH_SEED
# Dense-disagreement detector: a pixel counts as "intruder" when the ALIGNED network depth
# is nearer than the KNOWN static-geometry depth by more than this relative margin. Fixed
# threshold (not MAD-relative), so it does not collapse when the intruder is the majority.
DISAGREE_REL = 0.30
BUCKETS = [0, 10, 25, 50, 75, 90, 100]

# E2's exact ladder (see scripts/depth_exp/e2_occlusion.py): (dist_m, lat_m, z_or_None).
RUNGS: list[tuple[float, float, float | None]] = [
    (3.0, 0.0, None), (2.5, 0.0, None), (2.0, 0.0, None), (1.6, 0.0, None),
    (1.4, 0.0, None), (1.2, 0.0, None), (1.0, 0.0, None), (0.85, 0.0, None),
    (0.75, 0.0, None), (0.65, 0.0, None), (0.6, 0.0, None), (0.55, 0.0, None),
    (0.5, 0.0, None), (0.45, 0.0, None), (0.4, 0.0, None),
    (1.2, 0.35, None), (1.2, -0.35, None), (0.8, 0.3, None), (0.8, -0.3, None),
    (0.6, 0.0, 0.65), (0.5, 0.0, 0.60), (0.4, 0.0, 0.60), (0.35, 0.0, 0.55),
    (0.45, 0.0, 0.65), (0.4, 0.0, 0.70), (0.5, 0.0, 0.70), (0.5, 0.3, 0.70),
    (0.45, 0.0, 0.70), (0.5, 0.0, 0.68), (0.45, 0.0, 0.68), (0.55, 0.0, 0.70),
]

# The E2 "gate-passed 6x-wrong-scale coplanar-tags" robot0 pose (no occlusion; the tag fit
# is corrupted by depth-coplanar tags). Geometry re-run here as part (4).
COPLANAR_POSE = (8.25, 1.6, 2.356)


def cam_world(scene, ri=0, cam=CAM):
    m, d = scene._sim.model, scene._sim._data
    cid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, camera_name(ri, cam))
    return np.array(d.cam_xpos[cid], float), np.array(d.cam_xmat[cid], float).reshape(3, 3)


def place_blocker(scene, x, y, z=None, yaw=0.0):
    d = scene._sim._data
    qa = scene._qpos_adr[BLOCKER]
    d.qpos[qa + 0] = x
    d.qpos[qa + 1] = y
    if z is not None:
        d.qpos[qa + 2] = z
    d.qpos[qa + 3:qa + 7] = [np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]
    mujoco.mj_forward(scene._sim.model, d)


def detect_tags(rgb):
    try:
        return anchors_from_apriltags(rgb, CAM)
    except AssertionError:
        return []


def region_metrics(pred_m, gt_m, masks: dict) -> dict:
    out = {}
    for name, m in masks.items():
        dm = depth_metrics(pred_m, gt_m, mask=m) if pred_m is not None else \
            {"absrel": float("nan"), "rmse": float("nan"), "delta1": 0.0, "n_valid": 0}
        out[f"{name}_absrel"] = dm["absrel"]
        out[f"{name}_rmse"] = dm["rmse"]
        out[f"{name}_delta1"] = dm["delta1"]
        out[f"{name}_n"] = dm["n_valid"]
    return out


def outlier_fraction(align) -> float:
    return 1.0 - align.n_inliers / align.n_anchors if align.n_anchors else float("nan")


def fit_and_score(pred_inv, rgb, gt, anchors, masks):
    """Canonical fit -> gate -> metric -> region-score for a cached prediction + anchor set.

    Mirrors pipeline.run_frame's post-predict steps (same fit_scale_shift/gate_frame/
    metric_from_relative) but with pred_inv supplied so both sources share one prediction.
    Returns (rec_dict, uv, inlier_mask) — uv/inlier_mask for the geometry spatial analysis.
    """
    uv, dm = anchors_to_arrays(anchors)
    align = fit_scale_shift(pred_inv, uv, dm)  # robust=True default (Huber IRLS)
    verd = gate_frame(pred_inv, align, len(anchors), rgb)
    depth_m = metric_from_relative(pred_inv, align.scale, align.shift) if align.ok else None
    rm = region_metrics(depth_m, gt, masks)
    rec = {
        "n_anchors": int(align.n_anchors), "n_inliers": int(align.n_inliers),
        "outlier_fraction": outlier_fraction(align),
        "align_ok": bool(align.ok), "align_flags": list(align.flags),
        "scale": float(align.scale), "shift": float(align.shift),
        "condition": float(align.condition), "residual_rms": float(align.residual_rms),
        "gate_ok": bool(verd.ok), "gate_reasons": list(verd.reasons),
    }
    rec.update(rm)
    return rec, uv, (align.inlier_mask if align.n_anchors else np.zeros(0, bool)), depth_m


def geo_disagree(depth_fit, d_geo, geo_valid, occ_mask):
    """DENSE, fit-independent-of-MAD occlusion signal: where the aligned network depth is
    nearer than the KNOWN static-geometry depth by > DISAGREE_REL, an unknown object is
    intruding. Returns the disagreement AREA fraction plus its spatial precision/recall/IoU
    against the true occluded region. Unlike ``outlier_fraction`` (Huber/MAD, breaks down
    past ~30% contamination) this thresholds every pixel at a fixed relative level."""
    nan = float("nan")
    if depth_fit is None:
        return {"disagree_frac": nan, "disagree_precision": nan,
                "disagree_recall": nan, "disagree_iou": nan}
    valid = geo_valid & np.isfinite(depth_fit) & (depth_fit > 0)
    if not valid.any():
        return {"disagree_frac": nan, "disagree_precision": nan,
                "disagree_recall": nan, "disagree_iou": nan}
    rel = np.zeros_like(d_geo, dtype=np.float64)
    rel[valid] = (d_geo[valid] - depth_fit[valid]) / d_geo[valid]  # >0 => network nearer
    dis = valid & (rel > DISAGREE_REL)
    occ_v = occ_mask & valid
    inter = int((dis & occ_v).sum())
    union = int((dis | occ_v).sum())
    return {
        "disagree_frac": float(dis.sum() / valid.sum()),
        "disagree_precision": float(occ_v[dis].mean()) if dis.any() else nan,
        "disagree_recall": float(dis[occ_v].mean()) if occ_v.any() else nan,
        "disagree_iou": float(inter / union) if union else nan,
    }


def geo_spatial(uv, inlier_mask, occ_mask):
    """Anchor-level localization: do the flagged-outlier anchors sit on occluded pixels?"""
    if uv.shape[0] == 0:
        return {"n_outliers": 0, "frac_anchors_on_occ": float("nan"),
                "outlier_precision": float("nan"), "outlier_recall": float("nan"),
                "inlier_on_occ_frac": float("nan")}
    h, w = occ_mask.shape
    ui = np.clip(np.round(uv[:, 0]).astype(int), 0, w - 1)
    vi = np.clip(np.round(uv[:, 1]).astype(int), 0, h - 1)
    on_occ = occ_mask[vi, ui]                       # per-anchor: sits on truly occluded pixel
    outlier = ~inlier_mask
    n_out = int(outlier.sum())
    n_occ = int(on_occ.sum())
    return {
        "n_outliers": n_out,
        "frac_anchors_on_occ": float(on_occ.mean()),
        # precision: of anchors flagged outlier, fraction truly on the intruder
        "outlier_precision": float(on_occ[outlier].mean()) if n_out else float("nan"),
        # recall: of anchors truly on the intruder, fraction flagged outlier
        "outlier_recall": float(outlier[on_occ].mean()) if n_occ else float("nan"),
        # leak: of anchors flagged outlier while on CLEAN structure (false alarms)
        "inlier_on_occ_frac": float(on_occ[inlier_mask].mean()) if int(inlier_mask.sum()) else float("nan"),
    }


# ---- colorizers (cribbed from E2) ----------------------------------------------------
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
    cv2.putText(img, text, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (255, 255, 255), 1, cv2.LINE_AA)
    return img


def composite(rgb, pred_inv, gt_m, occ_mask, geo_uv, geo_inlier, tag_uv, title, sub):
    """4-panel: RGB+geometry-anchor overlay (green inlier / red outlier) | pred | gt | occ."""
    rgb_bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    over = rgb_bgr.copy()
    # geometry anchors: green inlier, red outlier
    for k in range(geo_uv.shape[0]):
        u, v = int(geo_uv[k, 0]), int(geo_uv[k, 1])
        color = (0, 200, 0) if geo_inlier[k] else (0, 0, 255)
        cv2.circle(over, (u, v), 3, color, -1)
    # tag anchors: yellow rings (baseline reference)
    for u, v in tag_uv:
        cv2.circle(over, (int(u), int(v)), 5, (0, 255, 255), 1)
    pred_bgr = _colorize_inv(pred_inv)
    gt_bgr = _colorize_depth_m(gt_m)
    occ_bgr = np.zeros_like(rgb_bgr)
    occ_bgr[occ_mask] = (0, 0, 255)
    occ_over = cv2.addWeighted(rgb_bgr, 0.6, occ_bgr, 0.4, 0)
    return np.hstack([
        _label(over, title),
        _label(pred_bgr, "pred inv-depth"),
        _label(gt_bgr, "gt depth (z, m)"),
        _label(occ_over, sub),
    ])


def masks_for(gt, occ_mask):
    valid_gt = np.isfinite(gt) & (gt > 0)
    clean_mask = valid_gt & ~occ_mask
    near = valid_gt & (gt < NEAR_M)
    return {
        "occ": occ_mask, "clean": clean_mask, "whole": valid_gt,
        "occ_near": occ_mask & near, "clean_near": clean_mask & near,
        "whole_near": near,
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    print("building battleroom static scene ...")
    scene = StaticScene.build(config="configs/battleroom.toml")
    scene.place_robots(list(PARK) + [(0, *R0), BLOCKER_PARK])

    est = DepthEstimator()
    # Geometry source: one instance, own GL renderer, built in THIS thread (reused).
    geo = FieldGeometryAnchorSource(scene._sim)

    pos, xmat = cam_world(scene)
    fwd_xy = (-xmat[:, 2])[:2]
    fwd_xy = fwd_xy / np.linalg.norm(fwd_xy)
    perp = np.array([-fwd_xy[1], fwd_xy[0]])
    est_pose = scene.robot_pose()  # TRUE pose = GPS with zero error (the delocalization ceiling)
    # Dense known-static-geometry depth from est_pose — IDENTICAL every ladder rung (robot0
    # fixed), so it is the stable reference the intruder is measured against.
    d_geo = geo.predicted_depth(est_pose, CAM).astype(np.float64)
    geo_valid = np.isfinite(d_geo) & (d_geo > 0) & (d_geo <= 30.0)
    print(f"cam_pos={pos.round(3)} fwd_xy={fwd_xy.round(3)} est_pose={tuple(round(v,3) for v in est_pose)} "
          f"provider={est.active_provider} d_geo_valid_frac={geo_valid.mean():.3f}")

    def eval_rung(rgb, gt, blocker_xy, dist, lat, z, kind, occ_mask):
        pred = est.predict(rgb)              # ONE prediction, shared by both sources
        lat_ms = est.last_latency_ms
        masks = masks_for(gt, occ_mask)
        # oracle (dense affine ceiling), scored per region
        os, ot = oracle_scale_shift(pred, gt)
        oracle_m = (metric_from_relative(pred, os, ot)
                    if np.isfinite(os) and np.isfinite(ot) else None)
        oracle_rm = region_metrics(oracle_m, gt, masks)

        # --- geometry anchoring (GPS-delocalized, est_pose = true pose) ---
        geo_anchors = geo.anchors(est_pose, CAM, rng=np.random.default_rng(GEO_SEED))
        g_rec, g_uv, g_inl, g_depth = fit_and_score(pred, rgb, gt, geo_anchors, masks)
        g_rec.update(geo_spatial(g_uv, g_inl, occ_mask))
        g_rec.update(geo_disagree(g_depth, d_geo, geo_valid, occ_mask))

        # --- apriltag anchoring (E2 baseline re-check) ---
        tags = detect_tags(rgb)
        t_rec, _, _, _ = fit_and_score(pred, rgb, gt, tags, masks)
        t_rec["n_tags"] = len(tags) // 4

        rec = {
            "kind": kind, "dist_m": dist, "lat_m": lat, "z": z,
            "blocker_xy": [round(float(blocker_xy[0]), 3), round(float(blocker_xy[1]), 3)],
            "occ_frac": float(occ_mask.mean()),
            "latency_ms": lat_ms,
            "pred_dynamic_range": float(_relative_dynamic_range(pred)),
            "texture": float(_laplacian_variance(rgb)),
            "oracle_scale": float(os), "oracle_shift": float(ot),
        }
        for k, v in oracle_rm.items():
            rec[f"oracle_{k}"] = v
        for k, v in g_rec.items():
            rec[f"geo_{k}"] = v
        for k, v in t_rec.items():
            rec[f"tag_{k}"] = v
        return rec, pred, g_uv, g_inl, [(a.u, a.v) for a in tags]

    records = []
    png_for_bucket: dict[int, tuple[float, np.ndarray]] = {}

    # rung 0: baseline (blocker parked far)
    base = scene.grab(CAM)
    zero_mask = np.zeros_like(base.depth_gt, dtype=bool)
    rec0, pred0, guv0, ginl0, tuv0 = eval_rung(
        base.rgb, base.depth_gt, (float("nan"), float("nan")),
        float("nan"), 0.0, None, "baseline", zero_mask)
    rec0["rung"] = "baseline"
    records.append(rec0)
    png_for_bucket[0] = (0.0, composite(
        base.rgb, pred0, base.depth_gt, zero_mask, guv0, ginl0, tuv0,
        "RGB baseline 0% (geo anchors)", "occluded (red)"))
    base_gt = base.depth_gt

    print(f"\n{'rung':<20}{'occ%':>6}{'geoOutF':>9}{'geoGate':>8}{'tagGate':>8}"
          f"{'geoClean':>9}{'tagClean':>9}")
    for i, (dist, lat, z) in enumerate(RUNGS):
        bx = pos[0] + fwd_xy[0] * dist + perp[0] * lat
        by = pos[1] + fwd_xy[1] * dist + perp[1] * lat
        place_blocker(scene, float(bx), float(by), z=z)
        occ = scene.grab(CAM)
        gt = occ.depth_gt
        base_or_inf = np.where(np.isfinite(base_gt), base_gt, np.inf)
        occ_mask = np.isfinite(gt) & (gt + OCC_TOL_M < base_or_inf)
        kind = "tall" if z is not None else "natural"
        label = f"d{dist}_lat{lat}_z{z}"
        rec, pred, g_uv, g_inl, tag_uv = eval_rung(occ.rgb, gt, (bx, by), dist, lat, z, kind, occ_mask)
        rec["rung"] = label
        records.append(rec)
        f = rec["occ_frac"]
        print(f"{label:<20}{f*100:6.1f}{rec['geo_outlier_fraction']:9.3f}"
              f"{str(rec['geo_gate_ok']):>8}{str(rec['tag_gate_ok']):>8}"
              f"{rec['geo_clean_absrel']:9.3f}{rec['tag_clean_absrel']:9.3f}")

        bucket = min(BUCKETS, key=lambda b: abs(f * 100 - b))
        prev = png_for_bucket.get(bucket)
        if prev is None or abs(f * 100 - bucket) < abs(prev[0] * 100 - bucket):
            png_for_bucket[bucket] = (f, composite(
                occ.rgb, pred, gt, occ_mask, g_uv, g_inl, tag_uv,
                f"occ={f*100:.0f}% {kind} d={dist}",
                f"outF={rec['geo_outlier_fraction']:.2f} prec={rec['geo_outlier_precision']:.2f}"))

    # restore blocker far for the coplanar section
    place_blocker(scene, *BLOCKER_PARK[1:3], z=None)

    # ---- save ladder PNGs ----
    png_paths = {}
    for bucket, (f, img) in sorted(png_for_bucket.items()):
        p = OUT / f"bucket_{bucket:03d}.png"
        cv2.imwrite(str(p), img)
        png_paths[str(bucket)] = str(p)

    ladder = [r for r in records if r["rung"] != "baseline"]

    # ============================ ANALYSES ============================
    def finite(v):
        return bool(np.isfinite(v))

    # (1) A GT-free signal as an occlusion detector.
    # Ground-truth "should reject" label: the ACHIEVABLE ceiling is broken, i.e. even the
    # dense oracle affine can't keep whole-near depth usable (oracle_whole_near_absrel >
    # ABSREL_BAD). Method-independent — occlusion has corrupted the monocular prediction
    # itself, so no anchoring can rescue the frame. We evaluate TWO GT-free geometry
    # signals against that label: outlier_fraction (the Huber/MAD signal the pipeline
    # already exposes) and disagree_frac (the dense fixed-threshold detector added here).
    def unusable(r):
        v = r["oracle_whole_near_absrel"]
        return bool(finite(v) and v > ABSREL_BAD)

    occf = np.array([r["occ_frac"] for r in ladder], float)
    label_bad = np.array([unusable(r) for r in ladder], bool)

    def pearson(a, b):
        m = np.isfinite(a) & np.isfinite(b)
        if m.sum() < 3:
            return float("nan")
        return float(np.corrcoef(a[m], b[m])[0, 1])

    def spearman(a, b):
        m = np.isfinite(a) & np.isfinite(b)
        if m.sum() < 3:
            return float("nan")
        ra = np.argsort(np.argsort(a[m]))
        rb = np.argsort(np.argsort(b[m]))
        return float(np.corrcoef(ra, rb)[0, 1])

    def trapz(y, x):
        return float(np.trapezoid(y, x)) if hasattr(np, "trapezoid") else float(np.trapz(y, x))

    def detector_eval(signal):
        """ROC + correlation of one GT-free signal vs the `unusable` label."""
        sig = np.array(signal, float)
        P = int(label_bad.sum())
        N = int((~label_bad).sum())
        vals = np.sort(sig[np.isfinite(sig)])
        thr_grid = np.unique(np.concatenate([[-0.01], vals, [vals.max() + 0.01 if vals.size else 1.01]]))
        roc = []
        best = None
        for thr in thr_grid:
            reject = sig >= thr                       # NaN signal never triggers a reject
            tp = int((reject & label_bad).sum())
            fp = int((reject & ~label_bad).sum())
            fn = int((~reject & label_bad).sum())
            tn = int((~reject & ~label_bad).sum())
            tpr = tp / P if P else float("nan")
            fpr = fp / N if N else float("nan")
            youden = tpr - fpr
            roc.append({"thr": float(thr), "tpr": tpr, "fpr": fpr, "tp": tp, "fp": fp,
                        "fn": fn, "tn": tn, "youden": youden})
            if best is None or (finite(youden) and youden > best["youden"]):
                best = roc[-1]
        pts = sorted({(r["fpr"], r["tpr"]) for r in roc if finite(r["fpr"]) and finite(r["tpr"])})
        auc = trapz([p[1] for p in pts], [p[0] for p in pts]) if len(pts) > 1 else float("nan")
        return {"pearson_vs_occfrac": pearson(sig, occf),
                "spearman_vs_occfrac": spearman(sig, occf),
                "auc": auc, "best_threshold": best, "roc": roc,
                "n_positive": P, "n_negative": N}

    of = np.array([r["geo_outlier_fraction"] for r in ladder], float)
    df = np.array([r["geo_disagree_frac"] for r in ladder], float)
    det_outlier = detector_eval(of)
    det_disagree = detector_eval(df)

    # the E2 "tag gate blind" pair: ~28% occ / tag absrel 2.46 (gate PASS) vs ~2% occ /
    # tag absrel 0.22 (gate PASS). Find the closest rungs and contrast the diagnostics.
    def nearest_rung(target_occ):
        return min(ladder, key=lambda r: abs(r["occ_frac"] - target_occ))

    def contrast_row(r):
        return {
            "rung": r["rung"], "occ_frac": r["occ_frac"],
            "tag_n_tags": r["tag_n_tags"], "tag_gate_ok": r["tag_gate_ok"],
            "tag_condition": r["tag_condition"], "tag_residual_rms": r["tag_residual_rms"],
            "tag_whole_near_absrel": r["tag_whole_near_absrel"],
            "tag_outlier_fraction": r["tag_outlier_fraction"],
            "geo_outlier_fraction": r["geo_outlier_fraction"],
            "geo_outlier_precision": r["geo_outlier_precision"],
            "geo_disagree_frac": r["geo_disagree_frac"],
            "geo_disagree_precision": r["geo_disagree_precision"],
            "geo_disagree_recall": r["geo_disagree_recall"],
            "geo_gate_ok": r["geo_gate_ok"], "geo_gate_reasons": r["geo_gate_reasons"],
            "geo_residual_rms": r["geo_residual_rms"],
            "geo_clean_absrel": r["geo_clean_absrel"],
            "geo_whole_near_absrel": r["geo_whole_near_absrel"],
            "oracle_whole_near_absrel": r["oracle_whole_near_absrel"],
        }
    blind_pair = {"low_occ_~2pct": contrast_row(nearest_rung(0.02)),
                  "mid_occ_~28pct": contrast_row(nearest_rung(0.277))}

    # (2) clean-region survival: geo vs tag vs oracle across the ladder
    survival = [
        {"occ_frac": r["occ_frac"], "kind": r["kind"], "n_tags": r["tag_n_tags"],
         "geo_outlier_fraction": r["geo_outlier_fraction"],
         "geo_disagree_frac": r["geo_disagree_frac"],
         "geo_gate_ok": r["geo_gate_ok"], "geo_gate_reasons": r["geo_gate_reasons"],
         "tag_gate_ok": r["tag_gate_ok"],
         "geo_clean_absrel": r["geo_clean_absrel"], "tag_clean_absrel": r["tag_clean_absrel"],
         "oracle_clean_absrel": r["oracle_clean_absrel"],
         "geo_clean_delta1": r["geo_clean_delta1"],
         "geo_whole_absrel": r["geo_whole_absrel"], "tag_whole_absrel": r["tag_whole_absrel"],
         "geo_whole_near_absrel": r["geo_whole_near_absrel"],
         "tag_whole_near_absrel": r["tag_whole_near_absrel"]}
        for r in sorted(ladder, key=lambda r: r["occ_frac"])
    ]
    # how tightly does geometry track the oracle CEILING on the clean region? (gap = geo-oracle)
    gaps = [(s["geo_clean_absrel"] - s["oracle_clean_absrel"]) for s in survival
            if finite(s["geo_clean_absrel"]) and finite(s["oracle_clean_absrel"])]
    clean_gap = {"median_geo_minus_oracle": float(np.median(gaps)) if gaps else float("nan"),
                 "p90": float(np.percentile(gaps, 90)) if gaps else float("nan"),
                 "n": len(gaps)}

    # (3) near-full-block signature (occ >= 0.75): does geometry reject unambiguously?
    full_block = [
        {"rung": r["rung"], "occ_frac": r["occ_frac"], "kind": r["kind"],
         "geo_n_anchors": r["geo_n_anchors"], "geo_n_inliers": r["geo_n_inliers"],
         "geo_outlier_fraction": r["geo_outlier_fraction"],
         "geo_align_ok": r["geo_align_ok"], "geo_align_flags": r["geo_align_flags"],
         "geo_residual_rms": r["geo_residual_rms"], "geo_condition": r["geo_condition"],
         "geo_gate_ok": r["geo_gate_ok"], "geo_gate_reasons": r["geo_gate_reasons"],
         "geo_outlier_precision": r["geo_outlier_precision"],
         "pred_dynamic_range": r["pred_dynamic_range"], "texture": r["texture"],
         "tag_n_tags": r["tag_n_tags"], "tag_gate_ok": r["tag_gate_ok"]}
        for r in sorted(ladder, key=lambda r: r["occ_frac"]) if r["occ_frac"] >= 0.75
    ]

    # geometry false accepts: gate PASSED but whole-near depth actually bad
    geo_false_accepts = [
        {"rung": r["rung"], "occ_frac": r["occ_frac"],
         "geo_whole_near_absrel": r["geo_whole_near_absrel"],
         "geo_clean_absrel": r["geo_clean_absrel"],
         "geo_outlier_fraction": r["geo_outlier_fraction"]}
        for r in ladder
        if r["geo_gate_ok"] and finite(r["geo_whole_near_absrel"])
        and r["geo_whole_near_absrel"] > ABSREL_BAD
    ]
    tag_false_accepts = [
        {"rung": r["rung"], "occ_frac": r["occ_frac"],
         "tag_whole_near_absrel": r["tag_whole_near_absrel"], "tag_n_tags": r["tag_n_tags"]}
        for r in ladder
        if r["tag_gate_ok"] and finite(r["tag_whole_near_absrel"])
        and r["tag_whole_near_absrel"] > ABSREL_BAD
    ]

    # spatial localization summary (rungs with a real intrusion, occ 5..70%)
    loc_rows = [
        {"rung": r["rung"], "occ_frac": r["occ_frac"],
         "frac_anchors_on_occ": r["geo_frac_anchors_on_occ"],
         "outlier_fraction": r["geo_outlier_fraction"],
         "outlier_precision": r["geo_outlier_precision"],
         "outlier_recall": r["geo_outlier_recall"],
         "disagree_frac": r["geo_disagree_frac"],
         "disagree_precision": r["geo_disagree_precision"],
         "disagree_recall": r["geo_disagree_recall"],
         "disagree_iou": r["geo_disagree_iou"]}
        for r in sorted(ladder, key=lambda r: r["occ_frac"])
    ]

    # ---- (4) coplanar-tags danger pose: geometry vs tags at (8.25,1.6,2.356) ----
    print("\n--- part 4: coplanar-tags danger pose", COPLANAR_POSE, "---")
    scene.place_robots([(0, *COPLANAR_POSE)])
    for ri in range(1, 6):  # park every other robot far away
        scene.place_robots([(ri, 1.0, 7.8 + 0.3 * ri, 0.0)])
    cp = scene.grab(CAM)
    cp_gt = cp.depth_gt
    cp_pred = est.predict(cp.rgb)
    cp_masks = masks_for(cp_gt, np.zeros_like(cp_gt, bool))
    cp_os, cp_ot = oracle_scale_shift(cp_pred, cp_gt)
    cp_oracle_m = metric_from_relative(cp_pred, cp_os, cp_ot) if np.isfinite(cp_os) else None
    cp_oracle_rm = region_metrics(cp_oracle_m, cp_gt, cp_masks)
    cp_pose_true = scene.robot_pose()
    cp_geo_anchors = geo.anchors(cp_pose_true, CAM, rng=np.random.default_rng(GEO_SEED))
    cp_g, cp_guv, cp_ginl, _ = fit_and_score(cp_pred, cp.rgb, cp_gt, cp_geo_anchors, cp_masks)
    cp_tags = detect_tags(cp.rgb)
    cp_t, _, _, _ = fit_and_score(cp_pred, cp.rgb, cp_gt, cp_tags, cp_masks)
    cp_t["n_tags"] = len(cp_tags) // 4
    coplanar = {
        "pose": list(cp_pose_true),
        "oracle_scale": float(cp_os), "oracle_shift": float(cp_ot),
        "oracle_whole_absrel": cp_oracle_rm["whole_absrel"],
        "tag": {"n_tags": cp_t["n_tags"], "scale": cp_t["scale"], "shift": cp_t["shift"],
                "condition": cp_t["condition"], "residual_rms": cp_t["residual_rms"],
                "gate_ok": cp_t["gate_ok"], "gate_reasons": cp_t["gate_reasons"],
                "whole_absrel": cp_t["whole_absrel"], "whole_near_absrel": cp_t["whole_near_absrel"],
                "scale_ratio_vs_oracle": float(cp_t["scale"] / cp_os) if cp_os else float("nan")},
        "geo": {"n_anchors": cp_g["n_anchors"], "n_inliers": cp_g["n_inliers"],
                "outlier_fraction": cp_g["outlier_fraction"], "scale": cp_g["scale"],
                "shift": cp_g["shift"], "condition": cp_g["condition"],
                "residual_rms": cp_g["residual_rms"], "gate_ok": cp_g["gate_ok"],
                "gate_reasons": cp_g["gate_reasons"], "whole_absrel": cp_g["whole_absrel"],
                "whole_near_absrel": cp_g["whole_near_absrel"],
                "scale_ratio_vs_oracle": float(cp_g["scale"] / cp_os) if cp_os else float("nan")},
    }
    cp_img = composite(cp.rgb, cp_pred, cp_gt, np.zeros_like(cp_gt, bool),
                       cp_guv, cp_ginl, [(a.u, a.v) for a in cp_tags],
                       "coplanar pose (geo anchors)",
                       f"tag scale x{coplanar['tag']['scale_ratio_vs_oracle']:.1f} vs oracle")
    cp_png = OUT / "coplanar_danger_pose.png"
    cv2.imwrite(str(cp_png), cp_img)
    png_paths["coplanar"] = str(cp_png)

    out = {
        "meta": {
            "experiment": "E5_occlusion", "cam": CAM, "robot0_pose": R0,
            "cam_pos": pos.tolist(), "cam_fwd_xy": fwd_xy.tolist(),
            "est_pose": list(est_pose), "operating_point": "fp32/CoreML/392x518",
            "active_provider": est.active_provider, "geo_seed": GEO_SEED,
            "occ_tol_m": OCC_TOL_M, "near_m": NEAR_M, "absrel_bad": ABSREL_BAD,
            "n_rungs": len(ladder), "runtime_s": round(time.time() - t0, 1),
            "note": "geometry est_pose = TRUE robot0 pose (GPS zero-error ceiling). "
                    "geometry anchor pixel set identical every rung (robot0 fixed, seed fixed).",
        },
        "records": records,
        "analysis": {
            "detector": {
                "label_def": "unusable := oracle_whole_near_absrel > %.2f" % ABSREL_BAD,
                "outlier_fraction": det_outlier,
                "disagree_frac": det_disagree,
            },
            "e2_tag_blind_pair": blind_pair,
            "clean_survival": survival,
            "clean_gap_geo_minus_oracle": clean_gap,
            "near_full_block": full_block,
            "geo_false_accepts": geo_false_accepts,
            "tag_false_accepts": tag_false_accepts,
            "spatial_localization": loc_rows,
            "coplanar_danger_pose": coplanar,
        },
        "png_paths": png_paths,
    }
    results_path = OUT / "results.json"
    with open(results_path, "w") as fp:
        json.dump(out, fp, indent=2, default=float)

    # ---- console summary ----
    print("\n=== (1) GT-free occlusion detectors (label: %s) ===" % out["analysis"]["detector"]["label_def"])
    for name, det in (("outlier_fraction", det_outlier), ("disagree_frac", det_disagree)):
        b = det["best_threshold"]
        print(f"  {name:18} pearson={det['pearson_vs_occfrac']:.3f} spearman={det['spearman_vs_occfrac']:.3f} "
              f"AUC={det['auc']:.3f}  P={det['n_positive']} N={det['n_negative']}")
        print(f"    best-Youden thr={b['thr']:.3f} tpr={b['tpr']:.2f} fpr={b['fpr']:.2f} "
              f"(tp={b['tp']} fp={b['fp']} fn={b['fn']} tn={b['tn']})")
    print("\nE2 tag-blind pair (tag gate gave identical PASS at 2% vs 28%):")
    for k, r in blind_pair.items():
        print(f"  {k}: occ={r['occ_frac']*100:.1f}% tagGate={r['tag_gate_ok']} "
              f"tag_wn_absrel={r['tag_whole_near_absrel']:.3f} tag_cond={r['tag_condition']:.4f} "
              f"| geoOutF={r['geo_outlier_fraction']:.3f} geoDisF={r['geo_disagree_frac']:.3f} "
              f"geoDisPrec={r['geo_disagree_precision']:.2f}")

    print("\n=== (2) clean-region survival (geo vs tag vs oracle) ===")
    print(f"{'occ%':>6}{'geoDisF':>8}{'geoClean':>9}{'tagClean':>9}{'oraClean':>9}")
    for s in survival:
        gc = s['geo_clean_absrel']; tc = s['tag_clean_absrel']; oc = s['oracle_clean_absrel']
        print(f"{s['occ_frac']*100:6.1f}{s['geo_disagree_frac']:8.3f}"
              f"{gc:9.3f}{tc:9.3f}{oc:9.3f}")
    print(f"clean-region gap geo-minus-oracle: median={clean_gap['median_geo_minus_oracle']:.3f} "
          f"p90={clean_gap['p90']:.3f} (n={clean_gap['n']})")

    print("\n=== (3) near-full block (occ>=75%) ===")
    for fb in full_block:
        print(f"  {fb['rung']} occ={fb['occ_frac']*100:.0f}% geoOutF={fb['geo_outlier_fraction']:.3f} "
              f"n_inl={fb['geo_n_inliers']}/{fb['geo_n_anchors']} geoAlignOK={fb['geo_align_ok']} "
              f"geoGate={fb['geo_gate_ok']} reasons={fb['geo_gate_reasons']}")

    print(f"\ngeo false-accepts (gate PASS but whole_near>{ABSREL_BAD}): {len(geo_false_accepts)}")
    for d in geo_false_accepts:
        print(f"  {d['rung']} occ={d['occ_frac']*100:.0f}% wn_absrel={d['geo_whole_near_absrel']:.3f} "
              f"outF={d['geo_outlier_fraction']:.3f}")
    print(f"tag false-accepts (gate PASS but whole_near>{ABSREL_BAD}): {len(tag_false_accepts)}")

    print("\n=== spatial localization (does the flagged region find the intruder?) ===")
    print(f"{'occ%':>6}{'disF':>7}{'disPrec':>9}{'disRec':>8}{'disIoU':>8}"
          f"{'outF':>7}{'outPrec':>9}")
    for r in loc_rows:
        print(f"{r['occ_frac']*100:6.1f}{r['disagree_frac']:7.3f}{r['disagree_precision']:9.2f}"
              f"{r['disagree_recall']:8.2f}{r['disagree_iou']:8.2f}"
              f"{r['outlier_fraction']:7.3f}{r['outlier_precision']:9.2f}")

    print("\n=== (4) coplanar-tags danger pose", COPLANAR_POSE, "===")
    print(f"oracle scale={coplanar['oracle_scale']:.4f} whole_absrel={coplanar['oracle_whole_absrel']:.3f}")
    print(f"  TAG: n={coplanar['tag']['n_tags']} scale={coplanar['tag']['scale']:.4f} "
          f"(x{coplanar['tag']['scale_ratio_vs_oracle']:.2f} vs oracle) gate={coplanar['tag']['gate_ok']} "
          f"whole_absrel={coplanar['tag']['whole_absrel']:.3f}")
    print(f"  GEO: n={coplanar['geo']['n_anchors']} scale={coplanar['geo']['scale']:.4f} "
          f"(x{coplanar['geo']['scale_ratio_vs_oracle']:.2f} vs oracle) gate={coplanar['geo']['gate_ok']} "
          f"whole_absrel={coplanar['geo']['whole_absrel']:.3f} outF={coplanar['geo']['outlier_fraction']:.3f}")

    print(f"\nwrote {results_path} and {len(png_paths)} PNGs; runtime {out['meta']['runtime_s']}s")
    geo.close()
    scene.close()


if __name__ == "__main__":
    main()
