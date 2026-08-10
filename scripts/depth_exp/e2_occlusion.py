"""EXPERIMENT E2 — occlusion ladder on ONE camera (front_left, +45deg mount).

Adam's core edge case: portions of robot0's front_left camera get blocked by an opponent
robot, from 0% up to fully blocked. We fix robot0 at a pose where front_left sees several
AprilTags cleanly, grab an UNOCCLUDED baseline, then teleport a blocker (robot1) along the
camera bearing to sweep the occluded fraction. The TRUE occluded fraction per rung is
measured from ground truth (pixels whose depth_gt dropped vs the baseline grab).

Key physical fact discovered in probing: a natural-height FRC robot (box top ~= the 0.475m
camera height) caps occlusion at ~73% — the top band of a LEVEL camera always sees over it.
To reach the 75/90/100% buckets we RAISE the blocker's z (blocker_kind="tall"), emulating a
robot with a raised mechanism or a large object pressed near the lens. Both regimes are
reported; the natural ceiling is itself a finding.

Per rung we record: true occluded fraction, blocker distance/lateral/z, n_tags visible,
align result, gate verdict + reasons + stats, and tag-anchored + ORACLE depth metrics
computed SEPARATELY over (a) occluded region, (b) clean region, (c) whole frame, each also
in a near-field (<5m) variant. Writes results.json (flat, plottable) + per-bucket PNGs to
sessions/depth_calibration/E2/. Run: uv run python scripts/depth_exp/e2_occlusion.py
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
# robot0 pose selected by ANCHOR QUALITY (probe4): front_left sees 3 tags spread across
# the clean UPPER half of the frame, well-conditioned (cond~0.24), baseline anchor absrel
# ~0.14 vs oracle ~0.13 — so the tag fit is trustworthy and occlusion is the only variable.
R0 = (6.0, 2.5, 2.094)
PARK = [(i, 1.2 + 0.6 * i, 7.6, 0.0) for i in range(2, 6)]  # unused robots out of view
BLOCKER = 1
OUT = Path("/Users/adam/Developer/FIR/src/PWRDrive/sessions/depth_calibration/E2")
OCC_TOL_M = 0.15   # depth must drop by > this vs baseline to count as occluded
NEAR_M = 5.0       # near-field cutoff
ABSREL_BAD = 0.30  # "unusable" threshold for the gate ROC
BUCKETS = [0, 10, 25, 50, 75, 90, 100]

# Occlusion ladder rungs: (dist_m, lat_m, z_or_None). z=None -> natural settled height.
# Natural blocker (caps ~73%): distance sweeps 0..~73%. Tall blocker: 75/90/100 buckets.
RUNGS: list[tuple[float, float, float | None]] = [
    # --- natural height, distance sweep (caps ~73%: robot top ~= camera height) ---
    (3.0, 0.0, None), (2.5, 0.0, None), (2.0, 0.0, None), (1.6, 0.0, None),
    (1.4, 0.0, None), (1.2, 0.0, None), (1.0, 0.0, None), (0.85, 0.0, None),
    (0.75, 0.0, None), (0.65, 0.0, None), (0.6, 0.0, None), (0.55, 0.0, None),
    (0.5, 0.0, None), (0.45, 0.0, None), (0.4, 0.0, None),
    # --- natural height, lateral offsets (multiple rungs / bucket) ---
    (1.2, 0.35, None), (1.2, -0.35, None), (0.8, 0.3, None), (0.8, -0.3, None),
    # --- tall blocker (raised z) for the 75/90/100 buckets ---
    (0.6, 0.0, 0.65), (0.5, 0.0, 0.60), (0.4, 0.0, 0.60), (0.35, 0.0, 0.55),
    (0.45, 0.0, 0.65), (0.4, 0.0, 0.70), (0.5, 0.0, 0.70), (0.5, 0.3, 0.70),
    (0.45, 0.0, 0.70), (0.5, 0.0, 0.68), (0.45, 0.0, 0.68), (0.55, 0.0, 0.70),
]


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
    """depth_metrics for each named mask; keys like 'occluded_absrel', 'occluded_n'."""
    out = {}
    for name, m in masks.items():
        dm = depth_metrics(pred_m, gt_m, mask=m) if pred_m is not None else \
            {"absrel": float("nan"), "rmse": float("nan"), "delta1": 0.0, "n_valid": 0}
        out[f"{name}_absrel"] = dm["absrel"]
        out[f"{name}_rmse"] = dm["rmse"]
        out[f"{name}_delta1"] = dm["delta1"]
        out[f"{name}_n"] = dm["n_valid"]
    return out


# ---- colorizers (cribbed from scripts/depth_smoke.py) --------------------------------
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


def composite(rgb, pred_inv, gt_m, occ_mask, tag_uv, title):
    rgb_bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    # draw tag anchor pixels
    for u, v in tag_uv:
        cv2.circle(rgb_bgr, (int(u), int(v)), 4, (0, 255, 0), -1)
    pred_bgr = _colorize_inv(pred_inv)
    gt_bgr = _colorize_depth_m(gt_m)
    occ_bgr = np.zeros_like(rgb_bgr)
    occ_bgr[occ_mask] = (0, 0, 255)
    occ_over = cv2.addWeighted(rgb_bgr, 0.6, occ_bgr, 0.4, 0)
    return np.hstack([
        _label(rgb_bgr, title),
        _label(pred_bgr, "pred inv-depth"),
        _label(gt_bgr, "gt depth (z, m)"),
        _label(occ_over, "occluded (red)"),
    ])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    print("building battleroom static scene ...")
    scene = StaticScene.build(config="configs/battleroom.toml")
    scene.place_robots(list(PARK) + [(0, *R0), (BLOCKER, 2.4, 7.6, 0.0)])

    est = DepthEstimator()
    pos, xmat = cam_world(scene)
    fwd_xy = (-xmat[:, 2])[:2]
    fwd_xy = fwd_xy / np.linalg.norm(fwd_xy)
    perp = np.array([-fwd_xy[1], fwd_xy[0]])

    # ---- baseline (blocker parked far) ----
    base = scene.grab(CAM)
    base_gt = base.depth_gt
    base_tags = detect_tags(base.rgb)
    print(f"cam_pos={pos.round(3)} fwd_xy={fwd_xy.round(3)} "
          f"baseline_tags={len(base_tags)//4} valid_gt_frac={np.isfinite(base_gt).mean():.3f}")

    # baseline metrics (0% reference) via apriltags
    base_pred = est.predict(base.rgb)
    b_uv, b_dm = anchors_to_arrays(base_tags)
    b_align = fit_scale_shift(base_pred, b_uv, b_dm)
    b_verd = gate_frame(base_pred, b_align, len(base_tags), base.rgb)
    b_os, b_ot = oracle_scale_shift(base_pred, base_gt)

    records = []
    png_for_bucket: dict[int, tuple[float, np.ndarray]] = {}

    # baseline as rung 0
    def eval_frame(rgb, gt, blocker_xy, dist, lat, z, kind, occ_mask):
        pred = est.predict(rgb)
        lat_ms = est.last_latency_ms
        tags = detect_tags(rgb)
        n_tags = len(tags) // 4
        uv, dm = anchors_to_arrays(tags)
        align = fit_scale_shift(pred, uv, dm)
        verd = gate_frame(pred, align, len(tags), rgb)
        depth_m = metric_from_relative(pred, align.scale, align.shift) if align.ok else None
        os, ot = oracle_scale_shift(pred, gt)
        oracle_m = (metric_from_relative(pred, os, ot)
                    if np.isfinite(os) and np.isfinite(ot) else None)

        valid_gt = np.isfinite(gt) & (gt > 0)
        clean_mask = valid_gt & ~occ_mask
        near = valid_gt & (gt < NEAR_M)
        masks = {
            "occ": occ_mask, "clean": clean_mask, "whole": valid_gt,
            "occ_near": occ_mask & near, "clean_near": clean_mask & near,
            "whole_near": near,
        }
        # --- PROPOSED GT-FREE near-intrusion signal (candidate gate for partial occlusion) ---
        # A near blocker occupies a large region whose ALIGNED depth sits far NEARER than any
        # anchor (anchors are on far tags). Two deployable variants, no ground truth needed:
        min_anchor_depth = float(dm.min()) if dm.size else float("nan")
        near_frac_abs = float("nan")   # fraction of frame with aligned depth < 1.0 m
        near_frac_rel = float("nan")   # fraction nearer than 0.5x the closest anchor
        # BETTER (fit-free) signal: the network's pred_inv AT THE ANCHORS defines the
        # range the affine map is actually constrained on. A near blocker creates a big
        # region with pred_inv far ABOVE the max anchor value (nearer than anything
        # anchored) -> the fit is extrapolating there. Measure that extrapolation fraction.
        extrap_near_frac = float("nan")  # frac of frame nearer (higher inv) than max anchor
        if uv.shape[0] > 0:
            ui = np.clip(np.round(uv[:, 0]).astype(int), 0, pred.shape[1] - 1)
            vi = np.clip(np.round(uv[:, 1]).astype(int), 0, pred.shape[0] - 1)
            anch_inv = pred[vi, ui]
            inv_hi = float(np.max(anch_inv))
            inv_lo = float(np.min(anch_inv))
            span = max(inv_hi - inv_lo, 1e-6)
            # nearer than the closest anchor by more than 25% of the anchor span
            extrap_near_frac = float(np.mean(pred > inv_hi + 0.25 * span))
        if depth_m is not None:
            fin = np.isfinite(depth_m) & (depth_m > 0)
            if int(fin.sum()):
                dd = depth_m[fin]
                near_frac_abs = float(np.mean(dd < 1.0))
                if np.isfinite(min_anchor_depth):
                    near_frac_rel = float(np.mean(dd < 0.5 * min_anchor_depth))
        gt_near_frac = float(np.mean((gt < 1.0) & np.isfinite(gt)))  # reference (GT) only

        rec = {
            "kind": kind, "dist_m": dist, "lat_m": lat, "z": z,
            "blocker_xy": [round(float(blocker_xy[0]), 3), round(float(blocker_xy[1]), 3)],
            "occ_frac": float(occ_mask.mean()),
            "n_tags": n_tags, "n_anchors": len(tags),
            "latency_ms": lat_ms,
            "align_ok": bool(align.ok), "scale": float(align.scale),
            "shift": float(align.shift), "condition": float(align.condition),
            "residual_rms": float(align.residual_rms), "n_inliers": int(align.n_inliers),
            "align_flags": list(align.flags),
            "gate_ok": bool(verd.ok), "gate_reasons": list(verd.reasons),
            "pred_dynamic_range": float(_relative_dynamic_range(pred)),
            "texture": float(_laplacian_variance(rgb)),
            "oracle_scale": float(os), "oracle_shift": float(ot),
            "min_anchor_depth_m": min_anchor_depth,
            "near_frac_abs": near_frac_abs, "near_frac_rel": near_frac_rel,
            "extrap_near_frac": extrap_near_frac, "gt_near_frac": gt_near_frac,
        }
        anchor_rm = region_metrics(depth_m, gt, masks)
        oracle_rm = region_metrics(oracle_m, gt, masks)
        for k, v in anchor_rm.items():
            rec[f"anchor_{k}"] = v
        for k, v in oracle_rm.items():
            rec[f"oracle_{k}"] = v
        return rec, pred, depth_m

    # rung 0: baseline
    zero_mask = np.zeros_like(base_gt, dtype=bool)
    rec0, pred0, _ = eval_frame(base.rgb, base_gt, (float("nan"), float("nan")),
                                float("nan"), 0.0, None, "baseline", zero_mask)
    rec0["rung"] = "baseline"
    records.append(rec0)
    png_for_bucket[0] = (0.0, composite(base.rgb, pred0, base_gt, zero_mask,
                                        [(a.u, a.v) for a in base_tags], "RGB baseline (0%)"))

    # ---- ladder ----
    print(f"{'rung':<22}{'occ':>7}{'tags':>5}{'gate':>6}  reasons")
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
        rec, pred, _ = eval_frame(occ.rgb, gt, (bx, by), dist, lat, z, kind, occ_mask)
        rec["rung"] = label
        records.append(rec)
        f = rec["occ_frac"]
        print(f"{label:<22}{f:7.3f}{rec['n_tags']:5d}{str(rec['gate_ok']):>6}  "
              f"{'; '.join(rec['gate_reasons'])[:60]}")

        # keep one representative composite per bucket (closest to bucket center)
        bucket = min(BUCKETS, key=lambda b: abs(f * 100 - b))
        tag_uv = [(a.u, a.v) for a in detect_tags(occ.rgb)]
        prev = png_for_bucket.get(bucket)
        if prev is None or abs(f * 100 - bucket) < abs(prev[0] * 100 - bucket):
            png_for_bucket[bucket] = (
                f, composite(occ.rgb, pred, gt, occ_mask, tag_uv,
                             f"RGB occ={f*100:.0f}% ({kind} d={dist})"))

    # ---- save PNGs ----
    png_paths = {}
    for bucket, (f, img) in sorted(png_for_bucket.items()):
        p = OUT / f"bucket_{bucket:03d}.png"
        cv2.imwrite(str(p), img)
        png_paths[bucket] = str(p)

    # ---- analyses ----
    ladder = [r for r in records if r["rung"] != "baseline"]

    # (1) clean-region survival: clean absrel vs occ_frac (anchor + oracle)
    clean_curve = [
        {"occ_frac": r["occ_frac"], "n_tags": r["n_tags"], "gate_ok": r["gate_ok"],
         "clean_absrel": r["anchor_clean_absrel"], "clean_delta1": r["anchor_clean_delta1"],
         "oracle_clean_absrel": r["oracle_clean_absrel"],
         "whole_absrel": r["anchor_whole_absrel"],
         "whole_near_absrel": r["anchor_whole_near_absrel"],
         "occ_absrel": r["anchor_occ_absrel"]}
        for r in sorted(ladder, key=lambda r: r["occ_frac"])
    ]

    # (2) tag collapse: first occ_frac where n_tags < 1 (anchoring lost)
    tag_loss = sorted([(r["occ_frac"], r["n_tags"]) for r in ladder])
    first_zero_tag = next((f for f, n in tag_loss if n == 0), None)
    first_below4 = next((f for f, n in tag_loss if n * 4 < 4), None)

    # (3) gate ROC. Only frames that actually PRODUCE depth (align.ok) can be a false
    # accept or an over-reject; align-failed frames have no depth to trust and are counted
    # separately as correctly-unusable. Among depth-producing frames, classify by whether
    # the depth is "bad" (whole / near-field anchor absrel > ABSREL_BAD):
    #   accept_good / accept_bad(MISS) / reject_good(over-reject) / reject_bad(correct).
    def bad(r, key):
        v = r[key]
        return bool(np.isfinite(v) and v > ABSREL_BAD)
    roc = {"whole": {"accept_good": 0, "accept_bad": 0, "reject_good": 0,
                     "reject_bad": 0, "no_depth_rejected": 0},
           "whole_near": {"accept_good": 0, "accept_bad": 0, "reject_good": 0,
                          "reject_bad": 0, "no_depth_rejected": 0}}
    danger = []  # gate PASSED but frame is bad (false accept)
    for r in ladder:
        reject = not r["gate_ok"]
        has_depth = r["align_ok"]
        for key, tag in (("anchor_whole_absrel", "whole"),
                         ("anchor_whole_near_absrel", "whole_near")):
            c = roc[tag]
            if not has_depth:
                c["no_depth_rejected"] += 1  # (align failed -> rejected, nothing to trust)
                continue
            is_bad = bad(r, key)
            if not reject and not is_bad:
                c["accept_good"] += 1
            elif not reject and is_bad:
                c["accept_bad"] += 1
                if tag == "whole_near":
                    danger.append({"rung": r["rung"], "occ_frac": r["occ_frac"],
                                   "n_tags": r["n_tags"],
                                   "whole_near_absrel": r["anchor_whole_near_absrel"],
                                   "whole_absrel": r["anchor_whole_absrel"],
                                   "occ_absrel": r["anchor_occ_absrel"],
                                   "clean_absrel": r["anchor_clean_absrel"]})
            elif reject and not is_bad:
                c["reject_good"] += 1
            else:
                c["reject_bad"] += 1

    # (4) full-block signature: rungs with occ_frac >= 0.95
    full_block = [
        {"rung": r["rung"], "occ_frac": r["occ_frac"], "n_tags": r["n_tags"],
         "pred_dynamic_range": r["pred_dynamic_range"], "texture": r["texture"],
         "gate_ok": r["gate_ok"], "gate_reasons": r["gate_reasons"],
         "residual_rms": r["residual_rms"], "condition": r["condition"]}
        for r in ladder if r["occ_frac"] >= 0.95
    ]

    # dangerous "all tags gone but textured" rungs (n_tags==0)
    tags_gone = [
        {"rung": r["rung"], "occ_frac": r["occ_frac"], "texture": r["texture"],
         "pred_dynamic_range": r["pred_dynamic_range"],
         "gate_ok": r["gate_ok"], "gate_reasons": r["gate_reasons"]}
        for r in ladder if r["n_tags"] == 0
    ]

    # (5) proposed near-intrusion signal: does it separate the gate's false-accepts
    # (gate passed but bad) from the truly-good accepted frames? (GT-free signal.)
    passed = [r for r in ladder if r["gate_ok"] and r["align_ok"]]
    sig_rows = [
        {"rung": r["rung"], "occ_frac": r["occ_frac"], "n_tags": r["n_tags"],
         "whole_near_absrel": r["anchor_whole_near_absrel"],
         "near_frac_abs": r["near_frac_abs"], "extrap_near_frac": r["extrap_near_frac"],
         "gt_near_frac": r["gt_near_frac"],
         "is_bad": bool(np.isfinite(r["anchor_whole_near_absrel"])
                        and r["anchor_whole_near_absrel"] > ABSREL_BAD)}
        for r in passed
    ]

    out = {
        "meta": {
            "cam": CAM, "robot0_pose": R0, "cam_pos": pos.tolist(),
            "cam_fwd_xy": fwd_xy.tolist(), "operating_point": "fp32/CoreML/392x518",
            "active_provider": est.active_provider,
            "occ_tol_m": OCC_TOL_M, "near_m": NEAR_M, "absrel_bad": ABSREL_BAD,
            "n_rungs": len(ladder), "runtime_s": round(time.time() - t0, 1),
        },
        "baseline": {
            "n_tags": len(base_tags) // 4, "gate_ok": bool(b_verd.ok),
            "gate_reasons": list(b_verd.reasons),
            "whole_absrel": rec0["anchor_whole_absrel"],
            "oracle_whole_absrel": rec0["oracle_whole_absrel"],
            "condition": rec0["condition"], "residual_rms": rec0["residual_rms"],
        },
        "records": records,
        "analysis": {
            "clean_survival_curve": clean_curve,
            "first_occ_frac_zero_tag": first_zero_tag,
            "first_occ_frac_below_min_anchors": first_below4,
            "gate_roc": roc,
            "gate_missed_bad_frames": danger,
            "full_block_signature": full_block,
            "tags_gone_textured": tags_gone,
            "near_intrusion_signal": sig_rows,
        },
        "png_paths": png_paths,
    }
    results_path = OUT / "results.json"
    with open(results_path, "w") as f:
        json.dump(out, f, indent=2, default=float)
    print(f"\nwrote {results_path} ({results_path.stat().st_size} bytes) and "
          f"{len(png_paths)} PNGs")

    # ---- console summary ----
    print("\n=== CLEAN vs OCC absrel (anchor) across the ladder ===")
    print(f"{'occ%':>6}{'tags':>5}{'gate':>6}{'clean':>9}{'occ':>9}{'whole':>9}{'wholeNear':>11}")
    for c in clean_curve:
        print(f"{c['occ_frac']*100:6.0f}{c['n_tags']:5d}{str(c['gate_ok']):>6}"
              f"{c['clean_absrel']:9.3f}{c['occ_absrel']:9.3f}"
              f"{c['whole_absrel']:9.3f}{c['whole_near_absrel']:11.3f}")
    print(f"\nfirst occ_frac with 0 tags: {first_zero_tag}")
    print(f"gate ROC (whole_near, bad=absrel>{ABSREL_BAD}): {roc['whole_near']}")
    print(f"gate FALSE ACCEPTS (passed but whole_near absrel>{ABSREL_BAD}): {len(danger)}")
    for d in danger:
        print(f"  {d['rung']} occ={d['occ_frac']:.2f} tags={d['n_tags']} "
              f"whole_near_absrel={d['whole_near_absrel']:.3f} occ_absrel={d['occ_absrel']:.3f}")
    print("\nfull-block signature (occ>=95%):")
    for fb in full_block:
        print(f"  {fb['rung']} occ={fb['occ_frac']:.2f} tags={fb['n_tags']} "
              f"dyn={fb['pred_dynamic_range']:.3f} tex={fb['texture']:.1f} "
              f"gate_ok={fb['gate_ok']} reasons={fb['gate_reasons']}")
    print("\nproposed near-intrusion signal on GATE-PASSED frames "
          "(near_frac_abs = frac aligned depth <1m):")
    print(f"{'rung':<20}{'occ%':>6}{'bad?':>6}{'wn_absrel':>10}{'near_abs':>10}{'extrap':>10}")
    for s in sorted(sig_rows, key=lambda s: s["extrap_near_frac"] if np.isfinite(s["extrap_near_frac"]) else -1):
        print(f"{s['rung']:<20}{s['occ_frac']*100:6.0f}{str(s['is_bad']):>6}"
              f"{s['whole_near_absrel']:10.3f}{s['near_frac_abs']:10.3f}{s['extrap_near_frac']:10.3f}")
    print(f"\ntotal runtime {out['meta']['runtime_s']}s")
    scene.close()


if __name__ == "__main__":
    main()
