"""EXPERIMENT E1 — static field sweep, ONE camera (front_right), AprilTags as the real anchor source.

Adopts E0's operating point (fp32 / CoreML EP / 392x518 — the DepthEstimator defaults and
the documented smoke config). Samples ~25 legal robot0 poses spread over the field (grid +
jitter, >=1m wall margin, varied yaw so AprilTag visibility ranges from 0 to many). At each
pose it grabs the front_right pinhole RGB + GT depth, predicts relative inverse depth ONCE,
then scores THREE anchor fits against the same prediction:

  * apriltags  — the canonical pipeline (predict->anchor->fit->gate->score), the real robot path.
  * truth16    — 16 stratified ground-truth anchors (idealized sparse-depth reference).
  * oracle     — dense full-image affine fit (the anchoring ceiling).

Every metric is computed both over the FULL frame and restricted to the NEAR field (gt < 5m,
the range that matters for a robot). Per frame we log: pose, n_tags, n_corner_anchors, tag ids,
the AprilTag AlignResult (s, t, residual, condition, flags), gate verdict + reasons, and
absrel/rmse/delta1 for all three fits (full + near).

Answers:
  (1) absrel vs n_tags — how many tags before tag-anchoring ~= oracle?
  (2) at 0 tags, does the gate reject 100% of frames?
  (3) gate as a classifier for 'tag-anchored absrel > 0.3' — precision/recall at E0's default
      thresholds; propose better if poor.
  (4) does single-wall tag clustering (low condition) actually correlate with bad scale?

Writes results.json (flat, plottable) + 4-6 representative side-by-side PNGs to
sessions/depth_calibration/E1/. Run: uv run python scripts/depth_exp/e1_static_sweep.py
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np

from pwrdrive.perception.depth import (
    DepthEstimator,
    StaticScene,
    anchors_from_apriltags,
    anchors_from_truth,
    anchors_to_arrays,
    depth_metrics,
    fit_scale_shift,
    gate_frame,
    metric_from_relative,
    oracle_scale_shift,
    run_frame,
    save_frames,
)
from pwrdrive.perception.depth.harness import FrameRecord

CAM = "front_right"
OUT = Path("/Users/adam/Developer/FIR/src/PWRDrive/sessions/depth_calibration/E1")
FRAMES_NPZ = OUT / "frames.npz"

# E0 operating point (DepthEstimator defaults = fp32 / CoreML EP / 392x518).
INPUT_HW = (392, 518)

NEAR_M = 5.0          # "near field" = gt depth < 5 m (what matters for a robot)
BAD_ABSREL = 0.3      # classifier target: a frame is "bad" if tag-anchored absrel > this
GOOD_ENOUGH_GAP = 0.03  # tag-anchoring "~= oracle" if absrel within this of oracle absrel

# Field ~16.5 x 8.2 m (WPILib blue origin). >=1 m wall margin -> x in [1.2,15.3], y in [1.2,7.0].
_SEED = 42


# ------------------------------------------------------------------ pose sampling
def _sample_poses(n_target: int = 25) -> list[tuple[float, float, float]]:
    """Grid over the field + jitter, with yaw cycled through 8 headings (jittered).

    Cycling yaw across headings makes some views face a wall (tags visible) and some face
    open field (no tags), so tag visibility spans 0..many as the experiment needs.
    """
    rng = np.random.default_rng(_SEED)
    xs = np.linspace(1.6, 15.0, 5)
    ys = np.linspace(1.5, 6.9, 3)
    base = [(float(x), float(y)) for x in xs for y in ys]  # 15
    # 10 extra fully-random legal positions to reach ~25.
    for _ in range(n_target - len(base)):
        base.append((float(rng.uniform(1.2, 15.3)), float(rng.uniform(1.2, 7.0))))

    poses: list[tuple[float, float, float]] = []
    for i, (x, y) in enumerate(base):
        # jitter position a little, clamp to legal box
        jx = float(np.clip(x + rng.uniform(-0.4, 0.4), 1.2, 15.3))
        jy = float(np.clip(y + rng.uniform(-0.4, 0.4), 1.2, 7.0))
        yaw = 2.0 * np.pi * (i % 8) / 8.0 + float(rng.uniform(-0.35, 0.35))
        poses.append((jx, jy, float(yaw)))
    return poses


# ------------------------------------------------------------------ capture (mujoco/GL thread)
def capture() -> list[FrameRecord]:
    if FRAMES_NPZ.is_file():
        from pwrdrive.perception.depth import load_frames
        print(f"[capture] reusing {FRAMES_NPZ}")
        return load_frames(FRAMES_NPZ)

    poses = _sample_poses()
    print(f"[capture] building static scene for {len(poses)} poses ...")
    scene = StaticScene.build()
    records: list[FrameRecord] = []
    try:
        for k, (x, y, yaw) in enumerate(poses):
            scene.place_robots([(0, x, y, yaw)])
            rec = scene.grab(CAM)
            records.append(rec)
            geom = float(np.isfinite(rec.depth_gt).mean())
            print(f"[capture] {k:2d} pose=({x:5.2f},{y:5.2f},{yaw:+.2f}) geom={geom:.2f}")
        save_frames(FRAMES_NPZ, records)
        print(f"[capture] saved {len(records)} frames -> {FRAMES_NPZ}")
    finally:
        scene.close()
    return records


# ------------------------------------------------------------------ colorize (crib: depth_smoke)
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


# ------------------------------------------------------------------ scoring helpers
def _score(pred_inv, align, depth_gt, near_mask):
    """Apply an affine fit to pred_inv and score full + near. Returns metrics dict (nan if unusable)."""
    if not (align.ok and np.isfinite(align.scale) and np.isfinite(align.shift)):
        return {"absrel": float("nan"), "rmse": float("nan"), "delta1": 0.0, "n_valid": 0,
                "near_absrel": float("nan"), "near_rmse": float("nan"),
                "near_delta1": 0.0, "near_n_valid": 0}
    depth_m = metric_from_relative(pred_inv, align.scale, align.shift)
    full = depth_metrics(depth_m, depth_gt)
    near = depth_metrics(depth_m, depth_gt, mask=near_mask)
    return {"absrel": full["absrel"], "rmse": full["rmse"], "delta1": full["delta1"],
            "n_valid": full["n_valid"], "near_absrel": near["absrel"], "near_rmse": near["rmse"],
            "near_delta1": near["delta1"], "near_n_valid": near["n_valid"]}


def _oracle_score(pred_inv, depth_gt, near_mask):
    os_, ot_ = oracle_scale_shift(pred_inv, depth_gt)
    if not (np.isfinite(os_) and np.isfinite(ot_)):
        return {"oracle_scale": float("nan"), "oracle_shift": float("nan"),
                "absrel": float("nan"), "rmse": float("nan"), "delta1": 0.0, "n_valid": 0,
                "near_absrel": float("nan"), "near_rmse": float("nan"),
                "near_delta1": 0.0, "near_n_valid": 0}
    depth_m = metric_from_relative(pred_inv, os_, ot_)
    full = depth_metrics(depth_m, depth_gt)
    near = depth_metrics(depth_m, depth_gt, mask=near_mask)
    return {"oracle_scale": float(os_), "oracle_shift": float(ot_),
            "absrel": full["absrel"], "rmse": full["rmse"], "delta1": full["delta1"],
            "n_valid": full["n_valid"], "near_absrel": near["absrel"], "near_rmse": near["rmse"],
            "near_delta1": near["delta1"], "near_n_valid": near["n_valid"]}


# ------------------------------------------------------------------ per-frame processing
def process(records: list[FrameRecord], est: DepthEstimator) -> list[dict]:
    rows: list[dict] = []
    kept_pred: dict[int, np.ndarray] = {}
    for fi, rec in enumerate(records):
        depth_gt = rec.depth_gt
        near_mask = np.isfinite(depth_gt) & (depth_gt > 0) & (depth_gt < NEAR_M)

        # --- canonical pipeline with AprilTag anchors (the real robot path) ---
        res = run_frame(rec.rgb, CAM, est, anchor_source="apriltags", depth_gt=depth_gt)
        pred_inv = res.pred_inv
        kept_pred[fi] = pred_inv

        apr_anchors = res.anchors
        n_corner_anchors = len(apr_anchors)
        n_tags = n_corner_anchors // 4
        tag_ids = sorted({a.tag_id for a in apr_anchors if a.tag_id is not None})

        # tag-anchored full + near metrics (recompute near from the SAME fit)
        apr_scores = _score(pred_inv, res.align, depth_gt, near_mask)

        # --- truth16 reference (stratified, fixed seed per frame) ---
        rng = np.random.default_rng(1000 + fi)
        t_anchors = anchors_from_truth(depth_gt, 16, rng=rng, strategy="stratified")
        t_uv, t_depth = anchors_to_arrays(t_anchors)
        t_align = fit_scale_shift(pred_inv, t_uv, t_depth)
        t_gate = gate_frame(pred_inv, t_align, len(t_anchors), rec.rgb)
        truth_scores = _score(pred_inv, t_align, depth_gt, near_mask)

        # --- oracle ceiling ---
        oracle = _oracle_score(pred_inv, depth_gt, near_mask)

        gap_full = (apr_scores["absrel"] - oracle["absrel"]) if np.isfinite(apr_scores["absrel"]) else float("nan")
        gap_near = (apr_scores["near_absrel"] - oracle["near_absrel"]) if np.isfinite(apr_scores["near_absrel"]) else float("nan")

        row = {
            "frame": fi,
            "pose": [float(v) for v in rec.robot_pose],
            "geom_frac": float(np.isfinite(depth_gt).mean()),
            "near_frac": float(near_mask.mean()),
            "n_tags": int(n_tags),
            "n_corner_anchors": int(n_corner_anchors),
            "tag_ids": [int(t) for t in tag_ids],
            "latency_ms": float(res.latency_ms) if res.latency_ms is not None else float("nan"),

            # AprilTag AlignResult
            "apr_scale": float(res.align.scale),
            "apr_shift": float(res.align.shift),
            "apr_residual_rms": float(res.align.residual_rms),
            "apr_condition": float(res.align.condition),
            "apr_n_inliers": int(res.align.n_inliers),
            "apr_align_ok": bool(res.align.ok),
            "apr_align_flags": list(res.align.flags),

            # AprilTag gate
            "gate_ok": bool(res.verdict.ok),
            "gate_reasons": list(res.verdict.reasons),
            "gate_condition": float(res.verdict.stats.get("condition", float("nan"))),
            "gate_residual_rms": float(res.verdict.stats.get("residual_rms", float("nan"))),
            "gate_pred_dynamic_range": float(res.verdict.stats.get("pred_dynamic_range", float("nan"))),
            "gate_texture": float(res.verdict.stats.get("texture", float("nan"))),
            "gate_anchors_n": int(res.verdict.stats.get("anchors_n", 0)),

            # tag-anchored accuracy (full + near)
            "apr_absrel": apr_scores["absrel"],
            "apr_rmse": apr_scores["rmse"],
            "apr_delta1": apr_scores["delta1"],
            "apr_n_valid": apr_scores["n_valid"],
            "apr_near_absrel": apr_scores["near_absrel"],
            "apr_near_rmse": apr_scores["near_rmse"],
            "apr_near_delta1": apr_scores["near_delta1"],
            "apr_near_n_valid": apr_scores["near_n_valid"],

            # truth16 accuracy (full + near)
            "truth_align_ok": bool(t_align.ok),
            "truth_condition": float(t_align.condition),
            "truth_gate_ok": bool(t_gate.ok),
            "truth_absrel": truth_scores["absrel"],
            "truth_delta1": truth_scores["delta1"],
            "truth_near_absrel": truth_scores["near_absrel"],
            "truth_near_delta1": truth_scores["near_delta1"],

            # oracle ceiling (full + near)
            "oracle_scale": oracle["oracle_scale"],
            "oracle_shift": oracle["oracle_shift"],
            "oracle_absrel": oracle["absrel"],
            "oracle_delta1": oracle["delta1"],
            "oracle_near_absrel": oracle["near_absrel"],
            "oracle_near_delta1": oracle["near_delta1"],

            "gap_to_oracle": float(gap_full),
            "near_gap_to_oracle": float(gap_near),
        }
        rows.append(row)
        print(f"[proc] f{fi:2d} tags={n_tags} ids={tag_ids} "
              f"apr_absrel={apr_scores['absrel'] if np.isfinite(apr_scores['absrel']) else float('nan'):.3f} "
              f"oracle={oracle['absrel']:.3f} cond={res.align.condition:.4f} "
              f"gate_ok={res.verdict.ok}")
    return rows, kept_pred


# ------------------------------------------------------------------ analyses
def analyze_absrel_vs_ntags(rows: list[dict]) -> list[dict]:
    """Group by n_tags; report mean tag-anchored absrel + oracle + gap (full & near)."""
    out = []
    ntags_vals = sorted({r["n_tags"] for r in rows})
    for nt in ntags_vals:
        sel = [r for r in rows if r["n_tags"] == nt]
        apr = [r["apr_absrel"] for r in sel if np.isfinite(r["apr_absrel"])]
        apr_near = [r["apr_near_absrel"] for r in sel if np.isfinite(r["apr_near_absrel"])]
        orc = [r["oracle_absrel"] for r in sel if np.isfinite(r["oracle_absrel"])]
        orc_near = [r["oracle_near_absrel"] for r in sel if np.isfinite(r["oracle_near_absrel"])]
        gap = [r["gap_to_oracle"] for r in sel if np.isfinite(r["gap_to_oracle"])]
        gap_near = [r["near_gap_to_oracle"] for r in sel if np.isfinite(r["near_gap_to_oracle"])]
        out.append({
            "n_tags": nt,
            "n_frames": len(sel),
            "n_with_depth": len(apr),
            "apr_absrel_mean": float(np.mean(apr)) if apr else float("nan"),
            "apr_absrel_median": float(np.median(apr)) if apr else float("nan"),
            "apr_near_absrel_mean": float(np.mean(apr_near)) if apr_near else float("nan"),
            "oracle_absrel_mean": float(np.mean(orc)) if orc else float("nan"),
            "oracle_near_absrel_mean": float(np.mean(orc_near)) if orc_near else float("nan"),
            "gap_mean": float(np.mean(gap)) if gap else float("nan"),
            "gap_median": float(np.median(gap)) if gap else float("nan"),
            "near_gap_mean": float(np.mean(gap_near)) if gap_near else float("nan"),
            "gate_pass_rate": float(np.mean([r["gate_ok"] for r in sel])),
        })
    return out


def analyze_zero_tags(rows: list[dict]) -> dict:
    z = [r for r in rows if r["n_tags"] == 0]
    return {
        "n_zero_tag_frames": len(z),
        "gate_reject_rate": float(np.mean([not r["gate_ok"] for r in z])) if z else float("nan"),
        "all_rejected": bool(all(not r["gate_ok"] for r in z)) if z else None,
        "align_ok_rate": float(np.mean([r["apr_align_ok"] for r in z])) if z else float("nan"),
        "reasons_sample": z[0]["gate_reasons"] if z else [],
    }


def _classifier_stats(labels_bad, predicted_reject):
    """positive class = 'bad frame' (want to reject). Gate reject = predicted positive."""
    labels_bad = np.asarray(labels_bad, dtype=bool)
    predicted_reject = np.asarray(predicted_reject, dtype=bool)
    tp = int((predicted_reject & labels_bad).sum())      # rejected & bad
    fp = int((predicted_reject & ~labels_bad).sum())     # rejected but good
    fn = int((~predicted_reject & labels_bad).sum())     # passed but bad (dangerous)
    tn = int((~predicted_reject & ~labels_bad).sum())    # passed & good
    precision = tp / (tp + fp) if (tp + fp) else float("nan")
    recall = tp / (tp + fn) if (tp + fn) else float("nan")
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision_bad": precision, "recall_bad": recall,
            "n": int(len(labels_bad))}


def analyze_gate_classifier(rows: list[dict]) -> dict:
    """Evaluate the gate (reject == predict 'bad') for target 'tag-anchored absrel > 0.3'.

    A frame is 'bad' if it produced no trustworthy depth: absrel is nan (align failed) OR
    absrel > BAD_ABSREL. Reported over (a) ALL frames and (b) frames with >=1 tag (the
    regime where an AprilTag fit was actually attempted, >=4 anchors)."""
    def label_bad(r):
        a = r["apr_absrel"]
        return (not np.isfinite(a)) or (a > BAD_ABSREL)

    all_bad = [label_bad(r) for r in rows]
    all_rej = [not r["gate_ok"] for r in rows]
    tagged = [r for r in rows if r["n_tags"] >= 1]
    tag_bad = [label_bad(r) for r in tagged]
    tag_rej = [not r["gate_ok"] for r in tagged]

    # Restrict further to frames where align produced a finite absrel (the "how good is
    # the number when we DO get one" regime) — evaluate whether the gate catches the >0.3 ones.
    finite = [r for r in rows if np.isfinite(r["apr_absrel"])]
    fin_bad = [r["apr_absrel"] > BAD_ABSREL for r in finite]
    fin_rej = [not r["gate_ok"] for r in finite]

    return {
        "target": f"tag-anchored absrel > {BAD_ABSREL}",
        "gate_defaults": {"min_anchors": 4, "max_residual": 0.05, "min_condition": 0.02,
                          "min_pred_dynamic_range": 0.05, "min_texture": 50.0},
        "all_frames": _classifier_stats(all_bad, all_rej),
        "tagged_frames": _classifier_stats(tag_bad, tag_rej),
        "finite_absrel_frames": _classifier_stats(fin_bad, fin_rej),
    }


def analyze_condition_vs_scale(rows: list[dict]) -> dict:
    """Does single-wall tag clustering (low align condition) predict bad scale?

    Over frames with a finite AprilTag absrel: correlate condition with absrel and with the
    gap to oracle, and sweep candidate min_condition thresholds as a 'bad-frame' classifier
    (bad == absrel > 0.3). Confirms or refutes the smoke frame's condition-0.02 rejection."""
    sel = [r for r in rows if r["n_tags"] >= 1 and np.isfinite(r["apr_absrel"])]
    if len(sel) < 3:
        return {"n": len(sel), "note": "too few tagged frames with finite absrel"}
    cond = np.array([r["apr_condition"] for r in sel])
    absrel = np.array([r["apr_absrel"] for r in sel])
    gap = np.array([r["gap_to_oracle"] for r in sel])

    def spearman(a, b):
        if len(a) < 3:
            return float("nan")
        return float(np.corrcoef(np.argsort(np.argsort(a)), np.argsort(np.argsort(b)))[0, 1])

    bad = absrel > BAD_ABSREL
    good = ~bad
    thr_sweep = []
    for thr in [0.005, 0.01, 0.015, 0.02, 0.03, 0.05, 0.08, 0.12, 0.2, 0.3, 0.5]:
        reject = cond < thr
        stats = _classifier_stats(bad, reject)
        # also: of GOOD frames, how many wrongly rejected (false-reject rate)?
        stats["threshold"] = thr
        stats["good_false_reject_rate"] = float(reject[good].mean()) if good.any() else float("nan")
        thr_sweep.append(stats)

    # condition stats split by good/bad
    return {
        "n": len(sel),
        "n_bad": int(bad.sum()),
        "n_good": int(good.sum()),
        "spearman_condition_absrel": spearman(cond, absrel),
        "spearman_condition_gap": spearman(cond, gap),
        "condition_mean_good": float(cond[good].mean()) if good.any() else float("nan"),
        "condition_mean_bad": float(cond[bad].mean()) if bad.any() else float("nan"),
        "condition_min": float(cond.min()), "condition_max": float(cond.max()),
        "condition_median": float(np.median(cond)),
        "per_frame": [{"frame": r["frame"], "n_tags": r["n_tags"], "condition": r["apr_condition"],
                       "absrel": r["apr_absrel"], "gap": r["gap_to_oracle"],
                       "tag_ids": r["tag_ids"], "gate_ok": r["gate_ok"]} for r in sel],
        "threshold_sweep": thr_sweep,
    }


# ------------------------------------------------------------------ PNGs
def render_pngs(records, rows, kept_pred):
    """Best / worst / 0-tag / low-condition / many-tags representative side-by-sides."""
    finite = [r for r in rows if np.isfinite(r["apr_absrel"])]
    picks: dict[str, int] = {}
    if finite:
        picks["best"] = min(finite, key=lambda r: r["apr_absrel"])["frame"]
        picks["worst"] = max(finite, key=lambda r: r["apr_absrel"])["frame"]
    zero = [r for r in rows if r["n_tags"] == 0]
    if zero:
        picks["zerotag"] = max(zero, key=lambda r: r["near_frac"])["frame"]
    tagged_fin = [r for r in rows if r["n_tags"] >= 1 and np.isfinite(r["apr_condition"])]
    if tagged_fin:
        picks["lowcond"] = min(tagged_fin, key=lambda r: r["apr_condition"])["frame"]
        picks["manytags"] = max(tagged_fin, key=lambda r: r["n_tags"])["frame"]

    written = []
    for tag, fi in picks.items():
        rec = records[fi]
        row = rows[fi]
        pred_inv = kept_pred[fi]
        # display fit: tag-anchored if usable, else raw inverse pred
        if row["apr_align_ok"] and np.isfinite(row["apr_scale"]):
            pred_m = metric_from_relative(pred_inv, row["apr_scale"], row["apr_shift"])
            mid = _label(_colorize_depth_m(pred_m), f"pred metric (apriltag, absrel={row['apr_absrel']:.2f})")
        else:
            mid = _label(_colorize_inv(pred_inv), "pred inv-depth (no tag fit)")
        panel = np.hstack([
            _label(cv2.cvtColor(rec.rgb, cv2.COLOR_RGB2BGR),
                   f"RGB f{fi} {CAM} tags={row['n_tags']}"),
            mid,
            _label(_colorize_depth_m(rec.depth_gt), "gt depth (z,m)"),
        ])
        p = OUT / f"{tag}_f{fi}.png"
        cv2.imwrite(str(p), panel)
        written.append(str(p))
        print(f"[png] {tag}: wrote {p}")
    return written


# ------------------------------------------------------------------ main
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    records = capture()
    print(f"\n[main] {len(records)} frames captured\n")

    print("[main] loading depth estimator (E0 op point: fp32/CoreML/392x518) ...")
    est = DepthEstimator(input_hw=INPUT_HW)
    est.predict(records[0].rgb)  # warmup
    print(f"[main] provider={est.active_provider}\n")

    rows, kept_pred = process(records, est)

    absrel_vs_ntags = analyze_absrel_vs_ntags(rows)
    zero_tags = analyze_zero_tags(rows)
    gate_clf = analyze_gate_classifier(rows)
    cond_scale = analyze_condition_vs_scale(rows)
    pngs = render_pngs(records, rows, kept_pred)

    out = {
        "meta": {
            "experiment": "E1",
            "cam": CAM,
            "operating_point": {"precision": "fp32", "provider": est.active_provider,
                                "input_hw": list(INPUT_HW)},
            "n_frames": len(records),
            "near_m": NEAR_M, "bad_absrel": BAD_ABSREL, "good_enough_gap": GOOD_ENOUGH_GAP,
            "tag_count_distribution": {str(k): int(sum(1 for r in rows if r["n_tags"] == k))
                                       for k in sorted({r["n_tags"] for r in rows})},
            "runtime_s": round(time.time() - t_start, 1),
        },
        "per_frame": rows,
        "analysis_absrel_vs_ntags": absrel_vs_ntags,
        "analysis_zero_tags": zero_tags,
        "analysis_gate_classifier": gate_clf,
        "analysis_condition_vs_scale": cond_scale,
        "pngs": pngs,
    }
    results_path = OUT / "results.json"
    with open(results_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n[main] wrote {results_path} ({results_path.stat().st_size} bytes)")

    # ---- compact console summary ----
    print("\n" + "=" * 72)
    print(f"E1 SUMMARY  cam={CAM}  frames={len(records)}  runtime={out['meta']['runtime_s']}s")
    print(f"tag-count distribution: {out['meta']['tag_count_distribution']}")
    print("-" * 72)
    print("(1) absrel vs n_tags  [full | near]  vs oracle:")
    for a in absrel_vs_ntags:
        print(f"  tags={a['n_tags']:<2} n={a['n_frames']:<2} depth={a['n_with_depth']:<2} "
              f"apr={a['apr_absrel_mean']:.3f}/{a['apr_near_absrel_mean']:.3f} "
              f"oracle={a['oracle_absrel_mean']:.3f}/{a['oracle_near_absrel_mean']:.3f} "
              f"gap={a['gap_mean']:.3f} gate_pass={a['gate_pass_rate']:.2f}")
    print("-" * 72)
    print(f"(2) 0-tag frames: {zero_tags['n_zero_tag_frames']}  "
          f"gate_reject_rate={zero_tags['gate_reject_rate']}  all_rejected={zero_tags['all_rejected']}")
    print("-" * 72)
    print(f"(3) gate as classifier for absrel>{BAD_ABSREL}:")
    for k in ("all_frames", "tagged_frames", "finite_absrel_frames"):
        c = gate_clf[k]
        print(f"  {k:<22} n={c['n']:<3} prec={c['precision_bad']:.2f} rec={c['recall_bad']:.2f} "
              f"tp={c['tp']} fp={c['fp']} fn={c['fn']} tn={c['tn']}")
    print("-" * 72)
    if "spearman_condition_absrel" in cond_scale:
        print(f"(4) condition vs scale (tagged, finite): n={cond_scale['n']} "
              f"spearman(cond,absrel)={cond_scale['spearman_condition_absrel']:.3f} "
              f"spearman(cond,gap)={cond_scale['spearman_condition_gap']:.3f}")
        print(f"    cond mean good={cond_scale['condition_mean_good']:.4f} "
              f"bad={cond_scale['condition_mean_bad']:.4f} "
              f"range=[{cond_scale['condition_min']:.4f},{cond_scale['condition_max']:.4f}]")
    else:
        print(f"(4) condition vs scale: {cond_scale.get('note')}")
    print("=" * 72)


if __name__ == "__main__":
    main()
