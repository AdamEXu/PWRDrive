"""Exports against a base model, on masked validation and Berkeley test, with 95% intervals for each gap.

    uv run --no-project --with opencv-python-headless --with numpy python train/export_report.py runs/train3/pred_export_s6b \
        --base s_float --models s_float_bytes_boxes_scores s_r3folder200 s_r2all200 --meta runs/train3/export_s6b

Thresholds come from validation only. Intervals resample whole clips, then frames within them, and score both models
on the same draw. Precision, recall, hidden recall and false alarms/img are at each model's own validation threshold.
Berkeley test was used during development and its labels are unreviewed; report for comparison only — final export
selection happens in S11 on Rubik Pi NPU + reviewed val_2026.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import score

HERE = Path(__file__).resolve().parent
IOUS = score.IOUS


def clip(name):
    return name.rsplit("_", 1)[0]


def read_tags(path):
    tags = defaultdict(dict)
    if path is None or not Path(path).exists():
        return tags
    for line in Path(path).read_text().splitlines():
        if line and not line.startswith("#"):
            frame, label, tag = line.split()
            tags[frame][int(label)] = tag
    return tags


def outcomes(pred, truth, threshold, tags=None):
    """Per frame: per-class/IoU scores and hits, thresholded hits/FA/labels, and hidden-bumper hits/labels."""
    frames = {}
    tags = tags or {}
    for f in truth:
        parts = {}
        found_ids = set()
        for c in (0, 1):
            for k, iou in enumerate(IOUS):
                dets, outcome, which, total = score.match(pred[f], truth[f], c, iou)
                counted = outcome >= 0
                parts[c, k] = (dets[counted, 1], outcome[counted], total)
                if k == 0:
                    kept = dets[:, 1] >= threshold
                    parts[c, "at"] = ((outcome[kept] == 1).sum(), (outcome[kept] == 0).sum(), total)
                    found_ids |= set(which[kept & (outcome == 1)].tolist())
        hidden_hits = sum(1 for label, tag in tags.get(f, {}).items() if tag == "hidden" and label in found_ids)
        hidden_total = sum(1 for tag in tags.get(f, {}).values() if tag == "hidden")
        parts["hidden"] = (hidden_hits, hidden_total)
        frames[f] = parts
    return frames


def safe_nanmean(values):
    arr = np.asarray(values, float)
    valid = ~np.isnan(arr)
    return float(arr[valid].mean()) if valid.any() else float("nan")


def summary(frames, weights):
    ap = np.full((2, len(IOUS)), np.nan)
    for c in (0, 1):
        for k in range(len(IOUS)):
            scores, hits, w, total = [], [], [], 0.0
            for f, weight in weights.items():
                s, h, t = frames[f][c, k]
                scores.append(s)
                hits.append(h)
                w.append(np.full(len(s), weight))
                total += weight * t
            if not total:
                continue
            s, h, w = np.concatenate(scores), np.concatenate(hits), np.concatenate(w)
            if not len(s):
                ap[c, k] = 0.0
                continue
            order = np.argsort(-s, kind="stable")
            tp = np.cumsum((h * w)[order])
            recall, precision = tp / total, tp / np.cumsum(w[order])
            envelope = np.maximum.accumulate(precision[::-1])[::-1]
            index = np.searchsorted(recall, np.linspace(0, 1, 101))
            ap[c, k] = np.mean([envelope[i] if i < len(envelope) else 0 for i in index])
    table = np.zeros((2, 3))
    hidden = np.zeros(2)
    total_frames = 0.0
    for f, weight in weights.items():
        total_frames += weight
        for c in (0, 1):
            table[c] += weight * np.array(frames[f][c, "at"], float)
        hidden += weight * np.array(frames[f]["hidden"], float)
    totals = table.sum(0)
    precision, recall, _ = score.rates(totals)
    return {
        "mAP50": safe_nanmean(ap[:, 0]),
        "mAP50-95": safe_nanmean(ap),
        "P": float(precision),
        "R": float(recall),
        "hidden_R": float(hidden[0] / hidden[1]) if hidden[1] > 0 else float("nan"),
        "fa_per_img": float(totals[1] / max(total_frames, 1.0)),
    }


def draws(truth, rounds, seed=0):
    rng = np.random.default_rng(seed)
    groups = defaultdict(list)
    for f in truth:
        groups[clip(f)].append(f)
    names = list(groups)
    for _ in range(rounds):
        weights = defaultdict(float)
        for i in rng.integers(len(names), size=len(names)):
            for f in rng.choice(groups[names[i]], len(groups[names[i]])):
                weights[f] += 1
        yield dict(weights)


def clean_json(obj):
    if isinstance(obj, float):
        return None if np.isnan(obj) or np.isinf(obj) else obj
    if isinstance(obj, dict):
        return {k: clean_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [clean_json(v) for v in obj]
    return obj


def fmt_meta(meta_path):
    if not meta_path or not meta_path.exists():
        return "-", "-", "-"
    meta = json.loads(meta_path.read_text())
    tflite = meta_path.with_name(meta_path.name.removesuffix(".meta.json"))
    size = f"{meta['size_bytes'] / 1e6:.2f} MB" if "size_bytes" in meta else (
        f"{tflite.stat().st_size / 1e6:.2f} MB" if tflite.exists() else "-"
    )
    if "int8_steps" in meta:
        ops = f"{meta['float_steps']} fp / {meta['int8_steps']} int8 ({meta['steps']})"
    else:
        ops = f"{meta['float_steps']} fp / {meta['steps']}"
    mode = meta.get("quantization_mode", "int8_whole" if meta.get("whole") else "int8_mixed")
    return size, mode, ops


def main():
    p = argparse.ArgumentParser()
    p.add_argument("pred", type=Path)
    p.add_argument("--base", required=True)
    p.add_argument("--models", nargs="+", required=True)
    p.add_argument("--data", type=Path, default=HERE.parent / "data/train640_r3")
    p.add_argument("--tags", type=Path, default=HERE / "berkeley_hidden.txt")
    p.add_argument("--meta", type=Path, help="folder with <model>.tflite.meta.json")
    p.add_argument("--rounds", type=int, default=500)
    p.add_argument("--out", type=Path)
    p.add_argument("--update-meta", action="store_true", help="write eval summary with CIs into each candidate's .meta.json")
    args = p.parse_args()

    truth = {split: score.load_truth(args.data, args.data / "ignore.json", split) for split in ("val", "test")}
    tags = read_tags(args.tags)
    models = [args.base] + [m for m in args.models if m != args.base]
    frames, thresholds = {}, {}
    for model in models:
        val = score.load_detections(args.pred / "val" / f"{model}.json")
        thresholds[model] = score.best_threshold(val, truth["val"])[0]
        for split in ("val", "test"):
            pred = val if split == "val" else score.load_detections(args.pred / split / f"{model}.json")
            frames[model, split] = outcomes(pred, truth[split], thresholds[model], tags=tags if split == "test" else None)

    result = {"base": args.base, "rounds": args.rounds, "note": "Berkeley test is not independent (unreviewed labels); final pick is in S11 on Rubik Pi NPU + val_2026."}
    gap_keys = ("mAP50", "mAP50-95", "R")
    ci_keys = ("mAP50", "mAP50-95", "P", "R", "hidden_R", "fa_per_img")
    for split in ("val", "test"):
        whole = {f: 1.0 for f in truth[split]}
        point = {m: summary(frames[m, split], whole) for m in models}
        abs_draws = defaultdict(list)
        gaps = defaultdict(list)
        for weights in draws(truth[split], args.rounds):
            base = summary(frames[args.base, split], weights)
            for key in ci_keys:
                abs_draws[args.base, key].append(base[key])
            for m in models[1:]:
                other = summary(frames[m, split], weights)
                for key in ci_keys:
                    abs_draws[m, key].append(other[key])
                for key in gap_keys:
                    gaps[m, key].append(other[key] - base[key])
        split_out = {}
        for m in models:
            row = {k: float(v) for k, v in point[m].items()}
            row["threshold"] = thresholds[m]
            for key in ci_keys:
                vals = np.asarray(abs_draws[m, key], float)
                valid = vals[~np.isnan(vals)]
                if len(valid):
                    low, high = np.percentile(valid, [2.5, 97.5])
                    row[f"{key}_ci95"] = [float(low), float(high)]
            if m != args.base:
                for key in gap_keys:
                    vals = np.asarray(gaps[m, key], float)
                    valid = vals[~np.isnan(vals)]
                    low, high = np.percentile(valid, [2.5, 97.5]) if len(valid) else (float("nan"), float("nan"))
                    row[f"{key} gap"] = [float(point[m][key] - point[args.base][key]), float(low), float(high)]
            split_out[m] = row
        result[split] = split_out

    def gap(row, key):
        if f"{key} gap" not in row:
            return f"{row[key]:.3f}"
        g, low, high = row[f"{key} gap"]
        return f"{row[key]:.3f} ({g:+.3f}, {low:+.3f} to {high:+.3f})"

    print(f"Gaps to {args.base} with 95% intervals ({args.rounds} draws); val {len(truth['val'])} frames, test {len(truth['test'])} frames")
    print("Note: Berkeley test was used during development and its labels are unreviewed; final pick happens in S11 on Rubik Pi NPU + reviewed val_2026.\n")
    print("| model | size | mode | ops | th (val) | val mAP50 | val mAP50-95 | val R | test mAP50 | test mAP50-95 | test P | test R | test hidden R | test FA/img |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for m in models:
        meta_path = args.meta / f"{m}.tflite.meta.json" if args.meta else None
        size, mode, ops = fmt_meta(meta_path)
        v, t = result["val"][m], result["test"][m]
        hidden = f"{t['hidden_R']:.3f}" if not np.isnan(t["hidden_R"]) else "-"
        print(
            f"| {m} | {size} | {mode} | {ops} | {thresholds[m]:.2f} | {gap(v, 'mAP50')} | {gap(v, 'mAP50-95')} | {gap(v, 'R')} | "
            f"{gap(t, 'mAP50')} | {gap(t, 'mAP50-95')} | {t['P']:.3f} | {gap(t, 'R')} | {hidden} | {t['fa_per_img']:.3f} |"
        )
        if args.update_meta and meta_path and meta_path.exists():
            meta = json.loads(meta_path.read_text())
            meta["eval"] = clean_json({
                "base": args.base,
                "rounds": args.rounds,
                "threshold_val": thresholds[m],
                "val_masked": v,
                "berkeley_test_not_independent": t,
            })
            meta_path.write_text(json.dumps(meta, indent=1, allow_nan=False) + "\n")
    if args.out:
        args.out.write_text(json.dumps(clean_json(result), indent=1, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
