"""Compare arms on one split, with thresholds taken from validation.

    uv run --no-project --with opencv-python-headless --with numpy python train/report.py runs/train2/pred --split test --out runs/train2/test.json
"""

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import score

IOU50 = np.array([0.5])
SIZES = {"under 6 px tall": (0, 6), "6-16 px": (6, 16), "over 16 px": (16, 1e9)}


def height_filter(low, high):
    return lambda boxes: (boxes[:, 3] - boxes[:, 1] >= low) & (boxes[:, 3] - boxes[:, 1] < high)


def text(values):
    values = np.array(values, float)
    spread = f" ± {values.std(ddof=1):.3f}" if len(values) > 1 else ""
    return f"{values.mean():.3f}{spread}"


def clip(name):
    return name.rsplit("_", 1)[0]


def bootstrap(per_arm, truth, rounds=300):
    """Resample whole frames within each match, and whole matches, to get an interval on arm differences."""
    rng = np.random.default_rng(0)
    groups = defaultdict(list)
    for f in truth:
        groups[clip(f)].append(f)
    names = list(groups)
    draws = defaultdict(list)
    for _ in range(rounds):
        frames = [f for i in rng.integers(len(names), size=len(names)) for f in rng.choice(groups[names[i]], len(groups[names[i]]))]
        for arm, preds in per_arm.items():
            pred = preds[rng.integers(len(preds))]
            draws[arm].append(np.nanmean(score.evaluate(pred, truth, frames, ious=IOU50)))
    return {arm: np.array(v) for arm, v in draws.items()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("pred", type=Path, help="folder holding val/ and test/ from predict.py")
    p.add_argument("--split", default="val")
    p.add_argument("--data", type=Path, default=Path("data/train640_r2"))
    p.add_argument("--ignore", type=Path, default=Path("data/real/yolo/ignore.json"))
    p.add_argument("--arms", nargs="*", help="only these, in this order")
    p.add_argument("--bootstrap", action="store_true")
    p.add_argument("--out", type=Path)
    args = p.parse_args()

    val = score.load_truth(args.data, args.ignore, "val")
    truth = val if args.split == "val" else score.load_truth(args.data, args.ignore, args.split)
    clips = sorted({clip(f) for f in truth})
    runs = defaultdict(list)
    for path in sorted((args.pred / args.split).glob("*.json")):
        runs[re.sub(r"_s\d+$", "", path.stem)].append(path)

    table, per_arm = {}, {}
    for arm in args.arms or list(runs):
        rows = defaultdict(list)
        per_arm[arm] = []
        for path in runs[arm]:
            pred = score.load_detections(path)
            per_arm[arm].append(pred)
            threshold, _ = score.best_threshold(score.load_detections(args.pred / "val" / path.name), val)
            ap = score.evaluate(pred, truth)
            rows["mAP50"].append(ap[:, 0].mean())
            rows["mAP50-95"].append(ap.mean())
            rows["mAP30"].append(np.nanmean(score.evaluate(pred, truth, ious=np.array([0.3]))))
            rows["threshold"].append(threshold)
            precision, recall, f1 = score.rates(score.counts(pred, truth, threshold))
            for c, name in enumerate(score.NAMES):
                rows[f"{name} AP50"].append(ap[c, 0])
                rows[f"{name} AP50-95"].append(ap[c].mean())
                rows[f"{name} precision"].append(precision[c])
                rows[f"{name} recall"].append(recall[c])
            rows["mean F1"].append(f1.mean())
            for label, limits in SIZES.items():
                keep = height_filter(*limits)
                rows[f"mAP50, {label}"].append(np.nanmean(score.evaluate(pred, truth, keep=keep, ious=IOU50)))
                counted = score.counts(pred, truth, threshold, keep=keep).sum(0)
                rows[f"recall, {label}"].append(counted[0] / max(counted[2], 1))
            for name in clips:
                frames = [f for f in truth if clip(f) == name]
                rows[f"F1 {name}"].append(score.rates(score.counts(pred, truth, threshold, frames).sum(0))[2])
        table[arm] = dict(rows)

    print(f"{args.split}: {len(truth)} frames, {sum(len(t['cls']) for t in truth.values())} boxes")
    print("| | " + " | ".join(f"{arm} ({len(runs[arm])})" for arm in table) + " |\n|---|" + "---|" * len(table))
    for key in next(iter(table.values())):
        print(f"| {key} | " + " | ".join(text(rows[key]) for rows in table.values()) + " |")
    if args.bootstrap:
        draws = bootstrap(per_arm, truth)
        base = next(iter(draws))
        for arm in list(draws)[1:]:
            low, high = np.nanpercentile(draws[arm] - draws[base], [2.5, 97.5])
            print(f"mAP50 {arm} minus {base}: {np.nanmean(draws[arm] - draws[base]):+.3f}, 95% interval {low:+.3f} to {high:+.3f}")
    if args.out:
        args.out.write_text(json.dumps({a: {k: [float(x) for x in v] for k, v in r.items()} for a, r in table.items()}, indent=1))


if __name__ == "__main__":
    main()
