"""How much scoring ignore.json regions as background moves the numbers, and which checkpoint the masked score picks.

    uv run --no-project --with opencv-python-headless --with numpy python train/masking.py runs/train3/pred_best runs/train3/pred_last --runs runs/train3/main runs/train2/main

Each prediction folder holds val/ and test/ from predict.py. Unmasked counts detections in a region as false alarms,
as Ultralytics' validation did when it picked best.pt.
"""

import argparse
import csv
from pathlib import Path

import numpy as np
import score


def scores(pred, truth, threshold):
    ap = score.evaluate(pred, truth)
    precision, recall, _ = score.rates(score.counts(pred, truth, threshold).sum(0))
    return {"mAP50": ap[:, 0].mean(), "mAP50-95": ap.mean(), "P": precision, "R": recall}


def without_regions(truth):
    return {name: {**frame, "ignore": frame["ignore"][:0]} for name, frame in truth.items()}


def stock(folders, name):
    """Ultralytics' validation mAP50-95 at its best epoch and at the last one, from results.csv."""
    for folder in folders:
        path = folder / name / "results.csv"
        if path.exists():
            rows = [{k.strip(): float(v) for k, v in row.items()} for row in csv.DictReader(path.open())]
            best = max(rows, key=lambda row: row["metrics/mAP50-95(B)"])
            return int(best["epoch"]), int(rows[-1]["epoch"])
    return None, None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("best", type=Path)
    p.add_argument("last", type=Path)
    p.add_argument("--runs", type=Path, nargs="*", default=[])
    p.add_argument("--data", type=Path, default=Path("data/train640_r3"))
    args = p.parse_args()
    truth = {split: score.load_truth(args.data, args.data / "ignore.json", split) for split in ("val", "test")}
    plain = {split: without_regions(frames) for split, frames in truth.items()}
    print(f"regions: val {sum(len(f['ignore']) for f in truth['val'].values())}, test {sum(len(f['ignore']) for f in truth['test'].values())}")

    print("\n| run | checkpoint | val mAP50-95 unmasked | val mAP50-95 masked | test mAP50 unmasked | test mAP50 masked "
          "| test mAP50-95 unmasked | test mAP50-95 masked | test R unmasked | test R masked |\n|---|---|---|---|---|---|---|---|---|---|")
    picks = []
    for path in sorted((args.best / "val").glob("*.json")):
        row = {}
        for checkpoint, folder in (("best", args.best), ("last", args.last)):
            if not (folder / "test" / path.name).exists():
                continue
            pred = {split: score.load_detections(folder / split / path.name) for split in ("val", "test")}
            out = {}
            for masked, frames in (("masked", truth), ("unmasked", plain)):
                threshold, _ = score.best_threshold(pred["val"], frames["val"])
                out[masked] = {split: scores(pred[split], frames[split], threshold) for split in ("val", "test")}
            row[checkpoint] = out
            m, u = out["masked"], out["unmasked"]
            print(f"| {path.stem} | {checkpoint} | {u['val']['mAP50-95']:.4f} | {m['val']['mAP50-95']:.4f} | {u['test']['mAP50']:.3f} | "
                  f"{m['test']['mAP50']:.3f} | {u['test']['mAP50-95']:.3f} | {m['test']['mAP50-95']:.3f} | {u['test']['R']:.3f} | {m['test']['R']:.3f} |")
        if len(row) == 2:
            picks.append((path.stem, row, stock(args.runs, path.stem)))

    print("\n| run | stock best epoch / last | masked val picks | test mAP50 of pick | test mAP50-95 of pick | change vs best.pt (mAP50-95) |\n|---|---|---|---|---|---|")
    for name, row, (best_epoch, last_epoch) in picks:
        pick = max(row, key=lambda checkpoint: row[checkpoint]["masked"]["val"]["mAP50-95"])
        test = row[pick]["masked"]["test"]
        print(f"| {name} | {best_epoch} / {last_epoch} | {pick} | {test['mAP50']:.3f} | {test['mAP50-95']:.3f} | "
              f"{test['mAP50-95'] - row['best']['masked']['test']['mAP50-95']:+.3f} |")
    moved = [r["best"]["masked"]["test"]["mAP50"] - r["best"]["unmasked"]["test"]["mAP50"] for _, r, _ in picks]
    if moved:
        print(f"\ntest mAP50 masked minus unmasked, best.pt: mean {np.mean(moved):+.4f}, range {min(moved):+.4f} to {max(moved):+.4f}")


if __name__ == "__main__":
    main()
