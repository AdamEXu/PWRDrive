"""Why labels were missed at the chosen threshold, as a share of all labels, averaged over an arm's seeds.

    uv run --no-project --with opencv-python-headless --with numpy python train/misses.py runs/train2/pred val --arms real r1
"""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import score

CAUSES = ("found", "right box, low confidence", "loose box", "other colour", "loose box, low confidence", "nothing")
SIZES = {"under 6 px tall": (0, 6), "6-16 px": (6, 16), "over 16 px": (16, 1e9)}


def cause(box, cls, dets, threshold):
    """Best explanation among detections, ignoring that another label may have claimed one."""
    if not len(dets):
        return "nothing"
    ious = score.overlap(box[None], dets[:, 2:])[0]
    same, sure = dets[:, 0] == cls, dets[:, 1] >= threshold
    seen = dets[:, 1] >= 0.05
    for name, hit in (
        ("loose box", same & sure & (ious >= 0.2)),
        ("right box, low confidence", same & seen & (ious >= 0.5)),
        ("other colour", ~same & sure & (ious >= 0.4)),
        ("loose box, low confidence", same & seen & (ious >= 0.2)),
    ):
        if hit.any():
            return name
    return "nothing"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("pred", type=Path)
    p.add_argument("split")
    p.add_argument("--arms", nargs="+", required=True)
    p.add_argument("--data", type=Path, default=Path("data/train640_r2"))
    p.add_argument("--ignore", type=Path, default=Path("data/real/yolo/ignore.json"))
    args = p.parse_args()

    val, truth = (score.load_truth(args.data, args.ignore, s) for s in ("val", args.split))
    print("| arm, label height | labels | " + " | ".join(CAUSES) + " |\n|---|---|" + "---|" * len(CAUSES))
    for arm in args.arms:
        tally = {size: Counter() for size in SIZES}
        paths = sorted((args.pred / args.split).glob(f"{arm}_s?.json"))
        for path in paths:
            threshold, _ = score.best_threshold(score.load_detections(args.pred / "val" / path.name), val)
            pred = score.load_detections(path)
            for name, frame in truth.items():
                dets = np.array(pred[name], float).reshape(-1, 6)
                hit = set()
                for c in (0, 1):
                    _, outcome, which, _ = score.match([d for d in pred[name] if d[1] >= threshold], frame, c, 0.5)
                    hit |= set(which[outcome == 1].tolist())
                for i, (cls, box) in enumerate(zip(frame["cls"], frame["box"], strict=True)):
                    size = next(s for s, (low, high) in SIZES.items() if low <= box[3] - box[1] < high)
                    tally[size]["found" if i in hit else cause(box, cls, dets, threshold)] += 1
        for size, counts in {"all": sum(tally.values(), Counter()), **tally}.items():
            total = sum(counts.values())
            print(f"| {arm}, {size} | {total // len(paths)} | " + " | ".join(f"{counts[c] / total:.0%}" for c in CAUSES) + " |")


if __name__ == "__main__":
    main()
