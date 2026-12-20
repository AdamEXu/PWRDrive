"""Intervals for the gap between each arm and the one before it on Berkeley, for all frames and for match play.

Seeds are averaged; whole matches, then frames within them, are resampled.

    uv run --no-project --with opencv-python-headless --with numpy python train/intervals.py runs/train2/pred --arms real r1 r2few r2all
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import score

IOU50 = np.array([0.5])


def arm_ap(preds, truth, frames):
    return np.mean([np.nanmean(score.evaluate(p, truth, frames, ious=IOU50)) for p in preds])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("pred", type=Path)
    p.add_argument("--rounds", type=int, default=400)
    p.add_argument("--arms", nargs="+", required=True)
    p.add_argument("--data", type=Path, default=Path("data/train640_r2"))
    args = p.parse_args()
    truth, val = (score.load_truth(args.data, "data/real/yolo/ignore.json", split) for split in ("test", "val"))
    play = {name: clip["play"] for name, clip in json.loads(Path("real/clips.json").read_text())["berkeley"].items()}
    arms, thresholds = {}, {}
    for arm in args.arms:
        paths = sorted((args.pred / "test").glob(f"{arm}_s?.json"))
        arms[arm] = [score.load_detections(path) for path in paths]
        thresholds[arm] = [score.best_threshold(score.load_detections(args.pred / "val" / path.name), val)[0] for path in paths]

    def match_of(name):
        return name.removeprefix("berkeley_").rsplit("_", 1)[0]

    def in_play(name):
        low, high = play[match_of(name)]
        return low <= int(Path(name).stem.rsplit("_", 1)[1]) <= high

    for title, frames in (("all frames", list(truth)), ("match play", [f for f in truth if in_play(f)]), ("before and after", [f for f in truth if not in_play(f)])):
        groups = defaultdict(list)
        for f in frames:
            groups[match_of(f)].append(f)
        groups = list(groups.values())
        print(f"{title}: {len(frames)} frames, {sum(len(truth[f]['cls']) for f in frames)} boxes")
        for arm, preds in arms.items():
            table = np.array([score.rates(score.counts(q, truth, t, frames).sum(0)) for q, t in zip(preds, thresholds[arm], strict=True)])
            print(f"  {arm}: mAP50 {arm_ap(preds, truth, frames):.3f}, precision {table[:, 0].mean():.3f}, recall {table[:, 1].mean():.3f}")
        rng = np.random.default_rng(0)
        gaps = defaultdict(list)
        for _ in range(args.rounds):
            drawn = [f for i in rng.integers(len(groups), size=len(groups)) for f in rng.choice(groups[i], len(groups[i]))]
            ap = [arm_ap(arms[arm], truth, drawn) for arm in args.arms]
            for k in range(1, len(ap)):
                gaps[args.arms[k], args.arms[k - 1]].append(ap[k] - ap[k - 1])
                if k > 1:
                    gaps[args.arms[k], args.arms[0]].append(ap[k] - ap[0])
        for (arm, base), values in gaps.items():
            low, high = np.nanpercentile(values, [2.5, 97.5])
            print(f"  {arm} minus {base}: 95% interval {low:+.3f} to {high:+.3f}, above zero in {np.nanmean(np.array(values) > 0):.0%}")


if __name__ == "__main__":
    main()
