"""Intervals for the gap between arms on Berkeley, for all frames and for frames during match play.

Seeds are averaged; whole matches, then frames within them, are resampled.

    uv run --no-project --with opencv-python-headless --with numpy python train/intervals.py runs/train/pred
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
    args = p.parse_args()
    truth = score.load_truth("data/train640", "data/real/yolo/ignore.json", "test")
    val = score.load_truth("data/train640", "data/real/yolo/ignore.json", "val")
    play = {name: clip["play"] for name, clip in json.loads(Path("real/clips.json").read_text())["berkeley"].items()}
    arms, thresholds = {}, {}
    for arm in ("real", "both", "synth"):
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
            base = arm_ap(arms["real"], truth, drawn)
            for arm in ("both", "synth"):
                gaps[arm].append(arm_ap(arms[arm], truth, drawn) - base)
        for arm, values in gaps.items():
            low, high = np.nanpercentile(values, [2.5, 97.5])
            print(f"  {arm} minus real: 95% interval {low:+.3f} to {high:+.3f}, above zero in {np.nanmean(np.array(values) > 0):.0%}")


if __name__ == "__main__":
    main()
