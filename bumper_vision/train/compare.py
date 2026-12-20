"""Berkeley scores with 95% intervals, gaps between arms, and recall by how much of the bumper is hidden.

    uv run --no-project --with opencv-python-headless --with numpy python train/compare.py runs/train3/pred --arms r2all_yolo11s r23all_yolo11s

Thresholds come from validation. Seeds are averaged; whole matches, then frames within them, are resampled. Gaps are to the first arm.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import score

GROUPS = ("visible", "hidden", "edge", "unsure")
HERE = Path(__file__).parent


def read_tags(path):
    tags = defaultdict(dict)
    for line in path.read_text().splitlines():
        if not line.startswith("#"):
            frame, label, tag = line.split()
            tags[frame][int(label)] = tag
    return tags


class Run:
    """One model's outcomes on every frame, ready to be reweighted by how often each frame is drawn."""

    def __init__(self, pred, truth, threshold, tags):
        self.threshold = threshold
        self.ap_parts, self.totals = [], np.array([[(t["cls"] == c).sum() for t in truth.values()] for c in (0, 1)])
        for c in (0, 1):
            for iou in score.IOUS:
                matched = [score.match(pred[f], frame, c, iou) for f, frame in truth.items()]
                scores = np.concatenate([d[:, 1] for d, *_ in matched])
                outcome = np.concatenate([o for _, o, *_ in matched])
                frame = np.repeat(np.arange(len(matched)), [len(o) for _, o, *_ in matched])
                order = np.argsort(-scores, kind="stable")
                order = order[outcome[order] >= 0]
                self.ap_parts.append((c, outcome[order] == 1, frame[order]))
        self.counts = np.zeros((len(truth), 3))  # hits, false alarms, labels
        self.grouped = np.zeros((len(truth), len(GROUPS), 2))  # hits, labels
        for i, (f, frame) in enumerate(truth.items()):
            found = set()
            for c in (0, 1):
                _, outcome, which, total = score.match([d for d in pred[f] if d[1] >= threshold], frame, c, 0.5)
                self.counts[i] += (outcome == 1).sum(), (outcome == 0).sum(), total
                found |= set(which[outcome == 1].tolist())
            for label, tag in tags.get(f, {}).items():
                self.grouped[i, GROUPS.index(tag)] += label in found, 1

    def scores(self, weight):
        aps = []
        for c, hits, frame in self.ap_parts:
            w = weight[frame]
            tp, seen = np.cumsum(hits * w), np.cumsum(w)
            recall = tp / max(self.totals[c] @ weight, 1)
            envelope = np.maximum.accumulate((tp / np.maximum(seen, 1))[::-1])[::-1]
            index = np.searchsorted(recall, np.linspace(0, 1, 101))
            aps.append(np.append(envelope, 0)[np.minimum(index, len(envelope))].mean())
        ap = np.array(aps).reshape(2, -1)
        hits, false, labels = weight @ self.counts
        found, of = np.einsum("f,fgk->kg", weight, self.grouped)
        return {
            "mAP50": ap[:, 0].mean(), "mAP50-95": ap.mean(), "precision": hits / max(hits + false, 1), "recall": hits / labels,
            "false alarms per image": false / weight.sum(),
        } | {f"recall, {g}": found[i] / of[i] if of[i] else np.nan for i, g in enumerate(GROUPS)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("pred", type=Path)
    p.add_argument("--arms", nargs="+", required=True)
    p.add_argument("--split", default="test")
    p.add_argument("--rounds", type=int, default=1000)
    p.add_argument("--data", type=Path, default=Path("data/train640_r3"))
    p.add_argument("--ignore", type=Path, default=Path("data/real/yolo/ignore.json"))
    p.add_argument("--tags", type=Path, default=HERE / "berkeley_hidden.txt")
    p.add_argument("--out", type=Path)
    args = p.parse_args()

    val, truth = (score.load_truth(args.data, args.ignore, s) for s in ("val", args.split))
    tags = read_tags(args.tags)
    arms = {}
    for arm in args.arms:
        arms[arm] = []
        for path in sorted((args.pred / args.split).glob(f"{arm}_s?.json")):
            threshold, _ = score.best_threshold(score.load_detections(args.pred / "val" / path.name), val)
            arms[arm].append(Run(score.load_detections(path), truth, threshold, tags))

    matches = defaultdict(list)
    for i, name in enumerate(truth):
        matches[name.rsplit("_", 1)[0]].append(i)
    matches = list(matches.values())
    rng = np.random.default_rng(0)
    weights = []
    for _ in range(args.rounds):
        drawn = np.concatenate([rng.choice(matches[i], len(matches[i])) for i in rng.integers(len(matches), size=len(matches))])
        weights.append(np.bincount(drawn, minlength=len(truth)).astype(float))

    table, draws = {}, {}
    for arm, runs in arms.items():
        whole = [run.scores(np.ones(len(truth))) for run in runs]
        table[arm] = {key: [float(w[key]) for w in whole] for key in whole[0]} | {"threshold": [run.threshold for run in runs]}
        sampled = [[run.scores(w) for run in runs] for w in weights]
        draws[arm] = {key: np.array([np.mean([s[key] for s in seeds]) for seeds in sampled]) for key in whole[0]}

    print(f"{args.split}: {len(truth)} frames, {sum(len(t['cls']) for t in truth.values())} boxes, {len(matches)} matches")
    print("mean ± deviation over seeds [95% interval from resampling matches and frames]")
    print("| | " + " | ".join(f"{arm} ({len(runs)})" for arm, runs in arms.items()) + " |\n|---|" + "---|" * len(arms))
    out = {}
    base = args.arms[0]
    for key in table[base]:
        cells = []
        for arm in args.arms:
            values = np.array(table[arm][key])
            cell = f"{values.mean():.3f}" + (f" ± {values.std(ddof=1):.3f}" if len(values) > 1 else "")
            if key in draws[arm]:
                low, high = np.nanpercentile(draws[arm][key], [2.5, 97.5])
                cell += f" [{low:.3f}, {high:.3f}]"
                out.setdefault(arm, {})[key] = {"seeds": values.tolist(), "interval": [low, high]}
            cells.append(cell)
        print(f"| {key} | " + " | ".join(cells) + " |")
    for arm in args.arms[1:]:
        print(f"\n{arm} minus {base}")
        for key, values in draws[arm].items():
            gap = values - draws[base][key]
            low, high = np.nanpercentile(gap, [2.5, 97.5])
            mean = np.mean(table[arm][key]) - np.mean(table[base][key])
            print(f"  {key}: {mean:+.3f} [{low:+.3f}, {high:+.3f}], above zero in {np.nanmean(gap > 0):.0%}")
            out[arm][key][f"minus {base}"] = [mean, low, high]
    if args.out:
        args.out.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
