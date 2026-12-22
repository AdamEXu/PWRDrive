"""Average precision, and precision and recall at a chosen threshold, from predict.py output.

Boxes are in pixels of a frame 640 wide. A detection that matches no label but lies mostly inside an
ignore.json region of its class counts neither for nor against the model.
"""

import json
from pathlib import Path

import cv2
import numpy as np

NAMES = ("red", "blue")
NMS = 0.5  # highest F1 on validation in every arm; AP is flat from 0.7 down
IOUS = np.arange(0.5, 0.96, 0.05)


def load_truth(root, ignore_file, split):
    ignore = json.loads(Path(ignore_file).read_text())
    original = Path(ignore_file).parent / "images" / split
    truth = {}
    for path in sorted((Path(root) / "images" / split).glob("*.jpg")):
        h, w = cv2.imread(str(path)).shape[:2]
        label = (Path(root) / "labels" / split / f"{path.stem}.txt").read_text()
        rows = np.array(label.split(), float).reshape(-1, 5)
        centre, size = rows[:, 1:3] * (w, h), rows[:, 3:5] * (w, h)
        skipped = np.array(ignore.get(path.name, []), float).reshape(-1, 5)
        if len(skipped):
            skipped[:, 1:] *= w / cv2.imread(str(original / path.name)).shape[1]
        truth[path.name] = {
            "cls": rows[:, 0].astype(int), "box": np.hstack([centre - size / 2, centre + size / 2]), "ignore": skipped,
        }
    return truth


def load_detections(path, nms=NMS):
    """Detections from predict.py, with overlaps of the same class above nms removed."""
    return suppress(json.loads(Path(path).read_text()), nms)


def suppress(found, nms=NMS):
    out = {}
    for name, dets in found.items():
        kept = []
        rows = np.array(dets, float).reshape(-1, 6)
        ious = overlap(rows[:, 2:], rows[:, 2:])
        for i in np.argsort(-rows[:, 1], kind="stable"):
            if all(rows[j, 0] != rows[i, 0] or ious[i, j] <= nms for j in kept):
                kept.append(i)
        out[name] = rows[kept].tolist()
    return out


def overlap(a, b, over_a=False):
    low, high = np.maximum(a[:, None, :2], b[None, :, :2]), np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(high - low, 0, None).prod(2)
    area_a, area_b = (a[:, 2:] - a[:, :2]).prod(1), (b[:, 2:] - b[:, :2]).prod(1)
    return inter / np.maximum(area_a[:, None] if over_a else area_a[:, None] + area_b - inter, 1e-9)


def match(dets, frame, cls, iou, keep=None):
    """Greedy matching in score order. Returns scores, outcomes (1 hit, 0 false alarm, -1 ignored), matched label ids.

    keep selects labels by box; the others become ignored, as COCO does for size ranges.
    """
    dets = np.array([d for d in dets if d[0] == cls], float).reshape(-1, 6)
    dets = dets[np.argsort(-dets[:, 1], kind="stable")]
    ids = np.flatnonzero(frame["cls"] == cls)
    boxes = frame["box"][ids]
    wanted = np.ones(len(ids), bool) if keep is None else keep(boxes)
    skipped = frame["ignore"][frame["ignore"][:, 0] == cls][:, 1:]
    ious = overlap(dets[:, 2:], boxes)
    covered = overlap(dets[:, 2:], skipped, over_a=True).max(1, initial=0) > 0.5
    free = np.ones(len(ids), bool)
    outcome, which = np.zeros(len(dets), int), np.full(len(dets), -1)
    for i in range(len(dets)):
        candidates = np.where(free & (ious[i] >= iou), ious[i] + wanted, -1)
        if len(ids) and candidates.max() > 0:
            j = candidates.argmax()
            free[j], which[i], outcome[i] = False, ids[j], 1 if wanted[j] else -1
        elif covered[i] or (keep is not None and not keep(dets[i : i + 1, 2:])[0]):
            outcome[i] = -1
    return dets, outcome, which, int(wanted.sum())


def average_precision(scores, hits, total):
    if not total:
        return np.nan
    order = np.argsort(-scores, kind="stable")
    tp = np.cumsum(hits[order])
    recall, precision = tp / total, tp / np.arange(1, len(tp) + 1)
    envelope = np.maximum.accumulate(precision[::-1])[::-1]
    index = np.searchsorted(recall, np.linspace(0, 1, 101))
    return float(np.mean([envelope[i] if i < len(envelope) else 0 for i in index]))


def evaluate(pred, truth, frames=None, keep=None, ious=IOUS):
    """AP per class and IoU, shape (2, len(ious))."""
    frames = list(truth) if frames is None else frames
    out = np.full((2, len(ious)), np.nan)
    for c in (0, 1):
        for k, iou in enumerate(ious):
            parts = [match(pred[f], truth[f], c, iou, keep) for f in frames]
            scores = np.concatenate([d[:, 1] for d, *_ in parts])
            outcome = np.concatenate([o for _, o, *_ in parts])
            counted = outcome >= 0
            out[c, k] = average_precision(scores[counted], outcome[counted], sum(p[3] for p in parts))
    return out


def counts(pred, truth, threshold, frames=None, keep=None):
    """Hits, false alarms and labels per class at IoU 0.5, shape (2, 3)."""
    out = np.zeros((2, 3), int)
    for f in list(truth) if frames is None else frames:
        for c in (0, 1):
            _, outcome, _, total = match([d for d in pred[f] if d[1] >= threshold], truth[f], c, 0.5, keep)
            out[c] += (outcome == 1).sum(), (outcome == 0).sum(), total
    return out


def rates(table):
    hits, false, total = table[..., 0], table[..., 1], table[..., 2]
    precision, recall = hits / np.maximum(hits + false, 1), hits / np.maximum(total, 1)
    return precision, recall, 2 * hits / np.maximum(hits + false + total, 1)


def best_threshold(pred, truth):
    """One confidence for both classes, as PhotonVision has: the highest mean F1."""
    grid = np.arange(0.05, 0.91, 0.01)
    f1 = [rates(counts(pred, truth, t))[2].mean() for t in grid]
    return round(float(grid[int(np.argmax(f1))]), 2), max(f1)
