"""List what one arm's seeds agree is a false alarm or a miss, and draw each at full resolution for review.

    uv run --no-project --with opencv-python-headless --with numpy python train/disagree.py runs/train2/pred both test runs/train2/disagree
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import score

COLOURS = ((60, 60, 255), (255, 170, 0))
TILE = 420


def kind(box, cls, frame):
    """What a false alarm overlaps, if anything."""
    if not len(frame["box"]):
        return "nothing there"
    ious = score.overlap(box[None], frame["box"])[0]
    same = frame["cls"] == cls
    if ious[~same].max(initial=0) >= 0.4:
        return "other colour"
    if ious[same].max(initial=0) >= 0.5:
        return "duplicate"
    inside = score.overlap(box[None], frame["box"], over_a=True)[0]
    if max(ious[same].max(initial=0) / 0.1, inside[same].max(initial=0) / 0.5) >= 1:
        return "loose box"
    return "nothing there"


def find(preds, thresholds, truth):
    """Disagreements at IoU 0.5 seen in at least half the runs."""
    need = len(preds) / 2
    out = []
    for name, frame in truth.items():
        missed, alarms = np.zeros(len(frame["cls"]), int), []
        for run, (pred, threshold) in enumerate(zip(preds, thresholds, strict=True)):
            kept = [d for d in pred[name] if d[1] >= threshold]
            for c in (0, 1):
                dets, outcome, which, _ = score.match(kept, frame, c, 0.5)
                ids = np.flatnonzero(frame["cls"] == c)
                missed[ids[~np.isin(ids, which[outcome == 1])]] += 1
                for det in dets[outcome == 0]:
                    for seen in alarms:
                        if seen["cls"] == c and score.overlap(det[None, 2:], seen["box"][None])[0, 0] > 0.4:
                            seen["by"].add(run)
                            break
                    else:
                        alarms.append({"cls": c, "box": det[2:], "score": det[1], "by": {run}})
        for i in np.flatnonzero(missed >= need):
            out.append({"type": "miss", "frame": name, "cls": int(frame["cls"][i]), "box": frame["box"][i], "runs": int(missed[i])})
        for a in alarms:
            a["runs"] = len(a.pop("by"))
            if a["runs"] >= need:
                out.append({"type": "alarm", "kind": kind(a["box"], a["cls"], frame), "frame": name, **a})
    return out


def draw(image, scale, box, colour, dashed=False):
    a, b = np.round(box[:2] * scale).astype(int) - 2, np.round(box[2:] * scale).astype(int) + 2
    if not dashed:
        return cv2.rectangle(image, a.tolist(), b.tolist(), colour, 2)
    for x in range(a[0], b[0], 10):
        for y in (a[1], b[1]):
            cv2.line(image, (x, int(y)), (min(x + 5, int(b[0])), int(y)), colour, 2)
    for y in range(a[1], b[1], 10):
        for x in (a[0], b[0]):
            cv2.line(image, (int(x), y), (int(x), min(y + 5, int(b[1]))), colour, 2)


def crop(images, item, frame, dets, caption):
    """Plain crop beside the same crop with labels solid and detections dashed."""
    image = cv2.imread(str(images / item["frame"]))
    scale = image.shape[1] / 640
    centre, size = (item["box"][:2] + item["box"][2:]) / 2 * scale, (item["box"][2:] - item["box"][:2]) * scale
    half = int(max(size.max() * 0.9, 110))
    padded = cv2.copyMakeBorder(image, half, half, half, half, cv2.BORDER_CONSTANT)
    marked = image.copy()
    for c, box in zip(frame["cls"], frame["box"], strict=True):
        draw(marked, scale, box, COLOURS[c])
    for d in dets:
        draw(marked, scale, np.array(d[2:]), (0, 255, 255) if d[0] == 0 else (0, 255, 0), dashed=True)
    marked = cv2.copyMakeBorder(marked, half, half, half, half, cv2.BORDER_CONSTANT)
    x, y = centre.astype(int)
    tile = np.hstack([cv2.resize(v[y : y + 2 * half, x : x + 2 * half], (TILE, TILE), interpolation=cv2.INTER_CUBIC) for v in (padded, marked)])
    cv2.putText(tile, caption, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(tile, caption, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return tile


def main():
    p = argparse.ArgumentParser()
    p.add_argument("pred", type=Path)
    p.add_argument("arm")
    p.add_argument("split")
    p.add_argument("out", type=Path)
    p.add_argument("--data", type=Path, default=Path("data/train640_r2"))
    p.add_argument("--real", type=Path, default=Path("data/real/yolo"))
    p.add_argument("--per-sheet", type=int, default=12)
    args = p.parse_args()

    ignore = args.real / "ignore.json"
    val, truth = (score.load_truth(args.data, ignore, s) for s in ("val", args.split))
    paths = sorted((args.pred / args.split).glob(f"{args.arm}_s?.json"))
    preds = [score.load_detections(path) for path in paths]
    thresholds = [score.best_threshold(score.load_detections(args.pred / "val" / path.name), val)[0] for path in paths]
    items = find(preds, thresholds, truth)
    args.out.mkdir(parents=True, exist_ok=True)
    tiles = []
    for i, item in enumerate(items):
        frame, name = truth[item["frame"]], item["frame"]
        dets = [d for d in preds[0][name] if d[1] >= thresholds[0]]
        caption = f"{i} {item['type']} {score.NAMES[item['cls']]} {item['runs']}/{len(preds)} {item.get('kind', '')} {Path(name).stem}"
        tiles.append(crop(args.real / "images" / args.split, item, frame, dets, caption))
        item["box"] = [round(float(v), 1) for v in item["box"]]
    for old in args.out.glob("sheet_*.jpg"):
        old.unlink()
    for start in range(0, len(tiles), args.per_sheet):
        page = tiles[start : start + args.per_sheet]
        page += [np.zeros_like(page[0])] * (-len(page) % 3)
        cv2.imwrite(str(args.out / f"sheet_{start // args.per_sheet:02}.jpg"), np.vstack([np.hstack(page[r : r + 3]) for r in range(0, len(page), 3)]))
    (args.out / "items.json").write_text(json.dumps(items, indent=1))
    kinds = [item.get("kind", "miss") for item in items]
    print({k: kinds.count(k) for k in sorted(set(kinds))})


if __name__ == "__main__":
    main()
