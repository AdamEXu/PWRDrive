"""One image of example hits, misses and false alarms for one arm, taken evenly from all that its seeds agree on.

    uv run --no-project --with opencv-python-headless --with numpy python train/examples.py runs/train2/pred both test runs/train2/examples.jpg
"""

import argparse
from pathlib import Path

import cv2
import disagree
import numpy as np
import score

COLUMNS, TILE, BAR = 5, (512, 320), 34
ROWS = (("HITS", (80, 200, 80)), ("MISSES", (0, 165, 255)), ("FALSE ALARMS", (90, 90, 255)))


def hits(preds, thresholds, truth):
    out = []
    for name, frame in truth.items():
        found = np.zeros(len(frame["cls"]), int)
        for pred, threshold in zip(preds, thresholds, strict=True):
            for c in (0, 1):
                _, outcome, which, _ = score.match([d for d in pred[name] if d[1] >= threshold], frame, c, 0.5)
                found[which[outcome == 1]] += 1
        out += [{"frame": name, "cls": int(frame["cls"][i]), "box": frame["box"][i]} for i in np.flatnonzero(found == len(preds))]
    return out


def tile(images, item, frame, dets):
    image = cv2.imread(str(images / item["frame"]))
    h, w = image.shape[:2]
    scale = w / 640
    box = item["box"] * scale
    width = min(int(max((box[2] - box[0]) * 2.2, (box[3] - box[1]) * 3.5, 420)), w, h * TILE[0] // TILE[1])
    height = width * TILE[1] // TILE[0]
    x = int(np.clip((box[0] + box[2]) / 2 - width / 2, 0, w - width))
    y = int(np.clip((box[1] + box[3]) / 2 - height / 2, 0, h - height))
    zoom = TILE[0] / width
    view = cv2.resize(image[y : y + height, x : x + width], TILE, interpolation=cv2.INTER_AREA if zoom < 1 else cv2.INTER_CUBIC)
    shift = np.array([x, y, x, y]) / scale
    for b in frame["box"]:
        disagree.draw(view, scale * zoom, b - shift, (255, 255, 255))
    for d in dets:
        colour = disagree.COLOURS[int(d[0])]
        disagree.draw(view, scale * zoom, np.array(d[2:]) - shift, colour, dashed=True)
        at = ((np.array(d[2:4]) - shift[:2]) * scale * zoom).astype(int)
        if 0 <= at[0] < TILE[0] - 60 and 20 < at[1] < TILE[1]:
            cv2.putText(view, f"{score.NAMES[int(d[0])]} {d[1]:.2f}", (int(at[0]), int(at[1]) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(view, f"{score.NAMES[int(d[0])]} {d[1]:.2f}", (int(at[0]), int(at[1]) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, colour, 1, cv2.LINE_AA)
    cv2.putText(view, Path(item["frame"]).stem, (6, TILE[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1, cv2.LINE_AA)
    return view


def bar(text, colour, width):
    out = np.full((BAR, width, 3), 25, np.uint8)
    cv2.putText(out, text, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, colour, 2, cv2.LINE_AA)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("pred", type=Path)
    p.add_argument("arm")
    p.add_argument("split")
    p.add_argument("out", type=Path)
    p.add_argument("--data", type=Path, default=Path("data/train640_r2"))
    p.add_argument("--real", type=Path, default=Path("data/real/yolo"))
    p.add_argument("--skip", nargs="*", default=[], help="item numbers from disagree.py judged to be label errors")
    args = p.parse_args()

    val, truth = (score.load_truth(args.data, args.real / "ignore.json", s) for s in ("val", args.split))
    paths = sorted((args.pred / args.split).glob(f"{args.arm}_s?.json"))
    preds = [score.load_detections(path) for path in paths]
    thresholds = [score.best_threshold(score.load_detections(args.pred / "val" / path.name), val)[0] for path in paths]
    items = [item for i, item in enumerate(disagree.find(preds, thresholds, truth)) if str(i) not in args.skip]
    first = [{name: [d for d in dets if d[1] >= thresholds[0]] for name, dets in preds[0].items()}][0]

    def seen(item):
        near = any(score.overlap(np.array([d[2:]]), item["box"][None])[0, 0] > 0.4 and d[0] == item["cls"] for d in first[item["frame"]])
        return near if item["type"] == "alarm" else not any(
            score.overlap(np.array([d[2:]]), item["box"][None])[0, 0] >= 0.5 and d[0] == item["cls"] for d in first[item["frame"]]
        )

    groups = (
        hits(preds, thresholds, truth),
        [i for i in items if i["type"] == "miss" and seen(i)],
        [i for i in items if i["type"] == "alarm" and seen(i)],
    )
    width = COLUMNS * TILE[0]
    rows = [bar(f"{args.arm}, {args.split} split. White solid: label. Dashed: detection with its colour and confidence (seed 0).", (255, 255, 255), width)]
    for (title, colour), group in zip(ROWS, groups, strict=True):
        rows.append(bar(f"{title} (agreed by {'all' if title == 'HITS' else 'at least half the'} seeds)", colour, width))
        chosen = [group[i] for i in np.linspace(0, len(group) - 1, 2 * COLUMNS).astype(int)]
        tiles = [tile(args.real / "images" / args.split, item, truth[item["frame"]], first[item["frame"]]) for item in chosen]
        rows += [np.hstack(tiles[:COLUMNS]), np.hstack(tiles[COLUMNS:])]
    cv2.imwrite(str(args.out), np.vstack(rows))


if __name__ == "__main__":
    main()
