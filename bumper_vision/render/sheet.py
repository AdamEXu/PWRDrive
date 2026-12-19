"""Contact sheets with boxes drawn, and synthetic frames beside real ones.

    uv run --no-project --with opencv-python-headless --with numpy render/sheet.py data/synth/yolo out.jpg --count 24
    ... sheet.py data/synth/yolo out.jpg --real data/real/yolo
"""

import argparse
from pathlib import Path

import cv2
import numpy as np

COLOURS = ((60, 60, 255), (255, 170, 0))


def tile(root, split, stem, width, height, draw=True):
    image = cv2.imread(str(root / "images" / split / f"{stem}.jpg"))
    h, w = image.shape[:2]
    scale = min(width / w, height / h)
    image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    h, w = image.shape[:2]
    for line in (root / "labels" / split / f"{stem}.txt").read_text().splitlines() if draw else ():
        cls, cx, cy, bw, bh = map(float, line.split())
        a = int((cx - bw / 2) * w) - 1, int((cy - bh / 2) * h) - 1
        b = int(np.ceil((cx + bw / 2) * w)) + 1, int(np.ceil((cy + bh / 2) * h)) + 1
        cv2.rectangle(image, a, b, COLOURS[int(cls)], 1)
        cv2.rectangle(image, (a[0] - 1, a[1] - 1), (b[0] + 1, b[1] + 1), (255, 255, 255), 1)
    out = np.zeros((height, width, 3), np.uint8)
    out[:h, :w] = image
    cv2.putText(out, stem, (6, height - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1, cv2.LINE_AA)
    return out


def spread(items, count):
    return [items[i] for i in np.unique(np.linspace(0, len(items) - 1, count).astype(int))]


def grid(tiles, columns):
    while len(tiles) % columns:
        tiles.append(np.zeros_like(tiles[0]))
    return np.vstack([np.hstack(tiles[i : i + columns]) for i in range(0, len(tiles), columns)])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("synth", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--real", type=Path, help="real YOLO folder; puts its train frames in the left column")
    p.add_argument("--count", type=int, default=24)
    p.add_argument("--columns", type=int, default=4)
    p.add_argument("--start", type=int, default=0, help="use consecutive frames from here instead of an even spread")
    p.add_argument("--width", type=int, default=480)
    p.add_argument("--no-boxes", action="store_true")
    args = p.parse_args()
    w, h = args.width, args.width * 9 // 16
    stems = sorted(f.stem for f in (args.synth / "images/train").glob("*.jpg"))
    chosen = stems[args.start : args.start + args.count] if args.start else spread(stems, args.count)
    if args.real:
        busy = [f.stem for f in sorted((args.real / "labels/train").glob("sfr*.txt")) if f.read_text().strip()]
        real = spread(busy, args.count)
        labelled = [s for s in stems if (args.synth / "labels/train" / f"{s}.txt").read_text().strip()]
        pairs = zip(real, spread(labelled, args.count))
        tiles = [t for a, b in pairs for t in (tile(args.real, "train", a, w, h, not args.no_boxes), tile(args.synth, "train", b, w, h, not args.no_boxes))]
        image = grid(tiles, args.columns // 2 * 2)
    else:
        image = grid([tile(args.synth, "train", s, w, h, not args.no_boxes) for s in chosen], args.columns)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.out), image, [cv2.IMWRITE_JPEG_QUALITY, 88])


main()
