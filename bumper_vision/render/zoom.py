"""Enlarged boxes next to the same crop without a box, for checking labels by eye.

    uv run --no-project --with opencv-python-headless --with numpy render/zoom.py data/synth/yolo out.jpg --smallest 30 --random 30

Green outlines the visible bumper pixels of the labelled robot, when the raw renders are given with --raw.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

COLOURS = ((60, 60, 255), (255, 170, 0))


def crop(image, box, side, pad=0.9):
    x0, y0, x1, y1 = box
    half = max(x1 - x0, y1 - y0, 24) * (0.5 + pad / 2)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    matrix = np.array([[side / 2 / half, 0, side / 2 - cx * side / 2 / half], [0, side / 2 / half, side / 2 - cy * side / 2 / half]])
    return cv2.warpAffine(image, matrix, (side, side), flags=cv2.INTER_CUBIC if side > 2 * half else cv2.INTER_AREA), matrix


def pair(root, raw, item, side):
    record, box = item
    image = cv2.imread(str(root / "images/train" / f"{record['name']}.jpg"))
    plain, m = crop(image, box["box"], side)
    marked = plain.copy()
    if raw:
        ids = cv2.imread(str(raw / f"{record['name'][6:]}_id.png"), cv2.IMREAD_GRAYSCALE)
        mask = (ids == box["robot"]).astype(np.uint8)
        scale = image.shape[1] / ids.shape[1]
        outline, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        for line in outline:
            points = (line[:, 0] + 0.5) * scale @ m[:, :2].T + m[:, 2]
            cv2.polylines(marked, [points.round().astype(np.int32)], True, (0, 255, 0), 1)
    a = m[:, :2] @ np.array(box["box"][:2]) + m[:, 2]
    b = m[:, :2] @ np.array(box["box"][2:]) + m[:, 2]
    cv2.rectangle(marked, tuple(int(v) for v in a), tuple(int(v) for v in b), COLOURS[box["class"]], 1)
    out = np.hstack((plain, marked, np.zeros((side, 4, 3), np.uint8)))
    w, h = np.subtract(box["box"][2:], box["box"][:2]) * 640 / record["size"][0]
    text = f"{record['seed']}#{box['robot']} {w:.0f}x{h:.0f} {box.get('reason', '')}"
    cv2.putText(out, text, (4, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(out, text, (4, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1, cv2.LINE_AA)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("synth", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--raw", type=Path)
    p.add_argument("--smallest", type=int, default=0)
    p.add_argument("--random", type=int, default=0)
    p.add_argument("--boxes", nargs="*", default=[], help="seed#robot")
    p.add_argument("--skipped", type=int, default=0, help="random bumpers sent to ignore.json")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--columns", type=int, default=5)
    p.add_argument("--side", type=int, default=230)
    args = p.parse_args()
    records = json.loads((args.synth / "frames.json").read_text())
    boxes = [(r, b) for r in records for b in r["boxes"]]
    skipped = [(r, b) for r in records for b in r["skipped"]]
    rng = np.random.default_rng(args.seed)
    size = [np.prod(np.subtract(b["box"][2:], b["box"][:2])) / r["size"][0] ** 2 for r, b in boxes]
    chosen = [boxes[i] for i in np.argsort(size)[: args.smallest]]
    chosen += [boxes[i] for i in rng.permutation(len(boxes))[: args.random]]
    chosen += [skipped[i] for i in rng.permutation(len(skipped))[: args.skipped]]
    chosen += [(r, b) for r, b in boxes + skipped if f"{r['seed']}#{b['robot']}" in args.boxes]
    tiles = [pair(args.synth, args.raw, item, args.side) for item in chosen]
    tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % args.columns)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.out), np.vstack([np.hstack(tiles[i : i + args.columns]) for i in range(0, len(tiles), args.columns)]), [cv2.IMWRITE_JPEG_QUALITY, 90])


main()
