"""Draw frames with numbered proposals, or with final labels, as contact sheets."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from common import BGR, DATA, HERE, load, proposals


def draw(frame: str, boxes: list, width: int, numbered: bool, ticks: bool) -> np.ndarray:
    image = load(frame)
    scale = width / image.shape[1]
    image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    for n, (cls, x1, y1, x2, y2, *score) in enumerate(boxes):
        p1 = round(x1 * scale) - 1, round(y1 * scale) - 1
        p2 = round(x2 * scale) + 1, round(y2 * scale) + 1
        cv2.rectangle(image, p1, p2, BGR[cls], 1)
        if numbered:
            text = f"{n}{cls}{score[0] * 100:.0f}"
            at = (p1[0], p1[1] - 3 if p1[1] > 14 else p2[1] + 12)
            cv2.putText(image, text, at, 0, 0.42, (0, 255, 0), 1)
    if ticks:
        for x in range(100, 1920, 100):
            long = 9 if x % 500 else 18
            cv2.line(image, (round(x * scale), 0), (round(x * scale), long), (0, 255, 255), 1)
        for y in range(100, round(image.shape[0] / scale), 100):
            long = 9 if y % 500 else 18
            cv2.line(image, (0, round(y * scale)), (long, round(y * scale)), (0, 255, 255), 1)
    title = frame.removesuffix(".jpg")
    cv2.rectangle(image, (20, 16), (24 + 9 * len(title), 36), (0, 0, 0), -1)
    cv2.putText(image, title, (22, 30), 0, 0.5, (0, 255, 255), 1)
    return image


def write_sheets(tiles: list[np.ndarray], cols: int, rows: int, prefix: Path):
    prefix.parent.mkdir(parents=True, exist_ok=True)
    height = max(t.shape[0] for t in tiles)
    tiles = [cv2.copyMakeBorder(t, 0, height - t.shape[0], 0, 0, 0) for t in tiles]
    for page, start in enumerate(range(0, len(tiles), cols * rows)):
        part = tiles[start : start + cols * rows]
        part += [np.zeros_like(part[0])] * (-len(part) % cols)
        lines = [np.hstack(part[i : i + cols]) for i in range(0, len(part), cols)]
        cv2.imwrite(f"{prefix}_{page:02d}.jpg", np.vstack(lines), [cv2.IMWRITE_JPEG_QUALITY, 88])
        print(f"{prefix}_{page:02d}.jpg")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("match", help="frame path prefix, such as berkeley/match2/")
    parser.add_argument("prefix", type=Path, help="output path without page number or extension")
    parser.add_argument("--proposals", type=Path, help="prelabels.jsonl; default is final labels")
    parser.add_argument("--cols", type=int, default=2)
    parser.add_argument("--rows", type=int, default=2)
    parser.add_argument("--width", type=int, default=960)
    args = parser.parse_args()
    if args.proposals:
        found = proposals(args.proposals)
        boxes = {f: found.get(f, []) for f in (HERE / "frames.txt").read_text().split()}
    else:
        boxes = json.loads((DATA / "labels.json").read_text())
    tiles = [
        draw(frame, found, args.width, bool(args.proposals), args.proposals is not None)
        for frame, found in sorted(boxes.items())
        if frame.startswith(args.match)
    ]
    write_sheets(tiles, args.cols, args.rows, args.prefix)


if __name__ == "__main__":
    main()
