"""Sheets of labelled bumpers, without predictions, for tagging by eye how much of each is hidden.

    uv run --no-project --with opencv-python-headless --with numpy python train/tag_sheets.py test runs/train3/tags
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
import score
from disagree import COLOURS

TILE, COLUMNS, ROWS = (480, 300), 4, 5


def tile(path, box, cls, caption):
    image = cv2.imread(str(path))
    h, w = image.shape[:2]
    x1, y1, x2, y2 = box * w / 640
    width = int(min(max((x2 - x1) * 2, (y2 - y1) * 4, 260), w))
    height = min(width * TILE[1] // TILE[0], h)
    x = int(np.clip((x1 + x2) / 2 - width / 2, 0, w - width))
    y = int(np.clip((y1 + y2) / 2 - height * 0.6, 0, h - height))
    zoom = min(TILE[0] / width, TILE[1] / height)
    view = np.zeros((TILE[1], TILE[0], 3), np.uint8)
    crop = cv2.resize(image[y : y + height, x : x + width], None, fx=zoom, fy=zoom, interpolation=cv2.INTER_CUBIC)[: TILE[1], : TILE[0]]
    view[: crop.shape[0], : crop.shape[1]] = crop
    low, high = ((np.array(p) - (x, y)) * zoom for p in ((x1, y1), (x2, y2)))
    cv2.rectangle(view, (low - 3).astype(int).tolist(), (high + 3).astype(int).tolist(), COLOURS[cls], 1)
    for colour, thick in (((0, 0, 0), 4), ((0, 255, 255), 1)):
        cv2.putText(view, caption, (5, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, colour, thick, cv2.LINE_AA)
    return view


def main():
    p = argparse.ArgumentParser()
    p.add_argument("split")
    p.add_argument("out", type=Path)
    p.add_argument("--data", type=Path, default=Path("data/train640_r2"))
    p.add_argument("--real", type=Path, default=Path("data/real/yolo"))
    args = p.parse_args()
    truth = score.load_truth(args.data, args.real / "ignore.json", args.split)
    args.out.mkdir(parents=True, exist_ok=True)
    tiles, index = [], []
    for name, frame in truth.items():
        for i, (cls, box) in enumerate(zip(frame["cls"], frame["box"], strict=True)):
            tiles.append(tile(args.real / "images" / args.split / name, box, int(cls), f"{len(tiles)} {score.NAMES[cls]}"))
            index.append(f"{len(index)} {name} {i}")
    (args.out / "index.txt").write_text("\n".join(index) + "\n")
    size = COLUMNS * ROWS
    for start in range(0, len(tiles), size):
        page = tiles[start : start + size]
        page += [np.zeros_like(page[0])] * (-len(page) % COLUMNS)
        sheet = np.vstack([np.hstack(page[r : r + COLUMNS]) for r in range(0, len(page), COLUMNS)])
        cv2.imwrite(str(args.out / f"tags_{start // size:02}.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(len(tiles), "bumpers")


if __name__ == "__main__":
    main()
