"""Automatic checks of a finished synthetic set against its raw renders: files, label lines, classes, boxes and hidden shares.

    uv run --no-project --with opencv-python-headless --with numpy render/check_set.py data/synth/raw data/synth/yolo
"""

import json
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from boxes import CLASSES

LENSES_16_10 = ("b0495", "b0495_wide")


def check(record, raw, out):
    info = json.loads((raw / f"{record['seed']:06d}.json").read_text())
    image = cv2.imread(str(out / "images/train" / f"{record['name']}.jpg"))
    ids = cv2.imread(str(raw / f"{record['seed']:06d}_id.png"), cv2.IMREAD_GRAYSCALE)
    width, height = record["size"]
    if image is None or image.shape[:2] != (height, width):
        yield "image size"
    if info["camera"]["lens"] in LENSES_16_10 and width * 10 != height * 16:
        yield "robot camera is not 16:10"
    lines = (out / "labels/train" / f"{record['name']}.txt").read_text().splitlines()
    if len(lines) != len(record["boxes"]):
        yield "label count"
    robots = {r["id"]: r for r in info["robots"]}
    if len({b["robot"] for b in record["boxes"]}) != len(record["boxes"]):
        yield "two boxes on one robot"
    for line, box in zip(lines, record["boxes"]):
        cls, cx, cy, w, h = map(float, line.split())
        if not (0 < w <= 1 and 0 < h <= 1 and cx - w / 2 > -1e-5 and cy - h / 2 > -1e-5 and cx + w / 2 < 1 + 1e-5 and cy + h / 2 < 1 + 1e-5):
            yield "box outside the image"
        if CLASSES[int(cls)] != f"{robots[box['robot']]['alliance']}_bumper":
            yield "class is not the robot's alliance"
        mask = ids == box["robot"]
        scale = ids.shape[1] / width
        x0, y0, x1, y1 = (round(v * scale) for v in box["box"])
        kept = mask[y0:y1, x0:x1].sum()
        # Only specks and hairlines may lie outside, and each side of the box must touch a bumper pixel.
        if kept < 0.75 * mask.sum():
            yield "bumper pixels outside the box"
        ys, xs = np.nonzero(mask[y0:y1, x0:x1])
        if not len(xs) or xs.min() > 0 or ys.min() > 0 or xs.max() < x1 - x0 - 1 or ys.max() < y1 - y0 - 1:
            yield "box is not tight"
        share = box.get("visible_fraction")
        if share is not None and not (0 < share <= 1 and abs(1 - share - sum(box["hidden_by"].values())) < 0.12):
            yield "hidden shares do not add up"


def main():
    raw, out = map(Path, sys.argv[1:3])
    records = json.loads((out / "frames.json").read_text())
    problems, examples = Counter(), {}
    for record in records:
        for problem in check(record, raw, out):
            problems[problem] += 1
            examples.setdefault(problem, []).append(record["name"])
    images = {p.stem for p in (out / "images/train").glob("*.jpg")}
    assert images == {p.stem for p in (out / "labels/train").glob("*.txt")} == {r["name"] for r in records}
    print(f"CHECK_SET {len(records)} images, {sum(len(r['boxes']) for r in records)} boxes, problems {dict(problems)}")
    for problem, names in examples.items():
        print(" ", problem, names[:6])
    raise SystemExit(bool(problems))


main()
