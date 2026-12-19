"""Compare bumper colours and crops between YOLO folders, with the same cloth-pixel rule for all of them.

    uv run --no-project --with opencv-python-headless --with numpy robots/colour.py real=data/real/yolo synth=data/synth/yolo --out runs/robots/colour

Only the train split is ever read, so the test event cannot leak into the look of the renders.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

CLASSES = ("red", "blue")
PERCENTILES = (10, 25, 50, 75, 90)


def boxes_of(root):
    for label in sorted((root / "labels/train").glob("*.txt")):
        if label.name.startswith("berkeley"):
            raise SystemExit("Berkeley is the test set")
        lines = [line.split() for line in label.read_text().splitlines()]
        if not lines:
            continue
        image = cv2.imread(str(root / "images/train" / f"{label.stem}.jpg"))
        h, w = image.shape[:2]
        for k, line in enumerate(lines):
            cx, cy, bw, bh = (float(v) for v in line[1:5])
            yield label.stem, k, int(line[0]), image, ((cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h)


def cloth(hsv, cls):
    """Hue of the alliance, any brightness that still shows colour. Leaves out digits, carpet and metal."""
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    hue = (h <= 9) | (h >= 168) if cls == 0 else (h >= 98) & (h <= 132)
    return hue & (s > 70) & (v > 22)


def measure(image, box, cls):
    x0, y0, x1, y1 = (round(v) for v in box)
    crop = image[max(0, y0) : y1, max(0, x0) : x1]
    if crop.size == 0:
        return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    keep = cloth(hsv, cls)
    if keep.sum() < 25 or keep.mean() < 0.12:
        return None
    h, s, v = hsv[keep].astype(float).T
    if cls == 0:
        h = np.where(h > 90, h - 180, h)
    frame = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return {
        "h": float(np.median(h)),
        "s": float(np.median(s)),
        "v": float(np.median(v)),
        "v_range": float(np.percentile(v, 90) - np.percentile(v, 10)),
        "bgr": np.median(crop[keep], 0).tolist(),
        "v_vs_frame": float(np.median(v) / max(1.0, np.median(frame))),
        "share": float(keep.mean()),
    }


def table(name, rows):
    for cls, label in enumerate(CLASSES):
        mine = [r for r in rows if r["cls"] == cls]
        good = [r for r in mine if r["colour"]]
        print(f"{name:10s} {label:4s} {len(good)}/{len(mine)} boxes measurable; percentiles {PERCENTILES}")
        if not good:
            continue
        for key in ("h", "s", "v", "v_range", "v_vs_frame"):
            values = np.percentile([r["colour"][key] for r in good], PERCENTILES)
            print(f"    {key:10s}", "  ".join(f"{v:6.2f}" if key == "v_vs_frame" else f"{v:6.0f}" for v in values))


def crops(rows, cls, count, rng, size=(220, 110)):
    mine = [r for r in rows if r["cls"] == cls and r["colour"] and r["box"][2] - r["box"][0] >= 0.05 * r["image_width"]]
    picks = [mine[i] for i in sorted(rng.permutation(len(mine))[:count])]
    tiles = []
    for r in picks:
        image = cv2.imread(r["path"])
        x0, y0, x1, y1 = r["box"]
        half = max((x1 - x0) * 0.62, (y1 - y0) * 1.3)
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2 - 0.35 * (y1 - y0)
        tile = cv2.getRectSubPix(image, (max(8, round(2 * half)), max(4, round(half))), (cx, cy))
        tile = cv2.resize(tile, size, interpolation=cv2.INTER_AREA if 2 * half > size[0] else cv2.INTER_CUBIC)
        tile[-12:, :] = np.round(r["colour"]["bgr"]).astype(np.uint8)
        tiles.append(tile)
    return tiles


def grid(tiles, columns, title):
    blank = np.zeros_like(tiles[0])
    tiles = tiles + [blank] * (-len(tiles) % columns)
    sheet = np.vstack([np.hstack(tiles[i : i + columns]) for i in range(0, len(tiles), columns)])
    bar = np.full((26, sheet.shape[1], 3), 30, np.uint8)
    cv2.putText(bar, title, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return np.vstack((bar, sheet))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("sets", nargs="+", help="name=yolo folder")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--only", default="", help="keep images whose name starts with this, in folders where any does")
    p.add_argument("--crops", type=int, default=24)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    summary, sheets = {}, {0: [], 1: []}
    for item in args.sets:
        name, root = item.split("=")
        rows = []
        for stem, k, cls, image, box in boxes_of(Path(root)):
            rows.append({"image": stem, "path": str(Path(root) / "images/train" / f"{stem}.jpg"), "image_width": image.shape[1], "k": k, "cls": cls, "box": box, "colour": measure(image, box, cls)})
        if args.only and any(r["image"].startswith(args.only) for r in rows):
            rows = [r for r in rows if r["image"].startswith(args.only)]
        table(name, rows)
        summary[name] = rows
        for cls in (0, 1):
            tiles = crops(rows, cls, args.crops, np.random.default_rng(5))
            if tiles:
                sheets[cls].append(grid(tiles, 8, f"{name}: {CLASSES[cls]} (bar = median cloth colour)"))
    (args.out / "colour.json").write_text(json.dumps(summary))
    for cls, parts in sheets.items():
        if parts:
            cv2.imwrite(str(args.out / f"crops_{CLASSES[cls]}.jpg"), np.vstack(parts), [cv2.IMWRITE_JPEG_QUALITY, 92])


if __name__ == "__main__":
    main()
