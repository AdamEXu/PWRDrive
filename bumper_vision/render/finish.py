"""Camera effects, labels and a YOLO folder from the raw renders.

    uv run --no-project --with opencv-python-headless --with numpy render/finish.py data/synth/raw data/synth/yolo

Safe to rerun with new settings: nothing is rendered again. visible_fraction.json has, for each image, the visible share
of every bumper in the order of its label lines; frames.json also says what hides the rest.
"""

import argparse
import collections
import json
import shutil
from pathlib import Path

import boxes
import camera
import cv2
import numpy as np

# Median level below which a frame is darker than any real one.
DARK = 24


def main():
    p = argparse.ArgumentParser()
    p.add_argument("raw", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--clean", action="store_true", help="labels only, no camera effects")
    p.add_argument("--unreadable", type=Path, help="seed#robot lines: boxes a hand review sent to ignore.json")
    args = p.parse_args()
    unreadable = set(args.unreadable.read_text().split()) if args.unreadable else set()
    if args.out.exists():
        shutil.rmtree(args.out)
    for kind in ("images", "labels"):
        (args.out / kind / "train").mkdir(parents=True)
    records, ignore, visible, dropped = [], {}, {}, collections.Counter()
    for meta in sorted(args.raw.glob("*.json")):
        info = json.loads(meta.read_text())
        raw = cv2.imread(str(meta.with_suffix(".png")))
        ids = cv2.imread(str(meta.with_name(f"{meta.stem}_id.png")), cv2.IMREAD_GRAYSCALE)
        if abs(ids.shape[1] / raw.shape[1] - ids.shape[0] / raw.shape[0]) > 0.01:
            raise SystemExit(f"{meta.stem}: id map {ids.shape} does not match image {raw.shape}")
        image, look = (raw, {}) if args.clean else camera.apply(raw, info["seed"], info["camera"]["lens"])
        if np.median(image) < DARK:
            dropped["dark"] += 1
            continue
        lens, map_path = info["camera"], meta.with_name(f"{meta.stem}_whole.png")
        whole = cv2.imread(str(map_path), cv2.IMREAD_GRAYSCALE) if map_path.exists() else None
        found, skipped = boxes.find(ids, info["robots"], image, lens["focal_mm"] / lens["sensor_mm"] * 640, whole)
        refused = [{**b, "reason": "review"} for b in found if f"{info['seed']}#{b['robot']}" in unreadable]
        found, skipped = [b for b in found if b["robot"] not in {r["robot"] for r in refused}], skipped + refused
        name = f"synth_{meta.stem}"
        h, w = image.shape[:2]
        cv2.imwrite(str(args.out / "images/train" / f"{name}.jpg"), image, [cv2.IMWRITE_JPEG_QUALITY, 95])
        lines = []
        for item in found:
            x0, y0, x1, y1 = item["box"]
            lines.append(f"{item['class']} {(x0 + x1) / 2 / w:.6f} {(y0 + y1) / 2 / h:.6f} {(x1 - x0) / w:.6f} {(y1 - y0) / h:.6f}\n")
        (args.out / "labels/train" / f"{name}.txt").write_text("".join(lines))
        if skipped:
            ignore[f"{name}.jpg"] = [[s["class"], *(round(v) for v in s["box"])] for s in skipped]
        if whole is not None:
            visible[f"{name}.jpg"] = [b["visible_fraction"] for b in found]
        record = {"name": name, "seed": info["seed"], "size": [w, h], "boxes": found, "skipped": skipped, "robots": len(info["robots"]), "look": look}
        record |= {"lens": info["camera"]["lens"], "venue": info["arena"]["venue"], "own": info["own_mechanism"], "arranged": info.get("arranged"), "lamps": info.get("lamps")}
        records.append(record | {"motion": info["motion"], "seconds": info["seconds"]})
    (args.out / "ignore.json").write_text(json.dumps(ignore, indent=1))
    if visible:
        (args.out / "visible_fraction.json").write_text(json.dumps(visible, indent=1))
    (args.out / "frames.json").write_text(json.dumps(records, indent=1))
    names = "\n".join(f"  {i}: {n}" for i, n in enumerate(boxes.CLASSES))
    (args.out / "data.yaml").write_text(f"train: images/train\nval: images/train\nnames:\n{names}\n")
    report(records, dropped)


def report(records, dropped):
    every = [(b, r["size"][0]) for r in records for b in r["boxes"]]
    print("frames", len(records), "dropped", dict(dropped), "boxes per frame", np.bincount([len(r["boxes"]) for r in records]).tolist())
    if not every:
        return
    side = np.array([np.sqrt((b["box"][2] - b["box"][0]) * (b["box"][3] - b["box"][1])) * 640 / w for b, w in every])
    for cls, label in enumerate(boxes.CLASSES):
        mine = side[[b["class"] == cls for b, _ in every]]
        bins = np.histogram(mine, (0, 16, 32, 96, 1e9))[0].tolist()
        print(label, len(mine), "by sqrt(area) at 640 wide <16, 16-32, 32-96, >96:", bins)
    width = np.array([(b["box"][2] - b["box"][0]) * 640 / w for b, w in every])
    height = np.array([(b["box"][3] - b["box"][1]) * 640 / w for b, w in every])
    for label, v in (("width", width), ("height", height)):
        print(label, "percentiles 5 25 50 75 95:", np.percentile(v, (5, 25, 50, 75, 95)).round(1).tolist())
    print("skipped", collections.Counter(s["reason"] for r in records for s in r["skipped"]))
    total = [r["seconds"]["total"] for r in records]
    print("seconds per frame: mean", round(np.mean(total), 2), "median", round(np.median(total), 2))


if __name__ == "__main__":
    main()
