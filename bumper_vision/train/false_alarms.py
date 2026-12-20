"""Pool every run's false alarms on one split, draw each once for review, and count them by place.

    uv run --no-project --with opencv-python-headless --with numpy python train/false_alarms.py runs/train2/pred test runs/train2/alarms --arms real r1 --places train/berkeley_alarms.txt

The sheets do not say which arm raised an alarm. After looking at them, add a line "<frame> <colour> <x> <y> <place>"
to the places file for each, where x, y is the centre printed on its tile, and run this again for the counts.
"""

import argparse
import re
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import disagree
import numpy as np
import score


def pool(runs, truth):
    """Alarms of all runs, merged where two of the same colour overlap."""
    out = []
    by_frame = defaultdict(list)
    for run, (pred, threshold) in runs.items():
        for name, frame in truth.items():
            for c in (0, 1):
                dets, outcome, *_ = score.match([d for d in pred[name] if d[1] >= threshold], frame, c, 0.5)
                for det in dets[outcome == 0]:
                    near = [a for a in by_frame[name, c] if score.overlap(det[None, 2:], a["box"][None])[0, 0] > 0.4]
                    if near:
                        near[0]["runs"][run] += 1
                        continue
                    item = {"frame": name, "cls": c, "box": det[2:], "kind": disagree.kind(det[2:], c, frame), "runs": Counter([run])}
                    by_frame[name, c].append(item)
                    out.append(item)
    return sorted(out, key=lambda a: (a["frame"], a["cls"], a["box"][0]))


def centre(item):
    return (item["box"][:2] + item["box"][2:]) / 2


def place_of(item, places):
    for frame, colour, x, y, place in places:
        if frame == item["frame"] and colour == score.NAMES[item["cls"]] and np.abs(centre(item) - (x, y)).max() <= 4:
            return place
    return "unreviewed"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("pred", type=Path)
    p.add_argument("split")
    p.add_argument("out", type=Path)
    p.add_argument("--arms", nargs="+", required=True)
    p.add_argument("--places", type=Path)
    p.add_argument("--data", type=Path, default=Path("data/train640_r2"))
    p.add_argument("--real", type=Path, default=Path("data/real/yolo"))
    p.add_argument("--per-sheet", type=int, default=12)
    args = p.parse_args()

    val, truth = (score.load_truth(args.data, args.real / "ignore.json", s) for s in ("val", args.split))
    runs = {}
    for arm in args.arms:
        for path in sorted((args.pred / args.split).glob(f"{arm}_s?.json")):
            threshold = score.best_threshold(score.load_detections(args.pred / "val" / path.name), val)[0]
            runs[path.stem] = score.load_detections(path), threshold
    items = pool(runs, truth)
    places = []
    if args.places and args.places.exists():
        for line in args.places.read_text().splitlines():
            if line and not line.startswith("#"):
                frame, colour, x, y, place = line.split(maxsplit=4)
                places.append((frame, colour, float(x), float(y), place))
    for item in items:
        item["place"] = place_of(item, places) if item["kind"] == "nothing there" else item["kind"]

    args.out.mkdir(parents=True, exist_ok=True)
    for old in args.out.glob("alarms_*.jpg"):
        old.unlink()
    tiles = []
    for item in (a for a in items if a["place"] == "unreviewed"):
        x, y = centre(item)
        caption = f"{score.NAMES[item['cls']]} {x:.0f} {y:.0f} {Path(item['frame']).stem}"
        tiles.append(disagree.crop(args.real / "images" / args.split, item, truth[item["frame"]], [(item["cls"], 1, *item["box"])], caption))
        print(item["frame"], score.NAMES[item["cls"]], f"{x:.0f} {y:.0f}")
    for start in range(0, len(tiles), args.per_sheet):
        page = tiles[start : start + args.per_sheet]
        page += [np.zeros_like(page[0])] * (-len(page) % 3)
        sheet = np.vstack([np.hstack(page[r : r + 3]) for r in range(0, len(page), 3)])
        cv2.imwrite(str(args.out / f"alarms_{start // args.per_sheet:02}.jpg"), sheet)

    counts = defaultdict(lambda: defaultdict(int))
    for item in items:
        for run, n in item["runs"].items():
            counts[item["place"]][run] += n
    print("| per run | " + " | ".join(args.arms) + " |\n|---|" + "---|" * len(args.arms))
    for place in sorted(counts, key=lambda k: -sum(counts[k].values())):
        cells = []
        for arm in args.arms:
            values = [counts[place][run] for run in runs if re.sub(r"_s\d$", "", run) == arm]
            cells.append(f"{np.mean(values):.1f} ({', '.join(map(str, values))})")
        print(f"| {place} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
