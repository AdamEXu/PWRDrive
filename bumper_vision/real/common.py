import json
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).parent
DATA = HERE.parent / "data" / "real"
RAW = DATA / "raw"
CLASSES = ("red_bumper", "blue_bumper")
BGR = {"R": (60, 60, 255), "B": (255, 150, 0)}
CLIPS = json.loads((HERE / "clips.json").read_text())

# The camera robot's own bumper always lies below these rows of the 1920x1080 frame.
CROP = {"clear": 1080, "mechanism": 900, "plate": 440}


def crop_height(frame: str) -> int:
    event, clip, name = frame.split("/")
    info = CLIPS[event][clip]
    second = int(name[:-4])
    for start, end, height in info.get("crops", []):
        if start <= second <= end:
            return height
    return CROP[info["view"]]


def load(frame: str) -> np.ndarray:
    return cv2.imread(str(RAW / frame))[: crop_height(frame)]


def colour_mask(image: np.ndarray, cls: str) -> np.ndarray:
    hue, sat, val = cv2.split(cv2.cvtColor(image, cv2.COLOR_BGR2HSV))
    in_hue = (hue < 9) | (hue > 168) if cls == "R" else (hue > 98) & (hue < 128)
    return in_hue & (sat > 110) & (val > 40)


def iou(a, b) -> float:
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    areas = sum((c[2] - c[0]) * (c[3] - c[1]) for c in (a, b))
    return w * h / (areas - w * h)


def proposals(path: Path, threshold: float = 0.15) -> dict[str, list]:
    """Numbered candidate boxes per frame: [class, x1, y1, x2, y2, score], best first."""
    result = {}
    for line in path.read_text().splitlines():
        record = json.loads(line)
        frame = record["frame"]
        image = load(frame)
        height, width = image.shape[:2]
        kept: list[list] = []
        for item in sorted(record["boxes"], key=lambda b: -b["score"]):
            x1, y1, x2, y2 = (round(v) for v in item["box"])
            x1, y1, x2, y2 = max(x1, 0), max(y1, 0), min(x2, width), min(y2, height)
            if item["score"] < threshold or "bumper" not in item["text"]:
                continue
            if x2 - x1 < 8 or y2 - y1 < 5 or (x2 - x1) * (y2 - y1) > 0.35 * width * height:
                continue
            patch = image[y1:y2, x1:x2]
            share = {c: colour_mask(patch, c).mean() for c in "RB"}
            cls = max(share, key=share.get)
            if share[cls] < 0.15 or any(iou(k[1:5], (x1, y1, x2, y2)) > 0.6 for k in kept):
                continue
            kept.append([cls, x1, y1, x2, y2, item["score"]])
        result[frame] = kept
    return result
