"""Combine proposals with the hand review in review/*.txt into labels.json.

One line per frame, `<event>/<clip>/<frame>: tokens`, in 1920x1080 frame pixels:
  3                 accept proposal 3 as it is
  R x1 y1 x2 y2     add a red box, tightened to the red pixels inside it (B for blue)
  =R x1 y1 x2 y2    add a red box exactly as given
  ~R x1 y1 x2 y2    not labelled, but not a fair false positive either: a reflection, or a real
                    bumper too small or hidden to identify. Written to ignore.json for scoring.
  ?                 the frame's labels are uncertain; a note may follow
  drop              leave the frame out
A frame with no tokens has been checked and holds no bumper. `@<event>/<clip>` sets a prefix.
"""

import json
from pathlib import Path

import cv2
import numpy as np
from common import DATA, HERE, colour_mask, load, proposals


def tighten(image: np.ndarray, cls: str, box: list[int]) -> list[int]:
    height, width = image.shape[:2]
    x1, y1, x2, y2 = max(box[0], 0), max(box[1], 0), min(box[2], width), min(box[3], height)
    mask = colour_mask(image[y1:y2, x1:x2], cls).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    count, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    big = stats[1:][stats[1:, 4] > 0.04 * mask.sum()] if count > 1 else []
    if not len(big):
        return [x1, y1, x2, y2]
    left, top = big[:, 0].min(), big[:, 1].min()
    right, bottom = (big[:, 0] + big[:, 2]).max(), (big[:, 1] + big[:, 3]).max()
    return [int(x1 + left), int(y1 + top), int(x1 + right), int(y1 + bottom)]


def parse(path: Path, candidates: dict, labels: dict, ignore: dict, unsure: dict):
    prefix = ""
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("@"):
            prefix = line[1:].rstrip("/") + "/"
            continue
        name, _, rest = line.partition(":")
        frame = f"{prefix}{name.strip()}.jpg"
        if frame in labels:
            raise ValueError(f"{frame} reviewed twice")
        rest, marked, note = rest.partition("?")
        tokens = rest.split()
        if tokens == ["drop"]:
            labels[frame] = None
            continue
        image = load(frame)
        boxes = []
        while tokens:
            token = tokens.pop(0)
            if token.isdigit():
                boxes.append(candidates[frame][int(token)][:5])
                continue
            box = [int(tokens.pop(0)) for _ in range(4)]
            cls = token[-1]
            if cls not in "RB" or box[0] >= box[2] or box[1] >= box[3]:
                raise ValueError(f"{frame}: bad box {token} {box}")
            box[3] = min(box[3], image.shape[0])
            if token[0] == "~":
                ignore.setdefault(frame, []).append([cls, *box])
                continue
            boxes.append([cls, *(box if token[0] == "=" else tighten(image, cls, box))])
        labels[frame] = boxes
        if marked:
            unsure[frame] = note.strip()


def main():
    candidates = proposals(DATA / "prelabels.jsonl")
    labels: dict = {}
    ignore: dict = {}
    unsure: dict = {}
    for path in sorted((HERE / "review").glob("*.txt")):
        parse(path, candidates, labels, ignore, unsure)
    missing = sorted(set((HERE / "frames.txt").read_text().split()) - set(labels))
    kept = {f: b for f, b in labels.items() if b is not None}
    (DATA / "labels.json").write_text(json.dumps(kept, indent=0))
    (DATA / "ignore.json").write_text(json.dumps(ignore, indent=0))
    (DATA / "unsure.json").write_text(json.dumps(unsure, indent=1))
    print(f"{len(kept)} labelled, {len(labels) - len(kept)} dropped, {len(unsure)} unsure")
    print(f"{len(missing)} not reviewed", missing[:3])


if __name__ == "__main__":
    main()
