"""Count labels of a finished synthetic set by class, size and hard-case type.

    uv run --no-project --with opencv-python-headless --with numpy render/counts.py data/synth/raw data/synth/yolo
"""

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from boxes import CLASSES, SIDE_METRES

SIZES = ((0, 16, "under 16"), (16, 32, "16-32"), (32, 96, "32-96"), (96, 1e9, "over 96"))
BARE = 0.45
HIDDEN = ((0.05, "under 5%"), (0.20, "5-20%"), (0.40, "20-40%"), (0.60, "40-60%"), (0.75, "60-75%"), (1.01, "over 75%"))


def box_kinds(box, record, info, robot):
    """Hard-case names that apply to one labelled bumper."""
    width, height = record["size"]
    x0, y0, x1, y1 = box["box"]
    lens = info["camera"]
    side = SIDE_METRES * (lens["focal_mm"] / lens["sensor_mm"] * 640 / robot["distance"]) ** 2
    if min(x0, y0) <= 1 or x1 >= width - 1 or y1 >= height - 1:
        yield "cut off by the frame edge"
    elif box["visible_px640"] / side < BARE:
        yield "mostly covered (under 45% of one side visible)"
    if "visible_fraction" in box:
        hidden = 1 - box["visible_fraction"]
        yield "hidden by others: " + next(text for limit, text in HIDDEN if hidden < limit)
        if hidden >= 0.2:
            yield f"hidden 20% or more, mostly by: {max(box['hidden_by'], key=box['hidden_by'].get, default='?')}"
    if robot["action"] == "behind":
        yield "behind reef branches"
    if robot["action"] == "screened":
        yield "behind another robot"
    if robot["distance"] < 1.3 or x1 - x0 > 0.45 * width:
        yield "very close (under 1.3 m or over 45% of the width)"
    if robot["cart"]:
        yield "on a cart"
    if robot["lift"]:
        yield "carried by people"


def frame_kinds(record, info):
    yield f"camera: {info['view']}"
    yield f"phase: {info['phase']}"
    yield f"lens: {info['camera']['lens']}"
    if any(0.2 <= 1 - b.get("visible_fraction", 1) <= 0.75 for b in record["boxes"]):
        yield "a labelled bumper 20-75% hidden"
    if (info.get("arranged") or {}).get("empty"):
        yield "planned without bumpers"
    if not record["boxes"]:
        yield "no label"
    if max(info["reef_top_px640"].values(), default=0) >= 100:
        yield "coloured reef top in view (100 px or more at 640)"
    if info["own_mechanism"]:
        yield "camera robot's mechanism in view"
    if info["guard"]:
        yield "clear plastic over the lens"
    if info["loose"]:
        yield "unlabelled clutter placed"
    if any(not r["bumpers_on"] for r in info["robots"]):
        yield "robot without bumpers"


def main():
    raw, out = map(Path, sys.argv[1:3])
    records = json.loads((out / "frames.json").read_text())
    sizes, kinds, frames = Counter(), Counter(), Counter()
    for record in records:
        info = json.loads((raw / f"{record['seed']:06d}.json").read_text())
        robots = {r["id"]: r for r in info["robots"]}
        frames.update(frame_kinds(record, info))
        for box in record["boxes"]:
            x0, y0, x1, y1 = box["box"]
            side = np.sqrt((x1 - x0) * (y1 - y0)) * 640 / record["size"][0]
            name = CLASSES[box["class"]]
            sizes[next(label for low, high, label in SIZES if low <= side < high), name] += 1
            kinds.update((kind, name) for kind in box_kinds(box, record, info, robots[box["robot"]]))
    print(f"{len(records)} frames, {sum(sizes.values())} labels\n\n| Labels | {' | '.join(CLASSES)} |\n|---|---|---|")
    rows = [(f"sqrt(area) {s[2]} px at 640 wide", sizes, s[2]) for s in SIZES] + [(k, kinds, k) for k in sorted({k for k, _ in kinds})]
    for text, table, key in rows:
        print(f"| {text} | {' | '.join(str(table[key, c]) for c in CLASSES)} |")
    print(f"| all | {' | '.join(str(sum(n for (_, c), n in sizes.items() if c == name)) for name in CLASSES)} |")
    print("\n| Frames | count |\n|---|---|")
    for kind, n in sorted(frames.items()):
        print(f"| {kind} | {n} |")


main()
