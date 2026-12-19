"""Pick an even spread of the extracted candidates from each clip, and write frames.txt."""

import json
from pathlib import Path

HERE = Path(__file__).parent
RAW = HERE.parent / "data" / "real" / "raw"
# Frames per clip: (during the match, parked on the field, elsewhere)
QUOTA = {
    ("berkeley", "clear"): (55, 12, 3),
    ("berkeley", "mechanism"): (40, 7, 3),
    ("sfr", "clear"): (75, 20, 5),
    ("sfr", "mechanism"): (32, 6, 2),
    ("cvde", "plate"): (45, 12, 0),
}


def spread(frames: list[int], count: int) -> list[int]:
    if len(frames) <= count:
        return frames
    return [frames[int((i + 0.5) * len(frames) / count)] for i in range(count)]


def main():
    lines = []
    for event, clips in json.loads((HERE / "clips.json").read_text()).items():
        for name, clip in clips.items():
            frames = sorted(int(p.stem) for p in (RAW / event / name).glob("*.jpg"))
            (p0, p1), (f0, f1) = clip["play"], clip["field"]
            play = [f for f in frames if p0 <= f < p1]
            field = [f for f in frames if f0 <= f <= f1 and f not in play]
            other = [f for f in frames if f not in play and f not in field]
            quota = QUOTA[event, clip["view"]]
            groups = zip((play, field, other), quota, strict=True)
            picked = sorted(f for group, count in groups for f in spread(group, count))
            print(event, name, len(picked))
            lines += [f"{event}/{name}/{f:05d}.jpg" for f in picked]
    (HERE / "frames.txt").write_text("\n".join(lines) + "\n")
    print(len(lines))


if __name__ == "__main__":
    main()
