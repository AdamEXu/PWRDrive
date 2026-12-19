"""Shrink both datasets to 640 px wide and write equal-length training lists for each arm.

    uv run --no-project --with opencv-python-headless --with numpy python train/prepare.py data/real/yolo data/synth/yolo data/train640
"""

import argparse
import random
import shutil
from pathlib import Path

import cv2

EPOCH = 928
WIDTH = 640


def shrink(source, split, out):
    stems = []
    (out / "images" / split).mkdir(parents=True, exist_ok=True)
    (out / "labels" / split).mkdir(parents=True, exist_ok=True)
    for path in sorted((source / "images" / split).glob("*.jpg")):
        image = cv2.imread(str(path))
        height = round(image.shape[0] * WIDTH / image.shape[1])
        image = cv2.resize(image, (WIDTH, height), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(out / "images" / split / path.name), image, [cv2.IMWRITE_JPEG_QUALITY, 96])
        shutil.copy(source / "labels" / split / f"{path.stem}.txt", out / "labels" / split)
        stems.append(f"./images/{split}/{path.name}")
    return stems


def fill(stems, count, rng):
    """Whole copies of the list, then a random part of one more, so every arm's epoch has the same length."""
    out = stems * (count // len(stems))
    return out + rng.sample(stems, count - len(out))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("real", type=Path)
    p.add_argument("synth", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()

    real = shrink(args.real, "train", args.out)
    synth = shrink(args.synth, "train", args.out)
    for split in ("val", "test"):
        shrink(args.real, split, args.out)

    half = EPOCH // 2
    arms = {
        "real": lambda rng: fill(real, EPOCH, rng),
        "synth": lambda rng: fill(synth, EPOCH, rng),
        "synth124": lambda rng: fill(synth[::4][:124], EPOCH, rng),
        "both": lambda rng: fill(real, half, rng) + fill(synth, half, rng),
        "both75": lambda rng: fill(real, EPOCH * 3 // 4, rng) + fill(synth, EPOCH // 4, rng),
    }
    for arm, build in arms.items():
        (args.out / f"{arm}.txt").write_text("\n".join(build(random.Random(0))) + "\n")
        (args.out / f"{arm}.yaml").write_text(
            f"train: {arm}.txt\nval: images/val\nnames:\n  0: red_bumper\n  1: blue_bumper\n"
        )
    print(f"{len(real)} real, {len(synth)} synthetic, {EPOCH} images per epoch in every arm")


if __name__ == "__main__":
    main()
