"""Resize the datasets to 640 px wide and list each arm's images.

    uv run --no-project --with opencv-python-headless --with numpy python train/prepare.py data/real/yolo data/synth/yolo data/synth/r2/yolo data/train640_r2
    (add --round3 data/synth/r3/yolo for the round 3 arms; --regions-only rewrites just ignore.json)

ignore.json in the output merges the sources' regions, in pixels of the resized images.
"""

import argparse
import json
import shutil
from pathlib import Path

import cv2
import numpy as np

SEEDS = 4
HALF = ("GX010205", "GX010217", "GX010218", "GX020290")  # about half of the real training frames, as whole matches; later seeds use the other half


def resize(source, split, out, width):
    stems = []
    (out / "images" / split).mkdir(parents=True, exist_ok=True)
    (out / "labels" / split).mkdir(parents=True, exist_ok=True)
    for path in sorted((source / "images" / split).glob("*.jpg")):
        image = cv2.imread(str(path))
        height = round(image.shape[0] * width / image.shape[1])
        image = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA if width < image.shape[1] else cv2.INTER_CUBIC)
        cv2.imwrite(str(out / "images" / split / path.name), image, [cv2.IMWRITE_JPEG_QUALITY, 96])
        shutil.copy(source / "labels" / split / f"{path.stem}.txt", out / "labels" / split)
        stems.append(f"./images/{split}/{path.name}")
    return stems


def write_regions(sources, out):
    regions = {}
    for source in sources:
        for name, boxes in json.loads((source / "ignore.json").read_text()).items():
            (resized,) = out.glob(f"images/*/{name}")
            (original,) = source.glob(f"images/*/{name}")
            scale = cv2.imread(str(resized)).shape[1] / cv2.imread(str(original)).shape[1]
            regions[name] = [[int(c), *(round(v * scale, 2) for v in box)] for c, *box in boxes]
    (out / "ignore.json").write_text(json.dumps(regions, sort_keys=True))
    return sum(map(len, regions.values()))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("real", type=Path)
    p.add_argument("round1", type=Path)
    p.add_argument("round2", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--round3", type=Path)
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--regions-only", action="store_true")
    args = p.parse_args()
    sources = [args.real, args.round1, args.round2] + ([args.round3] if args.round3 else [])
    if args.regions_only:
        return print(write_regions(sources, args.out), "ignored regions")

    real, round1, round2 = (resize(source, "train", args.out, args.width) for source in (args.real, args.round1, args.round2))
    round3 = resize(args.round3, "train", args.out, args.width) if args.round3 else []
    for split in ("val", "test"):
        resize(args.real, split, args.out, args.width)

    for seed in range(SEEDS):
        arms = {
            "real": real,
            "r1": real + round1,
            # A different quarter for each seed, so the arm's spread includes the choice of images.
            "r2few": real + round2[seed::SEEDS][: len(round1)],
            "r2all": real + round2,
            "halfreal": [image for image in real if any(clip in image for clip in HALF) == (seed < 2)] + round2,
        }
        if round3:
            arms |= {
                "r23all": real + round2 + round3,
                "r3only": real + round3,
                "r2same": real + [round2[i] for i in np.random.default_rng(seed).permutation(len(round2))[: len(round3)]],
            }
        for arm, images in arms.items():
            name = f"{arm}_s{seed}"
            (args.out / f"{name}.txt").write_text("\n".join(images) + "\n")
            (args.out / f"{name}.yaml").write_text(
                f"train: {name}.txt\nval: images/val\nnames:\n  0: red_bumper\n  1: blue_bumper\n"
            )
    print(write_regions(sources, args.out), "ignored regions")
    print(f"{len(real)} real, {len(round1)} from round 1, {len(round2)} from round 2, {len(round3)} from round 3")


if __name__ == "__main__":
    main()
