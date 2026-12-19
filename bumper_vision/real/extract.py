"""Extract varied candidate frames from the robot-mounted GoPro clips listed in clips.json.

Only keyframes are decoded: these GoPros write one every 1.001 s, which gives 1 fps almost for free.
"""

import argparse
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).parent
RAW = HERE.parent / "data" / "real" / "raw"
W, H = 1920, 1080
# (minimum mean pixel difference to every kept frame, minimum gap in frames)
PLAY, FIELD, ELSEWHERE = (5, 1), (9, 4), (12, 15)


def keyframes(path: Path):
    cmd = ["nice", "ffmpeg", "-v", "error", "-hwaccel", "videotoolbox", "-skip_frame", "nokey"]
    cmd += ["-i", str(path), "-vf", f"scale={W}:{H}:flags=area", "-fps_mode", "passthrough"]
    cmd += ["-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=W * H * 3)
    while len(buf := proc.stdout.read(W * H * 3)) == W * H * 3:
        yield np.frombuffer(buf, np.uint8).reshape(H, W, 3)
    if proc.wait():
        raise RuntimeError(f"ffmpeg failed on {path}")


def choose(features, sharpness, clip) -> list[int]:
    kept: list[int] = []
    blurry = 0.35 * np.median(sharpness)
    for i, feature in enumerate(features):
        if clip["play"][0] <= i < clip["play"][1]:
            threshold, gap = PLAY
        elif clip["field"][0] <= i <= clip["field"][1]:
            threshold, gap = FIELD
        else:
            threshold, gap = ELSEWHERE
        if sharpness[i] < blurry or (kept and i - kept[-1] < gap):
            continue
        if kept and np.abs(features[kept] - feature).mean((1, 2, 3)).min() < threshold:
            continue
        kept.append(i)
    return kept


def extract(source: Path, clip: dict, out: Path) -> int:
    jpegs, features, sharpness = [], [], []
    # Below this line the CVDE camera only sees its own robot.
    visible = 115 if clip["view"] == "plate" else 270
    for frame in keyframes(source):
        small = cv2.resize(frame, (480, 270), interpolation=cv2.INTER_AREA)[:visible]
        sharpness.append(cv2.Laplacian(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())
        blurred = cv2.GaussianBlur(small, (0, 0), 3)
        tiny = cv2.resize(blurred, (64, 36), interpolation=cv2.INTER_AREA)
        features.append(tiny.astype(np.float32))
        jpegs.append(cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 93])[1])
    kept = choose(np.array(features), np.array(sharpness), clip)
    out.mkdir(parents=True, exist_ok=True)
    for i in kept:
        jpegs[i].tofile(out / f"{i:05d}.jpg")
    return len(kept)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--footage", type=Path, default=Path("/Volumes/T9/FRC"))
    args = parser.parse_args()
    for event, clips in json.loads((HERE / "clips.json").read_text()).items():
        for name, clip in clips.items():
            out = RAW / event / name
            if out.exists():
                continue
            print(event, name, extract(args.footage / clip["file"], clip, out), flush=True)


if __name__ == "__main__":
    main()
