"""Write every detection of some trained runs on one split. Run inside train/.venv on Side B.

    .venv/bin/python predict.py val ../runs/train2/pred/val ../runs/train2/main/*_s?
"""

import argparse
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
os.environ.setdefault("YOLO_CONFIG_DIR", str(HERE / ".config"))

from ultralytics import YOLO  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("split")
    p.add_argument("out", type=Path)
    p.add_argument("runs", type=Path, nargs="+")
    p.add_argument("--checkpoint", default="best")
    p.add_argument("--data", type=Path, default=HERE.parent / "data/train640_r2")
    args = p.parse_args()

    images = sorted((args.data / "images" / args.split).glob("*.jpg"))
    args.out.mkdir(parents=True, exist_ok=True)
    for run in args.runs:
        model = YOLO(run / "weights" / f"{args.checkpoint}.pt")
        found = {}
        for start in range(0, len(images), 16):
            batch = [str(path) for path in images[start : start + 16]]
            # rect=False pads to the full 640x640 square the robot will run.
            for path, result in zip(
                batch,
                model.predict(batch, imgsz=640, rect=False, conf=0.001, iou=0.7, max_det=300, device="mps", verbose=False),
                strict=True,
            ):
                boxes = result.boxes
                found[Path(path).name] = [
                    [int(c), round(float(s), 5), *(round(float(v), 2) for v in xyxy)]
                    for c, s, xyxy in zip(boxes.cls.cpu(), boxes.conf.cpu(), boxes.xyxy.cpu(), strict=True)
                ]
        (args.out / f"{run.name}.json").write_text(json.dumps(found))
        print(run.name, sum(map(len, found.values())), "detections")


if __name__ == "__main__":
    main()
