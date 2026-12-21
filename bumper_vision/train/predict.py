"""Write every detection of some trained runs on one split, in pixels of a frame 640 wide. Run inside train/.venv on Side B.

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
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--data", type=Path, default=HERE.parent / "data/train640_r2")
    p.add_argument("--device", default="mps")
    args = p.parse_args()

    images = sorted((args.data / "images" / args.split).glob("*.jpg"))
    args.out.mkdir(parents=True, exist_ok=True)
    for run in args.runs:
        model = YOLO(run / "weights" / f"{args.checkpoint}.pt")
        found = {}
        for start in range(0, len(images), 16):
            batch = [str(path) for path in images[start : start + 16]]
            # rect=False pads to the full square the robot will run.
            for path, result in zip(
                batch,
                model.predict(batch, imgsz=args.imgsz, rect=False, conf=0.001, iou=0.7, max_det=300, device=args.device, verbose=False),
                strict=True,
            ):
                boxes, scale = result.boxes, 640 / result.orig_shape[1]
                found[Path(path).name] = [
                    [int(c), round(float(s), 5), *(round(float(v) * scale, 2) for v in xyxy)]
                    for c, s, xyxy in zip(boxes.cls.cpu(), boxes.conf.cpu(), boxes.xyxy.cpu(), strict=True)
                ]
        (args.out / f"{run.name}.json").write_text(json.dumps(found))
        print(run.name, sum(map(len, found.values())), "detections")


if __name__ == "__main__":
    main()
