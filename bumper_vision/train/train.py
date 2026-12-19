"""Train one arm for a fixed number of steps on MPS. Run inside train/.venv on Side B.

    .venv/bin/python train.py real --seed 0 --epochs 20 --project ../runs/train/main
"""

import argparse
import os
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
os.environ.setdefault("YOLO_CONFIG_DIR", str(HERE / ".config"))

from ultralytics import YOLO  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("arm")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, required=True)
    p.add_argument("--project", type=Path, required=True)
    p.add_argument("--weights", default="yolo11n.pt")
    p.add_argument("--data", type=Path, default=HERE.parent / "data/train640")
    p.add_argument("--tag", default="")
    p.add_argument("--set", nargs="*", default=[], help="extra Ultralytics arguments, key=number")
    args = p.parse_args()

    name = f"{args.arm}{args.tag}_s{args.seed}"
    out = args.project.resolve() / name
    if (out / "done").exists():
        return print(f"{name} already done")
    settings = dict(
        imgsz=640, batch=16, optimizer="AdamW", lr0=0.0017, momentum=0.9, cos_lr=True, close_mosaic=3, warmup_epochs=1,
    )
    settings |= {key: float(value) if "." in value else int(value) for key, value in (s.split("=") for s in args.set)}
    start = time.time()
    YOLO(HERE / args.weights).train(
        data=str(args.data / f"{args.arm}.yaml"), epochs=args.epochs, seed=args.seed, project=str(out.parent), name=name,
        exist_ok=True, device="mps", amp=False, workers=4, patience=0, plots=False, **settings,
    )
    (out / "done").write_text(f"{time.time() - start:.0f}\n")


if __name__ == "__main__":
    main()
