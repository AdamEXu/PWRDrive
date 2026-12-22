"""Detections of export_rubik.py models on one split, read out as PhotonVision's TFLiteJNI does, in predict.py's format.

    <export venv>/bin/python train/predict_tflite.py test runs/train3/pred_export/test runs/train3/export/r23all_yolo11s_s0.tflite

CPU only. Each output is named after its model file. Boxes are rounded to whole pixels of the 640 square, as on the robot,
then mapped back and clipped to the image file's pixel bounds [0, w] x [0, h], matching score.load_truth and train.py.
--as-bytes rounds a float model's boxes, scores or both to the steps of the byte outputs, named <model>_bytes_<parts>,
to separate the loss in those outputs from the loss inside the network.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
SIZE = 640


def letterbox(image):
    """As PhotonVision does it: linear resize and grey 128 bars."""
    h, w = image.shape[:2]
    scale = SIZE / max(h, w)
    resized = cv2.resize(image, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_LINEAR)
    top, left = (SIZE - resized.shape[0]) // 2, (SIZE - resized.shape[1]) // 2
    out = np.full((SIZE, SIZE, 3), 128, np.uint8)
    out[top : top + resized.shape[0], left : left + resized.shape[1]] = resized[..., ::-1]
    return out, scale, left, top


def read(net, output):
    values, (step, zero) = net.get_tensor(output["index"])[0], output["quantization"]
    return (values.astype(float) - zero) * step if step else values


def decode_detections(boxes, scores, classes, shape, scale, left, top, as_bytes=(), conf=0.001, iou=0.7, max_det=300):
    """Map raw [N, 4] boxes, [N] scores and [N] classes from the 640 square to clipped image-pixel detections."""
    boxes = np.asarray(boxes, dtype=float).reshape(-1, 4)
    scores = np.asarray(scores, dtype=float).reshape(-1)
    classes = np.asarray(classes, dtype=float).reshape(-1)
    if "boxes" in as_bytes:
        boxes = np.clip(np.round(boxes / (SIZE / 255)), 0, 255) * (SIZE / 255)
    if "scores" in as_bytes:
        scores = np.clip(np.round(scores * 256), 0, 255) / 256
    boxes = np.round(np.clip(boxes, 0, SIZE))
    h, w = shape[:2]
    back = (boxes - (left, top, left, top)) / scale
    back[:, [0, 2]] = np.clip(back[:, [0, 2]], 0, w)
    back[:, [1, 3]] = np.clip(back[:, [1, 3]], 0, h)
    kept = (scores >= conf) & (back[:, 0] < back[:, 2]) & (back[:, 1] < back[:, 3])
    if not kept.any():
        return []
    rows = np.column_stack([classes[kept], scores[kept], back[kept]])
    corner = np.column_stack([rows[:, 2:4], rows[:, 4:] - rows[:, 2:4]])
    indices = list(cv2.dnn.NMSBoxesBatched(corner, rows[:, 1], rows[:, 0].astype(int), conf, iou))[:max_det]
    rows = rows[indices]
    return [[int(r[0]), round(r[1], 5), *(round(v, 2) for v in r[2:])] for r in rows.tolist()]


def main():
    from ai_edge_litert.interpreter import Interpreter

    p = argparse.ArgumentParser()
    p.add_argument("split")
    p.add_argument("out", type=Path)
    p.add_argument("models", type=Path, nargs="+")
    p.add_argument("--data", type=Path, default=HERE.parent / "data/train640_r3")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--as-bytes", nargs="+", default=[], choices=("boxes", "scores"))
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    images = sorted((args.data / "images" / args.split).glob("*.jpg"))
    for path in args.models:
        net = Interpreter(str(path), num_threads=args.threads)
        net.allocate_tensors()
        given, outputs = net.get_input_details()[0], net.get_output_details()

        found = {}
        for image_path in images:
            image = cv2.imread(str(image_path))
            if image is None:
                raise SystemExit(f"cannot decode image {image_path}")
            square, scale, left, top = letterbox(image)
            net.set_tensor(given["index"], square[None] if given["dtype"] == np.uint8 else square[None].astype(np.float32) / 255)
            net.invoke()
            boxes, scores, classes = (read(net, output) for output in outputs)
            found[image_path.name] = decode_detections(
                boxes, scores, classes, image.shape, scale, left, top, as_bytes=args.as_bytes
            )
        suffix = "".join(f"_{part}" for part in ["bytes", *sorted(args.as_bytes)]) if args.as_bytes else ""
        (args.out / f"{path.stem}{suffix}.json").write_text(json.dumps(found))
        print(path.stem + suffix, sum(map(len, found.values())), "detections", flush=True)


if __name__ == "__main__":
    main()
