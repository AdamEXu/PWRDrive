"""Detections of export_rubik.py models on one split, read out as PhotonVision's TFLiteJNI does, in predict.py's format.

    <export venv>/bin/python train/predict_tflite.py test runs/train3/pred_export/test runs/train3/export/r23all_yolo11s_s0.tflite

CPU only. Each output is named after its model file. Boxes are rounded to whole pixels of the 640 square, as on the robot.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from ai_edge_litert.interpreter import Interpreter
from export_rubik import HERE, SIZE, letterbox


def read(net, output):
    values, (step, zero) = net.get_tensor(output["index"])[0], output["quantization"]
    return (values.astype(float) - zero) * step if step else values


def main():
    p = argparse.ArgumentParser()
    p.add_argument("split")
    p.add_argument("out", type=Path)
    p.add_argument("models", type=Path, nargs="+")
    p.add_argument("--data", type=Path, default=HERE.parent / "data/train640_r3")
    p.add_argument("--threads", type=int, default=4)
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
            square, scale, left, top = letterbox(image)
            net.set_tensor(given["index"], square[None] if given["dtype"] == np.uint8 else square[None].astype(np.float32) / 255)
            net.invoke()
            boxes, scores, classes = (read(net, output) for output in outputs)
            boxes = np.round(np.clip(boxes, 0, SIZE))
            kept = (scores >= 0.001) & (boxes[:, 0] < boxes[:, 2]) & (boxes[:, 1] < boxes[:, 3])
            back = (boxes[kept] - (left, top, left, top)) / scale * (640 / image.shape[1])
            rows = np.column_stack([classes[kept], scores[kept], back])
            corner = np.column_stack([rows[:, 2:4], rows[:, 4:] - rows[:, 2:4]])
            rows = rows[list(cv2.dnn.NMSBoxesBatched(corner, rows[:, 1], rows[:, 0].astype(int), 0.001, 0.7))[:300]]
            found[image_path.name] = [[int(r[0]), round(r[1], 5), *(round(v, 2) for v in r[2:])] for r in rows.tolist()]
        (args.out / f"{path.stem}.json").write_text(json.dumps(found))
        print(path.stem, sum(map(len, found.values())), "detections", flush=True)


if __name__ == "__main__":
    main()
