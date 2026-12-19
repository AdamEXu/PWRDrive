# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["pillow", "torch==2.16.0", "torchvision", "transformers==5.27.1"]
# ///
"""Propose bumper boxes with LLMDet, an open-vocabulary detector. Uses MPS, else the CPU."""

import argparse
import json
import time
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

MODEL = "iSEE-Laboratory/llmdet_large"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("out", type=Path, help="JSONL, appended to; finished frames are skipped")
    parser.add_argument(
        "--frames", type=Path, required=True, help="text file of frames relative to raw"
    )
    parser.add_argument("--prompt", default="red robot bumper. blue robot bumper. robot.")
    parser.add_argument("--threshold", type=float, default=0.15)
    args = parser.parse_args()

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    dtype = torch.float16 if device == "mps" else torch.float32
    processor = AutoProcessor.from_pretrained(MODEL)
    processor.image_processor.size = {"shortest_edge": 704, "longest_edge": 1252}
    # Full precision at higher resolution pushed a 16 GB Mac 5 GB into swap.
    model = AutoModelForZeroShotObjectDetection.from_pretrained(MODEL, dtype=dtype)
    model = model.to(device).eval()

    done = set()
    if args.out.exists():
        done = {json.loads(line)["frame"] for line in args.out.read_text().splitlines()}
    frames = [args.raw / f for f in args.frames.read_text().split() if f not in done]
    with args.out.open("a") as out:
        for path in frames:
            start = time.time()
            image = Image.open(path).convert("RGB")
            inputs = processor(images=image, text=args.prompt, return_tensors="pt").to(device)
            inputs["pixel_values"] = inputs["pixel_values"].to(dtype)
            with torch.no_grad():
                outputs = model(**inputs)
            found = processor.post_process_grounded_object_detection(
                outputs,
                inputs.input_ids,
                threshold=args.threshold,
                text_threshold=args.threshold,
                target_sizes=[image.size[::-1]],
            )[0]
            boxes = [
                {"box": [round(v, 1) for v in box], "score": round(score, 3), "text": text}
                for box, score, text in zip(
                    found["boxes"].tolist(),
                    found["scores"].tolist(),
                    found["text_labels"],
                    strict=True,
                )
            ]
            frame = str(path.relative_to(args.raw))
            out.write(json.dumps({"frame": frame, "boxes": boxes}) + "\n")
            out.flush()
            print(frame, len(boxes), f"{time.time() - start:.2f}s", flush=True)


if __name__ == "__main__":
    main()
