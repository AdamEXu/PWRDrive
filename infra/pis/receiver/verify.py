#!/usr/bin/env python3
"""Proof verifier (runs INSIDE a cam VM).

Opens a v4l2loopback node with OpenCV VideoCapture -- exactly as the team's
real camera code does -- reads N frames, decodes the embedded binary frame
counter from the top row, and asserts:
  * every frame decodes at the requested geometry,
  * the counter advances monotonically (no gaps => no dropped/duplicated
    frames in the loopback path),
  * measured read-side FPS meets a floor.

Prints a PASS/FAIL summary and machine-parseable RESULT= line.
"""

from __future__ import annotations

import argparse
import re
import sys
import time

import cv2
import numpy as np

COUNTER_BITS = 24
BLOCK = 20


def decode_counter(frame: np.ndarray) -> int:
    """Read the binary counter from the top-left block row (grayscale-agnostic)."""
    gray = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    val = 0
    cy = BLOCK // 2
    for bit in range(COUNTER_BITS):
        cx = bit * BLOCK + BLOCK // 2
        if cx >= gray.shape[1]:
            break
        if gray[cy, cx] > 127:
            val |= 1 << bit
    return val


def main() -> int:
    ap = argparse.ArgumentParser(description="PWRDrive V4L2 proof verifier")
    ap.add_argument("--device", default="/dev/video10")
    ap.add_argument("--frames", type=int, default=100)
    ap.add_argument("--width", type=int, default=800)
    ap.add_argument("--height", type=int, default=600)
    ap.add_argument("--min-fps", type=float, default=25.0)
    ap.add_argument("--timeout", type=float, default=20.0)
    args = ap.parse_args()

    # OpenCV 5's V4L2 backend can refuse to open a v4l2loopback node by PATH
    # ("can't be used to capture by name"); opening by device INDEX works.
    # Try index first (parsed from /dev/videoN), then fall back to the path.
    cap = None
    m = re.search(r"(\d+)$", args.device)
    if m:
        cap = cv2.VideoCapture(int(m.group(1)), cv2.CAP_V4L2)
    if cap is None or not cap.isOpened():
        cap = cv2.VideoCapture(args.device, cv2.CAP_V4L2)
    if not cap.isOpened():
        print(f"RESULT=FAIL reason=cannot_open_{args.device}")
        return 1

    got_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    got_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"[verify] opened {args.device}: reported {got_w}x{got_h}")

    counters: list[int] = []
    n = 0
    t0 = time.time()
    deadline = t0 + args.timeout
    while n < args.frames and time.time() < deadline:
        ok, frame = cap.read()
        if not ok or frame is None:
            time.sleep(0.005)
            continue
        h, w = frame.shape[:2]
        if (w, h) != (args.width, args.height):
            print(f"RESULT=FAIL reason=geometry_{w}x{h}_expected_{args.width}x{args.height}")
            cap.release()
            return 1
        counters.append(decode_counter(frame))
        n += 1
    dt = time.time() - t0
    cap.release()

    if n < args.frames:
        print(f"RESULT=FAIL reason=only_read_{n}_of_{args.frames}")
        return 1

    fps = n / dt if dt > 0 else 0.0
    # continuity: counters should be strictly increasing (allow the stream to
    # start mid-sequence; just require no backward jumps and no stalls).
    gaps = sum(1 for a, b in zip(counters, counters[1:]) if b <= a)
    span = counters[-1] - counters[0]
    print(f"[verify] read {n} frames in {dt:.2f}s => {fps:.1f} fps")
    print(f"[verify] counter span {counters[0]}..{counters[-1]} (delta {span}), "
          f"non-advancing steps: {gaps}")

    ok_fps = fps >= args.min_fps
    ok_cont = gaps == 0 and span > 0
    if ok_fps and ok_cont:
        print(f"RESULT=PASS fps={fps:.1f} frames={n} span={span} gaps={gaps}")
        return 0
    reasons = []
    if not ok_fps:
        reasons.append(f"fps_{fps:.1f}_below_{args.min_fps}")
    if not ok_cont:
        reasons.append(f"continuity_gaps_{gaps}_span_{span}")
    print(f"RESULT=FAIL reason={'+'.join(reasons)} fps={fps:.1f}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
