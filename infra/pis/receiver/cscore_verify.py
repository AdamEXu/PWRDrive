#!/usr/bin/env python3
"""CSCore proof verifier (runs INSIDE a cam VM).

This is the *milestone* proof: the team's real camera code uses
robotpy-cscore (cscore.UsbCamera + CvSink), NOT cv2.VideoCapture, and requests
MJPEG 800x600. This script mirrors that exact path against a v4l2loopback
device, so a PASS here means the real code will read our synthetic frames.

It:
  1. opens the loopback node with cscore.UsbCamera,
  2. requests a VideoMode (pixel format from --pixfmt, default kMJPEG) at
     --width x --height,
  3. reports the VideoMode cscore *actually* negotiated (it may fall back),
  4. pulls frames through a CvSink (the BGR path the real code uses),
  5. decodes the embedded frame counter, checks continuity + fps.

Prints a machine-parseable RESULT= line.
"""

from __future__ import annotations

import argparse
import sys
import time

import cv2  # noqa: F401  (cscore's CvSink hands us numpy/cv2 frames)
import numpy as np

try:
    import cscore
except ImportError:
    print("RESULT=FAIL reason=cscore_not_installed")
    sys.exit(2)

COUNTER_BITS = 24
BLOCK = 20

PIXFMT_ENUM = {
    "MJPG": cscore.VideoMode.PixelFormat.kMJPEG,
    "YUYV": cscore.VideoMode.PixelFormat.kYUYV,
    "GRAY8": cscore.VideoMode.PixelFormat.kGray,
    "BGR": cscore.VideoMode.PixelFormat.kBGR,
}


def decode_counter(frame: np.ndarray) -> int:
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
    ap = argparse.ArgumentParser(description="PWRDrive cscore/CvSink proof")
    ap.add_argument("--device", default="/dev/video10")
    ap.add_argument("--pixfmt", default="MJPG", choices=list(PIXFMT_ENUM))
    ap.add_argument("--width", type=int, default=800)
    ap.add_argument("--height", type=int, default=600)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--frames", type=int, default=100)
    ap.add_argument("--min-fps", type=float, default=25.0)
    ap.add_argument("--timeout", type=float, default=25.0)
    args = ap.parse_args()

    cam = cscore.UsbCamera("proofcam", args.device)
    requested = cscore.VideoMode(
        PIXFMT_ENUM[args.pixfmt], args.width, args.height, args.fps
    )
    ok = cam.setVideoMode(requested)
    print(f"[cscore] setVideoMode({args.pixfmt} {args.width}x{args.height}@{args.fps}) -> {ok}")

    sink = cscore.CvSink("proofsink")
    sink.setSource(cam)

    # report the mode cscore actually negotiated
    got = cam.getVideoMode()
    pf_name = {v: k for k, v in PIXFMT_ENUM.items()}.get(got.pixelFormat, str(got.pixelFormat))
    print(f"[cscore] negotiated VideoMode: {pf_name} {got.width}x{got.height}@{got.fps}")

    frame = np.zeros((args.height, args.width, 3), dtype=np.uint8)
    counters: list[int] = []
    n = 0
    t0 = time.time()
    deadline = t0 + args.timeout
    while n < args.frames and time.time() < deadline:
        ts, frame = sink.grabFrame(frame, timeout=1.0)
        if ts == 0:
            # 0 => error/timeout; surface cscore's reason once
            err = sink.getError()
            if err:
                print(f"[cscore] grab error: {err}")
            continue
        h, w = frame.shape[:2]
        if (w, h) != (args.width, args.height):
            print(
                f"RESULT=FAIL reason=geometry_{w}x{h} "
                f"negotiated={pf_name}_{got.width}x{got.height}"
            )
            return 1
        counters.append(decode_counter(frame))
        n += 1
    dt = time.time() - t0

    if n < args.frames:
        print(f"RESULT=FAIL reason=only_grabbed_{n}_of_{args.frames} negotiated={pf_name}")
        return 1

    fps = n / dt if dt > 0 else 0.0
    gaps = sum(1 for a, b in zip(counters, counters[1:], strict=False) if b <= a)
    span = counters[-1] - counters[0]
    print(f"[cscore] grabbed {n} frames in {dt:.2f}s => {fps:.1f} fps")
    print(f"[cscore] counter span {counters[0]}..{counters[-1]} (delta {span}), "
          f"non-advancing steps: {gaps}")

    ok_fps = fps >= args.min_fps
    ok_cont = gaps == 0 and span > 0
    if ok_fps and ok_cont:
        print(f"RESULT=PASS negotiated={pf_name} fps={fps:.1f} frames={n} span={span} gaps={gaps}")
        return 0
    reasons = []
    if not ok_fps:
        reasons.append(f"fps_{fps:.1f}_below_{args.min_fps}")
    if not ok_cont:
        reasons.append(f"continuity_gaps_{gaps}_span_{span}")
    print(f"RESULT=FAIL reason={'+'.join(reasons)} negotiated={pf_name} fps={fps:.1f}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
