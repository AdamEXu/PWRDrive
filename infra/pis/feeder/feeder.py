#!/usr/bin/env python3
"""PWRDrive camera feeder (runs on the HOST Mac).

Renders synthetic frames and streams them over TCP to a receiver daemon inside
a cam VM, which writes them into a v4l2loopback device. Used both as the
production stand-in for real cameras and as the proof harness.

Each frame carries a machine-readable frame counter encoded into pixels (a row
of on/off blocks along the top = binary counter) plus a big human-readable
number, so the VM-side verifier can confirm frame continuity and content.

Pixel formats: YUYV, GRAY8, MJPG (chosen per --pixfmt; the receiver is told via
the handshake).
"""

from __future__ import annotations

import argparse
import socket
import struct
import sys
import time

import cv2
import numpy as np

HANDSHAKE = struct.Struct("<4sIII8sI")
FRAME_HDR = struct.Struct("<IQ")
MAGIC = b"PWRD"
VERSION = 1

COUNTER_BITS = 24  # frames 0 .. 16.7M before wrap
BLOCK = 20  # px per counter block along the top edge


def render_bgr(idx: int, w: int, h: int) -> np.ndarray:
    """Render one BGR frame with an embedded, decodable frame counter."""
    img = np.zeros((h, w, 3), dtype=np.uint8)
    # moving gradient background so motion is visually obvious (do the maths in
    # a wide dtype, then wrap to uint8 -- numpy 2.x forbids uint8+int overflow).
    grad = ((np.linspace(0, 255, w).astype(np.int32) + idx) % 256).astype(np.uint8)
    img[:, :, 0] = grad  # blue ramp
    img[:, :, 1] = np.uint8((idx * 2) % 256)  # green pulse
    img[:, :, 2] = np.linspace(0, 255, h).astype(np.uint8)[:, None]  # red ramp

    # binary counter as high-contrast blocks along the very top row
    for bit in range(COUNTER_BITS):
        on = (idx >> bit) & 1
        val = 255 if on else 0
        x0 = bit * BLOCK
        img[0:BLOCK, x0 : x0 + BLOCK] = (val, val, val)

    # human-readable number
    cv2.putText(
        img, f"{idx:06d}", (30, h // 2),
        cv2.FONT_HERSHEY_SIMPLEX, 3.0, (255, 255, 255), 6, cv2.LINE_AA,
    )
    return img


def bgr_to_payload(img: np.ndarray, pixfmt: str) -> bytes:
    if pixfmt == "YUYV":
        yuyv = cv2.cvtColor(img, cv2.COLOR_BGR2YUV_YUY2)
        return yuyv.tobytes()
    if pixfmt == "GRAY8":
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        return gray.tobytes()
    if pixfmt == "MJPG":
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
        if not ok:
            raise RuntimeError("jpeg encode failed")
        return buf.tobytes()
    raise ValueError(f"unsupported pixfmt {pixfmt!r}")


def run(host: str, port: int, w: int, h: int, pixfmt: str, fps: float, count: int) -> None:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    print(f"[feeder] connecting to {host}:{port} ...", flush=True)
    sock.connect((host, port))
    hs = HANDSHAKE.pack(
        MAGIC, VERSION, w, h, pixfmt.encode("ascii").ljust(8, b"\x00"), 0
    )
    sock.sendall(hs)
    print(f"[feeder] streaming {w}x{h} {pixfmt} @ {fps} fps, count={count}", flush=True)

    period = 1.0 / fps if fps > 0 else 0.0
    idx = 0
    t_start = time.time()
    next_t = t_start
    try:
        while count <= 0 or idx < count:
            img = render_bgr(idx, w, h)
            payload = bgr_to_payload(img, pixfmt)
            hdr = FRAME_HDR.pack(len(payload), time.time_ns())
            sock.sendall(hdr + payload)
            idx += 1
            if period:
                next_t += period
                sleep = next_t - time.time()
                if sleep > 0:
                    time.sleep(sleep)
        dt = time.time() - t_start
        print(f"[feeder] sent {idx} frames in {dt:.2f}s ({idx / dt:.1f} fps)", flush=True)
    finally:
        sock.close()


def main() -> int:
    ap = argparse.ArgumentParser(description="PWRDrive host camera feeder")
    ap.add_argument("--host", required=True, help="cam VM IP")
    ap.add_argument("--port", type=int, default=5010)
    ap.add_argument("--width", type=int, default=800)
    ap.add_argument("--height", type=int, default=600)
    ap.add_argument("--pixfmt", default="YUYV", choices=["YUYV", "GRAY8", "MJPG"])
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--count", type=int, default=0, help="0 = stream forever")
    args = ap.parse_args()
    try:
        run(args.host, args.port, args.width, args.height, args.pixfmt, args.fps, args.count)
    except KeyboardInterrupt:
        print("\n[feeder] stopped", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
