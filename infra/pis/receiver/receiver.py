#!/usr/bin/env python3
"""PWRDrive camera receiver daemon (runs INSIDE a cam VM).

Listens on TCP for a feeder connection, negotiates geometry + pixel format via
a small handshake, then streams every received frame straight into a
v4l2loopback output device (/dev/videoN). Downstream, the team's real camera
code opens that same node with OpenCV / V4L2 and reads synthetic frames as if
they came from a USB camera.

Wire protocol (all integers little-endian):
  handshake (sent once by feeder, 32 bytes):
      magic   : 4s   b"PWRD"
      version : u32  == 1
      width   : u32
      height  : u32
      pixfmt  : 8s   ascii, nul-padded, one of YUYV / GRAY8 / MJPG
      reserved: u32
  then, repeated per frame:
      length  : u32  payload byte count
      stamp_ns: u64  host monotonic-ish send timestamp (ns) for latency probes
      payload : <length> bytes of raw frame data

The receiver echoes nothing per-frame (keeps it one-way + fast); latency is
measured VM-side by comparing stamp_ns against the local clock, and reported
via the --latency-log option.
"""

from __future__ import annotations

import argparse
import contextlib
import socket
import struct
import sys
import time

from v4l2_out import FRAME_BYTES, PIXFMT, V4L2Output

HANDSHAKE = struct.Struct("<4sIII8sI")  # 32 bytes
FRAME_HDR = struct.Struct("<IQ")  # length u32, stamp_ns u64
MAGIC = b"PWRD"
VERSION = 1


def _recvall(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("peer closed mid-frame")
        buf.extend(chunk)
    return bytes(buf)


def serve(device: str, host: str, port: int, latency_log: str | None) -> None:
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((host, port))
    srv.listen(1)
    print(f"[receiver] listening on {host}:{port} -> {device}", flush=True)

    with (
        open(latency_log, "w") if latency_log else contextlib.nullcontext()
    ) as latf:
        if latf:
            latf.write("frame_idx,latency_ms\n")
        try:
            while True:
                conn, addr = srv.accept()
                conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                print(f"[receiver] connection from {addr}", flush=True)
                try:
                    _handle_conn(conn, device, latf)
                except (ConnectionError, OSError) as e:
                    print(f"[receiver] connection ended: {e}", flush=True)
                finally:
                    conn.close()
        finally:
            srv.close()


def _handle_conn(conn: socket.socket, device: str, latf) -> None:
    raw = _recvall(conn, HANDSHAKE.size)
    magic, version, width, height, pixfmt_b, _ = HANDSHAKE.unpack(raw)
    if magic != MAGIC or version != VERSION:
        raise ConnectionError(f"bad handshake magic={magic!r} version={version}")
    pixfmt = pixfmt_b.rstrip(b"\x00").decode("ascii")
    if pixfmt not in PIXFMT:
        raise ConnectionError(f"unsupported pixfmt {pixfmt!r}")

    expected = FRAME_BYTES[pixfmt](width, height)
    print(
        f"[receiver] stream {width}x{height} {pixfmt} "
        f"(expect {expected} B/frame)" if expected else
        f"[receiver] stream {width}x{height} {pixfmt} (variable size)",
        flush=True,
    )

    out = V4L2Output(device, width, height, pixfmt)
    idx = 0
    t0 = time.time()
    try:
        while True:
            hdr = _recvall(conn, FRAME_HDR.size)
            length, stamp_ns = FRAME_HDR.unpack(hdr)
            payload = _recvall(conn, length)
            if expected is not None and length != expected:
                raise ConnectionError(
                    f"frame {idx}: got {length} B, expected {expected}"
                )
            out.write(payload)
            if latf is not None:
                lat_ms = (time.time_ns() - stamp_ns) / 1e6
                latf.write(f"{idx},{lat_ms:.3f}\n")
            idx += 1
            if idx % 100 == 0:
                dt = time.time() - t0
                print(
                    f"[receiver] {idx} frames, {idx / dt:.1f} fps in", flush=True
                )
    finally:
        out.close()
        print(f"[receiver] wrote {idx} frames to {device}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="PWRDrive V4L2 camera receiver")
    ap.add_argument("--device", default="/dev/video10")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=5010)
    ap.add_argument(
        "--latency-log",
        default=None,
        help="write per-frame host->VM latency (ms) to this CSV",
    )
    args = ap.parse_args()
    try:
        serve(args.device, args.host, args.port, args.latency_log)
    except KeyboardInterrupt:
        print("\n[receiver] shutdown", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
