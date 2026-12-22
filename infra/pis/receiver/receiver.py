#!/usr/bin/env python3
"""PWRDrive camera receiver daemon (runs INSIDE a cam VM).

Listens on TCP for a feeder connection, negotiates geometry + pixel format via
a small handshake, then streams the LATEST received frame into a v4l2loopback
output device (/dev/videoN) by piping it through **ffmpeg** at a fixed high rate.
Downstream, the team's real camera code (robotpy-cscore UsbCamera + CvSink) opens
that same node and reads the synthetic frames as if from a USB camera.

Why ffmpeg instead of a raw write() to the device?
  v4l2loopback's capture side (what cscore uses) allocates buffers via
  VIDIOC_REQBUFS/mmap. A writer that holds the device with the raw write() API
  (or O_RDWR) makes the capture-side REQBUFS return EBUSY, so cscore can never
  grab a frame. ffmpeg's `-f v4l2` output uses the streaming API that coexists
  cleanly with an mmap capture consumer. This was the project's #1 risk; ffmpeg
  is the proven-working transport. (See infra/pis/README.md "Camera stack".)

Why re-push the LATEST frame at --push-hz (default 90) instead of writing each
frame once as it arrives?
  The v4l2loopback ring (max_buffers) serves the capture side FIFO. cscore's
  MJPEG-decode consumer runs slower than the feeder's per-frame arrival rate, so
  writing one frame per arrival lets the ring back up and the frame cscore hands
  the detector goes STALE by roughly one frame period (measured: p50 ~50-65 ms,
  p90 ~120-200 ms at a 20 fps feed). Because the real april-server timestamps
  each tag at PUBLISH wall-clock (not at frame capture), that staleness maps 1:1
  into the fused-pose vision latency L, and error ≈ speed·L. The real OV2311
  delivers ~100 fps into cscore regardless of scene motion; a sim that only feeds
  the loopback at the render rate (~20 fps) is the infidelity. So we decouple the
  loopback rate from the arrival rate: a reader thread keeps the newest frame in a
  latest-wins slot, and a writer loop re-pushes that frame into ffmpeg at
  --push-hz. New content therefore reaches ffmpeg within one push period (~11 ms),
  collapsing the ring staleness toward the real camera's tens of ms (measured with
  the fix: p50 ~6 ms, p90 ~36 ms) with no extra network traffic (the vmnet still
  carries only the feeder's real frames). --push-hz 0 restores write-on-arrival.

Wire protocol (little-endian):
  handshake (32 bytes): magic b"PWRD", version u32==1, width u32, height u32,
                        pixfmt 8s (YUYV/GRAY8/MJPG), reserved u32
  per frame:            length u32, stamp_ns u64, payload[length]

For MJPG the payload is a JPEG that ffmpeg copies straight through. For raw
formats (YUYV/GRAY8) ffmpeg ingests the raw plane and outputs the same fourcc
to v4l2. Latency (host send stamp -> VM receive) is logged per frame.
"""

from __future__ import annotations

import argparse
import select
import socket
import struct
import subprocess
import sys
import threading
import time

HANDSHAKE = struct.Struct("<4sIII8sI")
FRAME_HDR = struct.Struct("<IQ")
MAGIC = b"PWRD"
VERSION = 1

# map our pixfmt -> (ffmpeg input args, ffmpeg output pixel/codec args)
# input: how ffmpeg should read the byte stream we pipe to its stdin
# output: how ffmpeg writes into the v4l2 device
FF_INPUT = {
    "MJPG": ["-f", "mjpeg"],
    "YUYV": ["-f", "rawvideo", "-pix_fmt", "yuyv422"],
    "GRAY8": ["-f", "rawvideo", "-pix_fmt", "gray"],
}
FF_OUTPUT = {
    "MJPG": ["-c:v", "copy"],  # already JPEG; pass through
    "YUYV": ["-pix_fmt", "yuyv422"],
    "GRAY8": ["-pix_fmt", "gray"],
}


def _recvall(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("peer closed mid-frame")
        buf.extend(chunk)
    return bytes(buf)


def _spawn_ffmpeg(device: str, width: int, height: int, pixfmt: str, fps: int):
    """Start ffmpeg reading frames from stdin and writing to the v4l2 device."""
    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error",
        "-use_wallclock_as_timestamps", "1",
        *FF_INPUT[pixfmt],
    ]
    # rawvideo needs explicit geometry + rate; mjpeg carries its own dimensions
    if pixfmt != "MJPG":
        cmd += ["-video_size", f"{width}x{height}", "-framerate", str(fps)]
    cmd += [
        "-i", "-",
        *FF_OUTPUT[pixfmt],
        "-f", "v4l2", device,
    ]
    print(f"[receiver] launching: {' '.join(cmd)}", flush=True)
    return subprocess.Popen(cmd, stdin=subprocess.PIPE)


def serve(
    device: str, host: str, port: int, fps: int, push_hz: float, latency_log: str | None
) -> None:
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((host, port))
    srv.listen(1)
    print(f"[receiver] listening on {host}:{port} -> {device} (push_hz={push_hz})", flush=True)

    latf = open(latency_log, "w") if latency_log else None
    if latf:
        latf.write("frame_idx,latency_ms\n")

    try:
        while True:
            conn, addr = srv.accept()
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            print(f"[receiver] connection from {addr}", flush=True)
            try:
                _handle_conn(conn, device, fps, push_hz, latf)
            except (ConnectionError, OSError, BrokenPipeError) as e:
                print(f"[receiver] connection ended: {e}", flush=True)
            finally:
                conn.close()
    finally:
        if latf:
            latf.close()
        srv.close()


def _writer_loop(ff, slot: "_LatestFrame", push_hz: float, stop: threading.Event) -> None:
    """Re-push the newest received payload into ffmpeg at push_hz (latest-wins).

    Keeps the v4l2loopback ring fed with the freshest frame so cscore's slower
    consumer never hands the detector a stale buffered frame (see module docstring).
    Writes nothing until the first frame arrives; on feeder silence it keeps the last
    frame live (a frozen camera), exactly as a real sensor would."""
    period = 1.0 / push_hz
    fd = ff.stdin.fileno()
    next_t = time.perf_counter()
    while not stop.is_set():
        payload = slot.get()
        if payload is not None:
            # Only push if ffmpeg's stdin pipe is ready to take a whole frame without
            # blocking. If it isn't, SKIP this tick: the current frame is already the
            # newest thing in the ring, so a dropped duplicate costs nothing — and this
            # is what stops an overdriven writer from stalling on flush() and then
            # bursting queued duplicates into the ring (which spikes staleness).
            if select.select([], [fd], [], 0)[1]:
                try:
                    ff.stdin.write(payload)
                    ff.stdin.flush()
                except (BrokenPipeError, OSError):
                    return
        next_t += period
        delay = next_t - time.perf_counter()
        if delay > 0:
            time.sleep(delay)
        else:
            next_t = time.perf_counter()  # fell behind; resync, don't burst


class _LatestFrame:
    """Single-slot latest-wins mailbox for the newest JPEG/raw payload (bytes)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._payload: bytes | None = None

    def put(self, payload: bytes) -> None:
        with self._lock:
            self._payload = payload

    def get(self) -> bytes | None:
        with self._lock:
            return self._payload


def _handle_conn(
    conn: socket.socket, device: str, fps: int, push_hz: float, latf
) -> None:
    raw = _recvall(conn, HANDSHAKE.size)
    magic, version, width, height, pixfmt_b, _ = HANDSHAKE.unpack(raw)
    if magic != MAGIC or version != VERSION:
        raise ConnectionError(f"bad handshake magic={magic!r} version={version}")
    pixfmt = pixfmt_b.rstrip(b"\x00").decode("ascii")
    if pixfmt not in FF_INPUT:
        raise ConnectionError(f"unsupported pixfmt {pixfmt!r}")
    print(f"[receiver] stream {width}x{height} {pixfmt} -> ffmpeg -> {device}", flush=True)

    ff = _spawn_ffmpeg(device, width, height, pixfmt, fps)
    slot = _LatestFrame() if push_hz > 0 else None
    stop = threading.Event()
    writer: threading.Thread | None = None
    if slot is not None:
        writer = threading.Thread(
            target=_writer_loop, args=(ff, slot, push_hz, stop), name="ff-writer", daemon=True
        )
        writer.start()
    idx = 0
    t0 = time.time()
    try:
        while True:
            hdr = _recvall(conn, FRAME_HDR.size)
            length, stamp_ns = FRAME_HDR.unpack(hdr)
            payload = _recvall(conn, length)
            if slot is not None:
                slot.put(payload)  # writer thread re-pushes it at push_hz
            else:
                ff.stdin.write(payload)  # legacy write-on-arrival (push_hz=0)
                ff.stdin.flush()
            if latf is not None:
                latf.write(f"{idx},{(time.time_ns() - stamp_ns) / 1e6:.3f}\n")
            idx += 1
            if idx % 100 == 0:
                if latf is not None:
                    latf.flush()
                dt = time.time() - t0
                print(f"[receiver] {idx} frames, {idx / dt:.1f} fps in", flush=True)
    finally:
        stop.set()
        if writer is not None:
            writer.join(timeout=2)
        try:
            ff.stdin.close()
        except OSError:
            pass
        ff.terminate()
        try:
            ff.wait(timeout=3)
        except subprocess.TimeoutExpired:
            ff.kill()
        print(f"[receiver] piped {idx} frames to {device}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="PWRDrive V4L2 camera receiver")
    ap.add_argument("--device", default="/dev/video10")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=5010)
    ap.add_argument("--fps", type=int, default=30, help="declared framerate for raw ffmpeg input")
    ap.add_argument(
        "--push-hz",
        type=float,
        default=90.0,
        help="re-push the latest frame into ffmpeg at this rate to keep the v4l2loopback "
        "ring fresh (0 = legacy write-on-arrival). Mirrors the real 100 fps camera and "
        "collapses capture->grab staleness; see module docstring.",
    )
    ap.add_argument("--latency-log", default=None, help="write per-frame host->VM latency (ms) CSV")
    args = ap.parse_args()
    try:
        serve(args.device, args.host, args.port, args.fps, args.push_hz, args.latency_log)
    except KeyboardInterrupt:
        print("\n[receiver] shutdown", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
