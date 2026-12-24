"""Frame bridge: FrameExport → TCP → in-VM receivers → /dev/videoN → REAL april-server.

The transport half of perception-in-the-loop (perception_plan.md §2). ``FeederSink``
implements the :class:`~pwrdrive.perception.frame_export.FrameSink` contract and streams
each camera's distorted BGR frames — as MJPG, over the feeder wire protocol
(``infra/pis/receiver/receiver.py``: 32-byte handshake, then ``(u32 len, u64 stamp_ns,
jpeg)`` per frame) — to the ``pwrdrive-receiver`` daemon inside the owning cam VM, which
pipes them through ffmpeg into the v4l2loopback device the team's UNMODIFIED april-server
holds open via cscore.

Camera → VM/port mapping (infra/pis/README.md topology; the udev rules inside the VMs
map the loopback devices to the ``/dev/usb_camN`` paths the real config pins):

    front_left   → agatha-king (192.168.252.3) :5010 → /dev/video10 → usb_cam1
    rear_left    → agatha-king (192.168.252.3) :5011 → /dev/video11 → usb_cam3
    front_right  → tynan       (192.168.252.4) :5010 → /dev/video10 → usb_cam1
    rear_right   → tynan       (192.168.252.4) :5011 → /dev/video11 → usb_cam4

Threading: ``push`` (called on the FrameExport worker thread, all four cameras
sequentially) only swaps the frame into a per-camera latest-wins slot — O(1), never
blocks on the network. One sender thread per camera JPEG-encodes and ``sendall``s;
a slow or dead link therefore costs only THAT camera's freshness, never the export
rate of the others and never the physics loop. Senders reconnect with backoff forever
(the receivers accept one connection at a time and survive reconnects), so the bridge
can outlive VM restarts. All failures are counted + surfaced in ``stats()``, not raised.

Purity: numpy + cv2 + stdlib only (no MuJoCo) — importable anywhere, including tests
that point it at a local fake receiver socket.
"""

from __future__ import annotations

import contextlib
import socket
import struct
import threading
import time
from dataclasses import dataclass

import cv2
import numpy as np

# Wire protocol constants — MUST match infra/pis/{feeder/feeder.py,receiver/receiver.py}.
HANDSHAKE = struct.Struct("<4sIII8sI")
FRAME_HDR = struct.Struct("<IQ")
MAGIC = b"PWRD"
VERSION = 1

# camera name -> (host, port). infra/pis topology: agatha-king=.3, tynan=.4;
# receiver :5010 → /dev/video10 (front cams), :5011 → /dev/video11 (rear cams).
DEFAULT_CAMERA_ENDPOINTS: dict[str, tuple[str, int]] = {
    "front_left": ("192.168.252.3", 5010),
    "rear_left": ("192.168.252.3", 5011),
    "front_right": ("192.168.252.4", 5010),
    "rear_right": ("192.168.252.4", 5011),
}


@dataclass
class _CamStats:
    """Per-camera counters (single-writer: that camera's sender thread)."""

    sent: int = 0
    dropped: int = 0  # frames overwritten in the slot before the sender took them
    errors: int = 0  # connect/send failures (each triggers a reconnect)
    connected: bool = False
    last_send_wall: float = 0.0


class _LatestSlot:
    """Latest-wins single-frame mailbox (push thread writes, sender thread takes)."""

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._frame: tuple[np.ndarray, float] | None = None
        self._closed = False
        self.overwrites = 0

    def put(self, frame: np.ndarray, t_wall: float) -> None:
        with self._cond:
            if self._frame is not None:
                self.overwrites += 1
            self._frame = (frame, t_wall)
            self._cond.notify()

    def take(self, timeout: float) -> tuple[np.ndarray, float] | None:
        deadline = time.perf_counter() + timeout
        with self._cond:
            while not self._closed:
                if self._frame is not None:
                    frame, self._frame = self._frame, None
                    return frame
                remaining = deadline - time.perf_counter()
                if remaining <= 0 or not self._cond.wait(remaining):
                    return None
            return None

    def close(self) -> None:
        with self._cond:
            self._closed = True
            self._cond.notify_all()


class FeederSink:
    """A :class:`FrameSink` that streams frames to the in-VM receivers (MJPG over TCP).

    ``endpoints`` maps camera name → ``(host, port)``; cameras absent from the map are
    silently ignored (counted in ``stats()['unmapped']``). ``connect_timeout`` bounds each
    TCP connect attempt; ``reconnect_delay`` is the backoff after a failure.
    """

    def __init__(
        self,
        endpoints: dict[str, tuple[str, int]] | None = None,
        *,
        width: int = 800,
        height: int = 600,
        jpeg_quality: int = 90,
        connect_timeout: float = 3.0,
        reconnect_delay: float = 1.0,
    ) -> None:
        self._endpoints = dict(DEFAULT_CAMERA_ENDPOINTS if endpoints is None else endpoints)
        self._w, self._h = int(width), int(height)
        self._quality = int(jpeg_quality)
        self._connect_timeout = float(connect_timeout)
        self._reconnect_delay = float(reconnect_delay)
        self._slots = {cam: _LatestSlot() for cam in self._endpoints}
        self._stats = {cam: _CamStats() for cam in self._endpoints}
        self._unmapped = 0
        self._closed = False
        self._threads: list[threading.Thread] = []
        for cam in self._endpoints:
            t = threading.Thread(
                target=self._sender, args=(cam,), name=f"feeder-{cam}", daemon=True
            )
            self._threads.append(t)
            t.start()

    # -- FrameSink contract ---------------------------------------------------------------

    def push(self, camera_name: str, frame_bgr: np.ndarray, t_wall: float) -> None:
        """Hand a distorted BGR frame to ``camera_name``'s sender (O(1), never blocks)."""
        slot = self._slots.get(camera_name)
        if slot is None:
            self._unmapped += 1
            return
        slot.put(frame_bgr, t_wall)

    def close(self) -> None:
        self._closed = True
        for slot in self._slots.values():
            slot.close()
        for t in self._threads:
            t.join(timeout=2.0)

    # -- sender thread (one per camera) -----------------------------------------------------

    def _sender(self, cam: str) -> None:
        host, port = self._endpoints[cam]
        slot = self._slots[cam]
        st = self._stats[cam]
        sock: socket.socket | None = None
        while not self._closed:
            frame = slot.take(timeout=0.2)
            if frame is None:
                continue
            bgr, t_wall = frame
            try:
                if sock is None:
                    sock = self._connect(host, port)
                    st.connected = True
                ok, buf = cv2.imencode(
                    ".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), self._quality]
                )
                if not ok:
                    raise RuntimeError("jpeg encode failed")
                payload = buf.tobytes()
                hdr = FRAME_HDR.pack(len(payload), int(t_wall * 1e9))
                sock.sendall(hdr + payload)
                st.sent += 1
                st.last_send_wall = time.time()
            except (OSError, RuntimeError):
                st.errors += 1
                st.connected = False
                if sock is not None:
                    with contextlib.suppress(OSError):
                        sock.close()
                    sock = None
                # Backoff, but stay responsive to close(); slot keeps only the newest frame
                # meanwhile, so we come back with fresh data, never a stale backlog.
                time.sleep(min(self._reconnect_delay, 1.0))
        if sock is not None:
            with contextlib.suppress(OSError):
                sock.close()

    def _connect(self, host: str, port: int) -> socket.socket:
        sock = socket.create_connection((host, port), timeout=self._connect_timeout)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        sock.settimeout(self._connect_timeout)
        hs = HANDSHAKE.pack(MAGIC, VERSION, self._w, self._h, b"MJPG".ljust(8, b"\x00"), 0)
        sock.sendall(hs)
        return sock

    # -- observability -----------------------------------------------------------------------

    def stats(self) -> dict:
        """Snapshot of per-camera send counters (for the --perception status line)."""
        out: dict = {"unmapped": self._unmapped, "cameras": {}}
        for cam, st in self._stats.items():
            out["cameras"][cam] = {
                "sent": st.sent,
                "dropped": self._slots[cam].overwrites,
                "errors": st.errors,
                "connected": st.connected,
                "last_send_wall": st.last_send_wall,
            }
        return out

    @property
    def endpoints(self) -> dict[str, tuple[str, int]]:
        return dict(self._endpoints)
