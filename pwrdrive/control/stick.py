"""The driver's flightstick over HID: 10f5:7055 with the F2 firmware in PC mode, input report 1
of 51 bytes, about 200 reports a second even at rest.

Ported from `pwrdrive/dash_sim/stick.py` at 8e3ade5 (feat/dash-sim-stick) without the trim wheel.
Read only, and opened shared: the dashboard reads the stick at the same time and is the only
program allowed to send it reports. An output report with byte 32 = 0x01 on interface 0 to 4
corrupts the stick's input.
"""

from __future__ import annotations

import contextlib
import ctypes
import math
import struct
import sys
import threading
import time
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

VID, PID = 0x10F5, 0x7055
USAGE_PAGE, USAGE_JOYSTICK = 0x01, 0x04
REPORT_ID, REPORT_LEN = 0x01, 51
AXES = 8
BUTTONS = 32
BUTTONS_AT = 18
READ_SIZE = 64
READ_TIMEOUT_MS = 50
STALE_S = 0.1
REOPEN_S = 0.5
SILENT_S = 1.0
DRIVE_DEADBAND = 0.05
REPORTS_KEPT = 4096
DEVICE_ERRORS = (OSError, ValueError, RuntimeError)


def ns(seconds: float) -> int:
    return round(seconds * 1e9)


@dataclass(frozen=True, slots=True)
class Sample:
    t: int  # time.monotonic_ns() when read
    axes: tuple[float, ...]  # HID X, Y, Z, Rx, Ry, Rz, Slider, Dial: WPILib axes 0 to 7, -1 to 1
    buttons: int  # bit i: WPILib button i (0-based), HID button i + 1


def decode(report: Sequence[int], t: int) -> Sample | None:
    if len(report) != REPORT_LEN or report[0] != REPORT_ID:
        return None
    data = bytes(report)
    axes = tuple(
        min(1.0, max(-1.0, 2.0 * v / 65535.0 - 1.0))
        for v in struct.unpack_from(f"<{AXES}H", data, 1)
    )
    return Sample(t, axes, int.from_bytes(data[BUTTONS_AT : BUTTONS_AT + 4], "little"))


def deadband(v: float, band: float = DRIVE_DEADBAND) -> float:
    """The robot's `LocalMath.deadband`: zero inside the band, then rescaled to reach 1."""
    if abs(v) <= band:
        return 0.0
    return math.copysign((abs(v) - band) / (1.0 - band), v)


@dataclass(frozen=True, slots=True)
class Stick:
    """Field-relative raw deflections, -1 to 1: x away from our driver station on blue, y to the
    left, r counter-clockwise."""

    x: float = 0.0
    y: float = 0.0
    r: float = 0.0


@dataclass(frozen=True, slots=True)
class Binding:
    """2026Rebuilt's `SwerveMoveTeleop` on one stick: forward = -axis 1, left = -axis 0,
    counter-clockwise = -axis 2 (the robot takes that one from its left stick). Each flip
    negates that axis."""

    forward: int = 1
    strafe: int = 0
    twist: int = 2
    flip_forward: bool = False
    flip_strafe: bool = False
    flip_twist: bool = False

    def __post_init__(self):
        for axis in (self.forward, self.strafe, self.twist):
            if not 0 <= axis < AXES:
                raise ValueError(f"axis {axis} is not one of the stick's 0 to {AXES - 1}")

    def stick(self, s: Sample) -> Stick:
        return Stick(
            -s.axes[self.forward] * (-1.0 if self.flip_forward else 1.0),
            -s.axes[self.strafe] * (-1.0 if self.flip_strafe else 1.0),
            -s.axes[self.twist] * (-1.0 if self.flip_twist else 1.0),
        )


class Device(Protocol):
    def read(self, timeout_ms: int) -> Sequence[int]: ...

    def close(self) -> None: ...


class Hid(Protocol):
    def find(self) -> Any | None:
        """The stick's joystick interface, or None."""

    def open(self, found: Any) -> Device: ...

    def release(self) -> None:
        """Called last, by the thread that called `find`."""


class ReadOnly:
    """A HID device that can only be read and closed: it holds those two bound methods and offers
    nothing else, so no caller can reach a write, output or feature report through it."""

    __slots__ = ("_read", "_close")

    def __init__(self, device: Any):
        self._read, self._close = device.read, device.close

    def read(self, timeout_ms: int) -> Sequence[int]:
        return self._read(READ_SIZE, timeout_ms)

    def close(self) -> None:
        self._close()


class Darwin:
    """The macOS calls that hidapi's library exports and its Python module does not."""

    def __init__(self, lib: Any):
        try:
            self._init, self._exit = lib.hid_init, lib.hid_exit
            self._set = lib.hid_darwin_set_open_exclusive
            self._get = lib.hid_darwin_get_open_exclusive
        except AttributeError as e:
            raise RuntimeError("this hidapi cannot open devices shared on macOS") from e
        self._init.argtypes, self._init.restype = [], ctypes.c_int
        self._exit.argtypes, self._exit.restype = [], ctypes.c_int
        self._set.argtypes, self._set.restype = [ctypes.c_int], None
        self._get.argtypes, self._get.restype = [], ctypes.c_int

    def restart(self) -> None:
        self._exit()

    def share(self) -> bool:
        """`hid_open_path` calls `hid_init`, which sets exclusive mode if hidapi is not running
        yet, so shared mode holds only when it is set after hidapi has started."""
        if self._init() != 0:
            return False
        self._set(0)
        return self.shared()

    def shared(self) -> bool:
        return self._get() == 0


# hidapi's device manager and its exclusive mode are one per process, without a lock of their own.
HIDAPI = threading.Lock()


def serial(found: dict) -> str:
    return found.get("serial_number") or ""


class HidApi:
    """The `hidapi` package. `find` starts hidapi afresh on the calling thread: on macOS its
    device list is updated by the run loop of the thread that initialised it, and `import hid`
    initialises it on the main thread, so a replugged stick could stay invisible to the reader.
    Every open sets macOS's exclusive mode off and checks it before and after.

    hidapi keeps that thread's run loop without retaining it, and `import hid` registers a
    `hid_exit` at interpreter exit that detaches from it. The thread must call `release` before it
    ends, or that `hid_exit` uses a freed run loop and crashes.

    The first stick opened is the only one it finds from then on. Without serial numbers a stick
    that comes back at a new path is taken for it unless it was already there beside it."""

    def __init__(self, module: Any = None, darwin: Any = None):
        if module is None:
            import hid as module
        self.hid = module
        self.darwin = darwin
        if darwin is None and sys.platform == "darwin":
            self.darwin = Darwin(ctypes.CDLL(module.__file__))
        self._chosen: dict | None = None
        self._seen: set[bytes] = set()
        self._others: set[bytes] = set()
        with HIDAPI:
            if self.darwin is not None:
                self.darwin.restart()

    def find(self) -> dict | None:
        with HIDAPI:
            if self.darwin is not None:
                self.darwin.restart()
            listed = self.hid.enumerate(VID, PID)
        joystick = (USAGE_PAGE, USAGE_JOYSTICK)
        found = [d for d in listed if (d["usage_page"], d["usage"]) == joystick]
        found.sort(key=lambda d: (d["interface_number"] < 0, d["interface_number"], d["path"]))
        self._seen = {d["path"] for d in found}
        if self._chosen is not None:
            found = self._mine(found, self._chosen)
        return found[0] if found else None

    def _mine(self, found: list[dict], chosen: dict) -> list[dict]:
        same = [d for d in found if serial(d) == serial(chosen)]
        return [d for d in same if d["path"] == chosen["path"]] or [
            d for d in same if d["path"] not in self._others
        ]

    def open(self, found: dict) -> Device:
        with HIDAPI:
            if self.darwin is not None and not self.darwin.share():
                raise OSError("hidapi would open the stick exclusively")
            device = self.hid.device()
            device.open_path(found["path"])
            if self.darwin is not None and not self.darwin.shared():
                device.close()
                raise OSError("hidapi opened the stick exclusively, closed it again")
        self._chosen, self._others = found, self._seen - {found["path"]}
        return ReadOnly(device)

    def release(self) -> None:
        with HIDAPI:
            if self.darwin is not None:
                self.darwin.restart()


def describe(found: Any) -> str:
    name = found.get("product_string") or "flightstick"
    return (
        f"{name} {VID:04x}:{PID:04x}, interface {found.get('interface_number')}, "
        f"serial {serial(found) or 'none'}, path {found['path'].decode(errors='replace')}"
    )


def say(text: str) -> None:
    print(f"flightstick: {text}", file=sys.stderr, flush=True)


class StickReader:
    """Reads the stick on its own thread at the device's rate and keeps every report until the
    sim loop takes them. When the stick goes away it says so once, and keeps trying to open it
    again until reports come."""

    def __init__(
        self,
        hid: Hid,
        clock: Callable[[], int] = time.monotonic_ns,
        report: Callable[[str], None] = say,
        reopen_s: float = REOPEN_S,
        silent_s: float = SILENT_S,
    ):
        self._hid, self.clock, self._say = hid, clock, report
        self._reopen_s, self._silent_s = reopen_s, silent_s
        self._lock = threading.Lock()
        self._latest: Sample | None = None
        self._new: deque[Sample | None] = deque(maxlen=REPORTS_KEPT)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._trouble_said = False
        self._reports = 0

    @property
    def reports(self) -> int:
        with self._lock:
            return self._reports

    def start(self) -> StickReader:
        self._thread = threading.Thread(target=self._run, name="flightstick", daemon=True)
        self._thread.start()
        return self

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    def latest(self) -> Sample | None:
        with self._lock:
            return self._latest

    def take(self) -> list[Sample | None]:
        """Every report since the last call, oldest first, and None where the stick was lost."""
        with self._lock:
            out = list(self._new)
            self._new.clear()
            return out

    def _trouble(self, text: str) -> None:
        if not self._trouble_said:
            self._trouble_said = True
            self._say(f"{text}; looking for it every {self._reopen_s:.1f} s")

    def _open(self) -> tuple[Device | None, Any]:
        try:
            found = self._hid.find()
            if found is None:
                self._trouble(f"not found ({VID:04x}:{PID:04x} in PC mode)")
                return None, None
            return self._hid.open(found), found
        except DEVICE_ERRORS as e:
            self._trouble(f"cannot open ({e})")
            return None, None

    def _lost(self, device: Device, why: str) -> None:
        with self._lock:
            self._latest = None
            self._new.append(None)
        with contextlib.suppress(*DEVICE_ERRORS):
            device.close()
        if self.reports:
            self._trouble(f"LOST: {why}, commanding zero motion")
        else:
            self._trouble(f"opened but it has not reported ({why}); it is not in control yet and "
                          "a keyboard fallback still drives")  # fmt: skip
        self._stop.wait(self._reopen_s)

    def _heard(self, sample: Sample, found: Any, first: bool) -> None:
        if first:
            self._say(f"{'back' if self.reports else 'opened'}: {describe(found)}, "
                      "shared, read only")  # fmt: skip
            self._trouble_said = False
        with self._lock:
            self._latest = sample
            self._new.append(sample)
            self._reports += 1

    def _run(self) -> None:
        try:
            self._read_until_stopped()
        finally:
            self._hid.release()

    def _read_until_stopped(self) -> None:
        device: Device | None = None
        found: Any = None
        heard, first = 0, True
        while not self._stop.is_set():
            if device is None:
                device, found = self._open()
                if device is None:
                    self._stop.wait(self._reopen_s)
                    continue
                heard, first = self.clock(), True
            try:
                data = device.read(READ_TIMEOUT_MS)
            except DEVICE_ERRORS as e:
                self._lost(device, str(e))
                device = None
                continue
            now = self.clock()
            sample = decode(data, now) if data else None
            if sample is not None:
                self._heard(sample, found, first)
                heard, first = now, False
            elif now - heard >= ns(self._silent_s):
                self._lost(device, f"no input report for {self._silent_s:.1f} s")
                device = None
        if device is not None:
            with contextlib.suppress(*DEVICE_ERRORS):
                device.close()
