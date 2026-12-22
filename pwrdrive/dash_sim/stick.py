"""Our flightstick, read live: 10f5:7055 with the F2 firmware in PC mode, input report 1 of 51
bytes, about 200 reports a second even at rest.

Read only, and opened shared so that the dashboard can read it at the same time: on macOS hidapi
seizes a device unless told not to. Nothing here can write to the stick. The dashboard must stay
its only sender: an output report with byte 32 = 0x01 on interface 0 to 4 corrupts the stick's
input.

uv run python -m pwrdrive.dash_sim.stick              # report rate, axes and buttons for 5 s
"""

from __future__ import annotations

import argparse
import contextlib
import ctypes
import math
import struct
import sys
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from .fsd import CENTRED, Stick

VID, PID = 0x10F5, 0x7055
USAGE_PAGE, USAGE_JOYSTICK = 0x01, 0x04
REPORT_ID, REPORT_LEN = 0x01, 51
AXES = 8
BUTTONS_AT = 18
READ_SIZE = 64
READ_TIMEOUT_MS = 50
STALE_S = 0.1
REOPEN_S = 0.5
SILENT_S = 1.0
DRIVE_BUTTONS = (4, 5)
DRIVE_DEADBAND = 0.05


@dataclass(frozen=True, slots=True)
class Sample:
    t: float  # time.monotonic() when read
    axes: tuple[float, ...]  # HID X, Y, Z, Rx, Ry, Rz, Slider, Dial: WPILib axes 0 to 7, -1 to 1
    buttons: int  # bit i: WPILib button i (0-based), HID button i + 1


def decode(report: Sequence[int], t: float) -> Sample | None:
    if len(report) != REPORT_LEN or report[0] != REPORT_ID:
        return None
    data = bytes(report)
    axes = tuple(min(1.0, max(-1.0, 2.0 * v / 65535.0 - 1.0))
                 for v in struct.unpack_from(f"<{AXES}H", data, 1))  # fmt: skip
    return Sample(t, axes, int.from_bytes(data[BUTTONS_AT : BUTTONS_AT + 4], "little"))


def deadband(v: float, band: float = DRIVE_DEADBAND) -> float:
    """The robot's `LocalMath.deadband`: zero inside the band, then rescaled to reach 1."""
    if abs(v) <= band:
        return 0.0
    return math.copysign((abs(v) - band) / (1.0 - band), v)


@dataclass(frozen=True, slots=True)
class Binding:
    """2026Rebuilt's `SwerveMoveTeleop` on one stick. The robot drives field-relative with
    forward = -axis 1 and left = -axis 0 of the right stick (negated on red; our simulated robot
    is blue) and turns counter-clockwise with -axis 2 of the left stick; its drive buttons are B5
    and B6 (0-based 4 and 5) of the right stick. Here all three come from the one stick. Each
    flip negates that axis against these defaults."""

    forward: int = 1
    strafe: int = 0
    twist: int = 2
    flip_forward: bool = False
    flip_strafe: bool = False
    flip_twist: bool = False
    buttons: tuple[int, ...] = DRIVE_BUTTONS

    def __post_init__(self):
        for axis in (self.forward, self.strafe, self.twist):
            if not 0 <= axis < AXES:
                raise ValueError(f"axis {axis} is not one of the stick's 0 to {AXES - 1}")
        for b in self.buttons:
            if not 0 <= b < 32:
                raise ValueError(f"button {b} is not one of the stick's 0 to 31")

    def stick(self, s: Sample) -> Stick:
        """Field-relative raw deflections: x away from our driver station on blue, y to the
        left, r counter-clockwise."""
        forward = -s.axes[self.forward] * (-1.0 if self.flip_forward else 1.0)
        left = -s.axes[self.strafe] * (-1.0 if self.flip_strafe else 1.0)
        ccw = -s.axes[self.twist] * (-1.0 if self.flip_twist else 1.0)
        pressed = any(s.buttons >> b & 1 for b in self.buttons)
        return Stick(forward, left, ccw, pressed)


class Device(Protocol):
    def read(self, timeout_ms: int) -> Sequence[int]: ...

    def close(self) -> None: ...


class Hid(Protocol):
    def find(self) -> Any | None:
        """The stick's joystick interface, or None."""

    def open(self, found: Any) -> Device: ...


class ReadOnly:
    """A HID device that can only be read and closed: it keeps those two methods and drops the
    device, so there is no write, output or feature report to reach."""

    __slots__ = ("_read", "_close")

    def __init__(self, device: Any):
        self._read, self._close = device.read, device.close

    def read(self, timeout_ms: int) -> Sequence[int]:
        return self._read(READ_SIZE, timeout_ms)

    def close(self) -> None:
        self._close()


def _darwin_exclusive(module: Any) -> tuple[Callable, Callable] | None:
    if sys.platform != "darwin":
        return None
    lib = ctypes.CDLL(module.__file__)
    try:
        set_, get = lib.hid_darwin_set_open_exclusive, lib.hid_darwin_get_open_exclusive
    except AttributeError as e:
        raise RuntimeError("this hidapi cannot open devices shared on macOS") from e
    set_.argtypes, set_.restype, get.argtypes, get.restype = [ctypes.c_int], None, [], ctypes.c_int
    return set_, get


class HidApi:
    """The `hidapi` package. Opens shared: hidapi's first `hid_init` sets macOS's exclusive
    mode, so the mode is set off after enumerating and checked before every open."""

    def __init__(self):
        import hid

        self.hid = hid
        self.exclusive = _darwin_exclusive(hid)

    def find(self) -> dict | None:
        found = [d for d in self.hid.enumerate(VID, PID)
                 if d["usage_page"] == USAGE_PAGE and d["usage"] == USAGE_JOYSTICK]  # fmt: skip
        found.sort(key=lambda d: (d["interface_number"] < 0, d["interface_number"], d["path"]))
        return found[0] if found else None

    def shared(self) -> bool:
        if self.exclusive is None:
            return True
        set_, get = self.exclusive
        set_(0)
        return get() == 0

    def open(self, found: dict) -> Device:
        if not self.shared():
            raise OSError("hidapi would open the stick exclusively")
        device = self.hid.device()
        device.open_path(found["path"])
        return ReadOnly(device)


def describe(found: Any) -> str:
    if isinstance(found, dict):
        return (f"{found.get('product_string') or 'flightstick'} {VID:04x}:{PID:04x}, "
                f"interface {found.get('interface_number')}")  # fmt: skip
    return str(found)


def say(text: str) -> None:
    print(f"dash_sim: flightstick: {text}", file=sys.stderr, flush=True)


class StickReader:
    """Reads the stick on its own thread at the device's rate and keeps the newest sample. When
    the stick goes away it drops the sample, says so once, and keeps trying to open it again."""

    def __init__(
        self,
        hid: Hid,
        clock: Callable[[], float] = time.monotonic,
        report: Callable[[str], None] = say,
        reopen_s: float = REOPEN_S,
        silent_s: float = SILENT_S,
    ):
        self._hid, self._clock, self._say = hid, clock, report
        self._reopen_s, self._silent_s = reopen_s, silent_s
        self._lock = threading.Lock()
        self._latest: Sample | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.reports = 0
        self.opens = 0
        self.connected = False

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

    def _open(self, missing_said: bool) -> tuple[Device | None, Any]:
        try:
            found = self._hid.find()
            if found is None:
                if not missing_said:
                    self._say("not found (10f5:7055 in PC mode); driving with zero input, "
                              f"looking for it every {self._reopen_s:.1f} s")  # fmt: skip
                return None, None
            return self._hid.open(found), found
        except OSError as e:
            if not missing_said:
                self._say(f"cannot open ({e}); driving with zero input, retrying")
            return None, None

    def _lost(self, device: Device, why: str) -> None:
        with self._lock:
            self._latest = None
        self.connected = False
        with contextlib.suppress(OSError):
            device.close()
        self._say(f"{why}; holding zero input, trying to reopen every {self._reopen_s:.1f} s")

    def _run(self) -> None:
        device: Device | None = None
        missing_said = False
        heard = 0.0
        while not self._stop.is_set():
            if device is None:
                device, found = self._open(missing_said)
                if device is None:
                    missing_said = True
                    self._stop.wait(self._reopen_s)
                    continue
                self.opens += 1
                self.connected, missing_said, heard = True, True, self._clock()
                self._say(("opened " if self.opens == 1 else "back: ")
                          + f"{describe(found)}, shared, read only")  # fmt: skip
            try:
                data = device.read(READ_TIMEOUT_MS)
            except OSError as e:
                self._lost(device, f"unplugged ({e})")
                device = None
                continue
            now = self._clock()
            sample = decode(data, now) if data else None
            if sample is not None:
                heard = now
                with self._lock:
                    self._latest = sample
                    self.reports += 1
            elif now - heard >= self._silent_s:
                self._lost(device, f"no input report for {self._silent_s:.1f} s")
                device = None
        if device is not None:
            device.close()
        self.connected = False


class LiveStick:
    """Our driver's stick for one sim loop: the newest sample, or centred when it is older than
    `stale_s` or there is none. The sample stays raw, for FSD's takeover rule; `deadband` is
    the robot's driving deadband, applied only to what drives it."""

    def __init__(
        self,
        reader: StickReader,
        binding: Binding,
        clock: Callable[[], float] = time.monotonic,
        stale_s: float = STALE_S,
        deadband: float = DRIVE_DEADBAND,
    ):
        if not 0.0 <= deadband < 1.0:
            raise ValueError(f"deadband {deadband} is not in [0, 1)")
        self.reader, self.binding = reader, binding
        self.deadband = deadband
        self.clock, self.stale_s = clock, stale_s
        self.loops = self.stale = 0
        self.counted = (clock(), 0)

    def __call__(self) -> Stick:
        self.loops += 1
        s = self.reader.latest()
        if s is None or self.clock() - s.t > self.stale_s:
            self.stale += 1
            return CENTRED
        return self.binding.stick(s)

    def summary(self) -> str:
        now, reports = self.clock(), self.reader.reports
        t0, n0 = self.counted
        self.counted = (now, reports)
        rate = (reports - n0) / (now - t0) if now > t0 else 0.0
        state = "connected" if self.reader.connected else "gone"
        stale = f"zero input in {self.stale} of {self.loops} loops"
        return f"flightstick {rate:.0f} reports/s, {state}, {stale}"


def main() -> None:
    p = argparse.ArgumentParser(description="Read the flightstick (read only, shared)")
    p.add_argument("--seconds", type=float, default=5.0)
    args = p.parse_args()
    api = HidApi()
    found = api.find()
    if found is None:
        raise SystemExit("no flightstick (10f5:7055, usage page 1, usage 4)")
    print(describe(found), found["path"])
    reader = StickReader(api).start()
    started = time.monotonic()
    last, count = started, 0
    try:
        while time.monotonic() - started < args.seconds:
            time.sleep(0.5)
            now, n = time.monotonic(), reader.reports
            s = reader.latest()
            axes = " ".join(f"{a:+.3f}" for a in s.axes) if s else "-"
            buttons = [i for i in range(32) if s and s.buttons >> i & 1]
            print(f"{(n - count) / (now - last):6.1f} reports/s  axes {axes}  buttons {buttons}",
                  flush=True)  # fmt: skip
            last, count = now, n
        if api.exclusive is not None:
            print("macOS open exclusive:", api.exclusive[1]())
    finally:
        reader.close()


if __name__ == "__main__":
    main()
