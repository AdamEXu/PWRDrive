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
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from . import contract as c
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
DRIVE_DEADBAND = 0.05
TRIM_PRESS = 14
TRIM_AXIS = 7
DOUBLE_PRESS_S = 0.35
STANCE_GAIN = 1000.0
STANCE_STEP = 5
TRIM_DEADBAND = 1.5 * 2.0 / 65535.0
PRESSES_KEPT = 16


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
    is blue) and turns counter-clockwise with -axis 2 of the left stick. Here all three come
    from the one stick. Each flip negates that axis against these defaults. No button drives:
    the robot's B5 and B6 (0-based 4 and 5) re-zero its driver-relative heading, so no button
    counts toward the takeover rule; the trim wheel's press is FSD's own control (`TrimWheel`)."""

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
        """Field-relative raw deflections: x away from our driver station on blue, y to the
        left, r counter-clockwise."""
        forward = -s.axes[self.forward] * (-1.0 if self.flip_forward else 1.0)
        left = -s.axes[self.strafe] * (-1.0 if self.flip_strafe else 1.0)
        ccw = -s.axes[self.twist] * (-1.0 if self.flip_twist else 1.0)
        return Stick(forward, left, ccw)


@dataclass(frozen=True, slots=True)
class Trim:
    """What the trim wheel asked for in one loop."""

    engage: bool = False
    cancel: bool = False
    stance: int = 0  # stance points to add


@dataclass(frozen=True, slots=True)
class TrimWheel:
    """FSD's own control on the trim wheel. Presses come in bursts, each press within
    `double_press_s` of the one before. A burst that starts while FSD is active (engaged, or an
    engage check pending) cancels on its first press; one that starts while it is not engages
    on its second. Every other press of a burst does nothing, so the press after a cancel
    cannot start an engage and the press after an engage cannot cancel it.

    The wheel is an endless encoder on `axis`, wrapping from +1 to -1. Each loop's change, the
    short way round the seam, is worth `gain` stance points per unit and goes out in whole
    `step`s, the remainder carried."""

    double_press_s: float = DOUBLE_PRESS_S
    gain: float = STANCE_GAIN
    step: int = STANCE_STEP
    axis: int = TRIM_AXIS
    button: int = TRIM_PRESS

    def __post_init__(self):
        if not self.double_press_s > 0.0:
            raise ValueError(f"double press window {self.double_press_s} s is not positive")
        if not 1 <= self.step <= 2 * c.OFFENSE_MAX:
            raise ValueError(f"stance step {self.step} is not 1 to {2 * c.OFFENSE_MAX}")
        if not 0 <= self.axis < AXES:
            raise ValueError(f"axis {self.axis} is not one of the stick's 0 to {AXES - 1}")
        if not 0 <= self.button < 32:
            raise ValueError(f"button {self.button} is not one of the stick's 0 to 31")


class TrimState:
    def __init__(self, wheel: TrimWheel):
        self.wheel = wheel
        self.last_press: float | None = None
        self.presses = 0
        self.cancels = False
        self.axis: float | None = None
        self.carry = 0.0

    def step(self, presses: Sequence[float], axis: float | None, active: bool) -> Trim:
        w = self.wheel
        engage = cancel = False
        for t in presses:
            if self.last_press is not None and t - self.last_press <= w.double_press_s + 1e-9:
                self.presses += 1
            else:
                self.presses, self.cancels = 1, active
            self.last_press = t
            if self.cancels and self.presses == 1:
                cancel = True
            elif not self.cancels and self.presses == 2:
                engage = True
        return Trim(engage and not cancel, cancel, self._stance(axis))

    def _stance(self, axis: float | None) -> int:
        before, self.axis = self.axis, axis
        if axis is None or before is None:
            return 0
        delta = axis - before
        if delta > 1.0:
            delta -= 2.0
        elif delta < -1.0:
            delta += 2.0
        if abs(delta) <= TRIM_DEADBAND:
            return 0
        self.carry += self.wheel.gain * delta
        steps = math.trunc(self.carry / self.wheel.step)
        self.carry -= steps * self.wheel.step
        return steps * self.wheel.step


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
        watch: int = TRIM_PRESS,
    ):
        self._hid, self._clock, self._say = hid, clock, report
        self._reopen_s, self._silent_s = reopen_s, silent_s
        self._watch = watch
        self._lock = threading.Lock()
        self._latest: Sample | None = None
        self._presses: deque[float] = deque(maxlen=PRESSES_KEPT)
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

    def presses(self) -> list[float]:
        """When the `watch` button went down since the last call, from every report read: a
        tap shorter than a sim loop still counts. A press already held when the stick opens,
        or comes back, is not one."""
        with self._lock:
            out = list(self._presses)
            self._presses.clear()
            return out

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
                down = bool(sample.buttons >> self._watch & 1)
                with self._lock:
                    before = self._latest
                    if down and before is not None and not before.buttons >> self._watch & 1:
                        self._presses.append(sample.t)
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
    the robot's driving deadband, applied only to what drives it. `trim` reads the trim wheel
    for the same loop."""

    def __init__(
        self,
        reader: StickReader,
        binding: Binding,
        clock: Callable[[], float] = time.monotonic,
        stale_s: float = STALE_S,
        deadband: float = DRIVE_DEADBAND,
        wheel: TrimWheel | None = None,
    ):
        if not 0.0 <= deadband < 1.0:
            raise ValueError(f"deadband {deadband} is not in [0, 1)")
        self.reader, self.binding = reader, binding
        self.deadband = deadband
        self.clock, self.stale_s = clock, stale_s
        self.wheel = wheel or TrimWheel()
        self.trimmed = TrimState(self.wheel)
        self.sample: Sample | None = None
        self.loops = self.stale = 0
        self.counted = (clock(), 0)

    def __call__(self) -> Stick:
        self.loops += 1
        s = self.reader.latest()
        if s is None or self.clock() - s.t > self.stale_s:
            self.stale += 1
            self.sample = None
            return CENTRED
        self.sample = s
        return self.binding.stick(s)

    def trim(self, active: bool) -> Trim:
        """After this loop's call: `active` is whether FSD is engaged or an engage check is
        pending."""
        axis = None if self.sample is None else self.sample.axes[self.wheel.axis]
        return self.trimmed.step(self.reader.presses(), axis, active)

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
