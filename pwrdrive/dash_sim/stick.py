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
REPORTS_KEPT = 4096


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
    `double_press_s` of the one before. A press while FSD is active (engaged, or an engage
    check pending) cancels, whoever started it, except that the presses after a burst's own
    engage leave that one alone. A burst's second press engages if nothing was active at either.
    A burst that has cancelled cannot engage.

    The wheel is an endless encoder on `axis`, wrapping from +1 to -1. Its change from report to
    report, the short way round the seam, adds up over a loop, is worth `gain` stance points per
    unit and goes out in whole `step`s, the remainder carried."""

    double_press_s: float = DOUBLE_PRESS_S
    gain: float = STANCE_GAIN
    step: int = STANCE_STEP
    axis: int = TRIM_AXIS
    button: int = TRIM_PRESS

    def __post_init__(self):
        if not (math.isfinite(self.double_press_s) and self.double_press_s > 0.0):
            raise ValueError(f"double press window {self.double_press_s} s is not a positive "
                             "finite time")  # fmt: skip
        if not math.isfinite(self.gain):
            raise ValueError(f"stance gain {self.gain} is not finite")
        if not 1 <= self.step <= 2 * c.OFFENSE_MAX:
            raise ValueError(f"stance step {self.step} is not 1 to {2 * c.OFFENSE_MAX}")
        if not 0 <= self.axis < AXES:
            raise ValueError(f"axis {self.axis} is not one of the stick's 0 to {AXES - 1}")
        if not 0 <= self.button < 32:
            raise ValueError(f"button {self.button} is not one of the stick's 0 to 31")


class TrimState:
    def __init__(self, wheel: TrimWheel, stale_ns: int = ns(STALE_S)):
        self.wheel, self.stale_ns = wheel, stale_ns
        self.window = ns(wheel.double_press_s)
        self.before: Sample | None = None
        self.last_press: int | None = None
        self.count = 0
        self.cancelled = False
        self.carry = 0.0

    def follow(self, samples: Sequence[Sample | None]) -> tuple[list[int | None], float]:
        """When the wheel went down, with None for each break in the stream (a lost stick or
        more than `stale_ns` without a report), and how far it rolled outside the breaks. A
        press already held when the stick comes back is not one."""
        presses: list[int | None] = []
        roll = 0.0
        bit, axis = self.wheel.button, self.wheel.axis
        for s in samples:
            before, self.before = self.before, s
            if s is None or before is None:
                presses.append(None)
                continue
            if s.t - before.t > self.stale_ns:
                presses.append(None)
            else:
                delta = s.axes[axis] - before.axes[axis]
                roll += delta - 2.0 if delta > 1.0 else delta + 2.0 if delta < -1.0 else delta
            if s.buttons >> bit & 1 and not before.buttons >> bit & 1:
                presses.append(s.t)
        return presses, roll

    def step(
        self,
        presses: Sequence[int | None],
        roll: float,
        started_by: c.Source | None,
        engage_from: float = -math.inf,
    ) -> Trim:
        """`started_by`: who started the active FSD or its check, None when there is neither.
        A press before `engage_from` can cancel but not engage."""
        engage = cancel = False
        for t in presses:
            if t is None:
                engage = False
                if not self.cancelled:
                    self.last_press = None
                continue
            if self.last_press is None or t - self.last_press > self.window:
                self.count, self.cancelled = 0, False
            self.count, self.last_press = self.count + 1, t
            own = started_by == c.Source.OWN_CONTROL and self.count > 2 and not self.cancelled
            if started_by is not None and not own:
                cancel = self.cancelled = True
            elif self.count == 2 and not self.cancelled and t >= engage_from:
                engage = True
        return Trim(engage and not cancel, cancel, self._stance(roll))

    def _stance(self, roll: float) -> int:
        if abs(roll) <= TRIM_DEADBAND:
            return 0
        self.carry += self.wheel.gain * roll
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
        self._hid, self._clock, self._say = hid, clock, report
        self._reopen_s, self._silent_s = reopen_s, silent_s
        self._lock = threading.Lock()
        self._latest: Sample | None = None
        self._new: deque[Sample | None] = deque(maxlen=REPORTS_KEPT)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._heard_ever = self._trouble_said = False
        self.reports = 0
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

    def take(self) -> list[Sample | None]:
        """Every report since the last call, oldest first, and None where the stick was lost."""
        with self._lock:
            out = list(self._new)
            self._new.clear()
            return out

    def _trouble(self, text: str) -> None:
        if not self._trouble_said:
            self._trouble_said = True
            self._say(text)

    def _open(self) -> tuple[Device | None, Any]:
        try:
            found = self._hid.find()
            if found is None:
                self._trouble("not found (10f5:7055 in PC mode); driving with zero input, "
                              f"looking for it every {self._reopen_s:.1f} s")  # fmt: skip
                return None, None
            return self._hid.open(found), found
        except OSError as e:
            self._trouble(f"cannot open ({e}); driving with zero input, retrying")
            return None, None

    def _lost(self, device: Device, why: str) -> None:
        with self._lock:
            self._latest = None
            self._new.append(None)
        self.connected = False
        with contextlib.suppress(OSError):
            device.close()
        self._trouble(f"{why}; holding zero input, trying to reopen every {self._reopen_s:.1f} s")
        self._stop.wait(self._reopen_s)

    def _heard(self, sample: Sample, found: Any, first: bool) -> None:
        if first:
            self._say(("back: " if self._heard_ever else "opened ")
                      + f"{describe(found)}, shared, read only")  # fmt: skip
            self._heard_ever, self._trouble_said = True, False
        with self._lock:
            self._latest = sample
            self._new.append(sample)
            self.reports += 1

    def _run(self) -> None:
        device: Device | None = None
        found: Any = None
        heard, first = 0, True
        while not self._stop.is_set():
            if device is None:
                device, found = self._open()
                if device is None:
                    self._stop.wait(self._reopen_s)
                    continue
                self.connected, heard, first = True, self._clock(), True
            try:
                data = device.read(READ_TIMEOUT_MS)
            except OSError as e:
                self._lost(device, f"unplugged ({e})")
                device = None
                continue
            now = self._clock()
            sample = decode(data, now) if data else None
            if sample is not None:
                self._heard(sample, found, first)
                heard, first = now, False
            elif now - heard >= ns(self._silent_s):
                self._lost(device, f"no input report for {self._silent_s:.1f} s")
                device = None
        if device is not None:
            device.close()
        self.connected = False


class LiveStick:
    """Our driver's stick for one sim loop: the newest sample, or centred when it is older than
    `stale_s` or there is none. The sample stays raw, for FSD's takeover rule; `deadband` is
    the robot's driving deadband, applied only to what drives it. A loop's stick and what `trim`
    says of the wheel come from the same reports."""

    def __init__(
        self,
        reader: StickReader,
        binding: Binding,
        clock: Callable[[], int] = time.monotonic_ns,
        stale_s: float = STALE_S,
        deadband: float = DRIVE_DEADBAND,
        wheel: TrimWheel | None = None,
    ):
        if not 0.0 <= deadband < 1.0:
            raise ValueError(f"deadband {deadband} is not in [0, 1)")
        self.reader, self.binding = reader, binding
        self.deadband = deadband
        self.clock, self.stale_ns = clock, ns(stale_s)
        self.wheel = wheel or TrimWheel()
        self.trimmed = TrimState(self.wheel, self.stale_ns)
        self.heard: tuple[list[int | None], float] = ([], 0.0)
        self.engage_from = math.inf
        self.loops = self.stale = 0
        self.counted = (clock(), 0)

    def __call__(self) -> Stick:
        self.loops += 1
        self.heard = self.trimmed.follow(self.reader.take())
        s, oldest = self.trimmed.before, self.clock() - self.stale_ns
        if s is None or s.t < oldest:
            self.stale += 1
            self.engage_from = math.inf
            return CENTRED
        self.engage_from = oldest
        return self.binding.stick(s)

    def trim(self, started_by: c.Source | None) -> Trim:
        """After this loop's call; `started_by` as `TrimState.step` takes it."""
        return self.trimmed.step(*self.heard, started_by, self.engage_from)

    def summary(self) -> str:
        now, reports = self.clock(), self.reader.reports
        t0, n0 = self.counted
        self.counted = (now, reports)
        rate = (reports - n0) * 1e9 / (now - t0) if now > t0 else 0.0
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
