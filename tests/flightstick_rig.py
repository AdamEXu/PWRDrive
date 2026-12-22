"""A fake `hid` module with one flightstick on it, for `control.stick.HidApi`. Its device
allows open, read and close; anything else, a write above all, is recorded and raises."""

from __future__ import annotations

import queue
import struct
import time

from pwrdrive.config.models import RobotParams
from pwrdrive.control.flightstick import FlightstickSource
from pwrdrive.control.stick import (
    PID,
    REPORT_LEN,
    USAGE_JOYSTICK,
    USAGE_PAGE,
    VID,
    HidApi,
    StickReader,
)

MS = 1_000_000
X, Y, TWIST = 0, 1, 2


def raw(v: float) -> int:
    return round((v + 1.0) / 2.0 * 65535)


def report(axes: dict[int, float] | None = None, buttons=()) -> list[int]:
    values = [0.0] * 8
    for i, v in (axes or {}).items():
        values[i] = v
    r = bytearray(REPORT_LEN)
    r[0] = 0x01
    struct.pack_into("<8H", r, 1, *map(raw, values))
    r[18:22] = sum(1 << b for b in buttons).to_bytes(4, "little")
    return list(r)


def wait_for(cond, timeout=3.0) -> bool:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.0002)
    return False


class FakeDevice:
    def __init__(self, bus: FakeHid):
        self._bus = bus

    def open_path(self, path):
        assert self._bus.darwin.shared, "opened exclusively"
        if not self._bus.plugged or path != self._bus.path:
            raise OSError("open failed")
        self._bus.opened += 1

    def read(self, size, timeout_ms):
        if not self._bus.plugged or self._bus.broken:
            raise self._bus.error
        try:
            return self._bus.reports.get(timeout=min(timeout_ms, 5) / 1000)
        except queue.Empty:
            return []

    def close(self):
        self._bus.closed += 1

    def __getattr__(self, name):
        self._bus.forbidden.append(name)
        raise AssertionError(f"the flightstick is read only, but {name} was used")


class FakeDarwin:
    """macOS's side of hidapi: a restart puts it back in exclusive mode."""

    def __init__(self):
        self.shared = False
        self.restarts = 0
        self.can_share = True

    def restart(self):
        self.shared = False
        self.restarts += 1

    def share(self):
        self.shared = self.can_share
        return self.shared


class FakeHid:
    def __init__(self):
        self.darwin = FakeDarwin()
        self.reports: queue.Queue = queue.Queue()
        self.plugged = True
        self.broken = False
        self.error: Exception = OSError("read error")
        self.path = b"DevSrvsID:1"
        self.opened = self.closed = 0
        self.forbidden: list[str] = []

    def enumerate(self, vid, pid):
        if not self.plugged:
            return []
        joystick = {
            "vendor_id": VID,
            "product_id": PID,
            "usage_page": USAGE_PAGE,
            "usage": USAGE_JOYSTICK,
            "interface_number": 0,
            "path": self.path,
            "product_string": "Flightstick",
        }
        return [{**joystick, "usage": 0x06, "path": b"keyboard"}, joystick]

    def device(self):
        return FakeDevice(self)

    def replug(self):
        self.path = b"DevSrvsID:%d" % (int(self.path.split(b":")[1]) + 1)
        self.broken, self.plugged = False, True


class Rig:
    """The real reader thread and source on the fake stick, on a clock the test moves."""

    def __init__(self, **source):
        self.now = 1_000_000 * MS
        self.bus = FakeHid()
        self.said: list[str] = []
        self.reader = StickReader(
            HidApi(self.bus, self.bus.darwin),
            clock=lambda: self.now,
            report=self.said.append,
            reopen_s=0.005,
        )
        self.params = RobotParams()
        self.source = FlightstickSource(self.params, self.reader, **source)
        self.reader.start()

    def __enter__(self) -> Rig:
        return self

    def __exit__(self, *_) -> None:
        self.reader.close()
        assert self.bus.forbidden == []

    def put(self, axes=None, buttons=(), after_ms=5) -> None:
        """One report, `after_ms` later, read by the reader's thread before this returns."""
        self.now += after_ms * MS
        n = self.reader.reports
        self.bus.reports.put(report(axes, buttons))
        assert wait_for(lambda: self.reader.reports == n + 1)

    def poll(self, axes=None, buttons=()):
        self.put(axes, buttons)
        return self.source.poll()

    def lose(self) -> None:
        assert wait_for(lambda: self.reader.latest() is None)
