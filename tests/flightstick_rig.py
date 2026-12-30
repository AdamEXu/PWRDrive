"""A fake `hid` module with one flightstick on it, for `control.stick.HidApi`. Its device
allows open, read and close; anything else, a write above all, is recorded and raises."""

from __future__ import annotations

import queue
import struct
import threading
import time

from pwrdrive.config.models import RobotParams
from pwrdrive.control.flightstick import FlightstickSource
from pwrdrive.control.stick import (
    PID,
    REPORT_LEN,
    USAGE_JOYSTICK,
    USAGE_PAGE,
    VID,
    Darwin,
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
        self._bus.lib.hid_init()
        if self._bus.during_open is not None:
            self._bus.during_open()
        if path not in [d["path"] for d in self._bus.enumerate(VID, PID)]:
            raise OSError("open failed")
        self._bus.exclusive.append(self._bus.lib.seizes)
        self._bus.opened += 1
        self._bus.opened_path = path

    def read(self, size, timeout_ms):
        if not self._bus.plugged or self._bus.broken:
            raise self._bus.error
        try:
            return self._bus.reports.get(timeout=min(timeout_ms, 5) / 1000)
        except queue.Empty:
            return report() if self._bus.at_rest else []

    def close(self):
        self._bus.closed += 1
        if self._bus.close_error is not None:
            raise self._bus.close_error

    def __getattr__(self, name):
        self._bus.forbidden.append(name)
        raise AssertionError(f"the flightstick is read only, but {name} was used")


class FakeLib:
    """hidapi 0.16.0's mac/hid.c: `hid_init` sets exclusive mode, but only when it is not running
    yet, and `hid_enumerate` and `hid_open_path` both call it. Importing hid starts it. `hid_exit`
    must run while the thread that started hidapi is alive: it uses that thread's run loop."""

    def __init__(self):
        self.running = self.seizes = True
        self.started_by = threading.current_thread()
        self.restarts = 0
        self.can_share = True
        self.hid_init = lambda: self._init()
        self.hid_exit = lambda: self._exit()
        self.hid_darwin_set_open_exclusive = lambda on: self._set(on)
        self.hid_darwin_get_open_exclusive = lambda: int(self.seizes)

    def _init(self):
        if not self.running:
            self.running = self.seizes = True
            self.started_by = threading.current_thread()
        return 0

    def _exit(self):
        assert not self.running or self.started_by.is_alive(), "hid_exit on a freed run loop"
        self.running = False
        self.restarts += 1
        return 0

    def _set(self, on):
        self.seizes = bool(on) or not self.can_share


def joystick(path: bytes, serial: str = "", interface: int = 0) -> dict:
    return {
        "vendor_id": VID,
        "product_id": PID,
        "usage_page": USAGE_PAGE,
        "usage": USAGE_JOYSTICK,
        "interface_number": interface,
        "path": path,
        "product_string": "Flightstick",
        "serial_number": serial,
    }


class FakeHid:
    def __init__(self):
        self.lib = FakeLib()
        self.reports: queue.Queue = queue.Queue()
        self.plugged = True
        self.broken = False
        self.at_rest = False
        self.error: Exception = OSError("read error")
        self.close_error: Exception | None = None
        self.path = b"DevSrvsID:1"
        self.serial = ""
        self.others: list[dict] = []
        self.opened = self.closed = 0
        self.opened_path: bytes | None = None
        self.exclusive: list[bool] = []
        self.during_open = None
        self.forbidden: list[str] = []

    def enumerate(self, vid, pid):
        self.lib.hid_init()
        if not self.plugged:
            return list(self.others)
        ours = joystick(self.path, self.serial)
        return [{**ours, "usage": 0x06, "path": b"keyboard"}, *self.others, ours]

    def device(self):
        return FakeDevice(self)

    def api(self) -> HidApi:
        return HidApi(self, Darwin(self.lib))

    def replug(self, path: bytes | None = None):
        self.path = path or b"DevSrvsID:%d" % (int(self.path.split(b":")[1]) + 1)
        self.broken, self.plugged = False, True


class Rig:
    """The real reader thread and source on the fake stick, on a clock the test moves."""

    def __init__(self, bus: FakeHid | None = None, **source):
        self.now = 1_000_000 * MS
        self.bus = bus or FakeHid()
        self.said: list[str] = []
        self.reader = StickReader(
            self.bus.api(),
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
        self.bus.lib.hid_exit()
        assert self.bus.forbidden == [] and not any(self.bus.exclusive)

    def put(self, axes=None, buttons=(), after_ms=5) -> None:
        """One report, `after_ms` later, read by the reader's thread before this returns."""
        self.now += after_ms * MS
        n = self.reader.reports
        self.bus.reports.put(report(axes, buttons))
        assert wait_for(lambda: self.reader.reports == n + 1)

    def advance(self, ms) -> None:
        self.now += ms * MS

    def poll(self, axes=None, buttons=()):
        self.put(axes, buttons)
        return self.source.poll()

    def lose(self) -> None:
        assert wait_for(lambda: self.reader.latest() is None)
