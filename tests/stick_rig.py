"""`SimRobot --stick` on a virtual clock, fed HID reports through the threaded reader."""

import queue
import struct
import time

import ntcore

from pwrdrive.dash_sim import contract as c
from pwrdrive.dash_sim.contract import Ack
from pwrdrive.dash_sim.server import Options, SimRobot, parse_cycle
from pwrdrive.dash_sim.stick import (
    REPORT_LEN,
    WHEEL_AXIS,
    WHEEL_BUTTON,
    Binding,
    LiveStick,
    ReadOnly,
    StickReader,
    TrimWheel,
)
from pwrdrive.dash_sim.world import SimWorld

MS = 1_000_000
LOOP = round(c.LOOP_S * 1000) * MS
PRESS = 1 << WHEEL_BUTTON
PRESS_GAP = 45 * MS  # from the last release: sooner is a bounce
SETTLE = 7  # loops after which a roll has ended


def raw(v):
    return round((v + 1.0) / 2.0 * 65535)


def dial(count):
    """The Dial axis with the wheel's counter at `count`."""
    return 2.0 * ((count % 1024) << 6 | 0x3F) / 65535.0 - 1.0


def report(axes=(0.0,) * 8, buttons=0):
    r = bytearray(REPORT_LEN)
    r[0] = 0x01
    struct.pack_into("<8H", r, 1, *map(raw, axes))
    r[18:22] = buttons.to_bytes(4, "little")
    return list(r)


def wait_for(cond, timeout=3.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.0002)
    return False


class FakeStick:
    """A bus with one stick on it and the hidapi device it opens: reports to hand out, a plug,
    and a record of every call that is not a read or a close."""

    def __init__(self):
        self.reports: queue.Queue = queue.Queue()
        self.plugged = True
        self.broken = False  # opens, but every read fails
        self.opened = 0
        self.writes: list = []

    def find(self):
        return {"path": b"fake", "interface_number": 0} if self.plugged else None

    def open(self, found):
        if not self.plugged:
            raise OSError("gone")
        self.opened += 1
        return ReadOnly(self)

    def read(self, size, timeout_ms):
        if not self.plugged or self.broken:
            raise OSError("read error")
        try:
            return self.reports.get(timeout=min(timeout_ms, 5) / 1000)
        except queue.Empty:
            return []

    def close(self):
        pass

    def write(self, data):
        self.writes.append(("write", bytes(data)))
        return len(data)

    def send_feature_report(self, data):
        self.writes.append(("send_feature_report", bytes(data)))
        return len(data)

    def get_feature_report(self, report_id, size):
        self.writes.append(("get_feature_report", report_id))
        return []

    def get_input_report(self, report_id, size):
        self.writes.append(("get_input_report", report_id))
        return []


class Planner:
    def __init__(self):
        self.refuse = ""
        self.checks = []

    def adjust(self, x, y, yaw):
        return x, y

    def route_ok(self, target):
        return True

    def covered(self, target):
        return False

    def engage_check(self, target, trip):
        self.checks.append((target, trip))
        return self.refuse


class Rig:
    def __init__(self, planner=None, seed=3, wheel=None, **options):
        self.now = 100_000 * MS
        self.hid, self.told, self.said = FakeStick(), [], []
        self.reader = StickReader(self.hid, clock=lambda: self.now, report=self.told.append,
                                  reopen_s=0.005, silent_s=60.0)  # fmt: skip
        self.live = LiveStick(self.reader, Binding(), clock=lambda: self.now,
                              wheel=wheel or TrimWheel())  # fmt: skip
        self.world = SimWorld("2026", seed=seed)
        self.inst = ntcore.NetworkTableInstance.create()
        options = Options(cycle=parse_cycle("HUMAN:600"), refuses=planner is not None, **options)
        self.robot = SimRobot(self.world, options, self.inst, stick=self.live,
                              on_stick=lambda t, s: self.said.append(s))  # fmt: skip
        if planner is not None:
            self.robot.fsd.planner = planner
        opts = ntcore.PubSubOptions(sendAll=True, pollStorage=1000, keepDuplicates=True)
        self.fsd = self.inst.getRawTopic(c.FSD).subscribe(c.TOPICS[c.FSD].type_string, b"", opts)
        self.refusal = self.inst.getRawTopic(c.FSD_REFUSAL).subscribe(
            c.TOPICS[c.FSD_REFUSAL].type_string, b"", opts)  # fmt: skip
        self.ack = self.inst.getIntegerArrayTopic(c.ACK).subscribe([], opts)
        self.cmd = self.inst.getStringArrayTopic(c.CMD).publish(opts)
        self.nonce = 0
        self.count = 500
        self.reader.start()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.reader.close()
        for handle in (self.fsd, self.refusal, self.ack, self.cmd):
            handle.close()
        self.robot.close()
        ntcore.NetworkTableInstance.destroy(self.inst)
        assert self.hid.writes == []

    @property
    def top(self):
        return float(self.world.w["max_speed"][0])

    def put(self, buttons=0, x=0.0, y=0.0, z=0.0):
        """One HID report, read by the reader's thread before this returns."""
        axes = [x, y, z] + [0.0] * 5
        axes[WHEEL_AXIS] = dial(self.count)
        n = self.reader.reports
        self.hid.reports.put(report(axes, buttons))
        assert wait_for(lambda: self.reader.reports == n + 1)

    def press(self, **axes):
        self.now += PRESS_GAP
        self.put(PRESS, **axes)
        self.put(0, **axes)

    def tick(self, n=1):
        """Sim loops without a new report."""
        for _ in range(n):
            self.now += LOOP
            self.robot.loop()

    def loop(self, n=1, press=False, roll=0, **axes):
        """Sim loops with a fresh report each; the first one's has the wheel's press too. `roll`:
        detents in each loop, DOWN positive, reported count by count."""
        for k in range(n):
            self.now += LOOP
            self.put(**axes)
            for _ in range(2 * abs(roll)):
                self.count += 1 if roll > 0 else -1
                self.put(**axes)
            if press and k == 0:
                self.press(**axes)
            self.robot.loop()

    def until_plan(self, loops):
        """Loops until the planner's next cycle is `loops` loops after the next one."""
        self.loop()
        while (self.robot.loops + loops) % c.PATH_LOOPS:
            self.loop()

    def engage(self):
        self.loop(press=True)
        self.loop(4)
        self.loop(press=True)
        self.loop(6)
        assert self.robot.fsd.engaged

    def unplug(self):
        self.hid.plugged = False
        assert wait_for(lambda: not self.reader.connected)

    def replug(self):
        self.hid.plugged = True
        assert wait_for(lambda: self.reader.connected)

    def send(self, name, *args):
        self.nonce += 1
        self.cmd.set([str(self.robot.boot), str(self.nonce), name, *map(str, args)])
        return self.nonce

    def acks(self):
        return [(n, Ack(r)) for n, r in (v.value for v in self.ack.readQueue())]

    def refusals(self):
        return [c.unpack_refusal(v.value) for v in self.refusal.readQueue()]

    def values(self):
        return [c.unpack_fsd(v.value) for v in self.fsd.readQueue()]

    def queued(self):
        """Our robot's command queue, oldest first: (the tick it arrives, x, y, turn)."""
        w = self.world.w
        head, size = int(w["q_head"][0]), len(w["q_at"][0])
        order = [(head + 1 + k) % size for k in range(size)]
        return [(int(w["q_at"][0, k]), *map(float, w["q_cmd"][0, k])) for k in order]
