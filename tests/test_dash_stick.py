import queue
import struct
import time

import ntcore
import pytest

from pwrdrive.dash_sim import contract as c
from pwrdrive.dash_sim.contract import Ack, Drive, Ended
from pwrdrive.dash_sim.fsd import CENTRED, DEADBAND, TakeoverRule
from pwrdrive.dash_sim.server import Options, SimRobot, parse_cycle
from pwrdrive.dash_sim.stick import (
    DRIVE_DEADBAND,
    REPORT_LEN,
    Binding,
    LiveStick,
    ReadOnly,
    Sample,
    StickReader,
    deadband,
    decode,
)
from pwrdrive.dash_sim.world import DEFAULT_DRIVER, Mode, SimWorld

needs_driver = pytest.mark.skipif(not DEFAULT_DRIVER.exists(), reason="driver.npz is missing")
REST = 0x7FFF


def report(x=REST, y=REST, z=REST, buttons=0, rest=REST):
    r = bytearray(REPORT_LEN)
    r[0] = 0x01
    struct.pack_into("<8H", r, 1, x, y, z, rest, rest, rest, rest, rest)
    r[18:22] = buttons.to_bytes(4, "little")
    r[25], r[26] = 1 << 2 | 0x03, 0x40 | 3
    return list(r)


def raw(v: float) -> int:
    return round((v + 1.0) / 2.0 * 65535)


class FakeStick:
    """A bus with one stick on it and the hidapi device it opens: reports to hand out, a plug,
    and a record of every call that is not a read or a close."""

    def __init__(self):
        self.reports: queue.Queue = queue.Queue()
        self.plugged = True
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
        if not self.plugged:
            raise OSError("read error")
        try:
            return self.reports.get(timeout=timeout_ms / 1000)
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


def wait_for(cond, timeout=3.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.005)
    return False


def sample(x=0.0, y=0.0, z=0.0, buttons=0, t=0.0, extra=(0.0,) * 5):
    return Sample(t, (x, y, z, *extra), buttons)


def test_a_report_decodes_to_wpilib_axes_and_0_based_buttons():
    s = decode(report(), 1.5)
    assert s.t == 1.5 and len(s.axes) == 8
    assert all(abs(a) < 1e-4 for a in s.axes) and s.buttons == 0
    s = decode(report(x=0, y=65535, z=raw(0.25), buttons=1 << 4 | 1 << 31), 0.0)
    assert s.axes[:3] == (-1.0, 1.0, pytest.approx(0.25, abs=1e-4))
    assert s.buttons >> 4 & 1 and s.buttons >> 31 & 1 and bin(s.buttons).count("1") == 2
    assert decode(report()[:50], 0.0) is None
    assert decode([0x03] + report()[1:], 0.0) is None


def test_the_driving_deadband_is_5_percent_and_rescaled_as_the_robot_does():
    assert DRIVE_DEADBAND == 0.05 and DEADBAND == 0.08
    assert deadband(0.0) == deadband(0.05) == deadband(-0.05) == 0.0
    assert deadband(0.06) == pytest.approx(0.01 / 0.95)
    assert deadband(-0.5) == pytest.approx(-0.45 / 0.95)
    assert deadband(1.0) == pytest.approx(1.0) and deadband(-1.0) == pytest.approx(-1.0)
    assert deadband(0.09, 0.08) == pytest.approx(0.01 / 0.92)
    assert LiveStick(StubReader(), Binding()).deadband == 0.05
    assert LiveStick(StubReader(), Binding(), deadband=0.1).deadband == 0.1
    for bad in (-0.01, 1.0):
        with pytest.raises(ValueError):
            LiveStick(StubReader(), Binding(), deadband=bad)


def test_the_robots_bindings_by_default():
    b = Binding()
    assert b.stick(sample(y=-1.0)).x == 1.0
    assert b.stick(sample(x=-1.0)).y == 1.0
    assert b.stick(sample(z=1.0)).r == -1.0
    assert b.stick(sample(buttons=1 << 4)).button and b.stick(sample(buttons=1 << 5)).button
    assert not b.stick(sample(buttons=1 << 0 | 1 << 17)).button


def test_each_axis_sign_flips_and_each_index_remaps():
    flipped = Binding(flip_forward=True, flip_strafe=True, flip_twist=True)
    s = sample(x=-0.4, y=-0.6, z=0.3)
    assert flipped.stick(s) == type(CENTRED)(-0.6, -0.4, 0.3)
    assert Binding(flip_twist=True).stick(s) == type(CENTRED)(0.6, 0.4, 0.3)
    moved = Binding(forward=3, strafe=4, twist=5, buttons=(0,))
    s = Sample(0.0, (0.9, 0.9, 0.9, -0.5, 0.25, 0.75, 0.0, 0.0), 1)
    assert moved.stick(s) == type(CENTRED)(0.5, -0.25, -0.75, True)
    with pytest.raises(ValueError):
        Binding(twist=8)
    with pytest.raises(ValueError):
        Binding(buttons=(32,))


def test_takeover_from_real_deflection():
    b = Binding()

    def loops(s, n):
        rule = TakeoverRule()
        return [rule.step(b.stick(s)) for _ in range(n)]

    assert loops(sample(y=-0.16), 5) == [False] * 4 + [True]
    assert not any(loops(sample(y=-0.14), 50))
    assert not any(loops(sample(z=0.149), 50))
    assert loops(sample(x=0.5), 1) == [True]
    assert loops(sample(z=-0.5), 1) == [True]
    assert loops(sample(buttons=1 << 5), 3) == [True, False, False]
    assert not any(loops(sample(buttons=1 << 17), 5))
    assert not any(loops(sample(y=-0.06, x=0.06, z=-0.06), 100))


def test_the_stick_reaches_fsd_raw_not_deadbanded():
    reader, now = StubReader(), [10.0]
    live = LiveStick(reader, Binding(), clock=lambda: now[0])
    reader.s = sample(y=-0.06, x=-0.06, z=-0.06, t=10.0)
    assert live() == type(CENTRED)(0.06, 0.06, 0.06)


class StubReader:
    def __init__(self):
        self.s = None
        self.reports = 0
        self.connected = True

    def latest(self):
        return self.s


def test_a_sample_older_than_100_ms_is_zero_input():
    reader, now = StubReader(), [10.0]
    live = LiveStick(reader, Binding(), clock=lambda: now[0])
    assert live() == CENTRED
    reader.s = sample(y=-0.7, t=10.0)
    assert live().x == pytest.approx(0.7)
    now[0] = 10.1
    assert live().x == pytest.approx(0.7)
    now[0] = 10.1001
    assert live() == CENTRED
    assert (live.stale, live.loops) == (2, 4)


def test_the_reader_keeps_the_newest_sample_and_survives_unplugging():
    fake, said = FakeStick(), []
    reader = StickReader(fake, report=said.append, reopen_s=0.01, silent_s=60.0).start()
    try:
        fake.reports.put(report(y=raw(-0.5)))
        fake.reports.put(report(y=raw(-1.0)))
        assert wait_for(lambda: reader.reports == 2)
        assert reader.latest().axes[1] == -1.0 and reader.connected
        assert len(said) == 1 and said[0].startswith("opened")

        fake.plugged = False
        assert wait_for(lambda: reader.latest() is None and not reader.connected)
        time.sleep(0.1)
        assert len(said) == 2 and said[1].startswith("unplugged") and "zero input" in said[1]

        fake.plugged = True
        assert wait_for(lambda: reader.connected)
        fake.reports.put(report(x=raw(0.3)))
        assert wait_for(lambda: reader.latest() is not None)
        assert reader.latest().axes[0] == pytest.approx(0.3, abs=1e-4)
        assert len(said) == 3 and said[2].startswith("back")
        assert fake.opened == 2
    finally:
        reader.close()
    assert fake.writes == []


def test_a_missing_stick_is_said_once_and_found_later():
    fake, said = FakeStick(), []
    fake.plugged = False
    reader = StickReader(fake, report=said.append, reopen_s=0.01).start()
    try:
        time.sleep(0.1)
        assert len(said) == 1 and said[0].startswith("not found") and reader.latest() is None
        fake.plugged = True
        fake.reports.put(report())
        assert wait_for(lambda: reader.latest() is not None)
        assert len(said) == 2 and said[1].startswith("opened")
    finally:
        reader.close()
    assert fake.writes == []


def test_a_silent_stick_is_reopened():
    fake, said = FakeStick(), []
    reader = StickReader(fake, report=said.append, reopen_s=0.01, silent_s=0.05).start()
    try:
        fake.reports.put(report())
        assert wait_for(lambda: fake.opened >= 2)
        assert any(s.startswith("no input report") for s in said)
    finally:
        reader.close()
    assert fake.writes == []


def test_the_reader_has_no_way_to_write():
    fake = FakeStick()
    device = ReadOnly(fake)
    assert not hasattr(device, "__dict__")
    assert sorted(n for n in dir(device) if not n.startswith("__")) == [
        "_close", "_read", "close", "read"]  # fmt: skip
    forbidden = ("write", "send", "feature", "output", "set_")
    for obj in (device, StickReader(fake), LiveStick(StickReader(fake), Binding())):
        assert not [n for n in dir(obj) if any(f in n for f in forbidden)], obj
    assert device.read(1) == [] and fake.writes == []


@needs_driver
def test_the_stick_drives_in_human_and_takes_fsd_back():
    reader, now = StubReader(), [0.0]
    live = LiveStick(reader, Binding(), clock=lambda: now[0])
    world = SimWorld("2026", seed=3)
    inst = ntcore.NetworkTableInstance.create()
    robot = SimRobot(world, Options(cycle=parse_cycle("HUMAN:60")), inst, stick=live)
    acks = inst.getIntegerArrayTopic(c.ACK).subscribe(
        [], ntcore.PubSubOptions(sendAll=True, keepDuplicates=True, pollStorage=20))
    cmd = inst.getStringArrayTopic(c.CMD).publish()
    top, turn = float(world.w["max_speed"][0]), world.K.max_omega

    def loop(n=1, lost=False, **axes):
        for _ in range(n):
            now[0] += c.LOOP_S
            reader.s = None if lost else sample(t=now[0], **axes)
            robot.loop()

    loop(5)
    assert world.mode == Mode.HUMAN and list(world.mask) == [0.0] * 6
    x0 = world.pose()[0]
    loop(50, y=1.0, z=0.5)
    assert list(world.mask[:3]) == [0.0] * 3
    assert world.mask[3:] == pytest.approx([-top, 0.0, -turn * 0.45 / 0.95])
    assert world.pose()[0] < x0 - 0.5 and world.pose()[3] < -0.9 and world.pose()[5] < 0.0
    loop(1, x=0.04, y=-0.05)
    assert list(world.mask) == [0.0] * 6
    loop(1, y=-0.06)
    assert world.mask[3:] == pytest.approx([top * 0.01 / 0.95, 0.0, 0.0])

    loop(10, y=-0.3)
    x, y = world.pose()[:2]
    cmd.set([str(robot.boot), "1", c.FSD_GOTO, str(c.cm(x + 1.0)), str(c.cm(y))])
    loop(1, y=-0.3)
    assert [list(v.value) for v in acks.readQueue()] == [[1, Ack.NOT_ALLOWED]]

    loop(10)
    robot.engage()
    loop(1)
    assert robot.fsd.engaged and world.mode == Mode.FSD
    loop(3)
    loop(10, lost=True)
    assert robot.fsd.engaged
    loop(50, y=-0.06, x=0.06, z=0.06)
    assert robot.fsd.engaged and world.mode == Mode.FSD
    loop(4, y=-0.16)
    assert robot.fsd.engaged
    loop(1, y=-0.16)
    assert not robot.fsd.engaged and robot.fsd.ended == Ended.DRIVER_TAKEOVER
    loop(10)
    robot.engage()
    loop(1)
    assert robot.fsd.engaged
    loop(1, z=0.6)
    assert not robot.fsd.engaged and robot.fsd.ended == Ended.DRIVER_TAKEOVER
    assert robot.drive == Drive.HUMAN and world.mode == Mode.HUMAN
    robot.close()


def test_a_real_stick_takes_no_rest_fsd_or_scenario():
    for cycle in ("HUMAN:5,REST:5", "FSD:5"):
        with pytest.raises(ValueError):
            SimRobot(None, Options(cycle=parse_cycle(cycle)), None, stick=object())
    with pytest.raises(ValueError):
        SimRobot(None, Options(cycle=parse_cycle("HUMAN:5")), None, scenario=1, stick=object())
