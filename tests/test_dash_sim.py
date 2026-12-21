import math
import tomllib

import ntcore
import numpy as np
import pytest

from pwrdrive.dash_sim import contract as c
from pwrdrive.dash_sim import field_2026
from pwrdrive.dash_sim.commands import CommandHandler
from pwrdrive.dash_sim.contract import Ack, Drive
from pwrdrive.dash_sim.server import Options, SimRobot, mode_at, parse_cycle
from pwrdrive.dash_sim.world import DEFAULT_DRIVER, Mode, SimWorld

BOOT = 12345
OPTIONS = ["Left", "Right"]


def hexbytes(text: str) -> bytes:
    return bytes.fromhex(text.replace(" ", ""))


def test_golden_bytes():
    assert c.pack_state(Drive.HUMAN, c.Alliance.RED) == hexbytes("03 01")
    assert c.pack_clock(c.Period.TELEOP, True, 135) == hexbytes("02 01 87 00")
    assert c.pack_clock(c.Period.NONE, False, c.NO_CLOCK) == hexbytes("00 00 ff ff")
    motion = hexbytes("0000803F 00000040 0000003F" + "00" * 12 + "01")
    assert c.pack_motion(1.0, 2.0, 0.5, 0, 0, 0, True) == motion
    assert c.unpack_motion(motion) == (1.0, 2.0, 0.5, 0.0, 0.0, 0.0, True)
    assert c.pack_path([(1.0, 2.0)]) == hexbytes("0000803F 00000040")
    assert c.hello(123456789, c.CAP_FSD) == [1, 0, 2027, 0, 123456789, 1]


def test_struct_types_and_sizes():
    sizes = {s.type_string: s.size for s in c.STRUCTS}
    assert sizes == {
        "struct:DashState": 2,
        "struct:DashClock": 4,
        "struct:DashMotion": 25,
        "struct:DashPathPoint": 8,
    }
    assert c.TOPICS[c.PATH].type_string == "struct:DashPathPoint[]"
    keep = {name for name, t in c.TOPICS.items() if t.keep_duplicates}
    assert keep == {c.MOTION, c.PATH, c.ACK}


def test_non_finite_motion_is_never_sent():
    x, *_, localized = c.unpack_motion(c.pack_motion(math.nan, 1, 2, 3, 4, 5, True))
    assert (x, localized) == (0.0, False)
    x, *_, localized = c.unpack_motion(c.pack_motion(1e39, 1, 2, 3, 4, 5, True))
    assert (x, localized) == (0.0, False)


class Commands:
    def __init__(self):
        self.handler = CommandHandler(BOOT)
        self.selected = None

    def send(self, drive, *cmd):
        def select(name):
            self.selected = name

        return self.handler.handle(list(cmd), drive, OPTIONS, select)


def test_selects_an_offered_auto_or_none_while_parked():
    h = Commands()
    assert h.send(Drive.PARKED, "12345", "7", "auto.select", "Left") == [7, Ack.APPLIED]
    assert h.selected == "Left"
    assert h.send(Drive.PARKED, "12345", "8", "auto.select", "") == [8, Ack.APPLIED]
    assert h.selected == ""


def test_refuses_while_not_parked():
    h = Commands()
    for k, drive in enumerate((Drive.HOLD, Drive.HUMAN, Drive.FSD, Drive.AUTO, Drive.FAULT, None)):
        assert h.send(drive, "12345", str(9 + k), "auto.select", "Left") == [9 + k, 1]
    assert h.selected is None


def test_wrong_boot_unknown_command_and_bad_arguments():
    h = Commands()
    assert h.send(Drive.PARKED, "999", "10", "auto.select", "Left") == [10, Ack.WRONG_BOOT_ID]
    assert h.send(Drive.PARKED, "12345", "11", "intake.speed", "1") == [11, 3]
    assert h.send(Drive.PARKED, "12345", "12", "auto.select", "Middle") == [12, 2]
    assert h.send(Drive.PARKED, "12345", "13", "auto.select") == [13, 2]
    assert h.selected is None


@pytest.mark.parametrize(
    "cmd, ack",
    [
        ((), [-1, 5]),
        (("12345",), [-1, 5]),
        (("12345", "50"), [50, 5]),
        (("boot", "50", "auto.select", "Left"), [50, 5]),
        (("", "50", "auto.select", "Left"), [50, 5]),
        (("12345", "x", "auto.select", "Left"), [-1, 5]),
        (("12345", "", "auto.select", "Left"), [-1, 5]),
        (("12345", " 50", "auto.select", "Left"), [-1, 5]),
        (("12345", "5_0", "auto.select", "Left"), [-1, 5]),
        (("12345", "0", "auto.select", "Left"), [-1, 5]),
        (("12345", "-7", "auto.select", "Left"), [-1, 5]),
        (("12345", str(2**31), "auto.select", "Left"), [-1, 5]),
    ],
)
def test_a_malformed_command_is_answered_and_uses_nothing_up(cmd, ack):
    h = Commands()
    assert h.send(Drive.PARKED, *cmd) == ack
    assert ack[1] == Ack.MALFORMED
    assert h.selected is None
    assert h.handler.seen == set()


def test_a_malformed_nonce_can_then_be_sent_well_formed():
    h = Commands()
    assert h.send(Drive.PARKED, "12345", "60") == [60, Ack.MALFORMED]
    assert h.send(Drive.PARKED, "boot", "60", "auto.select", "Left") == [60, Ack.MALFORMED]
    assert h.selected is None
    assert h.send(Drive.PARKED, "12345", "60", "auto.select", "Left") == [60, Ack.APPLIED]
    assert h.selected == "Left"


def test_nonce_range_edges():
    h = Commands()
    for nonce in ("1", str(2**31 - 1), "+9"):
        assert h.send(Drive.PARKED, "12345", nonce, "auto.select", "Left") == [int(nonce), 0]


def test_a_nonce_is_used_up_whatever_the_answer():
    h = Commands()
    assert h.send(Drive.HUMAN, "12345", "20", "auto.select", "Left") == [20, Ack.NOT_ALLOWED]
    assert h.send(Drive.PARKED, "12345", "20", "auto.select", "Left") == [20, Ack.NOT_ALLOWED]
    assert h.send(Drive.PARKED, "12345", "21", "auto.select", "Middle") == [21, 2]
    assert h.send(Drive.PARKED, "12345", "21", "auto.select", "Left") == [21, 1]
    assert h.selected is None


def test_a_wrong_boot_does_not_use_up_the_nonce():
    h = Commands()
    assert h.send(Drive.PARKED, "999", "30", "auto.select", "Left") == [30, 4]
    assert h.send(Drive.PARKED, "12345", "30", "auto.select", "Left") == [30, 0]
    assert h.selected == "Left"


def test_nonces_need_not_increase():
    h = Commands()
    for nonce in ("900", "5", "77", "1234567890"):
        assert h.send(Drive.PARKED, "12345", nonce, "auto.select", "Right") == [int(nonce), 0]


def test_a_republished_command_is_not_applied_again():
    h = Commands()
    assert h.send(Drive.PARKED, "12345", "40", "auto.select", "Left") == [40, 0]
    h.send(Drive.PARKED, "12345", "41", "auto.select", "Right")
    assert h.send(Drive.PARKED, "12345", "40", "auto.select", "Left") == [40, 1]
    assert h.selected == "Right"


def test_nonces_are_remembered_for_the_whole_boot():
    h = Commands()
    h.send(Drive.PARKED, "12345", "1", "auto.select", "Left")
    for n in range(2, 200):
        h.send(Drive.PARKED, "12345", str(n), "auto.select", "Right")
    assert h.send(Drive.PARKED, "12345", "1", "auto.select", "Left") == [1, 1]
    assert h.selected == "Right"


def test_cycle():
    cycle = parse_cycle("parked:2,HUMAN:3,FSD:5")
    assert [mode_at(cycle, t) for t in (0, 1.99, 2, 4.99, 5, 9.99, 10)] == [
        Mode.PARKED, Mode.PARKED, Mode.HUMAN, Mode.HUMAN, Mode.FSD, Mode.FSD, Mode.PARKED,
    ]  # fmt: skip


def test_plan_field_is_up_to_date():
    text = field_2026.render(tomllib.loads(field_2026.SOURCE.read_text()))
    assert field_2026.PLAN.read_text() == text


needs_driver = pytest.mark.skipif(not DEFAULT_DRIVER.exists(), reason="driver.npz is missing")


class FakeClock:
    def __init__(self):
        self.us = 1_000_000_000

    def __call__(self) -> int:
        return self.us


@pytest.fixture(scope="module")
def run():
    """12 s of a simulated robot on a local NT instance, read back through local subscribers."""
    inst = ntcore.NetworkTableInstance.create()
    opts = ntcore.PubSubOptions(sendAll=True, pollStorage=2000, keepDuplicates=True)
    subs = {
        name: inst.getRawTopic(name).subscribe(c.TOPICS[name].type_string, b"", opts)
        for name in (c.STATE, c.CLOCK, c.MOTION, c.PATH)
    }
    subs[c.AUTO_SELECTED] = inst.getStringTopic(c.AUTO_SELECTED).subscribe("", opts)
    ack = inst.getIntegerArrayTopic(c.ACK).subscribe([], opts)
    cmd = inst.getStringArrayTopic(c.CMD).publish()
    clock = FakeClock()
    world = SimWorld("2026", seed=11)
    options = Options(cycle=parse_cycle("PARKED:2,FSD:6,HUMAN:4"), teleop_clock_s=140.0)
    robot = SimRobot(world, options, inst, now=clock)
    hello = inst.getIntegerArrayTopic(c.HELLO).subscribe([]).get()
    got = {name: [] for name in subs} | {c.ACK: []}
    sent = [
        (1.0, [str(robot.boot), "5", "auto.select", "Left"]),
        (1.5, [str(robot.boot), "5", "auto.select", "Right"]),
        (1.6, [str(robot.boot + 1), "6", "auto.select", "Right"]),
        (3.0, [str(robot.boot), "7", "auto.select", "Right"]),
        (3.2, [str(robot.boot), "0", "auto.select", "Right"]),
        (3.4, [str(robot.boot), "x", "auto.select", "Right"]),
    ]
    for _ in range(600):
        for at, value in sent:
            if robot.loops == round(at / c.LOOP_S):
                cmd.set(value)
        robot.loop()
        for name, sub in subs.items():
            got[name] += [(v.time, v.value) for v in sub.readQueue()]
        got[c.ACK] += [(v.time, list(v.value)) for v in ack.readQueue()]
        clock.us += 20_000
    robot.close()
    ntcore.NetworkTableInstance.destroy(inst)
    return {"got": got, "hello": list(hello), "boot": robot.boot, "start": 1_000_000_000}


@needs_driver
def test_hello(run):
    assert run["hello"] == [1, 0, 2027, 0, run["boot"], 1]
    assert 0 <= run["boot"] < 2**31


@needs_driver
def test_state_goes_out_on_change_from_the_first_loop(run):
    states = [(t, c.unpack_state(v)) for t, v in run["got"][c.STATE]]
    assert states[0][0] == run["start"]
    assert [s for _, s in states] == [(1, 2), (5, 2), (3, 2)]
    assert [t - run["start"] for t, _ in states[1:]] == [2_000_000, 8_000_000]


@needs_driver
def test_motion_rates(run):
    times = np.array([t for t, _ in run["got"][c.MOTION]]) - run["start"]
    parked = times[times < 2_000_000]
    enabled = times[times >= 2_000_000]
    assert len(enabled) == 500
    assert set(np.diff(enabled)) == {20_000}
    assert set(np.diff(parked)) == {200_000}


@needs_driver
def test_clock_ticks_once_a_second_while_enabled(run):
    clocks = [(t - run["start"], c.unpack_clock(v)) for t, v in run["got"][c.CLOCK]]
    assert clocks[0] == (0, (0, False, 65535))
    running = [(t, v) for t, v in clocks if v[0] == c.Period.TELEOP]
    assert running[0] == (2_000_000, (2, True, 140))
    assert [v[2] for _, v in running] == list(range(140, 130, -1))
    assert set(np.diff([t for t, _ in running])) == {1_000_000}


@needs_driver
def test_path_rate_spacing_and_timestamps(run):
    motion = {t: c.unpack_motion(v) for t, v in run["got"][c.MOTION]}
    paths = [(t, c.unpack_path(v)) for t, v in run["got"][c.PATH]]
    times = np.array([t for t, _ in paths]) - run["start"]
    assert times[0] == 2_000_000
    assert set(np.diff(times)) == {100_000}
    assert all(len(p) == 16 for _, p in paths)
    errors = []
    for t, p in paths:
        assert p[0] == pytest.approx(motion[t][:2], abs=1e-6)
        if t + 3_000_000 < run["start"] + 8_000_000:
            for k in range(16):
                real = motion[t + k * 200_000][:2]
                errors.append(math.dist(p[k], real))
    assert np.percentile(errors, 90) < 0.25


@needs_driver
def test_acks(run):
    assert [v for _, v in run["got"][c.ACK]] == [[5, 0], [5, 1], [6, 4], [7, 1], [-1, 5], [-1, 5]]
    assert [v for _, v in run["got"][c.AUTO_SELECTED]] == ["", "Left"]
