import json
import re
import struct

import ntcore
import numpy as np
import pytest

from pwrdrive.dash_sim import contract as c
from pwrdrive.dash_sim import record
from pwrdrive.dash_sim.server import GAVE_UP, Mode, Options, SimRobot, parse_cycle
from pwrdrive.dash_sim.world import DEFAULT_DRIVER, SimWorld
from pwrdrive.learned_driving import strategist as sg
from pwrdrive.learned_driving.shield import Intervention

pytestmark = pytest.mark.skipif(not DEFAULT_DRIVER.exists(), reason="driver.npz is missing")

START = 1_000_000_000
LOG_TYPES = {"int[]": "int64[]"}
SCHEMA_FORMATS = {"float": "f", "double": "d", "bool": "?", "uint8": "B", "uint16": "H",
                  "int32": "i", "int64": "q", "int8": "b", "int16": "h"}  # fmt: skip


class FakeClock:
    def __init__(self):
        self.us = START

    def __call__(self) -> int:
        return self.us


CYCLE = "PARKED:2,FSD:6,HUMAN:4"
BOOT = 123_456


@pytest.fixture(scope="module")
def log_path(tmp_path_factory):
    """12 s of a simulated robot on a local NT instance, recorded."""
    path = tmp_path_factory.mktemp("record") / "run.wpilog"
    inst = ntcore.NetworkTableInstance.create()
    run = record.info(BOOT, 0, {"cycle": CYCLE}, ["--record", str(path)])
    recorder = record.Recorder(inst, path, run)
    cmd = inst.getStringArrayTopic(c.CMD).publish()
    clock = FakeClock()
    options = Options(cycle=parse_cycle(CYCLE), teleop_clock_s=140.0)
    world = SimWorld("2026", seed=0)
    robot = SimRobot(world, options, inst, now=clock, boot=BOOT, **recorder.hooks())
    recorder.boot(robot.boot, clock())
    sent = {50: [str(robot.boot), "5", "auto.select", "Left"],
            150: [str(robot.boot), "6", "auto.select", "Right"]}  # fmt: skip
    for _ in range(600):
        if robot.loops in sent:
            cmd.set(sent[robot.loops])
        robot.loop()
        recorder.boot(robot.boot, clock())
        clock.us += 20_000
    robot.close()
    recorder.close()
    ntcore.NetworkTableInstance.destroy(inst)
    return path


@pytest.fixture(scope="module")
def log(log_path):
    return record.read(log_path)


def values(log, name):
    return log["NT:" + name].records


def schema_format(schema: str) -> str:
    """Bit-fields of one type share its storage unit until it is full (WPILib struct spec)."""
    fmt, bits = "<", 0
    for field in schema.split(";"):
        kind, name = re.sub(r"^enum\s*\{[^}]*\}\s*", "", field).split()[:2]
        width = int(name.split(":")[1]) if ":" in name else 0
        if width and bits > 0 and bits + width <= 8 * struct.calcsize(SCHEMA_FORMATS[kind]):
            bits += width
            continue
        count = re.search(r"\[(\d+)\]", name)
        fmt += (count[1] if count else "") + SCHEMA_FORMATS[kind]
        bits = width
    return fmt


def test_every_topic_with_its_type(log):
    absent = {c.FSD_REFUSAL, c.FUEL}
    assert not {"NT:" + name for name in absent} & log.keys()
    for name, topic in c.TOPICS.items():
        if name in absent:
            continue
        entry = log["NT:" + name]
        assert entry.type == LOG_TYPES.get(topic.type_string, topic.type_string), name
        assert entry.records, name
    assert "NTConnection" in log


def test_struct_schemas_are_in_the_log(log):
    for s in c.STRUCTS:
        entry = log[f"NT:/.schema/{s.type_string}"]
        assert entry.type == "structschema"
        assert [v.decode() for _, v in entry.records] == [s.schema]
        assert struct.calcsize(schema_format(s.schema)) == s.size


def logged_formats(log) -> dict[str, str]:
    return {s.name: schema_format(log[f"NT:/.schema/{s.type_string}"].records[0][1].decode())
            for s in c.STRUCTS}  # fmt: skip


def rates(times) -> set[int]:
    return set(np.diff(times))


def test_rates(log):
    motion = np.array([t for t, _ in values(log, c.MOTION)]) - START
    assert rates(motion[motion < 2_000_000]) == {200_000}
    assert rates(motion[motion >= 2_000_000]) == {20_000}
    assert len(motion[motion >= 2_000_000]) == 500
    paths = [t for t, v in values(log, c.PATH) if v]
    assert rates(paths) == {100_000} and paths[0] - START == 2_000_000
    ticking = [t for t, v in values(log, c.CLOCK) if c.unpack_clock(v)[0] == c.Period.TELEOP]
    assert rates(ticking) == {1_000_000} and len(ticking) == 10


def test_values_match_the_golden_bytes_and_layout(log):
    state = values(log, c.STATE)
    assert [(t - START, v) for t, v in state] == [
        (0, bytes.fromhex("0102")), (2_000_000, bytes.fromhex("0502")),
        (8_000_000, bytes.fromhex("0302")),
    ]  # fmt: skip
    clocks = values(log, c.CLOCK)
    assert clocks[0] == (START, bytes.fromhex("0000ffff"))
    assert clocks[1] == (START + 2_000_000, bytes.fromhex("02018c00"))
    by_schema = logged_formats(log)
    for _, v in values(log, c.MOTION):
        assert len(v) == c.DASH_MOTION.size
        assert struct.unpack(by_schema["DashMotion"], v) == c.unpack_motion(v)
        assert c.pack_motion(*c.unpack_motion(v)) == v
    point = by_schema["DashPathPoint"]
    for _, v in values(log, c.PATH):
        assert len(v) in (0, c.PATH_POINTS * struct.calcsize(point))
        assert list(struct.iter_unpack(point, v)) == c.unpack_path(v)
        assert c.pack_path(c.unpack_path(v)) == v


def test_hello_commands_and_acks(log):
    ((_, hello),) = values(log, c.HELLO)
    boot = struct.unpack("<6q", hello)[4]
    assert struct.unpack("<6q", hello) == tuple(c.hello(boot, c.CAPS_ALL))
    cmds = [v for _, v in values(log, c.CMD)]
    assert len(cmds) == 2 and b"auto.select" in cmds[0] and b"Left" in cmds[0]
    acks = [struct.unpack("<2q", v) for _, v in values(log, c.ACK)]
    assert acks == [(5, 0), (6, 1)]
    selected = [v for _, v in values(log, c.AUTO_SELECTED)]
    assert selected == [b"", b"Left"]


def test_the_raw_plan_is_logged_beside_each_path_and_never_on_nt(log):
    raw = log[record.RAW_PATH]
    assert raw.type == c.TOPICS[c.PATH].type_string
    paths = {t: c.unpack_path(v) for t, v in values(log, c.PATH) if v}
    assert [t for t, _ in raw.records] == list(paths)
    for t, v in raw.records:
        points = c.unpack_path(v)
        assert len(points) == c.PATH_POINTS
        assert points[0] == paths[t][0]
    assert not [name for name in log if name.startswith("NT:") and "pwrdrive" in name]


def test_what_the_safety_filter_does_is_logged_on_change(log):
    entry = log[record.INTERVENTION]
    assert entry.type == "string"
    names = [v.decode() for _, v in entry.records]
    assert names and all(a != b for a, b in zip(names, names[1:], strict=False))
    assert set(names) <= {k.name for k in Intervention} | {GAVE_UP}
    fsd = START + 2_000_000
    assert all(fsd <= t < fsd + 6_000_000 or n == "NONE" for (t, _), n in zip(entry.records, names,
                                                                             strict=True))


def test_the_strategists_decision_is_logged_twice_a_second_while_enabled(log):
    entry = log[record.STRATEGY]
    assert entry.type == "string"
    times = [t - START for t, _ in entry.records]
    decisions = [json.loads(v) for _, v in entry.records]
    assert times[0] >= 2_000_000 and 18 <= len(decisions) <= 22
    for d in decisions:
        assert d["mode"] in sg.MODES and d["reason"] and d["offense"] == 0
        assert len(d["gain"]) == len(d["opponents"]) == sg.N_OPP
    assert not [name for name in log if name.startswith("NT:") and "strategy" in name]


def test_run_info_and_boot_id_in_the_log(log_path, log):
    run = record.header(log_path)
    assert run["boot_id"] == BOOT and run["seed"] == 0
    assert run["spec"] == f"dash/{c.CORE_MAJOR}.{c.CORE_MINOR}"
    assert (run["season"], run["game_rev"]) == (c.SEASON, c.GAME_REV)
    assert run["options"] == {"cycle": CYCLE} and run["argv"][0] == "--record"
    boots = log[record.BOOT_ID]
    assert boots.type == "int64" and json.loads(boots.metadata) == run
    assert boots.records == [(START, struct.pack("<q", BOOT))]


def test_only_a_new_boot_id_is_logged(tmp_path):
    path = tmp_path / "boots.wpilog"
    inst = ntcore.NetworkTableInstance.create()
    recorder = record.Recorder(inst, path, record.info(5, 0, {}, []))
    for boot, t in ((5, 10), (5, 20), (7, 30), (7, 40), (5, 50)):
        recorder.boot(boot, t)
    recorder.close()
    ntcore.NetworkTableInstance.destroy(inst)
    boots = record.read(path)[record.BOOT_ID].records
    assert boots == [(t, struct.pack("<q", b)) for b, t in ((5, 10), (7, 30), (5, 50))]


class Counting:
    def __init__(self, publisher):
        self.publisher, self.sent = publisher, []

    def set(self, value, time=0):
        self.sent.append(
            bytes(value) if isinstance(value, bytes) else struct.pack(f"<{len(value)}q", *value)
        )
        self.publisher.set(value, time)

    def close(self):
        self.publisher.close()


def test_a_still_parked_robot_logs_every_repeat(tmp_path):
    """Replay tells a still robot from a stale one only if every repeat is in the log."""
    path = tmp_path / "parked.wpilog"
    inst = ntcore.NetworkTableInstance.create()
    recorder = record.Recorder(inst, path, record.info(BOOT, 1, {}, []))
    cmd = inst.getStringArrayTopic(c.CMD).publish(ntcore.PubSubOptions(keepDuplicates=True))
    clock = FakeClock()
    robot = SimRobot(SimWorld("2026", seed=2), Options(cycle=[(Mode.PARKED, 60.0)]), inst,
                     now=clock, boot=BOOT)  # fmt: skip
    pub = robot.pub
    pub.motion, pub.path, pub.ack = Counting(pub.motion), Counting(pub.path), Counting(pub.ack)
    path_value = c.pack_path(robot.world.predict())
    for _ in range(250):
        if robot.loops % c.PATH_LOOPS == 0:
            pub.path.set(path_value, clock())
        if robot.loops % 25 == 0:
            cmd.set(["not a boot id"])
        robot.loop()
        clock.us += 20_000
    motion, paths, acks = pub.motion.sent, pub.path.sent, pub.ack.sent
    robot.close()
    recorder.close()
    ntcore.NetworkTableInstance.destroy(inst)
    log = record.read(path)
    assert (len(motion), len(paths), len(acks)) == (25, 50, 10)
    assert len(set(motion)) == len(set(paths)) == len(set(acks)) == 1
    assert acks[0] == struct.pack("<2q", c.NO_NONCE, c.Ack.MALFORMED)
    for name, sent in ((c.MOTION, motion), (c.PATH, paths), (c.ACK, acks)):
        assert [v for _, v in values(log, name)] == sent, name
    motion_times = [t - START for t, _ in values(log, c.MOTION)]
    assert motion_times == list(range(180_000, 5_000_000, 200_000))


@pytest.mark.parametrize("name", [n for n, t in c.TOPICS.items() if t.keep_duplicates])
def test_every_keep_duplicates_topic_logs_repeats(tmp_path, name):
    path = tmp_path / "repeats.wpilog"
    inst = ntcore.NetworkTableInstance.create()
    recorder = record.Recorder(inst, path, record.info(BOOT, 0, {}, []))
    topic = c.TOPICS[name]
    pub = inst.getRawTopic(name).publish(
        topic.type_string, ntcore.PubSubOptions(keepDuplicates=True)
    )
    for i in range(20):
        pub.set(b"\x01" * 16, START + i * 200_000)
    pub.close()
    recorder.close()
    ntcore.NetworkTableInstance.destroy(inst)
    assert [t - START for t, _ in values(record.read(path), name)] == [
        i * 200_000 for i in range(20)
    ]
