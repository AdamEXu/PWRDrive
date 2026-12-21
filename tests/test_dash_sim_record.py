import re
import struct

import ntcore
import numpy as np
import pytest

from pwrdrive.dash_sim import contract as c
from pwrdrive.dash_sim import record
from pwrdrive.dash_sim.server import Options, SimRobot, parse_cycle
from pwrdrive.dash_sim.world import DEFAULT_DRIVER, SimWorld

pytestmark = pytest.mark.skipif(not DEFAULT_DRIVER.exists(), reason="driver.npz is missing")

START = 1_000_000_000
LOG_TYPES = {"int[]": "int64[]"}
SCHEMA_FORMATS = {"float": "f", "double": "d", "bool": "?", "uint8": "B", "uint16": "H",
                  "int32": "i", "int64": "q"}  # fmt: skip


class FakeClock:
    def __init__(self):
        self.us = START

    def __call__(self) -> int:
        return self.us


@pytest.fixture(scope="module")
def log(tmp_path_factory):
    """12 s of a simulated robot on a local NT instance, recorded and read back."""
    path = tmp_path_factory.mktemp("record") / "run.wpilog"
    inst = ntcore.NetworkTableInstance.create()
    recorder = record.Recorder(inst, path)
    cmd = inst.getStringArrayTopic(c.CMD).publish()
    clock = FakeClock()
    options = Options(cycle=parse_cycle("PARKED:2,FSD:6,HUMAN:4"), teleop_clock_s=140.0)
    robot = SimRobot(SimWorld("2026", seed=11), options, inst, now=clock)
    sent = {50: [str(robot.boot), "5", "auto.select", "Left"],
            150: [str(robot.boot), "6", "auto.select", "Right"]}  # fmt: skip
    for _ in range(600):
        if robot.loops in sent:
            cmd.set(sent[robot.loops])
        robot.loop()
        clock.us += 20_000
    robot.close()
    recorder.close()
    ntcore.NetworkTableInstance.destroy(inst)
    return record.read(path)


def values(log, name):
    return log["NT:" + name].records


def schema_format(schema: str) -> str:
    fmt = "<"
    for field in schema.split(";"):
        kind = re.sub(r"^enum\s*\{[^}]*\}\s*", "", field.strip()).split()[0]
        fmt += SCHEMA_FORMATS[kind]
    return fmt


def test_every_topic_with_its_type(log):
    for name, topic in c.TOPICS.items():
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
    assert struct.unpack("<6q", hello) == tuple(c.hello(boot, c.CAP_FSD))
    cmds = [v for _, v in values(log, c.CMD)]
    assert len(cmds) == 2 and b"auto.select" in cmds[0] and b"Left" in cmds[0]
    acks = [struct.unpack("<2q", v) for _, v in values(log, c.ACK)]
    assert acks == [(5, 0), (6, 1)]
    selected = [v for _, v in values(log, c.AUTO_SELECTED)]
    assert selected == [b"", b"Left"]
