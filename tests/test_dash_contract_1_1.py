import math

import pytest

from pwrdrive.dash_sim import contract as c
from pwrdrive.dash_sim.contract import Contact, Ended, FsdValue, PathMeta, Safety, Status, Trip

H = c.NO_HEADING_MRAD


def hexbytes(text: str) -> bytes:
    return bytes.fromhex(text.replace(" ", ""))


def test_hello_golden_values():
    assert c.hello(123456789, 0) == [1, 3, 2027, 0, 123456789, 0]
    assert c.hello(123456789, c.CAP_FSD) == [1, 3, 2027, 0, 123456789, 1]
    assert c.hello(123456789, 15) == [1, 3, 2027, 0, 123456789, 15]
    assert c.hello(123456789, 15 | c.CAP_REFUSALS) == [1, 3, 2027, 0, 123456789, 31]
    assert c.hello(123456789, c.CAPS_ALL) == [1, 3, 2027, 0, 123456789, 127]


@pytest.mark.parametrize(
    ("meta", "golden"),
    [
        (PathMeta(5.0, 2.5, Contact.ROBOT, Safety.NONE, 7, 1.2, 0.18),
         "F4 01 FA 00 02 07 3C 12 FF"),
        (PathMeta(safety=Safety.STEERED, disagree=0.07), "00 00 00 00 20 00 00 07 FF"),
        (PathMeta(3.10, 7.55, Contact.STRUCTURE, Safety.STOPPED, 0, 0.40, None),
         "36 01 F3 02 41 00 14 FF FF"),
        (PathMeta(9.87, 1.02, Contact.PARTNER, Safety.FALLBACK_PLANNER, 3, 2.96, 3.10),
         "DB 03 66 00 33 03 94 FE FF"),
        (c.EMPTY_META, "00 00 00 00 00 00 00 FF FF"),
    ],
)  # fmt: skip
def test_path_meta_goldens(meta, golden):
    assert c.pack_meta(meta) == hexbytes(golden)
    assert c.unpack_meta(hexbytes(golden))[7] == 255


def test_path_meta_clamps_and_sentinels():
    far = c.unpack_meta(c.pack_meta(PathMeta(400.0, -400.0, Contact.STRUCTURE, contact_t=9.0)))
    assert far[:2] == (32767, -32767) and far[5] == 150
    assert c.unpack_meta(c.pack_meta(PathMeta(1, 1, Contact.ROBOT, contact_t=-1)))[5] == 0
    assert c.unpack_meta(c.pack_meta(PathMeta(disagree=2.539)))[6] == 254
    assert c.unpack_meta(c.pack_meta(PathMeta(disagree=99.0)))[6] == 254
    assert c.unpack_meta(c.pack_meta(PathMeta(disagree=0.0)))[6] == 0
    none = c.unpack_meta(c.pack_meta(PathMeta(5.0, 5.0, Contact.NONE, Safety.SLOWED, 9, 1.0)))
    assert none == (0, 0, 0, 1, 0, 0, 255, 255)


def robot(id, alliance, x, y, v, heading_deg, sigma, conf, age):
    vx, vy = v if v is not None else (None, None)
    heading = None if heading_deg is None else math.radians(heading_deg)
    return c.DetectedRobot(id, alliance, x, y, vx, vy, heading, sigma, conf, age)


@pytest.mark.parametrize(
    ("r", "golden"),
    [
        (robot(7, c.Alliance.RED, 12.40, 3.05, (1.5, -0.3), None, 0.40, 0.90, 0.2),
         "07 01 D8 04 31 01 0F FD 80 08 5A 02"),
        (robot(12, c.Alliance.BLUE, 0.00, 8.10, None, 179, 20.0, 0.35, 30.0),
         "0C 02 00 00 2A 03 80 80 A6 FF 23 FF"),
        (robot(200, c.Alliance.UNKNOWN, -0.05, 4.00, (-13.0, 0.04), -91, 0.12, 1.0, 0.0),
         "C8 00 FB FF 90 01 81 00 D3 02 64 00"),
    ],
)  # fmt: skip
def test_robot_goldens(r, golden):
    assert c.pack_robot(r) == hexbytes(golden)
    assert c.unpack_robots(hexbytes(golden))[0][0] == r.id


def test_robot_clamps_and_sentinels():
    def fields(**kw):
        base = dict(id=1, alliance=0, x=0, y=0, vx=0.0, vy=0.0, heading=0.0, sigma=0, conf=1,
                    age=0)  # fmt: skip
        return c.unpack_robots(c.pack_robot(c.DetectedRobot(**(base | kw))))[0]

    assert fields(x=500.0, y=-500.0)[2:4] == (32767, -32767)
    assert fields(vx=-12.8, vy=12.8)[4:6] == (-127, 127)
    assert fields(vx=None)[4:6] == (-128, -128)
    cases = ((179, -90), (180, -90), (-180, -90), (178, 89), (-179, -89), (-181, -90), (1, 1))
    for deg, want in cases:
        assert fields(heading=math.radians(deg))[6] == want, deg
    assert fields(heading=None)[6] == -128
    assert fields(sigma=12.75)[7] == 255 and fields(sigma=99)[7] == 255
    assert fields(age=25.5)[9] == 255 and fields(age=1e9)[9] == 255
    assert fields(conf=1.7)[8] == 100 and fields(conf=-1)[8] == 0
    with pytest.raises(ValueError):
        c.pack_robots([c.DetectedRobot(k, 0, 0, 0, None, None, None, 0, 1, 0) for k in range(9)])


@pytest.mark.parametrize(
    ("value", "golden"),
    [
        (FsdValue(), "00 00 00 00 00 00 00 80 00"),
        (FsdValue(Status.DRIVING), "01 00 00 00 00 00 00 80 00"),
        (FsdValue(Status.DRIVING, Trip.ERRAND, 0, 1240, 305), "11 00 D8 04 31 01 00 80 00"),
        (FsdValue(Status.DRIVING, Trip.GOTO_THEN_STOP, 60, 1240, 305, 1571),
         "21 3C D8 04 31 01 23 06 00"),
        (FsdValue(Status.ARRIVED, Trip.ERRAND, -100, 1500, 600), "12 9C DC 05 58 02 00 80 00"),
        (FsdValue(Status.DRIVING, Trip.NONE, -100), "01 9C 00 00 00 00 00 80 00"),
        (FsdValue(Status.ARRIVED, Trip.GOTO_THEN_STOP, 60, 1240, 305, 1571, Ended.REACHED),
         "22 3C D8 04 31 01 23 06 05"),
        (FsdValue(offense=60, ended=Ended.REACHED), "00 3C 00 00 00 00 00 80 05"),
        (FsdValue(Status.UNREACHABLE, Trip.GOTO_THEN_STOP, 0, 300, 750, -1571),
         "23 00 2C 01 EE 02 DD F9 00"),
        (FsdValue(ended=Ended.NO_ROUTE), "00 00 00 00 00 00 00 80 03"),
        (FsdValue(offense=-40, ended=Ended.DRIVER_TAKEOVER), "00 D8 00 00 00 00 00 80 01"),
        (FsdValue(offense=-40, ended=Ended.DISABLED), "00 D8 00 00 00 00 00 80 06"),
        (FsdValue(offense=60, ended=Ended.SAFETY_GAVE_UP), "00 3C 00 00 00 00 00 80 07"),
        (FsdValue(ended=Ended.CLEARED), "00 00 00 00 00 00 00 80 08"),
    ],
)  # fmt: skip
def test_fsd_goldens(value, golden):
    assert c.pack_fsd(value) == hexbytes(golden)
    assert c.unpack_fsd(hexbytes(golden)) == value


def test_fsd_start_up_value_and_heading_encoding():
    assert c.pack_fsd(c.START_FSD) == hexbytes("00 00 00 00 00 00 00 80 00")
    assert c.heading_mrad(None) == H
    assert c.heading_mrad(math.pi / 2) == 1571
    assert c.heading_mrad(math.pi) == 3142 and c.heading_mrad(-math.pi) == -3142
    assert c.heading_mrad(3 * math.pi / 2) == -1571
    assert c.cm(400.0) == 32767 and c.cm(-400.0) == -32767


SCHEMAS = {
    "DashState": "enum {PARKED=1,HOLD=2,HUMAN=3,AUTO=4,FSD=5,TEST=6,FAULT=7,ESTOP=8} uint8 drive;"
    "enum {UNKNOWN=0,RED=1,BLUE=2} uint8 alliance",
    "DashClock": "enum {NONE=0,AUTO=1,TELEOP=2} uint8 period;bool running;uint16 remaining_s",
    "DashMotion": "float x;float y;float heading;float vx;float vy;float omega;bool localized",
    "DashPathPoint": "float x;float y",
    "DashPathMeta": "int16 contact_x_cm;int16 contact_y_cm;enum {NONE=0,STRUCTURE=1,ROBOT=2,"
    "PARTNER=3} uint8 contact_kind:4;enum {NONE=0,SLOWED=1,STEERED=2,FALLBACK_PLANNER=3,"
    "STOPPED=4} uint8 safety:4;uint8 contact_track;uint8 contact_t_20ms;uint8 disagree_cm;"
    "uint8 conf_pct",
    "DashRobot": "uint8 id;enum {UNKNOWN=0,RED=1,BLUE=2} uint8 alliance;int16 x_cm;int16 y_cm;"
    "int8 vx_dmps;int8 vy_dmps;int8 heading_2deg;uint8 sigma_5cm;uint8 conf_pct;uint8 age_ds",
    "DashFsd": "enum {NONE=0,DRIVING=1,ARRIVED=2,UNREACHABLE=3} uint8 status:4;enum {NONE=0,"
    "ERRAND=1,GOTO_THEN_STOP=2} uint8 trip:4;int8 offense;int16 x_cm;int16 y_cm;int16 "
    "heading_mrad;enum {NONE=0,DRIVER_TAKEOVER=1,GAVE_UP=2,NO_ROUTE=3,INPUT_LOST=4,REACHED=5,"
    "DISABLED=6,SAFETY_GAVE_UP=7,CLEARED=8} uint8 ended",
    "DashFsdRefusal": "uint8 seq;uint8 reason;uint8 source",
    "DashFuel": "uint8 source;uint8 cols;uint8 rows;uint16 cell_mm;uint8 balls_20th[2211];"
    "uint8 conf[2211]",
}


def test_exact_schema_strings_and_sizes():
    assert {s.name: s.schema for s in c.STRUCTS} == SCHEMAS
    sizes = {s.name: s.size for s in c.STRUCTS}
    assert sizes == {"DashState": 2, "DashClock": 4, "DashMotion": 25, "DashPathPoint": 8,
                     "DashPathMeta": 9, "DashRobot": 12, "DashFsd": 9,
                     "DashFsdRefusal": 3, "DashFuel": 4427}  # fmt: skip


def test_no_whitespace_around_semicolons():
    for s in c.STRUCTS:
        assert not s.schema.endswith(";") and not s.schema.startswith(";")
        for piece in s.schema.split(";"):
            assert piece == piece.strip(), (s.name, piece)


def test_new_topics():
    assert c.TOPICS[c.PATH_META].type_string == "struct:DashPathMeta"
    assert c.TOPICS[c.ROBOTS].type_string == "struct:DashRobot[]"
    assert c.TOPICS[c.FSD].type_string == "struct:DashFsd"
    keep = {name for name, t in c.TOPICS.items() if t.keep_duplicates}
    assert keep == {c.MOTION, c.PATH, c.PATH_META, c.ROBOTS, c.ACK, c.FSD_REFUSAL, c.FUEL}
