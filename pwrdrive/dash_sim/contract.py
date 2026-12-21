"""The dashboard's `/dash` contract, dash/1.0: topics, NT types, struct layouts, units and rates.

Everything the simulator publishes about the contract is here, so that a change to the spec is
a change to this file. It follows robot-telemetry.md (dash/1.0) and the robot's reference
implementation (2026Rebuilt PR #20, DashConstants.java and util/dash/*).
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from enum import IntEnum

CORE_MAJOR = 1
CORE_MINOR = 0
SEASON = 2027
GAME_REV = 0
CAP_FSD = 1

PORT = 5810
LOOP_S = 0.02

HELLO = "/dash/hello"
STATE = "/dash/state"
CLOCK = "/dash/clock"
MOTION = "/dash/motion"
PATH = "/dash/path"
AUTO_OPTIONS = "/dash/auto/options"
AUTO_SELECTED = "/dash/auto/selected"
CMD = "/dash/cmd"
ACK = "/dash/ack"

STARTUP_WAIT_S = 2.0
MOVING_SPEED = 0.05  # m/s or rad/s
IDLE_MOTION_LOOPS = 10  # motion every 10th loop (5 Hz) while disabled and still
PATH_LOOPS = 5  # 10 Hz
PATH_STEP_S = 0.2
PATH_POINTS = 16
CMD_QUEUE_DEPTH = 16
AUTO_SELECT = "auto.select"


class Drive(IntEnum):
    PARKED = 1
    HOLD = 2
    HUMAN = 3
    AUTO = 4
    FSD = 5
    TEST = 6
    FAULT = 7
    ESTOP = 8


class Alliance(IntEnum):
    UNKNOWN = 0
    RED = 1
    BLUE = 2


class Period(IntEnum):
    NONE = 0
    AUTO = 1
    TELEOP = 2


class Ack(IntEnum):
    APPLIED = 0
    NOT_ALLOWED = 1  # also a nonce seen before in this boot
    BAD_ARGUMENTS = 2
    UNKNOWN_COMMAND = 3
    WRONG_BOOT_ID = 4
    MALFORMED = 5  # never applied, its nonce not used up; nonce -1 if unreadable


NO_CLOCK = 65535
NO_NONCE = -1


@dataclass(frozen=True, slots=True)
class StructType:
    name: str
    schema: str
    fmt: str  # little-endian, no padding

    @property
    def type_string(self) -> str:
        return f"struct:{self.name}"

    @property
    def size(self) -> int:
        return struct.calcsize(self.fmt)


DASH_STATE = StructType(
    "DashState",
    "enum {PARKED=1,HOLD=2,HUMAN=3,AUTO=4,FSD=5,TEST=6,FAULT=7,ESTOP=8} uint8 drive;"
    "enum {UNKNOWN=0,RED=1,BLUE=2} uint8 alliance",
    "<BB",
)
DASH_CLOCK = StructType(
    "DashClock",
    "enum {NONE=0,AUTO=1,TELEOP=2} uint8 period;bool running;uint16 remaining_s",
    "<B?H",
)
DASH_MOTION = StructType(
    "DashMotion",
    "float x;float y;float heading;float vx;float vy;float omega;bool localized",
    "<6f?",
)
DASH_PATH_POINT = StructType("DashPathPoint", "float x;float y", "<2f")
STRUCTS = (DASH_STATE, DASH_CLOCK, DASH_MOTION, DASH_PATH_POINT)


@dataclass(frozen=True, slots=True)
class Topic:
    name: str
    type_string: str
    keep_duplicates: bool = False


TOPICS = {
    t.name: t
    for t in (
        Topic(HELLO, "int[]"),
        Topic(STATE, DASH_STATE.type_string),
        Topic(CLOCK, DASH_CLOCK.type_string),
        Topic(MOTION, DASH_MOTION.type_string, keep_duplicates=True),
        Topic(PATH, f"{DASH_PATH_POINT.type_string}[]", keep_duplicates=True),
        Topic(AUTO_OPTIONS, "string[]"),
        Topic(AUTO_SELECTED, "string"),
        Topic(ACK, "int[]", keep_duplicates=True),
        Topic(CMD, "string[]"),
    )
}


def hello(boot_id: int, caps: int) -> list[int]:
    return [CORE_MAJOR, CORE_MINOR, SEASON, GAME_REV, boot_id, caps]


def pack_state(drive: int, alliance: int) -> bytes:
    return struct.pack(DASH_STATE.fmt, drive, alliance)


def pack_clock(period: int, running: bool, remaining_s: int) -> bytes:
    return struct.pack(DASH_CLOCK.fmt, period, running, remaining_s)


def pack_motion(x, y, heading, vx, vy, omega, localized: bool) -> bytes:
    values = [x, y, heading, vx, vy, omega]
    try:
        finite = all(math.isfinite(v) for v in struct.unpack("<6f", struct.pack("<6f", *values)))
    except OverflowError:
        finite = False
    if not finite:
        values, localized = [0.0] * 6, False
    return struct.pack(DASH_MOTION.fmt, *values, localized)


def pack_path(points) -> bytes:
    return b"".join(struct.pack(DASH_PATH_POINT.fmt, float(x), float(y)) for x, y in points)


def unpack_state(b: bytes) -> tuple[int, int]:
    return struct.unpack(DASH_STATE.fmt, b)


def unpack_clock(b: bytes) -> tuple[int, bool, int]:
    return struct.unpack(DASH_CLOCK.fmt, b)


def unpack_motion(b: bytes) -> tuple:
    return struct.unpack(DASH_MOTION.fmt, b)


def unpack_path(b: bytes) -> list[tuple[float, float]]:
    size = DASH_PATH_POINT.size
    if len(b) % size:
        raise ValueError(f"{len(b)} bytes is not a whole number of path points")
    return [struct.unpack_from(DASH_PATH_POINT.fmt, b, k) for k in range(0, len(b), size)]
