"""The dashboard's `/dash` contract, dash/1.3: topics, NT types, struct layouts, units and rates.

Everything the simulator publishes about the contract is here, so that a change to the spec is
a change to this file. It follows robot-telemetry.md (dash/1.2, 2026-12-21), for 1.0 the robot's
reference implementation (2026Rebuilt PR #20), and for 1.3 the fuel map agreed with the dashboard.
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from enum import IntEnum

import numpy as np

CORE_MAJOR = 1
CORE_MINOR = 3
SEASON = 2027
GAME_REV = 0
CAP_FSD = 1
CAP_ROBOTS = 2
CAP_FSD_CMD = 4
CAP_PATH_META = 8
CAP_REFUSALS = 16  # only with CAP_FSD
CAP_FSD_ENGAGE = 32  # only with CAP_FSD_CMD
CAP_FSD_CANCEL = 64  # only with CAP_FSD_CMD
CAP_FUEL = 128  # not in CAPS_ALL: the 2D simulator has no fuel map
CAPS_ALL = (
    CAP_FSD | CAP_ROBOTS | CAP_FSD_CMD | CAP_PATH_META | CAP_REFUSALS | CAP_FSD_ENGAGE
    | CAP_FSD_CANCEL
)  # fmt: skip

PORT = 5810
LOOP_S = 0.02

HELLO = "/dash/hello"
STATE = "/dash/state"
CLOCK = "/dash/clock"
MOTION = "/dash/motion"
PATH = "/dash/path"
PATH_META = "/dash/path/meta"
ROBOTS = "/dash/robots"
FSD = "/dash/fsd"
FSD_REFUSAL = "/dash/fsd/refusal"
AUTO_OPTIONS = "/dash/auto/options"
AUTO_SELECTED = "/dash/auto/selected"
CMD = "/dash/cmd"
ACK = "/dash/ack"
FUEL = "/dash/game/fuel"

STARTUP_WAIT_S = 2.0
MOVING_SPEED = 0.05  # m/s or rad/s
IDLE_MOTION_LOOPS = 10  # motion every 10th loop (5 Hz) while disabled and still
PATH_LOOPS = 5  # 10 Hz
PATH_STEP_S = 0.2
PATH_POINTS = 16
CMD_QUEUE_DEPTH = 16
AUTO_SELECT = "auto.select"
FSD_GOTO = "fsd.goto"
FSD_CLEAR = "fsd.clear"
FSD_STANCE = "fsd.stance"
FSD_ENGAGE = "fsd.engage"
FSD_CANCEL = "fsd.cancel"
FSD_COMMANDS = (FSD_GOTO, FSD_CLEAR, FSD_STANCE, FSD_ENGAGE, FSD_CANCEL)
OFFENSE_MAX = 100
ROBOTS_LOOPS = 5  # 10 Hz
MAX_ROBOTS = 8
FUEL_LOOPS = 10  # 5 Hz
FUEL_COLS, FUEL_ROWS, FUEL_CELL_MM = 67, 33, 250

TAKEOVER_DEFLECT = 0.15
TAKEOVER_HOLD_S = 0.10
TAKEOVER_FAST_DEFLECT = 0.50
ENGAGE_CHECK_S = 0.25
ENGAGE_CONTACT_S = 1.5
ENGAGE_MAX_AGE_S = 1.0  # of an fsd.engage when it is read
ARRIVE_POS_M = 0.10
ARRIVE_HEADING_RAD = 0.05
STOP_SPEED_MPS = 0.05
STOP_OMEGA_RADPS = 0.05
ARRIVED_S = 1.0
NO_ROUTE_S = 2.0
NO_ROUTE_RESET_S = 0.5
PARTNER_HARD_MPS = 1.0
GOTO_SETTLE_S = 3.0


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
    ENGAGE_REFUSED = 6


class Source(IntEnum):
    OWN_CONTROL = 0
    CMD = 1


class FuelSource(IntEnum):
    SIM_CAMERAS = 1
    ROBOT = 2


class Contact(IntEnum):
    NONE = 0
    STRUCTURE = 1
    ROBOT = 2  # a likely foul on a robot not known to be a partner
    PARTNER = 3  # a partner, closing faster than PARTNER_HARD_MPS


class Safety(IntEnum):
    NONE = 0
    SLOWED = 1
    STEERED = 2
    FALLBACK_PLANNER = 3
    STOPPED = 4


class Status(IntEnum):
    NONE = 0
    DRIVING = 1
    ARRIVED = 2
    UNREACHABLE = 3


class Trip(IntEnum):
    NONE = 0
    ERRAND = 1
    GOTO_THEN_STOP = 2


class Ended(IntEnum):
    NONE = 0
    DRIVER_TAKEOVER = 1
    GAVE_UP = 2
    NO_ROUTE = 3
    INPUT_LOST = 4
    REACHED = 5
    DISABLED = 6
    SAFETY_GAVE_UP = 7
    CLEARED = 8


ENDED_PRIORITY = (
    Ended.DISABLED,
    Ended.DRIVER_TAKEOVER,
    Ended.INPUT_LOST,
    Ended.SAFETY_GAVE_UP,
    Ended.CLEARED,
    Ended.NO_ROUTE,
    Ended.GAVE_UP,
    Ended.REACHED,
)

NO_CLOCK = 65535
NO_NONCE = -1
NO_HEADING_MRAD = -32768
NO_VELOCITY = -128
NO_ROBOT_HEADING = -128
NO_TRACK = 0
UNKNOWN_CM = 255  # disagree_cm
CONF_NOT_COMPUTED = 255
I16_MAX = 32767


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
DASH_PATH_META = StructType(
    "DashPathMeta",
    "int16 contact_x_cm;int16 contact_y_cm;"
    "enum {NONE=0,STRUCTURE=1,ROBOT=2,PARTNER=3} uint8 contact_kind:4;"
    "enum {NONE=0,SLOWED=1,STEERED=2,FALLBACK_PLANNER=3,STOPPED=4} uint8 safety:4;"
    "uint8 contact_track;uint8 contact_t_20ms;uint8 disagree_cm;uint8 conf_pct",
    "<hhBBBBB",
)
DASH_ROBOT = StructType(
    "DashRobot",
    "uint8 id;enum {UNKNOWN=0,RED=1,BLUE=2} uint8 alliance;int16 x_cm;int16 y_cm;int8 vx_dmps;"
    "int8 vy_dmps;int8 heading_2deg;uint8 sigma_5cm;uint8 conf_pct;uint8 age_ds",
    "<BBhhbbbBBB",
)
DASH_FSD = StructType(
    "DashFsd",
    "enum {NONE=0,DRIVING=1,ARRIVED=2,UNREACHABLE=3} uint8 status:4;"
    "enum {NONE=0,ERRAND=1,GOTO_THEN_STOP=2} uint8 trip:4;int8 offense;int16 x_cm;int16 y_cm;"
    "int16 heading_mrad;enum {NONE=0,DRIVER_TAKEOVER=1,GAVE_UP=2,NO_ROUTE=3,INPUT_LOST=4,"
    "REACHED=5,DISABLED=6,SAFETY_GAVE_UP=7,CLEARED=8} uint8 ended",
    "<BbhhhB",
)
DASH_FSD_REFUSAL = StructType("DashFsdRefusal", "uint8 seq;uint8 reason;uint8 source", "<BBB")
DASH_FUEL = StructType(
    "DashFuel",
    "uint8 source;uint8 cols;uint8 rows;uint16 cell_mm;uint8 balls_20th[2211];uint8 conf[2211]",
    "<BBBH2211s2211s",
)
STRUCTS = (
    DASH_STATE, DASH_CLOCK, DASH_MOTION, DASH_PATH_POINT, DASH_PATH_META, DASH_ROBOT, DASH_FSD,
    DASH_FSD_REFUSAL, DASH_FUEL,
)  # fmt: skip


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
        Topic(PATH_META, DASH_PATH_META.type_string, keep_duplicates=True),
        Topic(ROBOTS, f"{DASH_ROBOT.type_string}[]", keep_duplicates=True),
        Topic(FSD, DASH_FSD.type_string),
        Topic(FSD_REFUSAL, DASH_FSD_REFUSAL.type_string, keep_duplicates=True),
        Topic(AUTO_OPTIONS, "string[]"),
        Topic(AUTO_SELECTED, "string"),
        Topic(ACK, "int[]", keep_duplicates=True),
        Topic(CMD, "string[]"),
        Topic(FUEL, DASH_FUEL.type_string, keep_duplicates=True),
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


def round_half_up(x: float) -> int:
    """Java's Math.round: floor(x + 0.5)."""
    return math.floor(x + 0.5)


def _clamp(v: int, lo: int, hi: int) -> int:
    return max(lo, min(hi, v))


def _fixed(x: float, scale: float, lo: int, hi: int) -> int:
    v = x / scale
    if not math.isfinite(v):
        return hi if v > 0 else lo
    return _clamp(round_half_up(v), lo, hi)


def cm(x_m: float) -> int:
    return _fixed(x_m, 0.01, -I16_MAX, I16_MAX)


@dataclass(frozen=True, slots=True)
class PathMeta:
    contact_x: float = 0.0  # m
    contact_y: float = 0.0
    contact: int = Contact.NONE
    safety: int = Safety.NONE
    track: int = NO_TRACK
    contact_t: float = 0.0  # s after the value's timestamp
    disagree: float | None = None  # m; None: nothing to compare with


EMPTY_META = PathMeta()


def pack_meta(m: PathMeta) -> bytes:
    if m.contact == Contact.NONE:
        x = y = track = t = 0
    else:
        x, y, track = cm(m.contact_x), cm(m.contact_y), _clamp(int(m.track), 0, 255)
        t = _fixed(m.contact_t, 0.02, 0, 150)
    disagree = UNKNOWN_CM if m.disagree is None else _fixed(m.disagree, 0.01, 0, 254)
    kinds = (int(m.contact) & 0x0F) | ((int(m.safety) & 0x0F) << 4)
    return struct.pack(DASH_PATH_META.fmt, x, y, kinds, track, t, disagree, CONF_NOT_COMPUTED)


def unpack_meta(b: bytes) -> tuple[int, int, int, int, int, int, int, int]:
    """(contact_x_cm, contact_y_cm, contact_kind, safety, track, t_20ms, disagree_cm, conf_pct)"""
    x, y, kinds, track, t, disagree, conf = struct.unpack(DASH_PATH_META.fmt, b)
    return x, y, kinds & 0x0F, kinds >> 4, track, t, disagree, conf


@dataclass(frozen=True, slots=True)
class DetectedRobot:
    id: int
    alliance: int
    x: float  # m
    y: float
    vx: float | None  # m/s, None: unknown
    vy: float | None
    heading: float | None  # rad, None: unknown
    sigma: float  # m
    conf: float  # 0..1
    age: float  # s


def heading_2deg(rad: float) -> int:
    return (round_half_up(math.degrees(rad) / 2.0) + 90) % 180 - 90


def pack_robot(r: DetectedRobot) -> bytes:
    if r.vx is None or r.vy is None:
        vx = vy = NO_VELOCITY
    else:
        vx, vy = _fixed(r.vx, 0.1, -127, 127), _fixed(r.vy, 0.1, -127, 127)
    heading = NO_ROBOT_HEADING if r.heading is None else heading_2deg(r.heading)
    sigma, conf = _fixed(r.sigma, 0.05, 0, 255), _fixed(100.0 * r.conf, 1.0, 0, 100)
    age = _fixed(r.age, 0.1, 0, 255)
    return struct.pack(
        DASH_ROBOT.fmt, r.id, int(r.alliance), cm(r.x), cm(r.y), vx, vy, heading, sigma, conf, age
    )


def pack_robots(robots) -> bytes:
    if len(robots) > MAX_ROBOTS:
        raise ValueError(f"{len(robots)} robots; at most {MAX_ROBOTS} are sent")
    return b"".join(pack_robot(r) for r in robots)


def unpack_robots(b: bytes) -> list[tuple]:
    size = DASH_ROBOT.size
    if len(b) % size:
        raise ValueError(f"{len(b)} bytes is not a whole number of robots")
    return [struct.unpack_from(DASH_ROBOT.fmt, b, k) for k in range(0, len(b), size)]


@dataclass(frozen=True, slots=True)
class FsdValue:
    status: int = Status.NONE
    trip: int = Trip.NONE
    offense: int = 0
    x_cm: int = 0
    y_cm: int = 0
    heading_mrad: int = NO_HEADING_MRAD
    ended: int = Ended.NONE


START_FSD = FsdValue()


def heading_mrad(rad: float | None) -> int:
    if rad is None:
        return NO_HEADING_MRAD
    wrapped = math.atan2(math.sin(rad), math.cos(rad))
    return _clamp(round_half_up(wrapped * 1000.0), -3142, 3142)


def pack_fsd(v: FsdValue) -> bytes:
    return struct.pack(
        DASH_FSD.fmt, (int(v.status) & 0x0F) | ((int(v.trip) & 0x0F) << 4), int(v.offense),
        _clamp(int(v.x_cm), -I16_MAX, I16_MAX), _clamp(int(v.y_cm), -I16_MAX, I16_MAX),
        int(v.heading_mrad), int(v.ended),
    )  # fmt: skip


def unpack_fsd(b: bytes) -> FsdValue:
    byte0, offense, x, y, heading, ended = struct.unpack(DASH_FSD.fmt, b)
    return FsdValue(byte0 & 0x0F, byte0 >> 4, offense, x, y, heading, ended)


def pack_refusal(seq: int, reason: int, source: int) -> bytes:
    return struct.pack(DASH_FSD_REFUSAL.fmt, seq, reason, source)


def unpack_refusal(b: bytes) -> tuple[int, int, int]:
    return struct.unpack(DASH_FSD_REFUSAL.fmt, b)


def _bytes_half_up(x: np.ndarray, scale: float) -> bytes:
    return np.clip(np.floor(x.astype(np.float64) * scale + 0.5), 0, 255).astype(np.uint8).tobytes()


def pack_fuel(amount: np.ndarray, seen: np.ndarray, source: int = FuelSource.SIM_CAMERAS) -> bytes:
    """`amount`: balls a cell, `seen`: exp(-age / 3 s), 0 for never. Both [row, col] from the blue
    corner, x along the columns."""
    if amount.shape != (FUEL_ROWS, FUEL_COLS) or seen.shape != amount.shape:
        raise ValueError(f"fuel maps of {amount.shape} and {seen.shape} cells")
    return struct.pack(
        DASH_FUEL.fmt, source, FUEL_COLS, FUEL_ROWS, FUEL_CELL_MM, _bytes_half_up(amount, 20.0),
        _bytes_half_up(seen, 255.0),
    )  # fmt: skip


def unpack_fuel(b: bytes) -> tuple[int, int, np.ndarray, np.ndarray]:
    """(source, cell_mm, balls_20th [row, col], conf [row, col])"""
    source, cols, rows, cell_mm, balls, conf = struct.unpack(DASH_FUEL.fmt, b)
    shaped = (np.frombuffer(x, np.uint8).reshape(rows, cols) for x in (balls, conf))
    return source, cell_mm, *shaped
