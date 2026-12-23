"""Recording schema — the single source of truth for the tick + event tables (DESIGN §6).

``RECORDING_SCHEMA_V1``: one fixed-width row per 50 Hz control tick. The row is the full
``State`` (STATE_SCHEMA_V3, sim.py) flattened into Arrow columns:

  * scalars (tick, sim_time, match block scalars);
  * per-alliance match arrays as ``fixed_size_list`` of length 2 (order [RED, BLUE]);
  * robots[N] arrays flattened row-major into ``fixed_size_list`` of length N*K;
  * fuel[POOL] arrays flattened row-major into ``fixed_size_list`` of length POOL*K.

``fixed_size_list`` makes every row exactly the same width regardless of how many balls
are HOPPERED / IN_FLIGHT / captured / recirculated that tick — parked balls carry their
parking pose (§3.6), so the width never varies across a session (the fixed-width
invariant the recording depends on).

The applied controls that tick live in the same row (``ctrl_*`` columns) — this is what
makes the recording a re-simulation substrate (§3.1): re-run ``Sim`` from the header seed
+ config feeding these controls and you get the recorded ``State`` back bit-for-bit.

Purity: this module imports numpy + pyarrow + core enums only. No renderer, no GL.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pyarrow as pa

from pwrdrive.core.fuel import FuelState
from pwrdrive.core.match import EventType

RECORDING_SCHEMA_V1 = "RECORDING_SCHEMA_V1"

# Fuel state enum value -> name (documented wire mapping; values are the recorded ints).
FuelStateName = {int(s): s.name for s in FuelState}


class EventKind:
    """String tags used in the ``kind`` column of the event table.

    Match-FSM events (from ``core.match.EventType``) keep their enum ``.value``; the
    shooting/fuel side events add the remaining tags. Every tag a recorder can emit is
    enumerated here so the reader/docs stay in sync.
    """

    # From MatchFSM (EventType.value):
    MATCH_START = EventType.MATCH_START.value
    PERIOD_TRANSITION = EventType.PERIOD_TRANSITION.value
    HUB_STATE_CHANGE = EventType.HUB_STATE_CHANGE.value
    FUEL_SCORED = EventType.FUEL_SCORED.value
    FUEL_MISSED = EventType.FUEL_MISSED.value
    GAME_DATA_LATCH = EventType.GAME_DATA_LATCH.value
    G403_FOUL = EventType.G403_FOUL.value
    MATCH_END = EventType.MATCH_END.value
    # From ShootingSystem (ShotEvent.kind — ShotResult values + what became of the ball):
    SHOT_FIRED = "FIRED"
    HELD = "HELD"
    ARRIVAL = "ARRIVAL"
    MISSED = "MISSED"
    PASSED = "PASSED"
    RECIRC = "RECIRC"
    FOUL_G407 = "FOUL_G407"
    # From the intake system (captures/extakes), synthesized by the recorder:
    CAPTURE = "CAPTURE"
    EXTAKE = "EXTAKE"
    # Intake-impact signal: something hit a robot's intake collider above the free closing
    # speed. Payload (victim, aggressor, impulse_newton_seconds); aggressor is -1 when the
    # other party is field geometry. One event per contact episode, at onset.
    INTAKE_IMPACT = "INTAKE_IMPACT"
    # A raised intake meeting a TRENCH ceiling. Payload (robot, slab_name, u_milli_rot).
    TRENCH_STRIKE = "TRENCH_STRIKE"


# --------------------------------------------------------------------------------------
# Column dimensions (per-tick row). K is the trailing width of a (N, K) / (P, K) field.
# --------------------------------------------------------------------------------------

# Robot block: (name, trailing_width). Flattened row-major to a fixed_size_list of N*K.
_ROBOT_FIELDS: tuple[tuple[str, int, str], ...] = (
    ("robot_pose", 3, "float64"),  # x, y, yaw
    ("robot_z", 1, "float64"),  # body z
    ("robot_quat", 4, "float64"),  # w, x, y, z
    ("robot_vel", 6, "float64"),  # world lin(3) + ang(3)
    ("robot_last_controls", 3, "float64"),  # applied chassis command echo (vx, vy, omega)
    ("robot_hopper", 1, "int16"),  # flow-through-path ball count (STATE_SCHEMA_V4: no hopper)
    ("robot_intake_impacts", 1, "int32"),  # cumulative INTAKE_IMPACT count (STATE_SCHEMA_V4)
    ("robot_intake_down", 1, "bool"),  # intake deployed (wrist down) this tick (STATE_SCHEMA_V4)
    ("robot_intake_damage", 1, "float32"),  # cumulative impact severity (STATE_SCHEMA_V5)
    ("robot_intake_destroyed", 1, "bool"),  # intake written off (STATE_SCHEMA_V5)
    ("robot_flywheel_rpm", 2, "float64"),  # leader, follower wheel speed (STATE_SCHEMA_V6)
    ("robot_flywheel_sp", 1, "float64"),  # commanded RPM
    ("robot_spun_up", 1, "bool"),  # both wheels inside the 60 RPM band
    ("robot_turret", 1, "float64"),  # robot-frame turret azimuth, rad
    ("robot_turret_err", 1, "float64"),  # signed shortest-path aim error, rad
    # STATE_SCHEMA_V7 flow-through path. jammed is PRIVILEGED (unmeasurable on hardware,
    # like robot_hopper); shot_exit and feed_dry are reconstructible on the real robot.
    ("robot_path_jammed", 1, "uint8"),  # jammed balls in the path (STATE_SCHEMA_V7)
    ("robot_shot_exit", 1, "bool"),  # a ball left the turret this tick (STATE_SCHEMA_V7)
    ("robot_feed_dry", 1, "int32"),  # ticks intaking with no turret exit (STATE_SCHEMA_V7)
)

# Applied-controls block (the re-simulation inputs). Per-robot, fixed_size_list of N*K.
_CONTROL_FIELDS: tuple[tuple[str, int, str], ...] = (
    ("ctrl_chassis", 3, "float64"),  # (N,3) commanded chassis (vx, vy, omega)
    ("ctrl_intake_active", 1, "bool"),  # (N,) intake deployed+running
    ("ctrl_extake", 1, "bool"),  # (N,) extake
    ("ctrl_shoot", 1, "bool"),  # (N,) shot request
    ("ctrl_wrist_cmd", 1, "int8"),  # (N,) wrist setpoint code (CONTROL_SCHEMA_V3)
    ("ctrl_aim", 2, "float64"),  # (N,2) field point the turret aims at, NaN = own hub
)

# Fuel block: (name, trailing_width, dtype). Flattened row-major to fixed_size_list of P*K.
_FUEL_FIELDS: tuple[tuple[str, int, str], ...] = (
    ("fuel_pos", 3, "float32"),  # world position (parking pose when parked)
    ("fuel_vel", 3, "float32"),  # linear velocity (zeros when parked)
    ("fuel_state", 1, "uint8"),  # FuelState enum value
    ("fuel_owner", 1, "int16"),  # owning robot id, -1 when unowned
)

# Match block per-alliance arrays (length 2, order [RED, BLUE]).
_MATCH_ALLIANCE_FIELDS: tuple[tuple[str, int, str], ...] = (
    ("hub_status", 1, "int8"),
    ("hub_active", 1, "bool"),
    ("hub_deactivated_at", 1, "float32"),
    ("match_points", 1, "int32"),
    ("auto_fuel", 1, "int32"),
    ("teleop_fuel", 1, "int32"),
    ("tower_points", 1, "int32"),
    ("foul_points", 1, "int32"),
    ("rp_total", 1, "int32"),
    ("rp_flags", 5, "bool"),  # (2,5) -> fixed_size_list of 10
)

# Match block scalars.
_MATCH_SCALARS: tuple[tuple[str, str], ...] = (
    ("running", "bool"),
    ("match_state", "int8"),
    ("period", "int8"),
    ("shift", "int8"),
    ("clock", "float64"),
    ("elapsed", "float64"),
    ("game_data_latched", "bool"),
    ("game_data", "int8"),
)

_ARROW = {
    "float64": pa.float64(),
    "float32": pa.float32(),
    "int32": pa.int32(),
    "int16": pa.int16(),
    "int8": pa.int8(),
    "uint8": pa.uint8(),
    "bool": pa.bool_(),
}
_NP = {
    "float64": np.float64,
    "float32": np.float32,
    "int32": np.int32,
    "int16": np.int16,
    "int8": np.int8,
    "uint8": np.uint8,
    "bool": np.bool_,
}


@dataclass(frozen=True)
class TickLayout:
    """Column layout for the tick table, resolved for a concrete (num_robots, pool) config.

    Every list column is a ``fixed_size_list`` of a known length, so a row's width is a
    pure function of the config — the fixed-width invariant (DESIGN §6)."""

    num_robots: int
    pool_size: int
    num_alliances: int = 2

    def tick_schema(self) -> pa.Schema:
        """The Arrow schema for the tick table (order is stable + documented)."""
        fields: list[pa.Field] = [
            pa.field("tick", pa.int32(), nullable=False),
            pa.field("sim_time", pa.float64(), nullable=False),
        ]
        for name, dt in _MATCH_SCALARS:
            fields.append(pa.field(name, _ARROW[dt], nullable=False))
        for name, k, dt in _MATCH_ALLIANCE_FIELDS:
            fields.append(pa.field(name, _fsl(_ARROW[dt], self.num_alliances * k), nullable=False))
        for name, k, dt in _ROBOT_FIELDS:
            fields.append(pa.field(name, _fsl(_ARROW[dt], self.num_robots * k), nullable=False))
        for name, k, dt in _CONTROL_FIELDS:
            fields.append(pa.field(name, _fsl(_ARROW[dt], self.num_robots * k), nullable=False))
        for name, k, dt in _FUEL_FIELDS:
            fields.append(pa.field(name, _fsl(_ARROW[dt], self.pool_size * k), nullable=False))
        meta = {
            b"recording_schema": RECORDING_SCHEMA_V1.encode(),
            b"num_robots": str(self.num_robots).encode(),
            b"pool_size": str(self.pool_size).encode(),
            b"num_alliances": str(self.num_alliances).encode(),
        }
        return pa.schema(fields, metadata=meta)


def _fsl(value_type: pa.DataType, length: int) -> pa.DataType:
    return pa.list_(value_type, length)


# --------------------------------------------------------------------------------------
# State -> flat row dict (numpy arrays, one entry per column). Pure; no Arrow here so it
# is cheap to build on the recorder's producer side; the flush thread packs into Arrow.
# --------------------------------------------------------------------------------------


def state_to_row(state, controls) -> dict[str, np.ndarray]:
    """Flatten a ``State`` (+ the applied ``Controls``) into a column -> value dict.

    Values are python scalars or 1-D numpy arrays (already flattened row-major to the
    fixed length the schema expects). ``controls`` is the Controls actually applied that
    tick — i.e. ``state.robot_last_controls`` is the gated/effective chassis echo, while
    ``ctrl_*`` records the mechanism flags + commanded chassis for re-simulation."""
    m = state.match
    row: dict[str, object] = {
        "tick": int(state.tick),
        "sim_time": float(state.sim_time),
        "running": bool(m.running),
        "match_state": int(m.match_state),
        "period": int(m.period),
        "shift": int(m.shift),
        "clock": float(m.clock),
        "elapsed": float(m.elapsed),
        "game_data_latched": bool(m.game_data_latched),
        "game_data": int(m.game_data),
    }
    # Per-alliance match arrays.
    row["hub_status"] = np.asarray(m.hub_status, dtype=np.int8).reshape(-1)
    row["hub_active"] = np.asarray(m.hub_active, dtype=np.bool_).reshape(-1)
    row["hub_deactivated_at"] = np.asarray(m.hub_deactivated_at, dtype=np.float32).reshape(-1)
    row["match_points"] = np.asarray(m.match_points, dtype=np.int32).reshape(-1)
    row["auto_fuel"] = np.asarray(m.auto_fuel, dtype=np.int32).reshape(-1)
    row["teleop_fuel"] = np.asarray(m.teleop_fuel, dtype=np.int32).reshape(-1)
    row["tower_points"] = np.asarray(m.tower_points, dtype=np.int32).reshape(-1)
    row["foul_points"] = np.asarray(m.foul_points, dtype=np.int32).reshape(-1)
    row["rp_total"] = np.asarray(m.rp_total, dtype=np.int32).reshape(-1)
    row["rp_flags"] = np.asarray(m.rp_flags, dtype=np.bool_).reshape(-1)
    # Robots[N] (row-major flatten).
    row["robot_pose"] = np.asarray(state.robot_pose, dtype=np.float64).reshape(-1)
    row["robot_z"] = np.asarray(state.robot_z, dtype=np.float64).reshape(-1)
    row["robot_quat"] = np.asarray(state.robot_quat, dtype=np.float64).reshape(-1)
    row["robot_vel"] = np.asarray(state.robot_vel, dtype=np.float64).reshape(-1)
    row["robot_last_controls"] = np.asarray(state.robot_last_controls, dtype=np.float64).reshape(-1)
    row["robot_hopper"] = np.asarray(state.robot_hopper, dtype=np.int16).reshape(-1)
    row["robot_intake_impacts"] = np.asarray(
        state.robot_intake_impacts, dtype=np.int32
    ).reshape(-1)
    row["robot_intake_down"] = np.asarray(state.robot_intake_down, dtype=np.bool_).reshape(-1)
    row["robot_intake_damage"] = np.asarray(
        state.robot_intake_damage, dtype=np.float32
    ).reshape(-1)
    row["robot_intake_destroyed"] = np.asarray(
        state.robot_intake_destroyed, dtype=np.bool_
    ).reshape(-1)
    row["robot_flywheel_rpm"] = np.asarray(state.robot_flywheel_rpm, dtype=np.float64).reshape(-1)
    row["robot_flywheel_sp"] = np.asarray(state.robot_flywheel_sp, dtype=np.float64).reshape(-1)
    row["robot_spun_up"] = np.asarray(state.robot_spun_up, dtype=np.bool_).reshape(-1)
    row["robot_turret"] = np.asarray(state.robot_turret, dtype=np.float64).reshape(-1)
    row["robot_turret_err"] = np.asarray(state.robot_turret_err, dtype=np.float64).reshape(-1)
    row["robot_path_jammed"] = np.asarray(state.robot_path_jammed, dtype=np.uint8).reshape(-1)
    row["robot_shot_exit"] = np.asarray(state.robot_shot_exit, dtype=np.bool_).reshape(-1)
    row["robot_feed_dry"] = np.asarray(state.robot_feed_dry, dtype=np.int32).reshape(-1)
    # Applied controls (the re-simulation inputs).
    row["ctrl_chassis"] = np.asarray(controls.chassis, dtype=np.float64).reshape(-1)
    row["ctrl_intake_active"] = np.asarray(controls.intake_active, dtype=np.bool_).reshape(-1)
    row["ctrl_extake"] = np.asarray(controls.extake, dtype=np.bool_).reshape(-1)
    row["ctrl_shoot"] = np.asarray(controls.shoot, dtype=np.bool_).reshape(-1)
    # Pre-V3 callers build Controls without a wrist command; -1 (AUTO) is what the Sim
    # applied for them, so that is what the re-simulation substrate has to record.
    wrist_cmd = np.asarray(getattr(controls, "wrist_cmd", ()), dtype=np.int8).reshape(-1)
    n_robots = np.asarray(state.robot_hopper).size
    if wrist_cmd.size != n_robots:
        wrist_cmd = np.full(n_robots, -1, dtype=np.int8)
    row["ctrl_wrist_cmd"] = wrist_cmd
    aim = np.asarray(getattr(controls, "aim", ()), dtype=np.float64).reshape(-1)
    row["ctrl_aim"] = aim if aim.size == 2 * n_robots else np.full(2 * n_robots, np.nan)
    # Fuel[POOL] (row-major flatten).
    row["fuel_pos"] = np.asarray(state.fuel_pos, dtype=np.float32).reshape(-1)
    row["fuel_vel"] = np.asarray(state.fuel_vel, dtype=np.float32).reshape(-1)
    row["fuel_state"] = np.asarray(state.fuel_state, dtype=np.uint8).reshape(-1)
    row["fuel_owner"] = np.asarray(state.fuel_owner, dtype=np.int16).reshape(-1)
    return row  # type: ignore[return-value]


# --------------------------------------------------------------------------------------
# Column list -> Arrow table. Builds a fixed_size_list column from a stacked 2-D ndarray
# (n_rows, width). This is the flush-thread's packing routine.
# --------------------------------------------------------------------------------------


def rows_to_table(rows: list[dict], layout: TickLayout) -> pa.Table:
    """Pack a list of ``state_to_row`` dicts into an Arrow table matching ``tick_schema``."""
    schema = layout.tick_schema()
    n = len(rows)
    arrays: list[pa.Array] = []
    for field in schema:
        name = field.name
        if pa.types.is_fixed_size_list(field.type):
            width = field.type.list_size
            value_type = field.type.value_type
            np_dt = _np_for_arrow(value_type)
            flat = np.empty(n * width, dtype=np_dt)
            for i, r in enumerate(rows):
                flat[i * width : (i + 1) * width] = r[name]
            values = pa.array(flat, type=value_type)
            arrays.append(pa.FixedSizeListArray.from_arrays(values, width))
        else:
            np_dt = _np_for_arrow(field.type)
            col = np.array([r[name] for r in rows], dtype=np_dt)
            arrays.append(pa.array(col, type=field.type))
    return pa.Table.from_arrays(arrays, schema=schema)


def _np_for_arrow(t: pa.DataType):
    for name, at in _ARROW.items():
        if at == t:
            return _NP[name]
    raise TypeError(f"no numpy dtype for arrow type {t}")


# --------------------------------------------------------------------------------------
# Event table schema. Sparse: one row per event. ``payload`` is a stringified tuple (the
# event ``data``) — small, immutable, human-readable; the reader parses it back.
# --------------------------------------------------------------------------------------

EVENT_SCHEMA = pa.schema(
    [
        pa.field("tick", pa.int32(), nullable=False),
        pa.field("t", pa.float64(), nullable=False),  # enabled-time seconds (event's t)
        pa.field("kind", pa.string(), nullable=False),
        pa.field("robot", pa.int16(), nullable=False),  # -1 for non-robot events
        pa.field("payload", pa.string(), nullable=False),  # repr of the event data tuple
    ],
    metadata={b"recording_schema": RECORDING_SCHEMA_V1.encode()},
)
