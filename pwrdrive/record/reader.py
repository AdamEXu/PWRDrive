"""Session reader — load + validate + lazily access a recorded session (DESIGN §6).

    reader = SessionReader(path)          # path = the <stem>.parquet tick table
    reader.header                          # SessionHeader (validated schema version)
    reader.num_ticks                       # rows in the tick table
    state = reader.state_at(tick)          # reconstruct a State (STATE_SCHEMA_V3) for replay
    controls = reader.controls_at(tick)    # the applied Controls (for re-simulation)
    events = reader.events                  # the sparse event table as rows

Lazy: the Parquet file is memory-mapped and columns are pulled per requested tick, so a
full 160 s match (8000 rows × 504 balls) does not have to be materialized to scrub. Schema
version is validated on construction — a mismatch raises before any row is read.

Purity: imports core (to rebuild State/Controls) + config + pyarrow + stdlib.
"""

from __future__ import annotations

import ast
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from pwrdrive.core.fuel import FuelState
from pwrdrive.core.sim import STATE_SCHEMA_V7, Controls, MatchStateBlock, State
from pwrdrive.record.schema import RECORDING_SCHEMA_V1


class SchemaVersionError(RuntimeError):
    """Raised when a session's recording schema version is not supported by this reader."""


@dataclass(frozen=True)
class SessionHeader:
    """Parsed session header (DESIGN §6). ``raw`` keeps the full JSON for anything not
    surfaced as a typed field (e.g. re-simulation re-reads the full resolved config)."""

    recording_schema: str
    state_schema: str
    rng_stream_doc_version: str
    seed: int
    num_robots: int
    pool_size: int
    num_alliances: int
    mjcf_model_hash: str
    git_sha: str | None
    created_utc: str
    package_versions: dict
    config: dict
    # Sim tick the match started (AUTO began) while recording, for the re-simulation recipe
    # (M1). -1 = never started while recording; 0 = at reset (auto-start / non-practice).
    match_start_tick: int
    raw: dict

    @classmethod
    def from_json(cls, data: dict) -> SessionHeader:
        return cls(
            recording_schema=data["recording_schema"],
            state_schema=data.get("state_schema", ""),
            rng_stream_doc_version=str(data.get("rng_stream_doc_version", "")),
            seed=int(data["seed"]),
            num_robots=int(data["num_robots"]),
            pool_size=int(data["pool_size"]),
            num_alliances=int(data.get("num_alliances", 2)),
            mjcf_model_hash=data.get("mjcf_model_hash", ""),
            git_sha=data.get("git_sha"),
            created_utc=data.get("created_utc", ""),
            package_versions=data.get("package_versions", {}),
            config=data.get("config", {}),
            # Back-compat: older headers (pre-M1) lack this key -> default 0 (they recorded
            # non-practice / auto-start sessions where the match ran from reset).
            match_start_tick=int(data.get("match_start_tick", 0)),
            raw=data,
        )


@dataclass(frozen=True)
class EventRow:
    tick: int
    t: float
    kind: str
    robot: int
    payload: tuple  # parsed back from the recorded repr


class SessionReader:
    """Load a recorded session and access ticks/events lazily (DESIGN §6)."""

    def __init__(self, path: str | Path):
        self._path = Path(path)
        if self._path.is_dir():
            raise IsADirectoryError(f"expected a .parquet tick file, got a directory: {self._path}")
        stem = _stem_path(self._path)
        self._events_path = stem.with_suffix(".events.parquet")
        self._header_path = stem.with_suffix(".header.json")

        if not self._header_path.exists():
            raise FileNotFoundError(f"missing session header: {self._header_path}")
        self.header = SessionHeader.from_json(json.loads(self._header_path.read_text()))
        self._validate_schema()

        # Memory-map the tick table; keep the ParquetFile for lazy row-group access.
        self._pf = pq.ParquetFile(str(self._path), memory_map=True)
        self._schema = self._pf.schema_arrow
        self._n = self.header.num_robots
        self._pool = self.header.pool_size
        self._na = self.header.num_alliances
        # Row-group boundaries let state_at pull only the group containing a tick.
        self._rg_rows = [self._pf.metadata.row_group(i).num_rows
                         for i in range(self._pf.num_row_groups)]
        self._num_ticks = int(sum(self._rg_rows))
        # Cache the most recently loaded row-group as a dict of column -> ndarray.
        self._cache_rg = -1
        self._cache_cols: dict[str, np.ndarray] = {}

    # -- validation --------------------------------------------------------------------

    def _validate_schema(self) -> None:
        rs = self.header.recording_schema
        if rs != RECORDING_SCHEMA_V1:
            raise SchemaVersionError(
                f"unsupported recording schema {rs!r}; this reader supports "
                f"{RECORDING_SCHEMA_V1!r}"
            )
        ss = self.header.state_schema
        if ss and ss != STATE_SCHEMA_V7:
            raise SchemaVersionError(
                f"session state schema {ss!r} != reader {STATE_SCHEMA_V7!r}; "
                "State reconstruction may be lossy"
            )

    # -- basic access ------------------------------------------------------------------

    @property
    def num_ticks(self) -> int:
        return self._num_ticks

    @property
    def num_robots(self) -> int:
        return self._n

    @property
    def pool_size(self) -> int:
        return self._pool

    @property
    def paths(self) -> tuple[Path, Path, Path]:
        return self._path, self._events_path, self._header_path

    def _row_group_for(self, row: int) -> tuple[int, int]:
        """(row_group_index, local_offset) for a global row index."""
        acc = 0
        for gi, n in enumerate(self._rg_rows):
            if row < acc + n:
                return gi, row - acc
            acc += n
        raise IndexError(f"tick {row} out of range (num_ticks={self._num_ticks})")

    def _load_row_group(self, gi: int) -> dict[str, np.ndarray]:
        if gi == self._cache_rg:
            return self._cache_cols
        table = self._pf.read_row_group(gi)
        cols: dict[str, np.ndarray] = {}
        for field in self._schema:
            name = field.name
            col = table.column(name)
            import pyarrow as pa

            if pa.types.is_fixed_size_list(field.type):
                width = field.type.list_size
                flat = col.combine_chunks().values.to_numpy(zero_copy_only=False)
                cols[name] = flat.reshape(-1, width)
            else:
                cols[name] = col.to_numpy(zero_copy_only=False)
        self._cache_rg = gi
        self._cache_cols = cols
        return cols

    def _row(self, tick: int) -> dict[str, np.ndarray]:
        """The raw flat column values for a single tick (dict of name -> ndarray/scalar)."""
        if tick < 0 or tick >= self._num_ticks:
            raise IndexError(f"tick {tick} out of range (num_ticks={self._num_ticks})")
        gi, off = self._row_group_for(tick)
        cols = self._load_row_group(gi)
        out: dict[str, np.ndarray] = {}
        for name, arr in cols.items():
            out[name] = arr[off]
        return out

    # -- reconstruction ----------------------------------------------------------------

    def state_at(self, tick: int) -> State:
        """Reconstruct the full ``State`` (STATE_SCHEMA_V3) recorded at ``tick``.

        This is the replay surface (DESIGN §5/§6): set qpos from ``fuel_pos`` /
        ``robot_*`` into a display MjData via mj_forward — no stepping, no dynamics."""
        r = self._row(tick)
        n, na, pool = self._n, self._na, self._pool
        match = MatchStateBlock(
            running=bool(r["running"]),
            match_state=int(r["match_state"]),
            period=int(r["period"]),
            shift=int(r["shift"]),
            clock=float(r["clock"]),
            elapsed=float(r["elapsed"]),
            game_data_latched=bool(r["game_data_latched"]),
            game_data=int(r["game_data"]),
            hub_status=np.asarray(r["hub_status"], dtype=np.int8).reshape(na),
            hub_active=np.asarray(r["hub_active"], dtype=np.bool_).reshape(na),
            hub_deactivated_at=np.asarray(r["hub_deactivated_at"], dtype=np.float32).reshape(na),
            match_points=np.asarray(r["match_points"], dtype=np.int32).reshape(na),
            auto_fuel=np.asarray(r["auto_fuel"], dtype=np.int32).reshape(na),
            teleop_fuel=np.asarray(r["teleop_fuel"], dtype=np.int32).reshape(na),
            tower_points=np.asarray(r["tower_points"], dtype=np.int32).reshape(na),
            foul_points=np.asarray(r["foul_points"], dtype=np.int32).reshape(na),
            rp_total=np.asarray(r["rp_total"], dtype=np.int32).reshape(na),
            rp_flags=np.asarray(r["rp_flags"], dtype=np.bool_).reshape(na, 5),
        )
        return State(
            schema=STATE_SCHEMA_V7,
            tick=int(r["tick"]),
            sim_time=float(r["sim_time"]),
            match=match,
            robot_pose=np.asarray(r["robot_pose"], dtype=np.float64).reshape(n, 3),
            robot_z=np.asarray(r["robot_z"], dtype=np.float64).reshape(n),
            robot_quat=np.asarray(r["robot_quat"], dtype=np.float64).reshape(n, 4),
            robot_vel=np.asarray(r["robot_vel"], dtype=np.float64).reshape(n, 6),
            robot_last_controls=np.asarray(
                r["robot_last_controls"], dtype=np.float64
            ).reshape(n, 3),
            robot_hopper=np.asarray(r["robot_hopper"], dtype=np.int16).reshape(n),
            robot_intake_impacts=np.asarray(
                r["robot_intake_impacts"], dtype=np.int32
            ).reshape(n),
            robot_intake_down=np.asarray(r["robot_intake_down"], dtype=np.bool_).reshape(n),
            robot_intake_damage=np.asarray(
                r["robot_intake_damage"], dtype=np.float32
            ).reshape(n),
            robot_intake_destroyed=np.asarray(
                r["robot_intake_destroyed"], dtype=np.bool_
            ).reshape(n),
            robot_flywheel_rpm=np.asarray(
                r["robot_flywheel_rpm"], dtype=np.float64
            ).reshape(n, 2),
            robot_flywheel_sp=np.asarray(r["robot_flywheel_sp"], dtype=np.float64).reshape(n),
            robot_spun_up=np.asarray(r["robot_spun_up"], dtype=np.bool_).reshape(n),
            robot_turret=np.asarray(r["robot_turret"], dtype=np.float64).reshape(n),
            robot_turret_err=np.asarray(r["robot_turret_err"], dtype=np.float64).reshape(n),
            robot_path_jammed=np.asarray(r["robot_path_jammed"], dtype=np.uint8).reshape(n),
            robot_shot_exit=np.asarray(r["robot_shot_exit"], dtype=np.bool_).reshape(n),
            robot_feed_dry=np.asarray(r["robot_feed_dry"], dtype=np.int32).reshape(n),
            fuel_pos=np.asarray(r["fuel_pos"], dtype=np.float32).reshape(pool, 3),
            fuel_vel=np.asarray(r["fuel_vel"], dtype=np.float32).reshape(pool, 3),
            fuel_state=np.asarray(r["fuel_state"], dtype=np.uint8).reshape(pool),
            fuel_owner=np.asarray(r["fuel_owner"], dtype=np.int16).reshape(pool),
        )

    def controls_at(self, tick: int) -> Controls:
        """The ``Controls`` actually applied at ``tick`` (the re-simulation input, §3.1)."""
        r = self._row(tick)
        n = self._n
        aim = np.asarray(r.get("ctrl_aim", np.full(2 * n, np.nan)), dtype=float).reshape(n, 2)
        controls = Controls(
            chassis=np.asarray(r["ctrl_chassis"], dtype=np.float64).reshape(n, 3),
            intake_active=np.asarray(r["ctrl_intake_active"], dtype=np.bool_).reshape(n),
            extake=np.asarray(r["ctrl_extake"], dtype=np.bool_).reshape(n),
            shoot=np.asarray(r["ctrl_shoot"], dtype=np.bool_).reshape(n),
            wrist_cmd=np.asarray(r["ctrl_wrist_cmd"], dtype=np.int8).reshape(n),
        )
        controls.aim = None if np.isnan(aim).all() else aim
        return controls

    def iter_controls(self):
        """Yield ``controls_at(t)`` for t in [0, num_ticks) in order (re-simulation feed)."""
        for t in range(self._num_ticks):
            yield self.controls_at(t)

    # -- events ------------------------------------------------------------------------

    @property
    def events(self) -> list[EventRow]:
        """The sparse event table as parsed rows (payload tuple re-parsed from its repr)."""
        if not self._events_path.exists():
            return []
        table = pq.read_table(str(self._events_path))
        ticks = table.column("tick").to_numpy(zero_copy_only=False)
        ts = table.column("t").to_numpy(zero_copy_only=False)
        kinds = table.column("kind").to_pylist()
        robots = table.column("robot").to_numpy(zero_copy_only=False)
        payloads = table.column("payload").to_pylist()
        out: list[EventRow] = []
        for i in range(len(ticks)):
            out.append(
                EventRow(
                    tick=int(ticks[i]),
                    t=float(ts[i]),
                    kind=str(kinds[i]),
                    robot=int(robots[i]),
                    payload=_parse_payload(payloads[i]),
                )
            )
        return out

    def rebuild_config(self):
        """Reconstruct the resolved ``Config`` from the header (for re-simulation)."""
        from pwrdrive.config.models import Config

        raw = dict(self.header.config)
        # Recorded before our robot had an intake of its own, and when it could hold balls.
        raw.setdefault("our_intake", {"enabled": False})
        raw.setdefault("our_shooter", {"enabled": False})
        if raw.get("robots") and "stores_balls" not in raw["robots"][0]:
            raw["robots"] = [r | {"stores_balls": True} for r in raw["robots"]]
        # Recorded when the belly's drag still acted at the centre of mass.
        if "robot_params" in raw:
            raw["robot_params"] = {"belly_drag_at_contact": False} | raw["robot_params"]
        # Recorded before the manual's fouls and the pause after AUTO.
        if "rules" not in raw.get("match", {}):
            raw["match"] = raw.get("match", {}) | {"rules": "old"}
        return Config.model_validate(raw)


def _parse_payload(s: str) -> tuple:
    """Parse a recorded event payload repr back into a tuple (safe literal eval)."""
    try:
        val = ast.literal_eval(s)
    except (ValueError, SyntaxError):
        return (s,)
    return val if isinstance(val, tuple) else (val,)


def _stem_path(tick_path: Path) -> Path:
    """The shared stem path from any of the trio's paths.

    Accepts ``<stem>.parquet`` (the canonical tick path). ``.events.parquet`` /
    ``.header.json`` are derived from it. ``.with_suffix`` on ``<stem>.parquet`` yields
    the stem cleanly since the tick file has a single ``.parquet`` suffix."""
    return tick_path


# Named re-export (owner id sentinel + fuel state names for consumers/tests).
UNOWNED = -1
FUEL_STATE_NAMES = {int(s): s.name for s in FuelState}
