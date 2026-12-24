"""Session writer — buffered, off-the-hot-path Parquet recorder (DESIGN §6).

The app loop calls a ``RecorderSink`` once per control tick with ``(tick, State,
Controls, events)``. ``ParquetRecorder`` flattens each ``State`` into a fixed-width row
(schema.py) and hands it to a **background flush thread** through a bounded queue: the
physics tick never blocks on IO. If the disk can't keep up and the queue fills, the
recorder applies the documented **backpressure policy** (default: drop the tick + WARN
once) so the sim keeps running at realtime instead of stalling — a dropped tick is
logged and leaves a gap the reader reports, it never corrupts the file.

Three artifacts share a stem ``sessions/<timestamp>_<seed>``:
    <stem>.parquet          tick table   (RECORDING_SCHEMA_V1 rows)
    <stem>.events.parquet   event table  (sparse)
    <stem>.header.json      session header (re-simulation metadata, §3.1)

The tick table is written in row-group batches as they flush (streaming ``ParquetWriter``)
so memory stays bounded for a full 160 s match (8000 ticks). ``close()`` drains the queue,
finalizes the Parquet files, and writes the header JSON.

Purity: imports core + config + pyarrow + stdlib. Never a renderer / GL. ``core`` never
imports this module (dependency rule, DESIGN §2).
"""

from __future__ import annotations

import hashlib
import json
import queue
import subprocess
import threading
import warnings
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from pwrdrive.core.model import build_mjcf
from pwrdrive.record.schema import (
    EVENT_SCHEMA,
    RECORDING_SCHEMA_V1,
    EventKind,
    TickLayout,
    rows_to_table,
    state_to_row,
)

if TYPE_CHECKING:  # pragma: no cover - typing only
    from pwrdrive.config.models import Config
    from pwrdrive.core.sim import Controls, State

# The RNG stream call-order doc version (sim.py module doc). Bumped when the documented
# spawn order / draw order changes; recorded so a re-simulation validates against it.
# Mechanism rebuild: the root-stream draw order changed (capture now draws capture-roll +
# jam-at-intake-roll; end-of-transit jam rolls; shove self-jam rolls) — see intake.py.
# Shooter: the shooting stream gained one uniform per LAUNCHED shot (the accuracy roll),
# drawn before that tick's recirculations — see shooting.py.
# The serial-queue path changed the root draw order again — the end-of-transit jam roll now
# fires once per ball ARRIVING at the path end (only the front ball can), and the shove
# self-jam roll once per shove resolved rather than per shove-cooldown tick.
RNG_STREAM_DOC_VERSION = "6"  # STATE_SCHEMA_V7 (root/match/shooting/chute).


class RecorderSink(Protocol):
    """The interface the app loop calls each control tick (DESIGN §6 deliverable 2).

    Kept deliberately tiny so the call-site addition in the app loop is one obvious line;
    the render-rework agent only needs to call ``record(tick, state, controls, events)``
    after ``sim.step`` each tick. ``events`` is the flat list the sim produced that tick
    (match-FSM + shooting events), or ``None`` if the caller has none to hand over."""

    def record(self, tick: int, state: State, controls: Controls, events: list | None) -> None:
        """Record one control tick. Must not block the physics loop."""
        ...

    def close(self) -> None:
        """Finalize the session (drain, close files, write header)."""
        ...


class NullRecorder:
    """A no-op sink — recording disabled. Lets the app loop always hold a sink."""

    def record(self, tick: int, state: State, controls: Controls, events: list | None) -> None:
        return

    def close(self) -> None:
        return


def default_session_path(config: Config, sessions_dir: str | Path = "sessions") -> Path:
    """``sessions/<timestamp>_<seed>.parquet`` — the tick-table path (stem for the trio).

    Timestamp is UTC ``YYYYmmdd-HHMMSS`` so sessions sort chronologically and the seed is
    visible in the name (DESIGN §6 file naming)."""
    ts = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    return Path(sessions_dir) / f"{ts}_{config.seed}.parquet"


def mjcf_model_hash(config: Config) -> str:
    """SHA-256 of the compiled MJCF XML for ``config`` (primitive-visual path).

    The MJCF is the deterministic physics definition; hashing the XML string pins the
    exact model a re-simulation must reproduce (DESIGN §6). Visual meshes do not affect
    physics, so the hash is computed over the primitive (visual=None) MJCF."""
    xml = build_mjcf(config, visual=None)
    return hashlib.sha256(xml.encode("utf-8")).hexdigest()


def _git_sha() -> str | None:
    """Current git commit sha, or None if not a repo / git unavailable."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            cwd=Path(__file__).resolve().parent,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode != 0:
        return None
    return out.stdout.strip() or None


def _pkg_version(name: str) -> str | None:
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def build_header(config: Config) -> dict:
    """Assemble the session header (DESIGN §6). Everything needed to re-simulate.

    JSON-serializable: config via ``model_dump(mode='json')``, versions/hash/sha/date as
    strings/ints. The full resolved config INCLUDES the pinned solver settings (§3.1)."""
    return {
        "recording_schema": RECORDING_SCHEMA_V1,
        "state_schema": _state_schema_version(),
        "rng_stream_doc_version": RNG_STREAM_DOC_VERSION,
        "seed": int(config.seed),
        "num_robots": int(config.num_robots),
        "pool_size": int(config.fuel.pool_size),
        "num_alliances": 2,
        "mjcf_model_hash": mjcf_model_hash(config),
        "config": config.model_dump(mode="json"),
        "package_versions": {
            "mujoco": _pkg_version("mujoco"),
            "numpy": _pkg_version("numpy"),
            "pyarrow": _pkg_version("pyarrow"),
            "pwrdrive": _pkg_version("pwrdrive"),
        },
        "git_sha": _git_sha(),
        "created_utc": datetime.now(UTC).isoformat(),
    }


def _state_schema_version() -> str:
    # Imported lazily to avoid a core import at module import time in TYPE_CHECKING mode.
    from pwrdrive.core.sim import STATE_SCHEMA_V7

    return STATE_SCHEMA_V7


@dataclass
class _EventRow:
    tick: int
    t: float
    kind: str
    robot: int
    payload: str


# Sentinel pushed onto the queue to tell the flush thread to finish.
_SENTINEL = object()


class ParquetRecorder:
    """Buffered Parquet session recorder (DESIGN §6). One instance per recorded session.

    Producer side (``record``): called on the physics/app thread each tick. It flattens
    the State into a row dict and enqueues it. Enqueue is non-blocking (``put_nowait``);
    on a full queue the backpressure policy runs (default: drop + WARN once).

    Consumer side (a daemon thread): pops rows, batches them, and streams row-groups to
    the tick Parquet file; events accumulate and are written on close.
    """

    def __init__(
        self,
        config: Config,
        path: str | Path,
        *,
        queue_max: int = 4096,
        batch_rows: int = 200,
        drop_on_full: bool = True,
    ):
        self._config = config
        self._path = Path(path)
        self._events_path = self._path.with_suffix(".events.parquet")
        self._header_path = self._path.with_suffix(".header.json")
        self._path.parent.mkdir(parents=True, exist_ok=True)

        self._layout = TickLayout(
            num_robots=config.num_robots, pool_size=config.fuel.pool_size
        )
        self._tick_schema = self._layout.tick_schema()
        self._batch_rows = max(1, batch_rows)
        self._drop_on_full = drop_on_full

        self._queue: queue.Queue = queue.Queue(maxsize=max(1, queue_max))
        self._events: list[_EventRow] = []  # written on close (sparse, small).
        self._events_lock = threading.Lock()

        # Diagnostics (thread-safe-enough: ints incremented on the producer thread only,
        # read after join).
        self.dropped_ticks = 0
        self.recorded_ticks = 0
        # Sim tick at which the match started (AUTO began). Captured from the MATCH_START
        # event so a re-simulation of a practice-mode session (late M-press) can replay
        # start_match() at the exact recorded tick (M1). -1 = the match never started while
        # recording (pure PRE_MATCH capture); 0 = started at reset (auto-start / non-practice).
        self.match_start_tick = -1
        self._warned_full = False
        self._closed = False

        # Streaming Parquet writer for the tick table — created lazily on the first batch
        # so an empty session still writes a valid (0-row) file at close.
        self._writer: pq.ParquetWriter | None = None
        self._pending: list[dict] = []

        self._thread = threading.Thread(
            target=self._run, name="pwrdrive-recorder", daemon=True
        )
        self._thread.start()

    # -- producer side -----------------------------------------------------------------

    def record(self, tick: int, state: State, controls: Controls, events: list | None) -> None:
        """Enqueue one control tick. Non-blocking; never stalls the physics loop."""
        if self._closed:
            return
        row = state_to_row(state, controls)
        ev_rows = _flatten_events(tick, events) if events else []
        # Capture the match-start Sim tick from the MATCH_START event (M1). This is the
        # authoritative "when was M pressed" the re-simulation recipe replays.
        if self.match_start_tick < 0 and events:
            for ev in events:
                if getattr(getattr(ev, "type", None), "value", None) == "MATCH_START":
                    self.match_start_tick = int(tick)
                    break
        try:
            self._queue.put_nowait((row, ev_rows))
            self.recorded_ticks += 1
        except queue.Full:
            self.dropped_ticks += 1
            if self._drop_on_full and not self._warned_full:
                warnings.warn(
                    "pwrdrive recorder: flush queue full — disk cannot keep up; dropping "
                    "ticks (recorded file will have gaps). This never blocks the physics "
                    "tick (DESIGN §6 backpressure policy).",
                    RuntimeWarning,
                    stacklevel=2,
                )
                self._warned_full = True

    # -- consumer side -----------------------------------------------------------------

    def _run(self) -> None:
        while True:
            item = self._queue.get()
            if item is _SENTINEL:
                self._flush_pending()
                self._queue.task_done()
                return
            row, ev_rows = item
            self._pending.append(row)
            if ev_rows:
                with self._events_lock:
                    self._events.extend(ev_rows)
            if len(self._pending) >= self._batch_rows:
                self._flush_pending()
            self._queue.task_done()

    def _flush_pending(self) -> None:
        if not self._pending:
            return
        table = rows_to_table(self._pending, self._layout)
        if self._writer is None:
            self._writer = pq.ParquetWriter(str(self._path), self._tick_schema)
        self._writer.write_table(table)
        self._pending = []

    # -- finalize ----------------------------------------------------------------------

    def close(self) -> None:
        """Drain the queue, finalize both Parquet files, and write the header JSON.

        Idempotent. Blocks the CALLER (app shutdown) until the flush thread drains — the
        hot path is already done by then, so this is fine."""
        if self._closed:
            return
        self._closed = True
        self._queue.put(_SENTINEL)
        self._thread.join()

        # Finalize the tick table. If nothing was written, emit an empty-but-valid file.
        if self._writer is None:
            self._writer = pq.ParquetWriter(str(self._path), self._tick_schema)
            self._writer.write_table(self._tick_schema.empty_table())
        self._writer.close()
        self._writer = None

        # Events table (sparse; written once).
        self._write_events()

        # Header last, so its presence signals a complete session.
        header = build_header(self._config)
        header["recorded_ticks"] = int(self.recorded_ticks)
        header["dropped_ticks"] = int(self.dropped_ticks)
        header["match_start_tick"] = int(self.match_start_tick)
        self._header_path.write_text(json.dumps(header, indent=2, sort_keys=False))

    def _write_events(self) -> None:
        with self._events_lock:
            evs = list(self._events)
        if evs:
            table = pa.table(
                {
                    "tick": np.array([e.tick for e in evs], dtype=np.int32),
                    "t": np.array([e.t for e in evs], dtype=np.float64),
                    "kind": [e.kind for e in evs],
                    "robot": np.array([e.robot for e in evs], dtype=np.int16),
                    "payload": [e.payload for e in evs],
                },
                schema=EVENT_SCHEMA,
            )
        else:
            table = EVENT_SCHEMA.empty_table()
        pq.write_table(table, str(self._events_path))

    @property
    def paths(self) -> tuple[Path, Path, Path]:
        """(tick, events, header) paths for this session."""
        return self._path, self._events_path, self._header_path


# --------------------------------------------------------------------------------------
# Event flattening. Accepts the heterogeneous per-tick event list the sim hands over:
# core.match.MatchEvent and core.shooting.ShotEvent instances. Each becomes one _EventRow.
# --------------------------------------------------------------------------------------


def _flatten_events(tick: int, events: list) -> list[_EventRow]:
    from pwrdrive.core.match import MatchEvent
    from pwrdrive.core.shooting import ShotEvent

    out: list[_EventRow] = []
    for ev in events:
        if isinstance(ev, MatchEvent):
            out.append(
                _EventRow(
                    tick=int(ev.tick),
                    t=float(ev.t),
                    kind=str(ev.type.value),
                    robot=-1,
                    payload=repr(tuple(ev.data)),
                )
            )
        elif isinstance(ev, ShotEvent):
            out.append(
                _EventRow(
                    tick=int(ev.tick),
                    t=float(ev.tick) * _TICK_DT,
                    kind=str(ev.kind),
                    robot=int(ev.robot),
                    payload=repr(tuple(ev.data)),
                )
            )
        else:  # pragma: no cover - defensive: unknown event type recorded generically.
            out.append(
                _EventRow(
                    tick=int(tick),
                    t=float(tick) * _TICK_DT,
                    kind=str(getattr(ev, "kind", type(ev).__name__)),
                    robot=int(getattr(ev, "robot", -1)),
                    payload=repr(getattr(ev, "data", ())),
                )
            )
    return out


# Local copy of the 50 Hz tick period (avoid importing core.match at module import time;
# it is a documented constant, DESIGN §3.1).
_TICK_DT = 0.02


# Re-export for callers building custom events (e.g. capture/extake synthesis).
__all__ = [
    "EventKind",
    "NullRecorder",
    "ParquetRecorder",
    "RecorderSink",
    "RNG_STREAM_DOC_VERSION",
    "build_header",
    "default_session_path",
    "mjcf_model_hash",
]
