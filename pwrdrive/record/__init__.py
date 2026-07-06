"""Session recording + replay (DESIGN §6).

A recorded session is three artifacts sharing a stem ``sessions/<timestamp>_<seed>``:

    <stem>.parquet          the tick table  — one fixed-width row per 50 Hz control tick,
                            the full ``State`` (§3.2): match block + robots[N] block (incl.
                            the controls actually applied that tick) + fuel[POOL] block.
    <stem>.events.parquet   the sparse event table — captures, shots, arrivals,
                            recirculations, fouls, period/hub transitions, game-data latch.
    <stem>.header.json      the session header — schema version, full resolved config
                            (incl. pinned solver), seed, MJCF model hash, package versions,
                            git sha, date. Everything needed to re-SIMULATE, not just
                            re-watch (§3.1 determinism contract).

See ``docs/recording_schema.md`` for the complete column-by-column schema and the
re-simulation contract. Public surface:

    RecorderSink            the interface the app loop calls each tick (writer.py).
    ParquetRecorder         the buffered, off-hot-path Parquet sink (writer.py).
    NullRecorder            a no-op sink (recording disabled).
    SessionReader           load + validate + lazily access a recorded session (reader.py).

Purity: this package imports core (it consumes ``State`` / events); core never imports it.
"""

from pwrdrive.record.reader import SessionHeader, SessionReader
from pwrdrive.record.schema import (
    RECORDING_SCHEMA_V1,
    EventKind,
    FuelStateName,
)
from pwrdrive.record.writer import (
    NullRecorder,
    ParquetRecorder,
    RecorderSink,
    default_session_path,
)

__all__ = [
    "RECORDING_SCHEMA_V1",
    "EventKind",
    "FuelStateName",
    "NullRecorder",
    "ParquetRecorder",
    "RecorderSink",
    "SessionHeader",
    "SessionReader",
    "default_session_path",
]
