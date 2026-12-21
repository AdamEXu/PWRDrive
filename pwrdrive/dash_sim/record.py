"""Records every `/dash` topic and the struct schemas to a WPILib `.wpilog`, through ntcore's
own entry data log: each value is logged with its NT timestamp (integer µs) as published or, for
`/dash/cmd`, as received.

Entries are named `NT:` + the topic name (`NT:/dash/motion`, `NT:/.schema/struct:DashMotion`),
as WPILib's DataLogManager names them, so AdvantageScope reads the log as a robot's. `NTConnection`
holds the dashboard's connects and disconnects.

ntcore logs every value a keepDuplicates publisher sets, repeats included, which replay needs to
tell a still robot from a stale one. The log header is the run's `info()` as JSON, and
`dash_sim/boot_id` holds each boot_id the robot announces, from the NT time it took effect.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import ntcore
import wpiutil
from wpiutil.log import DataLogReader, IntegerLogEntry

from . import contract as c

PREFIXES = ("/dash/", "/.schema/")
LOG_PREFIX = "NT:"
CONNECTIONS = "NTConnection"
BOOT_ID = "dash_sim/boot_id"


def info(boot_id: int, seed: int, options: Mapping[str, Any], argv: Sequence[str]) -> dict:
    return {
        "tool": "pwrdrive.dash_sim",
        "spec": f"dash/{c.CORE_MAJOR}.{c.CORE_MINOR}",
        "season": c.SEASON,
        "game_rev": c.GAME_REV,
        "boot_id": boot_id,
        "seed": seed,
        "options": dict(options),
        "argv": list(argv),
    }


class Recorder:
    """Start before the first publisher so that no value goes out unlogged."""

    def __init__(self, inst: ntcore.NetworkTableInstance, path: str | Path, run: Mapping[str, Any]):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.inst, self.path = inst, path
        header = json.dumps(run, sort_keys=True, default=str)
        self.log = wpiutil.DataLogWriter(str(path), header)
        self.entries = [inst.startEntryDataLog(self.log, p, LOG_PREFIX + p) for p in PREFIXES]
        self.connections = inst.startConnectionDataLog(self.log, CONNECTIONS)
        self.boot_entry = IntegerLogEntry(self.log, BOOT_ID, header)
        self.boot_id: int | None = None

    def boot(self, boot_id: int, nt_time_us: int) -> None:
        """Call with the robot's boot_id every loop; only a new one is logged."""
        if boot_id != self.boot_id:
            self.boot_id = boot_id
            self.boot_entry.append(boot_id, nt_time_us)

    def flush(self) -> None:
        self.log.flush()

    def close(self) -> None:
        for handle in self.entries:
            self.inst.stopEntryDataLog(handle)
        self.inst.stopConnectionDataLog(self.connections)
        self.boot_entry.finish()
        self.log.flush()
        self.log.stop()


@dataclass
class Entry:
    type: str
    metadata: str
    records: list[tuple[int, bytes]] = field(default_factory=list)


def header(path: str | Path) -> dict:
    return json.loads(DataLogReader(str(path)).getExtraHeader())


def read(path: str | Path) -> dict[str, Entry]:
    """Every entry of a wpilog by name, its records as (timestamp µs, raw bytes) in file order."""
    by_id: dict[int, Entry] = {}
    out: dict[str, Entry] = {}
    for r in DataLogReader(str(path)):
        if r.isStart():
            d = r.getStartData()
            by_id[d.entry] = out.setdefault(d.name, Entry(d.type, d.metadata))
        elif r.isFinish():
            by_id.pop(r.getFinishEntry(), None)
        elif not r.isControl():
            by_id[r.getEntry()].records.append((r.getTimestamp(), bytes(r.getRaw())))
    return out
