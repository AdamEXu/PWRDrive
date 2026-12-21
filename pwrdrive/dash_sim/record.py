"""Records every `/dash` topic and the struct schemas to a WPILib `.wpilog`, through ntcore's
own entry data log: each value is logged with its NT timestamp (integer µs) as published or, for
`/dash/cmd`, as received.

Entries are named `NT:` + the topic name (`NT:/dash/motion`, `NT:/.schema/struct:DashMotion`),
as WPILib's DataLogManager names them, so AdvantageScope reads the log as a robot's. `NTConnection`
holds the dashboard's connects and disconnects.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import ntcore
import wpiutil
from wpiutil.log import DataLogReader

PREFIXES = ("/dash/", "/.schema/")
LOG_PREFIX = "NT:"
CONNECTIONS = "NTConnection"


class Recorder:
    """Start before the first publisher so that no value goes out unlogged."""

    def __init__(self, inst: ntcore.NetworkTableInstance, path: str | Path, header: str = ""):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.inst, self.path = inst, path
        self.log = wpiutil.DataLogWriter(str(path), header)
        self.entries = [inst.startEntryDataLog(self.log, p, LOG_PREFIX + p) for p in PREFIXES]
        self.connections = inst.startConnectionDataLog(self.log, CONNECTIONS)

    def flush(self) -> None:
        self.log.flush()

    def close(self) -> None:
        for handle in self.entries:
            self.inst.stopEntryDataLog(handle)
        self.inst.stopConnectionDataLog(self.connections)
        self.log.flush()
        self.log.stop()


@dataclass
class Entry:
    type: str
    metadata: str
    records: list[tuple[int, bytes]] = field(default_factory=list)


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
