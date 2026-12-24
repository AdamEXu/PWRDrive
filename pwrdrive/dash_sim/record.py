"""Records every `/dash` topic and the struct schemas to a WPILib `.wpilog`, through ntcore's
own entry data log: each value is logged with its NT timestamp (integer µs) as published or, for
`/dash/cmd`, as received.

Entries are named `NT:` + the topic name (`NT:/dash/motion`, `NT:/.schema/struct:DashMotion`),
as WPILib's DataLogManager names them, so AdvantageScope reads the log as a robot's. `NTConnection`
holds the dashboard's connects and disconnects.

ntcore logs every value a keepDuplicates publisher sets, repeats included, which replay needs to
tell a still robot from a stale one. The log header is the run's `info()` as JSON, and
`dash/boot_id` holds each boot_id the robot announces, from the NT time it took effect
(section 14.5 rule 4).

Some entries are for us, never on NT: `debug/path_raw`, the learned driver's plan without the
safety filter, `struct:DashPathPoint[]` written with every `/dash/path` value at its timestamp
and empty with an empty one (section 14.5 rule 5), `debug/intervention`, what the filter does in
FSD from each change on, `debug/strategy`, the strategist's decision as JSON at each of its
evaluations: mode (offense, defense, post, errand), mark (world index), reason, the values it
compared and the stance it read from `fsd.stance`, and with `--stick` `debug/stick`, each double
press, cancelling press and refused engage of the trim wheel, with the reason in words.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import ntcore
import wpiutil
from wpiutil.log import DataLogReader, IntegerLogEntry, RawLogEntry, StringLogEntry

from . import contract as c

PREFIXES = ("/dash/", "/.schema/")
LOG_PREFIX = "NT:"
CONNECTIONS = "NTConnection"
BOOT_ID = "dash/boot_id"
RAW_PATH = "debug/path_raw"
INTERVENTION = "debug/intervention"
STRATEGY = "debug/strategy"
STICK = "debug/stick"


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

    def __init__(
        self,
        inst: ntcore.NetworkTableInstance,
        path: str | Path,
        run: Mapping[str, Any],
        now: Callable[[], int] = ntcore._now,
    ):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.inst, self.path = inst, path
        header = json.dumps(run, sort_keys=True, default=str)
        self.log = wpiutil.DataLogWriter(str(path), header)
        self.entries = [inst.startEntryDataLog(self.log, p, LOG_PREFIX + p) for p in PREFIXES]
        self.connections = inst.startConnectionDataLog(self.log, CONNECTIONS)
        self.now, start = now, now()
        self.boot_entry = IntegerLogEntry(self.log, BOOT_ID, header, start)
        self.boot_id: int | None = None
        self.raw_entry = RawLogEntry(self.log, RAW_PATH, "", c.TOPICS[c.PATH].type_string, start)
        self.intervention_entry = StringLogEntry(self.log, INTERVENTION, "", start)
        self.strategy_entry = StringLogEntry(self.log, STRATEGY, "json", "", start)
        self.stick_entry: StringLogEntry | None = None

    def boot(self, boot_id: int, nt_time_us: int) -> None:
        """Call with the robot's boot_id every loop; only a new one is logged."""
        if boot_id != self.boot_id:
            self.boot_id = boot_id
            self.boot_entry.append(boot_id, nt_time_us)

    def hooks(self) -> dict:
        """`SimRobot` keywords that feed the debug entries."""
        return {
            "on_intervention": self.intervention,
            "on_raw_path": self.raw_path,
            "on_strategy": self.strategy,
            "on_stick": self.stick,
        }

    def raw_path(self, nt_time_us: int, points) -> None:
        self.raw_entry.append(c.pack_path(points), nt_time_us)

    def intervention(self, nt_time_us: int, name: str) -> None:
        self.intervention_entry.append(name, nt_time_us)

    def strategy(self, nt_time_us: int, decision: str) -> None:
        self.strategy_entry.append(decision, nt_time_us)

    def stick(self, nt_time_us: int, text: str) -> None:
        if self.stick_entry is None:
            self.stick_entry = StringLogEntry(self.log, STICK, "", nt_time_us)
        self.stick_entry.append(text, nt_time_us)

    def flush(self) -> None:
        self.log.flush()

    def close(self) -> None:
        for handle in self.entries:
            self.inst.stopEntryDataLog(handle)
        self.inst.stopConnectionDataLog(self.connections)
        entries = (self.boot_entry, self.raw_entry, self.intervention_entry, self.strategy_entry,
                   self.stick_entry)  # fmt: skip
        for entry in entries:
            if entry is not None:
                entry.finish(self.now())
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
