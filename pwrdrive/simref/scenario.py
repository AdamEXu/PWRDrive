"""One scenario: everything a simulator needs to play it, and nothing that depends on one."""

from __future__ import annotations

import gzip
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

DT = 0.02  # s, one tick
AUTO_ARM, ARM_DOWN, ARM_MID, ARM_UP = -1, 0, 1, 2
AT_MOUTH, AT_MUZZLE = 1, 2


@dataclass
class Robot:
    """`drive` is who gives the commands: "schedule" (the scenario's own list), "script" (the
    simulator's scripted driver), "fsd" (self-driving) or "idle". `auto` is the same for AUTO, where
    "script" is the scripted AUTO routine and "idle" stands still, balls held."""

    alliance: str
    pose: tuple[float, float, float]
    drive: str = "schedule"
    auto: str = "schedule"
    held: int = 0  # balls aboard at the start, queued from the intake's mouth
    vel: tuple[float, float, float] = (0.0, 0.0, 0.0)


@dataclass
class Scenario:
    """Metres, m/s, rad, WPILib blue-origin frame, 50 ticks a second.

    schedule: rows (tick, robot, vx, vy, omega, intake, extake, shoot, arm); a row holds until the
    robot's next one. The command is field-relative.
    gives: rows (tick, robot, AT_MOUTH or AT_MUZZLE); a ball from outside the field appears in the
    robot: at the mouth as one just taken in, if there is room; at the muzzle ready to leave, or one
    ball's length behind the last one if any are inside. When the `spare` balls are used
    up the lowest-numbered ball lying on the field is taken.
    aims: rows (tick, robot, x, y); from then on the robot shoots at that point, not at its hub.
    layout "match" stages the 504 balls as the game manual does and ignores `balls`.
    match "running": AUTO starts at tick 0. "off": it never does, and robots may drive.
    trigger: a ball ready at the muzzle waits for `shoot`.
    cold: the robots were disabled until tick 0, so the flywheels stand still.
    ours: the robots built like ours, with its intake and shooter.
    Ball numbers: `balls`, then each robot's held ones, then `waiting` (blue, red human player),
    then the spare ones."""

    behaviour: str
    condition: str
    seed: int
    ticks: int
    robots: list[Robot] = field(default_factory=list)
    balls: list[tuple[float, float, float, float, float, float]] = field(default_factory=list)
    schedule: list[tuple] = field(default_factory=list)
    gives: list[tuple[int, int, int]] = field(default_factory=list)
    aims: list[tuple[int, int, float, float]] = field(default_factory=list)
    waiting: tuple[int, int] = (0, 0)
    spare: int = 0
    layout: str = "given"
    match: str = "off"
    trigger: bool = False
    cold: bool = False
    engage_tick: int = 1001  # when self-driving is switched on
    ball_every: int = 1  # ticks between two stored ball positions
    needs: tuple[str, ...] = ()
    rules: str = "old"  # `match.rules`; the reference numbers were taken under the old ones
    field_name: str = "2026_v2"  # as in assets/field; the reference numbers were taken on this one
    notes: dict = field(default_factory=dict)  # what the measurements need to know
    ours: tuple[int, ...] = (0,)

    def to_json(self) -> dict:
        d = asdict(self)
        if self.ours == (0,):
            del d["ours"]  # the fingerprints of the reference are older than this field
        if self.rules == "old":  # as the stored scenarios and their fingerprints have it
            del d["rules"]
        if self.field_name == "2026_v2":
            del d["field_name"]
        return d

    @classmethod
    def from_json(cls, d: dict) -> Scenario:
        ours = tuple(d.get("ours", (0,)))
        return cls(**{**d, "robots": [Robot(**r) for r in d["robots"]], "ours": ours})


def save(path: Path, scenarios: list[Scenario]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "\n".join(json.dumps(s.to_json(), separators=(",", ":")) for s in scenarios)
    path.write_bytes(gzip.compress(text.encode(), mtime=0))


def load(path: Path) -> list[Scenario]:
    lines = gzip.decompress(Path(path).read_bytes()).decode().splitlines()
    return [Scenario.from_json(json.loads(line)) for line in lines]
