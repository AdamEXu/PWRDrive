"""What a simulator has to offer, and what is kept of a run. Imports no simulator."""

from __future__ import annotations

from collections import namedtuple
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Protocol

import numpy as np

from .scenario import AUTO_ARM, DT, Scenario

FIELD, HELD, FLYING, WAITING, IN_HUB = range(5)  # where a ball is
STRUCTURE, ROBOT, INTAKE, BUMP = 1, 2, 4, 8  # bits of `Frame.touch`
RED, BLUE = 0, 1


@dataclass
class Command:
    """One tick for N robots, with the names `core.sim.Controls` uses."""

    chassis: np.ndarray  # (N, 3) field-relative vx, vy, omega
    intake_active: np.ndarray  # (N,) bool
    extake: np.ndarray  # (N,) bool
    shoot: np.ndarray  # (N,) bool, only looked at when the scenario has a trigger
    wrist_cmd: np.ndarray  # (N,) -1 the intake's own choice, 0 down, 1 middle, 2 up
    give: np.ndarray  # (N,) 0, AT_MOUTH or AT_MUZZLE
    aim: np.ndarray | None = None  # (N, 2) field point to shoot at, NaN for the own hub

    @classmethod
    def zeros(cls, n: int) -> Command:
        no = lambda: np.zeros(n, bool)  # noqa: E731
        return cls(
            np.zeros((n, 3)), no(), no(), no(), np.full(n, AUTO_ARM, np.int8), np.zeros(n, np.int8)
        )


def _nan(*shape):
    return field(default_factory=lambda: np.full(shape, np.nan))


@dataclass
class Frame:
    """The world after a tick. Leave out what the simulator does not have: a measurement that
    needs it is reported as missing."""

    # N robots
    pose: np.ndarray  # (N, 3) x, y, yaw
    vel: np.ndarray  # (N, 3) field-relative vx, vy, omega
    # P balls, always in the same order
    ball_pos: np.ndarray = _nan(0, 3)
    ball_vel: np.ndarray = _nan(0, 3)
    ball_state: np.ndarray = field(default_factory=lambda: np.zeros(0, np.uint8))
    ball_owner: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int16))  # -1: nobody
    # N robots
    z: np.ndarray | None = None  # (N,) m above where it stands on the carpet
    quat: np.ndarray | None = None  # (N, 4) w, x, y, z
    jammed: np.ndarray | None = None  # (N,) balls stuck inside
    rpm: np.ndarray | None = None  # (N, 2)
    rpm_set: np.ndarray | None = None  # (N,)
    turret: np.ndarray | None = None  # (N,) rad, robot frame
    wrist: np.ndarray | None = None  # (N,) rotations, 0.005 down, 0.1 middle, 0.338 up
    damage: np.ndarray | None = None  # (N,) of the intake, 1 is broken
    touch: np.ndarray | None = None  # (N,) bits
    sent: np.ndarray | None = None  # (N, 3) the command that acted, after its delay
    feed_dry: np.ndarray | None = None  # (N,) ticks of intaking since the last ball left
    # The match
    elapsed: float = np.nan  # s since AUTO began
    match_state: int = 0  # 0 before, 1 AUTO, 2 TELEOP, 3 over
    game_data: int = -1  # the alliance whose hub is off in SHIFT 1
    hub_on: np.ndarray | None = None  # (2,) red, blue
    auto_fuel: np.ndarray | None = None  # (2,)
    teleop_fuel: np.ndarray | None = None  # (2,)
    fouls: np.ndarray | None = None  # (2,) points received
    points: np.ndarray | None = None  # (2,)
    penalties: np.ndarray | None = None  # (N, 9) of each robot so far, by core.fouls.KINDS

    @property
    def held(self) -> np.ndarray:
        own = self.ball_owner[self.ball_state == HELD]
        return np.bincount(own[own >= 0], minlength=len(self.pose))


class Simulator(Protocol):
    """`features` names optional parts, of which scenarios may need some: "aim"."""

    features: frozenset[str]

    def start(self, scenario: Scenario) -> Frame: ...

    def step(self, command: Command) -> Frame: ...


Change = namedtuple("Change", "tick ball was now robot")
OF_BALLS = ("ball_pos", "ball_vel")
SHAPES = {
    "z": ("N",),
    "quat": ("N", 4),
    "jammed": ("N",),
    "rpm": ("N", 2),
    "rpm_set": ("N",),
    "turret": ("N",),
    "wrist": ("N",),
    "damage": ("N",),
    "touch": ("N",),
    "sent": ("N", 3),
    "feed_dry": ("N",),
    "hub_on": (2,),
    "auto_fuel": (2,),
    "teleop_fuel": (2,),
    "fouls": (2,),
    "points": (2,),
    "penalties": ("N", 9),
}
EVERY_TICK = [
    f.name for f in fields(Frame) if f.name not in (*OF_BALLS, "ball_state", "ball_owner")
]


@dataclass
class Recording:
    """Row k of every array is the world after k ticks. `ball_pos` and `ball_vel` have one row per
    `ball_every` ticks. `changes`: every time a ball went from one place to another."""

    scenario: Scenario
    data: dict[str, np.ndarray]
    changes: list[Change]

    def __getattr__(self, name):
        data = self.__dict__.get("data", {})
        if name in data:
            return data[name]
        if name in SHAPES:
            k, n = len(data["pose"]), len(self.scenario.robots)
            return np.full((k, *(n if d == "N" else d for d in SHAPES[name])), np.nan)
        raise AttributeError(name)

    @property
    def absent(self) -> set[str]:
        return set(SHAPES) - set(self.data)

    def went(self, was: int, now: int, robot: int | None = None) -> list[Change]:
        return [
            c for c in self.changes if c.was == was and c.now == now and robot in (None, c.robot)
        ]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        small = {
            k: v.astype(np.float32) if v.dtype == np.float64 else v for k, v in self.data.items()
        }
        np.savez_compressed(path, **small, changes=np.array(self.changes, np.int32).reshape(-1, 5))

    @classmethod
    def load(cls, path: Path, scenario: Scenario) -> Recording:
        with np.load(path) as f:
            data = {k: f[k] for k in f.files}
        return cls(scenario, data, [Change(*map(int, c)) for c in data.pop("changes")])


def _schedule(tick: int, cmd: Command, rows: dict[int, list]) -> None:
    for _, i, vx, vy, omega, intake, extake, shoot, arm in rows.get(tick, ()):
        cmd.chassis[i] = vx, vy, omega
        cmd.intake_active[i], cmd.extake[i], cmd.shoot[i] = intake, extake, shoot
        cmd.wrist_cmd[i] = arm


def run(sim: Simulator, scenario: Scenario) -> Recording:
    s = scenario
    frame = sim.start(s)
    n = len(s.robots)
    drivers = None
    if any(r.drive in ("script", "fsd") or r.auto == "script" for r in s.robots):
        from .drivers import Drivers

        drivers = Drivers(s)
    rows, gives, aims = {}, {}, {}
    for row in s.schedule:
        rows.setdefault(row[0], []).append(row)
    for t, i, where in s.gives:
        gives.setdefault(t, []).append((i, where))
    for t, i, *at in s.aims:
        aims.setdefault(t, []).append((i, at))
    aim = np.full((n, 2), np.nan) if s.aims else None
    kept = {k: [] for k in EVERY_TICK if getattr(frame, k) is not None}
    kept |= {"held": [], **{k: [] for k in OF_BALLS}}
    changes: list[Change] = []
    held = Command.zeros(n)
    state, owner = frame.ball_state.copy(), frame.ball_owner.copy()

    def keep(tick, f):
        for k, v in kept.items():
            if k not in OF_BALLS or tick % s.ball_every == 0:
                v.append(np.array(getattr(f, k)))

    keep(0, frame)
    for tick in range(s.ticks):
        _schedule(tick, held, rows)
        cmd = Command(
            *(
                getattr(held, k).copy()
                for k in ("chassis", "intake_active", "extake", "shoot", "wrist_cmd", "give")
            )
        )
        for i, where in gives.get(tick, ()):
            cmd.give[i] = where
        for i, at in aims.get(tick, ()):
            aim[i] = at
        cmd.aim = None if aim is None else aim.copy()
        if drivers is not None:
            drivers.command(cmd, frame, tick)
        frame = sim.step(cmd)
        for b in np.flatnonzero(frame.ball_state != state):
            who = frame.ball_owner[b] if frame.ball_owner[b] >= 0 else owner[b]
            changes.append(
                Change(tick + 1, int(b), int(state[b]), int(frame.ball_state[b]), int(who))
            )
        state, owner = frame.ball_state.copy(), frame.ball_owner.copy()
        keep(tick + 1, frame)
    data = {k: np.array(v) for k, v in kept.items()}
    data["t"] = np.arange(s.ticks + 1) * DT
    return Recording(s, data, changes)
