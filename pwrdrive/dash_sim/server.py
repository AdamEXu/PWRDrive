"""The simulated robot on NetworkTables 4: an NT4 server publishing `/dash/*` from `SimWorld`."""

from __future__ import annotations

import logging
import math
import secrets
import tempfile
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import ntcore
import numpy as np

from . import contract as c
from .commands import CommandHandler
from .world import Mode, Robot, SimWorld

GAVE_UP = "SAFETY_GAVE_UP"

log = logging.getLogger("dash_sim")

FAULTS = (
    "no-path",  # never publish /dash/path
    "planner-stops",  # the planner stops for 3 s of every 15 s
    "stale-path",  # path timestamps 1 s in the past
    "heartbeat-stop",  # nothing published for 5 s of every 30 s, socket open
    "timestamps-x1000",  # motion timestamps 1000 times too large
    "wrong-major",  # hello says core_major 2
    "wrong-struct-size",  # motion values one byte short
    "boot-id-change",  # a new boot_id every 30 s
    "drive-0",  # drive = 0 for 3 s of every 20 s
    "drive-99",  # drive = 99 for 3 s of every 20 s
)
DRIVE_OF = {Mode.PARKED: c.Drive.PARKED, Mode.HUMAN: c.Drive.HUMAN, Mode.FSD: c.Drive.FSD}
DEFAULT_AUTOS = ("Left", "Middle", "Right")
SUMMARY_S = 30.0


def parse_cycle(text: str) -> list[tuple[Mode, float]]:
    """ "HUMAN:20,FSD:40" -> [(HUMAN, 20.0), (FSD, 40.0)], repeated for ever."""
    out = []
    for part in text.split(","):
        name, _, seconds = part.partition(":")
        out.append((Mode(name.strip().upper()), float(seconds)))
    if not out or any(s <= 0 for _, s in out):
        raise ValueError(f"bad cycle {text!r}")
    return out


def mode_at(cycle: Sequence[tuple[Mode, float]], t: float) -> Mode:
    t %= sum(s for _, s in cycle)
    for mode, seconds in cycle:
        if t < seconds:
            return mode
        t -= seconds
    return cycle[-1][0]


def boot_id() -> int:
    return secrets.randbits(31)


@dataclass
class Options:
    host: str = "127.0.0.1"
    port: int = c.PORT
    cycle: list[tuple[Mode, float]] = field(
        default_factory=lambda: [(Mode.HUMAN, 20.0), (Mode.FSD, 40.0)]
    )
    fsd_caps: bool = True
    alliance: c.Alliance = c.Alliance.BLUE
    autos: tuple[str, ...] = DEFAULT_AUTOS
    faults: frozenset[str] = frozenset()
    teleop_clock_s: float = 0.0  # a practice countdown of this length while enabled; 0 = none
    measured: str = ""


class DashPublisher:
    """All `/dash` publishers and the command subscriber on one NT instance."""

    def __init__(self, inst: ntcore.NetworkTableInstance, autos: Sequence[str]):
        self.inst = inst
        for s in c.STRUCTS:
            inst.addSchema(s.type_string, "structschema", s.schema)

        def raw(name: str):
            t = c.TOPICS[name]
            opts = ntcore.PubSubOptions(keepDuplicates=t.keep_duplicates)
            return inst.getRawTopic(name).publish(t.type_string, opts)

        self.hello = inst.getIntegerArrayTopic(c.HELLO).publish()
        self.state, self.clock = raw(c.STATE), raw(c.CLOCK)
        self.motion, self.path = raw(c.MOTION), raw(c.PATH)
        self.auto_options = inst.getStringArrayTopic(c.AUTO_OPTIONS).publish()
        self.auto_selected = inst.getStringTopic(c.AUTO_SELECTED).publish()
        self.ack = inst.getIntegerArrayTopic(c.ACK).publish(
            ntcore.PubSubOptions(keepDuplicates=True)
        )
        self.cmd = inst.getStringArrayTopic(c.CMD).subscribe(
            [],
            ntcore.PubSubOptions(sendAll=True, keepDuplicates=True, pollStorage=c.CMD_QUEUE_DEPTH),
        )
        self.auto_options.set(list(autos))

    def say_hello(self, boot: int, caps: int, major: int = c.CORE_MAJOR) -> None:
        value = c.hello(boot, caps)
        value[0] = major
        self.hello.set(value)

    def close(self) -> None:
        for p in (self.hello, self.state, self.clock, self.motion, self.path, self.auto_options,
                  self.auto_selected, self.ack, self.cmd):  # fmt: skip
            p.close()


class SimRobot:
    """One `loop()` per 20 ms: step the world, publish, answer commands."""

    def __init__(
        self,
        world: SimWorld,
        options: Options,
        inst: ntcore.NetworkTableInstance,
        on_others: Callable[[int, list[Robot]], None] | None = None,
        now: Callable[[], int] = ntcore._now,
        boot: int | None = None,
        on_intervention: Callable[[int, str], None] | None = None,
        on_raw_path: Callable[[int, np.ndarray], None] | None = None,
    ):
        """`on_others(nt_time_us, robots)` is called every loop with the other robots as they
        truly are: the hook for a detected-robots topic. `now` is the NT clock in µs.
        `on_intervention(nt_time_us, name)` hears every change of what the safety filter does
        in FSD: an `Intervention` name, or GAVE_UP when it hands the robot back to our human.
        `on_raw_path(nt_time_us, points)` gets the learned driver's plan without the filter,
        with every /dash/path and its timestamp."""
        if not options.fsd_caps and any(m == Mode.FSD for m, _ in options.cycle):
            raise ValueError("FSD is sent only by a robot whose caps declare it")
        self.world, self.o, self.inst = world, options, inst
        self.on_others, self.now = on_others, now
        self.on_intervention, self.on_raw_path = on_intervention, on_raw_path
        self.intervention = "NONE"
        self.released = False
        self.boot = boot_id() if boot is None else boot
        self.caps = c.CAP_FSD if options.fsd_caps else 0
        self.commands = CommandHandler(self.boot)
        self.pub = DashPublisher(inst, options.autos)
        self.major = 2 if "wrong-major" in options.faults else c.CORE_MAJOR
        self.pub.say_hello(self.boot, self.caps, self.major)
        self.selected = ""
        self.loops = 0
        self.drive: c.Drive | None = None
        self.last_path: int | None = None
        self.clock_loops: int | None = None
        self.next_summary = SUMMARY_S
        self.paths = 0
        self.contacts = 0
        log.info("boot_id %d, caps %d, game %s", self.boot, self.caps, world.game.name)

    @property
    def t(self) -> float:
        return round(self.loops * c.LOOP_S, 6)

    def _faulty(self, name: str, every: float, length: float) -> bool:
        return name in self.o.faults and self.t % every < length

    def loop(self) -> None:
        now = self.now()
        mode = mode_at(self.o.cycle, self.t)
        self.released = self.released and mode == Mode.FSD
        if self.released:
            mode = Mode.HUMAN
        if mode != self.world.mode:
            log.info("t=%.2f s: %s -> %s", self.t, self.world.mode, mode)
            self.world.set_mode(mode)
        event = self.world.step()
        if event is not None:
            self._report(event)
        self._safety(now)
        self.drive = DRIVE_OF[self.world.mode]
        if self.drive in (c.Drive.HUMAN, c.Drive.FSD):
            self.clock_loops = 0 if self.clock_loops is None else self.clock_loops + 1
        self.loops += 1
        if "boot-id-change" in self.o.faults and self.loops % round(30 / c.LOOP_S) == 0:
            self.boot = boot_id()
            self.commands = CommandHandler(self.boot)
            self.pub.say_hello(self.boot, self.caps, self.major)
            log.info("fault: new boot_id %d", self.boot)
        self._commands()
        if self._faulty("heartbeat-stop", 30.0, 5.0):
            return
        self._publish(now)
        if self.on_others is not None:
            self.on_others(now, self.world.others())
        if self.t >= self.next_summary:
            self.next_summary += SUMMARY_S
            self._summary()

    def _publish(self, now: int) -> None:
        p, w = self.pub, self.world
        drive = int(self.drive)
        if self._faulty("drive-0", 20.0, 3.0):
            drive = 0
        elif self._faulty("drive-99", 20.0, 3.0):
            drive = 99
        p.state.set(c.pack_state(drive, int(self.o.alliance)), now)
        p.clock.set(self._clock(), now)
        enabled = self.drive in (c.Drive.HUMAN, c.Drive.FSD)
        x, y, yaw, vx, vy, omega = w.pose()
        moving = math.hypot(vx, vy) > c.MOVING_SPEED or abs(omega) > c.MOVING_SPEED
        if enabled or moving or self.loops % c.IDLE_MOTION_LOOPS == 0:
            value = c.pack_motion(x, y, yaw, vx, vy, omega, True)
            if "wrong-struct-size" in self.o.faults:
                value = value[:-1]
            p.motion.set(value, now * 1000 if "timestamps-x1000" in self.o.faults else now)
        p.auto_selected.set(self.selected)
        self._path(now)

    def _path(self, now: int) -> None:
        if "no-path" in self.o.faults:
            return
        planner = self.world.mode == Mode.FSD or (self.world.mode == Mode.HUMAN and self.caps)
        planner = planner and not self._faulty("planner-stops", 15.0, 3.0)
        if not planner:
            if self.last_path is not None:
                self.pub.path.set(b"", now)
            self.last_path = None
            return
        if self.last_path is not None and self.loops - self.last_path < c.PATH_LOOPS:
            return
        self.last_path = self.loops
        points = self.world.predict()
        stamp = now - 1_000_000 if "stale-path" in self.o.faults else now
        self.pub.path.set(c.pack_path(points), stamp)
        self.paths += 1
        self.contacts += self.world.predicted_contact
        if self.on_raw_path is not None:
            self.on_raw_path(stamp, self.world.predict(filtered=False))

    def _safety(self, now: int) -> None:
        w = self.world
        name = w.intervention.name if w.mode == Mode.FSD else "NONE"
        if w.mode == Mode.FSD and w.safety_gave_up:
            name = GAVE_UP
            log.warning("t=%.2f s: the safety filter found nothing safe; FSD released", self.t)
            self.released = True
            w.set_mode(Mode.HUMAN)
        if name != self.intervention:
            self.intervention = name
            if self.on_intervention is not None:
                self.on_intervention(now, name)

    def _clock(self) -> bytes:
        if self.o.teleop_clock_s <= 0 or self.clock_loops is None:
            return c.pack_clock(c.Period.NONE, False, c.NO_CLOCK)
        length = round(self.o.teleop_clock_s / c.LOOP_S)
        left = length - self.clock_loops % length
        seconds = -(-left * round(c.LOOP_S * 1000) // 1000)
        running = self.drive in (c.Drive.HUMAN, c.Drive.FSD)
        return c.pack_clock(c.Period.TELEOP, running, min(seconds, c.NO_CLOCK - 1))

    def _commands(self) -> None:
        for v in self.pub.cmd.readQueue():
            cmd = list(v.value)
            ack = self.commands.handle(cmd, self.drive, self.o.autos, self._select)
            self.pub.ack.set(ack)
            log.info("cmd %s -> ack %s", cmd, ack)

    def _select(self, name: str) -> None:
        self.selected = name

    def _report(self, e) -> None:
        if e.kind == "crashed":
            log.warning("%s CRASHED into a structure at %.1f m/s, (%.2f, %.2f), t=%.1f s",
                        e.mode, e.speed, e.x, e.y, e.t)  # fmt: skip
        elif e.kind == "timed_out":
            log.warning("FSD TIMED OUT at (%.2f, %.2f), t=%.1f s", e.x, e.y, e.t)
        else:
            log.info("FSD arrived at (%.2f, %.2f), t=%.1f s", e.x, e.y, e.t)

    def _summary(self) -> None:
        n = self.world.counts
        steps_in = sum(v for k, v in self.world.interventions.items() if k.name != "NONE")
        log.info(
            "learned driver so far: %d arrived, %d crashed, %d timed out; safety filter stepped "
            "in at %d of %d decisions; %d of %d paths predict contact; %s",
            n[Mode.FSD, "arrived"], n[Mode.FSD, "crashed"], n[Mode.FSD, "timed_out"], steps_in,
            sum(self.world.interventions.values()), self.contacts, self.paths, self.o.measured,
        )  # fmt: skip

    def close(self) -> None:
        self.pub.close()


def start_server(host: str, port: int) -> tuple[ntcore.NetworkTableInstance, Path]:
    inst = ntcore.NetworkTableInstance.create()
    folder = Path(tempfile.mkdtemp(prefix="dash_sim_"))
    inst.startServer(str(folder / "networktables.json"), host, port4=port)
    return inst, folder


class Clock:
    """Absolute 50 Hz deadlines: a late loop does not push the later ones back. `stamp()` is the
    NT time of the deadline being served, which is the time the simulated state is valid for."""

    def __init__(self, period_s: float = c.LOOP_S):
        self.period = round(period_s * 1e9)
        self.start = time.monotonic_ns()
        self.nt_start = ntcore._now()
        self.k = 0
        self.overruns = 0

    def wait(self) -> None:
        self.k += 1
        deadline = self.start + self.k * self.period
        late = time.monotonic_ns() - deadline
        if late > self.period:
            self.overruns += 1
        if late < 0:
            time.sleep(-late / 1e9)

    def stamp(self) -> int:
        return self.nt_start + self.k * self.period // 1000
