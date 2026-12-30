"""The dashboard's `/dash` topics (dash/1.3) from Sim ``State``.

The wire format, the encoders, each topic's publisher settings and the command checks are the 2D
publisher's own (``pwrdrive.dash_sim.contract`` and ``commands``). Our robot is the first
human-driven one, else robot 0. ``/dash/motion`` is its true pose. ``/dash/robots`` lists the
others as its cameras and tracker make them out (:mod:`.robot_sight`), or with ``robots_truth`` as
they truly are, as the 2D publisher does with ``--perfect-perception``. Velocities
are the change of pose since the previous ``/dash/motion`` value, or since the previous tick for
the true robots, over the simulation time between them. Without self-driving no capability bit
but ROBOTS is set and ``/dash/fsd`` stays idle. With it (``driver``) the commands go to its rules
and ``/dash/fsd``, ``/dash/path`` and ``/dash/fsd/refusal`` come from them. In HUMAN the path is
the one self-driving would start on if engaged now. In AUTO it is empty: the routines steer by
what they see each tick and follow no trajectory. ``/dash/path/meta`` is not sent: the planner does
not predict contacts. ``/dash/game/fuel`` is a smoothed estimate for display from the fuel map of a
driver that keeps one (:mod:`.fuel_display`), each value with the timestamp of the tick the map is
of. It is not a ball count and not exactly what the driver sees. The driver does not read this feed:
it goes by the exact robots whatever ``/dash/robots`` says.
"""

from __future__ import annotations

import math
import secrets
import sys
from collections import deque
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import ntcore
import numpy as np

from pwrdrive.config.models import ControlSource
from pwrdrive.core.match import AUTO_DURATION
from pwrdrive.core.model import load_field
from pwrdrive.dash_sim import contract as c
from pwrdrive.dash_sim.commands import Command, CommandHandler, Field
from pwrdrive.dash_sim.record import Recorder, info
from pwrdrive.fakerobot.fuel_display import FuelDisplay
from pwrdrive.fakerobot.robot_sight import RobotSight

CAPS = c.CAP_ROBOTS
FSD_CAPS = (
    CAPS | c.CAP_FSD | c.CAP_FSD_CMD | c.CAP_REFUSALS | c.CAP_FSD_ENGAGE | c.CAP_FSD_CANCEL
)
PRE_MATCH, AUTO, TELEOP, POST_MATCH = range(4)  # State.match.match_state
PLANNED = (c.Drive.HUMAN, c.Drive.FSD, c.Drive.AUTO)
ALLIANCES = {"red": c.Alliance.RED, "blue": c.Alliance.BLUE}


# WPILib's DataLogWriter locks itself up for good when 1 MiB waits in it: about 40 s of this feed.
FLUSH_LOOPS = 50
MAX_SPEED, MAX_SPIN = 15.0, 30.0  # m/s, rad/s: a pose that changed faster was teleported


def drive_state(match_state: int, human_in_auto: bool, practice_drive: bool = True) -> c.Drive:
    if match_state == POST_MATCH or (match_state == PRE_MATCH and not practice_drive):
        return c.Drive.PARKED
    if match_state == AUTO and not human_in_auto:
        return c.Drive.AUTO
    return c.Drive.HUMAN


def heading_rate(quat: Sequence[float], spin: Sequence[float]) -> float:
    """``spin`` is a MuJoCo free joint's angular velocity, which is in the body's axes: on a
    tilted robot its z component is not the rate of the published heading."""
    w, x, y, z = map(float, quat)
    left, up = 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)
    return (float(spin[1]) * left + float(spin[2]) * up) / max(left * left + up * up, 1e-6)


def velocity(state: Any, i: int, since: tuple[float, np.ndarray] | None) -> tuple:
    """Robot ``i``'s mean vx, vy and heading rate since the (sim_time, robot_pose) ``since``. Its
    instantaneous ones if there is no such pose, or a reset or teleport came in between."""
    if since is not None and (elapsed := float(state.sim_time) - since[0]) > 0:
        dx, dy, turned = map(float, state.robot_pose[i] - since[1][i])
        vx, vy = dx / elapsed, dy / elapsed
        omega = math.remainder(turned, 2 * math.pi) / elapsed
        if math.hypot(vx, vy) <= MAX_SPEED and abs(omega) <= MAX_SPIN:
            return vx, vy, omega
    vx, vy = map(float, state.robot_vel[i, :2])
    return vx, vy, heading_rate(state.robot_quat[i], state.robot_vel[i, 3:])


def clock_value(match: Any) -> bytes:
    state = int(match.match_state)
    if state == PRE_MATCH:
        return c.pack_clock(c.Period.NONE, False, c.NO_CLOCK)
    if state == AUTO:
        period, left = c.Period.AUTO, AUTO_DURATION - float(match.elapsed)
    else:
        period, left = c.Period.TELEOP, float(match.clock)
    seconds = -(-round(max(left, 0.0) * 1000) // 1000)
    return c.pack_clock(period, state != POST_MATCH and bool(match.running), seconds)


class DashFeed:
    """Every `/dash` publisher on a running NT server. ``publish`` once per control tick."""

    def __init__(
        self,
        inst: ntcore.NetworkTableInstance,
        sim: Any,
        *,
        record: str | Path | None = None,
        now: Callable[[], int] = ntcore._now,
        boot: int | None = None,
        driver: Any = None,
        robots_truth: bool = False,
    ) -> None:
        """``driver``: the self-driving of our robot, a ``pwrdrive.fsd.switch.Switch``."""
        self.inst, self.now, self.driver = inst, now, driver
        self.caps = CAPS if driver is None else FSD_CAPS
        if driver is not None and driver.pilot.maps_fuel:
            self.caps |= c.CAP_FUEL
        self.boot = secrets.randbits(31) if boot is None else boot
        self.alliances = [ALLIANCES[name] for name in sim.robot_alliance_names]
        self.us = next(
            (i for i, r in enumerate(sim.config.robots) if r.control == ControlSource.HUMAN), 0
        )
        self.others = [i for i in range(len(self.alliances)) if i != self.us][: c.MAX_ROBOTS]
        self.practice_drive = sim.config.match.practice_drive
        self.sight = (
            RobotSight(sim, self.us, self.others, self.alliances)
            if self.others and not robots_truth
            else None
        )
        self.commands = CommandHandler(self.boot)
        if driver is not None:
            field = Field(round(driver.field.length * 100), round(driver.field.width * 100))
            self.commands = CommandHandler(self.boot, True, field)
            driver.inbox = self._inbox
        self.acks: list[list[int]] = []
        self.last_fsd = c.pack_fsd(c.START_FSD)
        self.last_drive: c.Drive | None = None
        self.path_loop, self.plan_failed = 0, False
        self.refusals = 0
        self.fuel_due, self.fuel_look = 0, None
        self.display, self.match_ran = None, False
        if self.caps & c.CAP_FUEL:
            self.display = FuelDisplay(load_field(sim.config.field_file).raw["hubs"])
        self.stamps: deque[tuple[float, int]] = deque(maxlen=2)  # sim_time and timestamp of a tick
        self.loops = 0
        self.last_tick: tuple[float, np.ndarray] | None = None
        self.last_motion: tuple[float, np.ndarray] | None = None

        self.recorder: Recorder | None = None
        if record is not None:
            run = info(self.boot, int(sim.config.seed), {}, sys.argv[1:])
            self.recorder = Recorder(inst, record, run | {"tool": "pwrdrive.fakerobot"}, now)
            self.recorder.boot(self.boot, now())

        # inst.addSchema would stamp these with ntcore's own clock.
        self.schemas = [
            inst.getRawTopic(f"/.schema/{s.type_string}").publishEx(
                "structschema", {"retained": True}
            )
            for s in c.STRUCTS
        ]
        for publisher, s in zip(self.schemas, c.STRUCTS, strict=True):
            publisher.set(s.schema.encode(), now())
        self.hello = inst.getIntegerArrayTopic(c.HELLO).publish()
        self.state, self.clock = self._raw(c.STATE), self._raw(c.CLOCK)
        self.motion, self.robots = self._raw(c.MOTION), self._raw(c.ROBOTS)
        self.fsd = self._raw(c.FSD)
        self.path = None if driver is None else self._raw(c.PATH)
        self.refusal: ntcore.RawPublisher | None = None
        self.fuel = self._raw(c.FUEL) if self.caps & c.CAP_FUEL else None
        self.ack = inst.getIntegerArrayTopic(c.ACK).publish(
            ntcore.PubSubOptions(keepDuplicates=c.TOPICS[c.ACK].keep_duplicates)
        )
        self.cmd = inst.getStringArrayTopic(c.CMD).subscribe(
            [],
            ntcore.PubSubOptions(sendAll=True, keepDuplicates=True, pollStorage=c.CMD_QUEUE_DEPTH),
        )
        self.hello.set(c.hello(self.boot, self.caps), now())
        self.fsd.set(self.last_fsd, now())

    def _raw(self, name: str) -> ntcore.RawPublisher:
        t = c.TOPICS[name]
        options = ntcore.PubSubOptions(keepDuplicates=t.keep_duplicates)
        return self.inst.getRawTopic(name).publish(t.type_string, options)

    def publish(self, state: Any, human_in_auto: Sequence[bool] = ()) -> None:
        """``human_in_auto``: per robot, whether a person keeps driving it through AUTO."""
        now = self.now()
        drive = drive_state(
            int(state.match.match_state),
            bool(human_in_auto and human_in_auto[self.us]),
            self.practice_drive,
        )
        if self.driver is not None and self.driver.engaged:
            drive = c.Drive.FSD
        self.state.set(c.pack_state(drive, self.alliances[self.us]), now)
        if self.driver is not None:
            self._self_driving(state, now, drive)
        if self.fuel is not None:
            self._fuel_map(state, now)
        self.clock.set(clock_value(state.match), now)

        x, y, yaw = map(float, state.robot_pose[self.us])
        here = (float(state.sim_time), state.robot_pose.copy())
        vx, vy, omega = velocity(state, self.us, self.last_tick)
        moving = math.hypot(vx, vy) > c.MOVING_SPEED or abs(omega) > c.MOVING_SPEED
        if drive != c.Drive.PARKED or moving or (self.loops + 1) % c.IDLE_MOTION_LOOPS == 0:
            twist = velocity(state, self.us, self.last_motion)
            self.motion.set(c.pack_motion(x, y, yaw, *twist, True), now)
            self.last_motion = here
        if self.sight is not None:
            self.sight.step(state)
        if self.loops % c.ROBOTS_LOOPS == 0:
            self.robots.set(c.pack_robots(self._robots(state)), now)
        self.last_tick = here

        if self.driver is None:
            for v in self.cmd.readQueue():
                self.ack.set(self._answer(list(v.value)), now)
        self.loops += 1
        if self.recorder is not None and self.loops % FLUSH_LOOPS == 0:
            self.recorder.flush()

    def _inbox(self) -> list[Command]:
        """The commands for self-driving that came since the last tick. The rest is answered."""
        out = []
        for v in self.cmd.readQueue():
            checked = self.commands.check(list(v.value), (), v.time)
            if isinstance(checked, Command) and checked.name in c.FSD_COMMANDS:
                out.append(checked)
            elif isinstance(checked, Command):
                self.acks.append([checked.nonce, int(c.Ack.NOT_ALLOWED)])
            else:
                self.acks.append([int(x) for x in checked])
        return out

    def _self_driving(self, state: Any, now: int, drive: c.Drive) -> None:
        """What the driver decided this tick. The dashboard pairs a change of ``/dash/state``'s
        drive with the ``/dash/fsd`` value of exactly the same timestamp."""
        value = c.pack_fsd(self.driver.rules.value())
        if value != self.last_fsd:
            self.fsd.set(value, now)
            self.last_fsd = value
        step = self.driver.take_step()
        for ack in (*self.acks, *step.acks):
            self.ack.set(ack, now)
        self.acks = []
        for reason, source in step.refusals if self.caps & c.CAP_REFUSALS else ():
            if self.refusal is None:
                self.refusal = self._raw(c.FSD_REFUSAL)
            self.refusals = (self.refusals + 1) % 256
            self.refusal.set(c.pack_refusal(self.refusals, reason, source), now)
        changed, self.last_drive = drive != self.last_drive, drive
        due = drive in PLANNED and self.loops - self.path_loop >= c.PATH_LOOPS
        if changed or due:
            self.path_loop = self.loops
            self.path.set(c.pack_path(self._plan(state)), now)

    def _fuel_map(self, state: Any, now: int) -> None:
        self.stamps.appendleft((float(state.sim_time), now))
        running = bool(state.match.running)
        begins, self.match_ran = running and not self.match_ran, running
        found = self.driver.pilot.fuel_map()
        look, amount, seen = found or (None, None, None)
        changed, self.fuel_look = look != self.fuel_look, look
        if begins or found is None:
            self.display.forget()
        if found is not None and (changed or begins):
            self.display.look(look, amount, seen)
        stamp = next((t for of, t in self.stamps if of == look), None)
        if not changed or stamp is None or self.loops < self.fuel_due:
            return
        self.fuel.set(c.pack_fuel(*self.display.shown()), stamp)
        self.fuel_due += c.FUEL_LOOPS * (1 + (self.loops - self.fuel_due) // c.FUEL_LOOPS)

    def _plan(self, state: Any) -> Any:
        try:
            points = self.driver.path(state)
        except Exception as exc:  # noqa: BLE001 (the other topics go on)
            if not self.plan_failed:
                print(f"note: no /dash/path, the planner failed ({type(exc).__name__}: {exc})")
            self.plan_failed = True
            return ()
        self.plan_failed = False
        return () if points is None else points

    def _robots(self, state: Any) -> list[c.DetectedRobot]:
        if self.sight is not None:
            return self.sight.estimate()
        return [self._robot(state, i) for i in self.others]

    def _robot(self, state: Any, i: int) -> c.DetectedRobot:
        x, y, yaw = map(float, state.robot_pose[i])
        vx, vy, _ = velocity(state, i, self.last_tick)
        track = 1 + self.others.index(i)
        return c.DetectedRobot(
            track, self.alliances[i], x, y, vx, vy, yaw, sigma=0.0, conf=1.0, age=0.0
        )

    def _answer(self, cmd: list[str]) -> list[int]:
        """Nothing is ever applied. Every ``fsd.*`` command is answered 3, as from any robot
        without the FSD_CMD capability; ``auto.select`` needs no capability and gets 1."""
        checked = self.commands.check(cmd, ())
        if not isinstance(checked, list):
            return [checked.nonce, int(c.Ack.NOT_ALLOWED)]
        return [int(x) for x in checked]

    def close(self) -> None:
        if self.path is not None:
            self.path.set(c.pack_path(()), self.now())
            self.inst.flush()
        if self.recorder is not None:
            self.recorder.close()
            self.recorder = None
        if self.driver is not None:
            self.driver.inbox = tuple
        for handle in (*self.schemas, self.hello, self.state, self.clock, self.motion, self.robots,
                       self.fsd, self.ack, self.cmd, self.path, self.refusal,
                       self.fuel):  # fmt: skip
            if handle is not None:
                handle.close()
