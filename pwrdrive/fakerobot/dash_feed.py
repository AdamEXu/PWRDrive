"""The dashboard's `/dash` topics (dash/1.2) from Sim ``State``.

The wire format, the encoders, each topic's publisher settings and the command checks are the 2D
publisher's own (``pwrdrive.dash_sim.contract`` and ``commands``). Our robot is the first
human-driven one, else robot 0. ``/dash/motion`` is its true pose. ``/dash/robots`` lists the
others as its cameras and tracker make them out (:mod:`.robot_sight`), or with ``robots_truth`` as
they truly are, as the 2D publisher does with ``--perfect-perception``. Velocities
are the change of pose since the previous ``/dash/motion`` value, or since the previous tick for
the true robots, over the simulation time between them. There is no self-driving here, so no
capability bit but ROBOTS is set and ``/dash/fsd`` stays idle.
"""

from __future__ import annotations

import math
import secrets
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import ntcore
import numpy as np

from pwrdrive.config.models import ControlSource
from pwrdrive.core.match import AUTO_DURATION
from pwrdrive.dash_sim import contract as c
from pwrdrive.dash_sim.commands import CommandHandler
from pwrdrive.dash_sim.record import Recorder, info
from pwrdrive.fakerobot.robot_sight import RobotSight

CAPS = c.CAP_ROBOTS
PRE_MATCH, AUTO, TELEOP, POST_MATCH = range(4)  # State.match.match_state
ALLIANCES = {"red": c.Alliance.RED, "blue": c.Alliance.BLUE}


MAX_SPEED, MAX_SPIN = 15.0, 30.0  # m/s, rad/s: a pose that changed faster was teleported


def drive_state(match_state: int, human_in_auto: bool) -> c.Drive:
    if match_state == POST_MATCH:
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
        robots_truth: bool = False,
    ) -> None:
        self.inst, self.now = inst, now
        self.boot = secrets.randbits(31) if boot is None else boot
        self.alliances = [ALLIANCES[name] for name in sim.robot_alliance_names]
        self.us = next(
            (i for i, r in enumerate(sim.config.robots) if r.control == ControlSource.HUMAN), 0
        )
        self.others = [i for i in range(len(self.alliances)) if i != self.us][: c.MAX_ROBOTS]
        self.sight = (
            RobotSight(sim, self.us, self.others, self.alliances)
            if self.others and not robots_truth
            else None
        )
        self.commands = CommandHandler(self.boot)
        self.loops = 0
        self.last_tick: tuple[float, np.ndarray] | None = None
        self.last_motion: tuple[float, np.ndarray] | None = None

        self.recorder: Recorder | None = None
        if record is not None:
            run = info(self.boot, int(sim.config.seed), {}, sys.argv[1:])
            self.recorder = Recorder(inst, record, run | {"tool": "pwrdrive.fakerobot"})
            self.recorder.boot(self.boot, now())

        for s in c.STRUCTS:
            inst.addSchema(s.type_string, "structschema", s.schema)
        self.hello = inst.getIntegerArrayTopic(c.HELLO).publish()
        self.state, self.clock = self._raw(c.STATE), self._raw(c.CLOCK)
        self.motion, self.robots = self._raw(c.MOTION), self._raw(c.ROBOTS)
        self.fsd = self._raw(c.FSD)
        self.ack = inst.getIntegerArrayTopic(c.ACK).publish(
            ntcore.PubSubOptions(keepDuplicates=c.TOPICS[c.ACK].keep_duplicates)
        )
        self.cmd = inst.getStringArrayTopic(c.CMD).subscribe(
            [],
            ntcore.PubSubOptions(sendAll=True, keepDuplicates=True, pollStorage=c.CMD_QUEUE_DEPTH),
        )
        self.hello.set(c.hello(self.boot, CAPS))
        self.fsd.set(c.pack_fsd(c.START_FSD), now())

    def _raw(self, name: str) -> ntcore.RawPublisher:
        t = c.TOPICS[name]
        options = ntcore.PubSubOptions(keepDuplicates=t.keep_duplicates)
        return self.inst.getRawTopic(name).publish(t.type_string, options)

    def publish(self, state: Any, human_in_auto: Sequence[bool] = ()) -> None:
        """``human_in_auto``: per robot, whether a person keeps driving it through AUTO."""
        now = self.now()
        drive = drive_state(
            int(state.match.match_state), bool(human_in_auto and human_in_auto[self.us])
        )
        self.state.set(c.pack_state(drive, self.alliances[self.us]), now)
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

        for v in self.cmd.readQueue():
            self.ack.set(self._answer(list(v.value)), now)
        self.loops += 1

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
        if self.recorder is not None:
            self.recorder.close()
            self.recorder = None
        for handle in (self.hello, self.state, self.clock, self.motion, self.robots, self.fsd,
                       self.ack, self.cmd):  # fmt: skip
            handle.close()
