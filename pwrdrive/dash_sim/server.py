"""The simulated robot on NetworkTables 4: an NT4 server publishing `/dash/*` from `SimWorld`."""

from __future__ import annotations

import logging
import math
import secrets
import tempfile
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from enum import StrEnum
from pathlib import Path

import ntcore
import numpy as np

from . import contract as c
from .commands import Command, CommandHandler, Field
from .contract import Drive, Ended, Safety
from .fsd import CENTRED, DEADBAND, FsdController, Inputs, Stick, Target
from .paths import rms_disagreement
from .perception import Tracker
from .stick import LiveStick, Trim, deadband
from .strategy import Strategy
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
DEFAULT_AUTOS = ("Left", "Middle", "Right")
SUMMARY_S = 30.0
ENGAGE_RETRY_S = 0.5
REACT_S = 1.5  # after a hand-back it did not start, our driver waits this long before driving
PUSHES = {
    "fast": Stick(0.0, 0.6, 0.0),  # past TAKEOVER_FAST_DEFLECT: takeover in that loop
    "hold": Stick(0.0, 0.3, 0.0),  # past TAKEOVER_DEFLECT: takeover after TAKEOVER_HOLD_S
    "button": Stick(button=True),
}
REST = Stick(0.03, -0.02, 0.01)


class Intent(StrEnum):
    """What our driver wants in a stretch of the cycle. PARKED: disabled. AUTO: the autonomous
    period. HUMAN: driving. REST: enabled, hands off the sticks. FSD: engaged with the
    driver's own control, retried while the engage check refuses."""

    PARKED = "PARKED"
    HUMAN = "HUMAN"
    REST = "REST"
    FSD = "FSD"
    AUTO = "AUTO"


BASE = {
    Intent.PARKED: Drive.PARKED,
    Intent.AUTO: Drive.AUTO,
    Intent.HUMAN: Drive.HUMAN,
    Intent.REST: Drive.HUMAN,
    Intent.FSD: Drive.HUMAN,
}
WORLD_MODE = {Drive.PARKED: Mode.PARKED, Drive.AUTO: Mode.AUTO, Drive.HUMAN: Mode.HUMAN,
              Drive.FSD: Mode.FSD}  # fmt: skip


def parse_cycle(text: str) -> list[tuple[Intent, float]]:
    """ "HUMAN:20,FSD:40" -> [(HUMAN, 20.0), (FSD, 40.0)], repeated for ever."""
    out = []
    for part in text.split(","):
        name, _, seconds = part.partition(":")
        out.append((Intent(name.strip().upper()), float(seconds)))
    if not out or any(s <= 0 for _, s in out):
        raise ValueError(f"bad cycle {text!r}")
    return out


def mode_at(cycle: Sequence[tuple[Intent, float]], t: float) -> Intent:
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
    cycle: list[tuple[Intent, float]] = field(
        default_factory=lambda: [(Intent.HUMAN, 20.0), (Intent.FSD, 40.0)]
    )
    fsd_caps: bool = True
    alliance: c.Alliance = c.Alliance.BLUE
    autos: tuple[str, ...] = DEFAULT_AUTOS
    faults: frozenset[str] = frozenset()
    teleop_clock_s: float = 0.0  # a practice countdown of this length while enabled; 0 = none
    measured: str = ""
    perfect_perception: bool = False
    takeover: str = "fast"  # how our driver takes FSD back when a stretch of FSD ends: PUSHES
    rest: Stick = REST
    seed: int = 0
    refuses: bool = False  # refuse and give up as section 11.4 has it, for a dashboard to show
    check_driver_engage: bool = False  # the engage check before the driver's own control


class DashPublisher:
    """All `/dash` publishers and the command subscriber on one NT instance."""

    def __init__(self, inst: ntcore.NetworkTableInstance, autos: Sequence[str]):
        self.inst = inst
        for s in c.STRUCTS:
            inst.addSchema(s.type_string, "structschema", s.schema)

        raw = self._raw
        self.hello = inst.getIntegerArrayTopic(c.HELLO).publish()
        self.state, self.clock = raw(c.STATE), raw(c.CLOCK)
        self.motion, self.path = raw(c.MOTION), raw(c.PATH)
        self.meta, self.robots, self.fsd = raw(c.PATH_META), raw(c.ROBOTS), raw(c.FSD)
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
        self.refusal = None
        self.refusal_seq = 0

    def refuse(self, reason: int, source: int, now: int) -> None:
        """The topic is published with a boot's first refusal, not before."""
        if self.refusal is None:
            self.refusal = self._raw(c.FSD_REFUSAL)
        self.refusal_seq = (self.refusal_seq + 1) % 256
        self.refusal.set(c.pack_refusal(self.refusal_seq, reason, source), now)

    def forget_refusals(self) -> None:
        if self.refusal is not None:
            self.refusal.close()
        self.refusal, self.refusal_seq = None, 0

    def _raw(self, name: str):
        t = c.TOPICS[name]
        opts = ntcore.PubSubOptions(keepDuplicates=t.keep_duplicates)
        return self.inst.getRawTopic(name).publish(t.type_string, opts)

    def say_hello(self, boot: int, caps: int, major: int = c.CORE_MAJOR) -> None:
        value = c.hello(boot, caps)
        value[0] = major
        self.hello.set(value)

    def close(self) -> None:
        for p in (self.hello, self.state, self.clock, self.motion, self.path, self.meta,
                  self.robots, self.fsd, self.auto_options, self.auto_selected, self.ack,
                  self.cmd):  # fmt: skip
            p.close()
        self.forget_refusals()


class Planner:
    """What the FSD controller asks of the world."""

    def __init__(self, world: SimWorld):
        self.world = world

    def adjust(self, x: float, y: float, yaw: float | None) -> tuple[float, float]:
        return self.world.adjust(x, y, yaw)

    def route_ok(self, target: Target) -> bool:
        return self.world.route_ok(target.x, target.y, target.yaw)

    def covered(self, target: Target) -> bool:
        return self.world.covered(target.x, target.y)

    def beside(self, target: Target) -> tuple[float, float]:
        return self.world.beside(target.x, target.y, target.yaw)

    def engage_check(self, target: Target | None, trip) -> str:
        goal = None if target is None else (target.x, target.y, target.yaw)
        return self.world.engage_check(goal, dock=target is not None)


class Sticks:
    """Our driver's controller: the human-like driver's commands while driving, the sticks at
    rest while hands are off, a push to take FSD back, or a scenario's script."""

    def __init__(self, rest: Stick, push: Stick):
        self.rest, self.push = rest, push
        self.pushing = False
        self.hands_off_until = -math.inf
        self.script: list[tuple[float, float, Stick]] = []

    def scripted(self, t: float) -> Stick | None:
        for t0, t1, s in self.script:
            if t0 <= t < t1:
                return s
        return None


class SimRobot:
    """One `loop()` per 20 ms: read the sticks and commands, decide who drives, step the world,
    publish."""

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
        on_strategy: Callable[[int, str], None] | None = None,
        scenario=None,
        stick: LiveStick | None = None,
        on_stick: Callable[[int, str], None] | None = None,
    ):
        """`on_others(nt_time_us, robots)` is called every loop with the other robots as they
        truly are. `now` is the NT clock in µs. `on_intervention(nt_time_us, name)` hears every
        change of what the safety filter does in FSD: an `Intervention` name, or GAVE_UP when
        it hands the robot back to our human. `on_raw_path(nt_time_us, points)` gets the
        learned driver's plan without the filter with every /dash/path and its timestamp, empty
        with an empty path. `on_strategy(nt_time_us, json)` gets the strategist's decision
        (`strategy.Strategy`) at every evaluation while enabled. `scenario`
        (`scenarios.Scenario`) acts at set times. `stick`: our driver is a person on a real
        stick, who drives in HUMAN, engages FSD's own play with a double press of the trim
        wheel, takes FSD back with the stick or one press of the wheel, and rolls the wheel to set
        the stance; without the FSD cap the stick only drives.
        `on_stick(nt_time_us, text)` hears each double press, cancelling press and refused
        engage."""
        if not options.fsd_caps and any(m == Intent.FSD for m, _ in options.cycle):
            raise ValueError("FSD is sent only by a robot whose caps declare it")
        if stick is not None and (scenario is not None or any(
                m in (Intent.REST, Intent.FSD) for m, _ in options.cycle)):  # fmt: skip
            raise ValueError("a real stick takes PARKED, AUTO and HUMAN only and no scenario")
        self.live, self.on_stick = stick, on_stick
        self.world, self.o, self.inst = world, options, inst
        world.live = stick is not None
        self.on_others, self.now = on_others, now
        self.on_intervention, self.on_raw_path = on_intervention, on_raw_path
        self.on_strategy = on_strategy
        self.strategy = Strategy(world, options.seed)
        self.stance: tuple[str, int | None] | None = None
        self.intervention = "NONE"
        self.boot = boot_id() if boot is None else boot
        self.caps = c.CAPS_ALL if options.fsd_caps else c.CAP_ROBOTS | c.CAP_PATH_META
        F = world.F
        self.field = Field(round(F.length * 100), round(F.width * 100))
        self.commands = CommandHandler(self.boot, bool(self.caps & c.CAP_FSD_CMD), self.field)
        self.pub = DashPublisher(inst, options.autos)
        self.major = 2 if "wrong-major" in options.faults else c.CORE_MAJOR
        self.pub.say_hello(self.boot, self.caps, self.major)
        refuses = options.refuses or (scenario is not None and scenario.refuses)
        self.fsd = FsdController(Planner(world), check_driver=options.check_driver_engage,
                                 refuses=refuses)  # fmt: skip
        self.pub.fsd.set(c.pack_fsd(c.START_FSD), now())
        self.tracker = Tracker(F, seed=options.seed, perfect=options.perfect_perception)
        self.listed: dict[int, int] = {}
        self.sticks = Sticks(options.rest, PUSHES[options.takeover])
        self.scenario = scenario
        self.selected = ""
        self.loops = 0
        self.drive: c.Drive | None = None
        self.intent: Intent | None = None
        self.released = False
        self.engage_at = math.inf
        self.engage_now = False
        self.sent: Target | None = None  # the target the world's trip is to
        self.last_path: int | None = None
        self.last_points: np.ndarray | None = None
        self.safety = Safety.NONE
        self.clock_loops: int | None = None
        self.next_summary = SUMMARY_S
        self.paths = 0
        self.contacts = 0
        self.history: list[tuple[float, str]] = []
        log.info("boot_id %d, caps %d, game %s", self.boot, self.caps, world.game.name)

    @property
    def t(self) -> float:
        return round(self.loops * c.LOOP_S, 6)

    def _faulty(self, name: str, every: float, length: float) -> bool:
        return name in self.o.faults and self.t % every < length

    def engage(self) -> None:
        """Our driver presses the engage control in the next loop."""
        self.engage_now = True

    def loop(self) -> None:
        now, t = self.now(), self.t
        if self.scenario is not None:
            self.scenario.act(self, t)
        intent = mode_at(self.o.cycle, t)
        if intent != self.intent:
            self._new_stretch(intent, t)
        acks, fsd_cmds = self._read_commands()
        yields = self.live is None and intent == Intent.HUMAN and not self.fsd.refuses
        if yields and any(self._lets_go(cmd) for cmd in fsd_cmds):
            # Unlike a person on a stick, the simulated driver lets go for the dashboard.
            self.sticks.hands_off_until = t + c.ENGAGE_CHECK_S
            fsd_cmds = [replace(cmd, sent=ntcore._now()) if self._lets_go(cmd) else cmd
                        for cmd in fsd_cmds]  # fmt: skip
        stick = self._stick(t, intent) if self.live is None else self.live()
        trim = Trim()
        if self.live is not None and self.caps & c.CAP_FSD:
            trim = self.live.trim(self.fsd.started_by)
        pressed = self.engage_now or (
            intent == Intent.FSD
            and not self.released
            and not self.fsd.engaged
            and t >= self.engage_at - 1e-9
        )
        if pressed and not self.engage_now:
            self.engage_at = t + ENGAGE_RETRY_S
        self.engage_now = False
        w = self.world
        planner_up = not self._faulty("planner-stops", 15.0, 3.0)
        inp = Inputs(
            t=t,
            base=BASE[intent],
            stick=stick,
            pose=w.pose(),
            inputs_ok=planner_up,
            safety_gave_up=w.mode == Mode.FSD and w.safety_gave_up,
            engage_pressed=pressed,
            planner_cycle=planner_up and (self.loops % c.PATH_LOOPS == 0),
            engage_checked=trim.engage,
            cancel_pressed=trim.cancel,
            stance_nudge=trim.stance,
            # Not `now`, a deadline that falls behind the clock of `Command.sent` in late loops.
            nt_now=ntcore._now(),
        )
        before = self.fsd.drive
        step = self.fsd.step(inp, fsd_cmds)
        acks += step.acks
        self._after(step, t, intent)
        if self.live is not None:
            self._trimmed(now, t, trim, step)
        self._apply_to_world(intent, stick)
        event = w.step()
        if event is not None:
            self._report(event)
        self._safety(now, step.ended)
        self.drive = self.fsd.drive
        changed = self.drive != before
        if self.drive in (Drive.HUMAN, Drive.FSD):
            self.clock_loops = 0 if self.clock_loops is None else self.clock_loops + 1
        self.tracker.step(t, w.pose()[:2], w.others())
        self._strategy(now, t)
        self.loops += 1
        if "boot-id-change" in self.o.faults and self.loops % round(30 / c.LOOP_S) == 0:
            self.boot = boot_id()
            self.commands = CommandHandler(self.boot, self.commands.fsd_cmd, self.field)
            self.pub.say_hello(self.boot, self.caps, self.major)
            self.pub.forget_refusals()
            log.info("fault: new boot_id %d", self.boot)
        for ack in acks:
            self.pub.ack.set(ack, now)
        if self.caps & c.CAP_REFUSALS:
            for reason, source in step.refusals:
                self.pub.refuse(reason, source, now)
        if self._faulty("heartbeat-stop", 30.0, 5.0):
            return
        self._publish(now, t, changed)
        if self.on_others is not None:
            self.on_others(now, w.others())
        if self.t >= self.next_summary:
            self.next_summary += SUMMARY_S
            self._summary()

    def _lets_go(self, cmd: Command) -> bool:
        if cmd.name == c.FSD_ENGAGE:
            return not self.fsd.stale(cmd.sent, ntcore._now())
        return cmd.name == c.FSD_GOTO

    def _new_stretch(self, intent: Intent, t: float) -> None:
        if self.intent is not None:
            log.info("t=%.2f s: %s -> %s", t, self.intent, intent)
        if self.live is None and self.fsd.engaged and intent in (Intent.HUMAN, Intent.REST):
            self.sticks.pushing = True
        self.intent, self.released = intent, False
        self.engage_at = t if intent == Intent.FSD else math.inf

    def _stick(self, t: float, intent: Intent) -> Stick:
        s = self.sticks
        scripted = s.scripted(t)
        if scripted is not None:
            return scripted
        if s.pushing:
            return s.push
        hands_on = intent == Intent.HUMAN and not self.fsd.engaged and t >= s.hands_off_until
        if hands_on and self.world.mode == Mode.HUMAN:
            w, K = self.world.w, self.world.K
            top = float(w["max_speed"][0])
            return Stick(float(w["prev"][0, 0]) / top, float(w["prev"][0, 1]) / top,
                         float(w["prev"][0, 2]) / K.max_omega)  # fmt: skip
        return s.rest if intent != Intent.PARKED else CENTRED

    def _read_commands(self) -> tuple[list[list[int]], list[Command]]:
        acks, fsd_cmds = [], []
        for v in self.pub.cmd.readQueue():
            cmd = list(v.value)
            checked = self.commands.check(cmd, self.o.autos, v.time)
            if isinstance(checked, Command) and checked.name == c.AUTO_SELECT:
                drive = self.fsd.drive if self.drive is not None else None
                if drive == Drive.PARKED:
                    self.selected = checked.args[0]
                    checked = [checked.nonce, c.Ack.APPLIED]
                else:
                    checked = [checked.nonce, c.Ack.NOT_ALLOWED]
            if isinstance(checked, Command):
                fsd_cmds.append(checked)
                log.info("cmd %s", cmd)
            else:
                acks.append([int(x) for x in checked])
                log.info("cmd %s -> ack %s", cmd, checked)
        return acks, fsd_cmds

    def _after(self, step, t: float, intent: Intent) -> None:
        for nonce, result in step.acks:
            log.info("t=%.2f s: ack [%d, %d]%s", t, nonce, result,
                     f" ({self.fsd.why})" if result == c.Ack.ENGAGE_REFUSED else "")  # fmt: skip
        if step.engaged:
            log.info("t=%.2f s: FSD engaged, %s", t, self.fsd.value())
            self.history.append((t, "engaged"))
        if step.ended is not None:
            log.info("t=%.2f s: FSD ended %s", t, step.ended.name)
            self.history.append((t, step.ended.name))
            self.released = True
            if step.ended not in (Ended.DRIVER_TAKEOVER, Ended.DISABLED):
                self.sticks.hands_off_until = t + REACT_S
        if step.takeover or not self.fsd.engaged:
            self.sticks.pushing = False

    def _trimmed(self, now: int, t: float, trim: Trim, step) -> None:
        if trim.stance:
            log.info("t=%.2f s: trim wheel: stance %+d, now %d", t, trim.stance, self.fsd.offense)
        said = ["double press: engage own play"] if trim.engage else []
        if trim.cancel:
            said.append("press: cancel")
        if step.refused is not None:
            code, why = step.refused
            said.append(f"engage refused, ack {int(code)} if it had one: {why}")
        for text in said:
            log.info("t=%.2f s: trim wheel: %s", t, text)
            if self.on_stick is not None:
                self.on_stick(now, text)

    def _apply_to_world(self, intent: Intent, stick: Stick) -> None:
        w, f = self.world, self.fsd
        mode = WORLD_MODE.get(f.drive, Mode.PARKED)
        if mode != w.mode:
            w.set_mode(mode)
        if mode == Mode.FSD:
            if f.target is None:
                w.own_play()
            else:
                if w.trip is None or f.target != self.sent:
                    w.trip_to(f.target.x, f.target.y, f.target.yaw)
                    self.sent = f.target
            w.hold = f.hold
        mask = np.zeros(6)
        if mode == Mode.HUMAN and self.live is not None:
            top = float(w.w["max_speed"][0])
            for k, (v, scale) in enumerate(((stick.x, top), (stick.y, top),
                                            (stick.r, w.K.max_omega))):  # fmt: skip
                if f.mask[k]:
                    mask[3 + k] = deadband(v, self.live.deadband) * scale
        elif mode == Mode.HUMAN:
            hands_on = (intent == Intent.HUMAN and self.t >= self.sticks.hands_off_until
                        and self.sticks.scripted(self.t) is None)  # fmt: skip
            if hands_on:
                mask[:3] = f.mask
            else:
                stick = self.sticks.scripted(self.t) or self.sticks.rest
                top = float(w.w["max_speed"][0])
                scale = (top, top, w.K.max_omega)
                for k, v in enumerate((stick.x, stick.y, stick.r)):
                    if f.mask[k] and abs(v) > DEADBAND:
                        mask[3 + k] = v * scale[k]
        w.mask = mask

    def _publish(self, now: int, t: float, changed: bool) -> None:
        p, w = self.pub, self.world
        drive = int(self.drive)
        if self._faulty("drive-0", 20.0, 3.0):
            drive = 0
        elif self._faulty("drive-99", 20.0, 3.0):
            drive = 99
        p.state.set(c.pack_state(drive, int(self.o.alliance)), now)
        p.fsd.set(c.pack_fsd(self.fsd.value()), now)
        p.clock.set(self._clock(), now)
        enabled = self.drive in (c.Drive.HUMAN, c.Drive.FSD, c.Drive.AUTO)
        x, y, yaw, vx, vy, omega = w.pose()
        moving = math.hypot(vx, vy) > c.MOVING_SPEED or abs(omega) > c.MOVING_SPEED
        if enabled or moving or self.loops % c.IDLE_MOTION_LOOPS == 0:
            value = c.pack_motion(x, y, yaw, vx, vy, omega, True)
            if "wrong-struct-size" in self.o.faults:
                value = value[:-1]
            p.motion.set(value, now * 1000 if "timestamps-x1000" in self.o.faults else now)
        p.auto_selected.set(self.selected)
        if round(t / c.LOOP_S) % c.ROBOTS_LOOPS == 0:
            robots, self.listed = self.tracker.estimate(t)
            p.robots.set(c.pack_robots(robots), now)
        self._path(now, changed)

    def _path(self, now: int, changed: bool) -> None:
        if "no-path" in self.o.faults:
            return
        w = self.world
        if w.mode == Mode.FSD:
            self.safety = max(self.safety, Safety(int(w.intervention)))
        planner = self.drive in (Drive.FSD, Drive.AUTO) or (
            self.drive == Drive.HUMAN and self.caps & c.CAP_FSD
        )
        planner = planner and not self._faulty("planner-stops", 15.0, 3.0)
        stamp = now - 1_000_000 if "stale-path" in self.o.faults else now
        if not planner:
            if self.last_path is not None:
                self._send_path(stamp, b"", c.PathMeta(safety=self.safety), np.zeros((0, 2)))
            self.last_path, self.last_points = None, None
            return
        due = self.last_path is None or self.loops - self.last_path >= c.PATH_LOOPS
        if not (due or changed):
            return
        shift = None if self.last_path is None else (self.loops - self.last_path) * c.LOOP_S
        self.last_path = self.loops
        points = w.predict()
        pred = w.last
        self.paths += 1
        self.contacts += w.predicted_contact
        if self.drive == Drive.HUMAN:
            self.safety = max(self.safety, Safety(int(pred.first_kind)))
        elif self.drive == Drive.AUTO:
            self.safety = Safety.NONE
        disagree = None
        if self.last_points is not None and len(self.last_points):
            disagree = rms_disagreement(self.last_points, points, shift, w.every * 0.02)
        self.last_points = points
        k = pred.contact
        meta = c.PathMeta(safety=self.safety, disagree=disagree)
        if k is not None:
            track = self.listed.get(k.robot, c.NO_TRACK) if k.robot else c.NO_TRACK
            meta = c.PathMeta(k.x, k.y, k.kind, self.safety, track, k.t, disagree)
        raw = None
        if self.on_raw_path is not None:
            raw = points if w.mode == Mode.AUTO else w.predict(filtered=False)
        self._send_path(stamp, c.pack_path(points), meta, raw)

    def _send_path(self, stamp: int, path: bytes, meta: c.PathMeta, raw: np.ndarray | None) -> None:
        self.pub.path.set(path, stamp)
        self.pub.meta.set(c.pack_meta(meta), stamp)
        self.safety = Safety.NONE
        if self.on_raw_path is not None:
            self.on_raw_path(stamp, raw)

    def _strategy(self, now: int, t: float) -> None:
        drive = self.fsd.drive
        if drive not in (Drive.HUMAN, Drive.FSD, Drive.AUTO):
            return
        names = {robot: f"track {track}" for robot, track in self.listed.items()}
        errand = self.fsd.engaged and self.fsd.target is not None
        decision = self.strategy.step(
            self.fsd.offense, errand, drive == Drive.AUTO, self._left(), names
        )
        if decision is None:
            return
        stance = decision["mode"], decision["mark"]
        if stance != self.stance:
            self.stance = stance
            log.info("t=%.2f s: strategist: %s", t, decision["reason"])
        if self.on_strategy is not None:
            self.on_strategy(now, Strategy.wire(decision))

    def _left(self) -> float | None:
        """Seconds left on the practice clock, or None without one."""
        if self.o.teleop_clock_s <= 0 or self.clock_loops is None:
            return None
        length = round(self.o.teleop_clock_s / c.LOOP_S)
        return (length - self.clock_loops % length) * c.LOOP_S

    def _safety(self, now: int, ended: Ended | None) -> None:
        w = self.world
        name = w.intervention.name if w.mode == Mode.FSD else "NONE"
        if ended == Ended.SAFETY_GAVE_UP:
            name = GAVE_UP
            log.warning("t=%.2f s: the safety filter found nothing safe; FSD released", self.t)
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
        if self.live is not None:
            log.info(self.live.summary())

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
