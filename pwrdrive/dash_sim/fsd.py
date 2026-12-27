"""FSD engagement, trips, stance and end reasons (dash/1.2 sections 5.1, 9.5, 9.6 and 11.4), as a
pure calculator: driver input, commands and what the planner says go in once per loop, and out
come who drives, the `/dash/fsd` value, the acks, the engages refused and what the drivetrain
should do.

The order within a loop is section 9.5 robot rule 5's: the takeover rule, then queued commands,
then trip progress. When two ends fall in one loop the reason reported is the first in
`contract.ENDED_PRIORITY`.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import Protocol

from . import contract as c
from .commands import Command
from .contract import Ack, Drive, Ended, FsdValue, Source, Status, Trip

HOLD_LOOPS = round(c.TAKEOVER_HOLD_S / c.LOOP_S)
DEADBAND = 0.08  # our driving deadband, raw deflection
WAIT_WITHIN_M = 3.0  # of the goal: farther off, a robot on it may be gone by the time ours comes
UNCOVERED_S = 1.0  # that nobody has stood on the goal before the robot waiting beside it goes
EPS = 1e-9


@dataclass(frozen=True, slots=True)
class Stick:
    """Raw deflections after calibration, -1 to 1, and whether a driving button is held."""

    x: float = 0.0
    y: float = 0.0
    r: float = 0.0
    button: bool = False

    @property
    def deflection(self) -> float:
        return max(math.hypot(self.x, self.y), abs(self.r))

    @property
    def active(self) -> bool:
        """The takeover input of section 11.4 rule 3: the driver is driving."""
        return self.deflection > c.TAKEOVER_DEFLECT or self.button

    @property
    def centred(self) -> bool:
        return max(abs(self.x), abs(self.y), abs(self.r)) <= DEADBAND and not self.button


CENTRED = Stick()


class TakeoverRule:
    """Section 5.1: a hold above TAKEOVER_DEFLECT or of a driving button, a deflection reaching
    TAKEOVER_FAST_DEFLECT, or a press of a driving button."""

    def __init__(self):
        self.above = 0
        self.held = False

    def reset(self) -> None:
        self.above = 0

    def step(self, s: Stick) -> bool:
        pressed = s.button and not self.held
        self.held = s.button
        self.above = self.above + 1 if s.active else 0
        return pressed or s.deflection >= c.TAKEOVER_FAST_DEFLECT or self.above >= HOLD_LOOPS


class Latch:
    """The no-drift latch of section 5.1: after a hand-back the driver did not start, each axis
    is held at zero until it returns inside the deadband or the takeover rule passes."""

    def __init__(self):
        self.held = [False, False, False]

    def set(self) -> None:
        self.held = [True, True, True]

    def clear(self) -> None:
        self.held = [False, False, False]

    def step(self, s: Stick, deliberate: bool) -> tuple[bool, bool, bool]:
        """Which axes (x, y, r) the drivetrain obeys this loop."""
        if deliberate:
            self.clear()
        for k, v in enumerate((s.x, s.y, s.r)):
            if abs(v) <= DEADBAND:
                self.held[k] = False
        return tuple(not h for h in self.held)


@dataclass(frozen=True, slots=True)
class Target:
    x: float  # m
    y: float
    yaw: float | None  # rad; None: the robot picks

    def wire(self) -> tuple[int, int, int]:
        return c.cm(self.x), c.cm(self.y), c.heading_mrad(self.yaw)


def asked_for(cmd: Command) -> Target:
    """The target of an `fsd.goto`."""
    yaw = cmd.args[2] / 1000.0 if len(cmd.args) == 3 else None
    return Target(cmd.args[0] / 100.0, cmd.args[1] / 100.0, yaw)


class Planner(Protocol):
    def adjust(self, x: float, y: float, yaw: float | None) -> tuple[float, float]:
        """The spot nearest to a point that the robot can get to and stand on."""

    def route_ok(self, target: Target) -> bool:
        """Whether there is a route to the target right now."""

    def covered(self, target: Target) -> bool:
        """Whether another robot stands on the target, so that ours can only wait nearby."""

    def beside(self, target: Target) -> tuple[float, float]:
        """The spot nearest to a covered target where ours can wait."""

    def engage_check(self, target: Target | None, trip: Trip) -> str:
        """The section 11.4 engage check on the first plan; "" passes, else why it fails."""


@dataclass(frozen=True, slots=True)
class Inputs:
    t: float  # s
    base: Drive  # the drive state if FSD is not engaged: HUMAN in enabled teleop
    stick: Stick = CENTRED
    pose: tuple[float, float, float, float, float, float] = (0.0,) * 6  # x y yaw vx vy omega
    inputs_ok: bool = True  # localized, perception and planner running
    safety_gave_up: bool = False
    model_ok: bool = True
    engage_pressed: bool = False  # the driver's own engage control, this loop
    planner_cycle: bool = True  # the planner makes a plan this loop
    engage_checked: bool = False  # the driver's own engage control, behind fsd.goto's checks
    cancel_pressed: bool = False  # the driver's own cancel control: a takeover
    stance_nudge: int = 0  # stance points the driver adds
    nt_now: int = 0  # NT server time once the driver's controls were read, us

    @property
    def driving(self) -> bool:
        """The driver has the robot, whatever a command of the same loop asks."""
        return self.stick.active or self.cancel_pressed


@dataclass(frozen=True, slots=True)
class Shown:
    trip: Trip
    target: Target
    until: float


@dataclass
class Pending:
    nonce: int | None  # None: the driver's own engage control, which has no ack
    asked: Target | None  # None: own play
    target: Target | None
    read_at: float
    read_loop: int

    @property
    def source(self) -> Source:
        return Source.OWN_CONTROL if self.nonce is None else Source.CMD


@dataclass
class Step:
    """What one loop decided."""

    acks: list[list[int]] = field(default_factory=list)
    ended: Ended | None = None
    engaged: bool = False  # engaged this loop
    takeover: bool = False
    refused: tuple[Ack, str] | None = None  # the driver's own checked engage, what an ack would say
    refusals: list[tuple[Ack, Source]] = field(default_factory=list)  # for /dash/fsd/refusal
    cancelled: bool = False  # by an `fsd.cancel`


class FsdController:
    def __init__(self, planner: Planner, check_latency_s: float = 0.0, check_driver: bool = True,
                 refuses: bool = True):  # fmt: skip
        """`check_driver`: run the engage check before the driver's own engage control too.
        `refuses`: refuse to engage, and end a trip that does not settle, whenever section 11.4
        lets the robot. Without it an engage is refused only while the robot is not in HUMAN or
        FSD's inputs are missing, and a trip arrives as the robot stands once it is at rest on the
        target and turns no further."""
        self.refuses = refuses
        self.planner = planner
        self.check_latency_s = check_latency_s
        self.check_driver = check_driver
        self.rule = TakeoverRule()
        self.latch = Latch()
        self.mask = (True, True, True)
        self.hands_on = False  # since a takeover or cancel the stick has not been centred
        self.firing = False  # the takeover rule's last answer
        self.driven_at = -1  # NT time of the last loop with `hands_on` while FSD was off, us
        self.closed_at = -1  # and of the last one that ended with nothing for an engage to start
        self.on_at = -1  # and of the last one that ended with FSD on
        self.read_at = -1  # and of the last one
        self.began_at = -1  # an `fsd.cancel` sent up to then is from before FSD as started now
        self.stopped_at = -1  # when the newest `fsd.cancel` was sent
        self.waiting = False  # FSD is off, but comes on again by itself unless it is cancelled
        self.engaged = False
        self.trip = Trip.NONE
        self.asked: Target | None = None  # as the dashboard sent it
        self.goal: Target | None = None  # the nearest the robot can get to that
        self.target: Target | None = None  # where it drives now: the goal, or a place to wait
        self.status = Status.NONE
        self.ended = Ended.NONE
        self.offense = 0
        self.shown: Shown | None = None
        self.pending: Pending | None = None
        self.engaged_by: Source | None = None
        self.no_route_since: float | None = None
        self.driving_since: float | None = None
        self.settle_since: float | None = None
        self.uncovered_since: float | None = None
        self.applied_loop = -1
        self.loop = -1
        self.t = 0.0
        self.drive: Drive = Drive.PARKED
        self.why = ""

    @property
    def hold(self) -> bool:
        return self.engaged and self.status == Status.UNREACHABLE

    @property
    def started_by(self) -> Source | None:
        """Who asked for the engage check pending or, without one, for FSD as engaged now."""
        if self.pending is not None:
            return self.pending.source
        return self.engaged_by if self.engaged else None

    def value(self) -> FsdValue:
        if self.shown is not None:
            x, y, h = self.shown.target.wire()
            return FsdValue(Status.ARRIVED, self.shown.trip, self.offense, x, y, h, self.ended)
        if self.engaged and self.target is not None:
            x, y, h = self.target.wire()
            return FsdValue(self.status, self.trip, self.offense, x, y, h, self.ended)
        status = Status.DRIVING if self.engaged else Status.NONE
        return FsdValue(status, Trip.NONE, self.offense, ended=self.ended)

    def step(self, inp: Inputs, commands: Sequence[Command] = ()) -> Step:
        self.loop += 1
        self.t = inp.t
        out = Step()
        before = self.drive
        if inp.nt_now < self.read_at:  # the clock went back: any `fsd.cancel` counts
            self.read_at = self.began_at = self.stopped_at = -1
        fired = self.rule.step(inp.stick)
        grabbed, self.firing = fired and not self.firing, fired
        if fired or inp.cancel_pressed:
            self.hands_on = True
        elif inp.stick.centred:
            self.hands_on = False
        if self.engaged and inp.base != Drive.HUMAN:
            self._end(Ended.DISABLED, out)
        if self.engaged and (fired or inp.cancel_pressed):
            self._end(Ended.DRIVER_TAKEOVER, out)
            out.takeover = True
        if self.engaged and not inp.inputs_ok:
            self._end(Ended.INPUT_LOST, out)
        if self.engaged and inp.safety_gave_up:
            self._end(Ended.SAFETY_GAVE_UP, out)
        if self.hands_on and not self.engaged:
            self.driven_at = inp.nt_now
        driven = grabbed or self._driven(inp)
        if self.pending is not None and (self._drive(inp) != Drive.HUMAN or driven):
            self.why = "the driver is driving" if driven else "not HUMAN"
            self._answer_pending(Ack.NOT_ALLOWED, out)
        for cmd in commands:
            result = self._apply(cmd, inp, out)
            if result is not None:
                out.acks.append([cmd.nonce, int(result)])
        if inp.stance_nudge and self._drive(inp) not in (Drive.TEST, Drive.FAULT, Drive.ESTOP):
            self.offense = max(-c.OFFENSE_MAX, min(c.OFFENSE_MAX, self.offense + inp.stance_nudge))
        if inp.engage_pressed:
            self._engage_control(inp, out)
        if inp.engage_checked:
            self._engage_checked(inp, out)
        if self.pending is not None:
            self._check_pending(inp, out)
        if self.engaged:
            self._progress(inp, out)
        if self.shown is not None and inp.t >= self.shown.until - EPS:
            self.shown = None
        self.drive = self._drive(inp)
        if inp.base != Drive.HUMAN or not inp.inputs_ok:
            self.closed_at = inp.nt_now
        if self.engaged:
            self.on_at = inp.nt_now
        self.read_at = inp.nt_now
        self.stopped_at = min(self.stopped_at, inp.nt_now)
        if self.drive != before:
            if self.drive == Drive.PARKED:
                self.offense = 0
            goto = self.shown is not None and self.shown.trip == Trip.GOTO_THEN_STOP
            if goto and self.drive != Drive.HUMAN:
                self.shown = None
        if self.engaged:
            self.mask = (True, True, True)
        else:
            self.mask = self.latch.step(inp.stick, fired and not out.takeover)
        return out

    def _drive(self, inp: Inputs) -> Drive:
        return Drive.FSD if self.engaged else inp.base

    def _driven(self, inp: Inputs) -> bool:
        """Whether an engage is refused because of what the driver does."""
        return inp.driving if self.refuses else inp.cancel_pressed

    def _held(self, inp: Inputs, out: Step) -> bool:
        """Whether a command finds the robot in the driver's hands. It is then refused."""
        if not (self.hands_on or inp.stick.active):
            return False
        out.refusals.append((Ack.NOT_ALLOWED, Source.CMD))
        return True

    def stale(self, sent: int, now: int) -> bool:
        """Whether an `fsd.engage` is too old to act on, whatever the driver did since: it would
        start the robot long after the tap, or was sent while it could not start anything."""
        return sent <= max(self.closed_at, self.on_at) or now - sent > c.ENGAGE_MAX_AGE_S * 1e6

    def _late(self, cmd: Command, inp: Inputs, out: Step) -> bool:
        """Whether a command is from before the driver last had the robot or the dashboard last
        cancelled. It is then refused."""
        stale = cmd.name == c.FSD_ENGAGE and self.stale(cmd.sent, inp.nt_now)
        if cmd.sent > max(self.driven_at, self.stopped_at) and not stale:
            return False
        out.refusals.append((Ack.NOT_ALLOWED, Source.CMD))
        return True

    def _begin(self, cmd: Command, inp: Inputs) -> None:
        ahead = cmd.sent > inp.nt_now
        self.began_at = self.read_at if ahead else cmd.sent - 1

    def _begin_own(self) -> bool:
        """False if an `fsd.cancel` of this loop may be newer than the driver's engage."""
        began = self.began_at if self.waiting else self.read_at
        if self.stopped_at > began:
            self.why = "fsd.cancel"
            return False
        self.began_at = began
        return True

    def _cancel(self, cmd: Command, inp: Inputs, out: Step) -> Ack:
        """What the driver's own cancel control does, as of when the command was sent."""
        self.stopped_at = max(self.stopped_at, cmd.sent)
        if not (self.engaged or self.pending is not None or self.waiting):
            return Ack.APPLIED
        if cmd.sent <= self.began_at:
            return Ack.NOT_ALLOWED
        out.cancelled = True
        if self.pending is not None:
            self.why = "fsd.cancel"
            self._answer_pending(Ack.NOT_ALLOWED, out)
        if self.engaged:
            self._end(Ended.DRIVER_TAKEOVER, out)
            out.takeover = True
        self.on_at = min(self.on_at, cmd.sent)
        if not inp.stick.centred:
            self.hands_on, self.driven_at = True, inp.nt_now
        return Ack.APPLIED

    def _fitted(self, asked: Target) -> Target:
        x, y = self.planner.adjust(asked.x, asked.y, asked.yaw)
        return replace(asked, x=x, y=y)

    def _head_for(self, asked: Target | None, goal: Target | None) -> None:
        self.asked, self.goal, self.target = asked, goal, goal
        self.uncovered_since = None

    def _wait_or_go(self, inp: Inputs) -> None:
        """Wait beside the goal for as long as another robot stands on it."""
        if self.planner.covered(self.goal):
            self.uncovered_since = None
            off = math.dist(inp.pose[:2], (self.goal.x, self.goal.y))
            if (off < WAIT_WITHIN_M if self.target == self.goal
                    else self.planner.covered(self.target)):  # fmt: skip
                x, y = self.planner.beside(self.goal)
                self.target = replace(self.goal, x=x, y=y)
        elif self.target != self.goal:
            if self.uncovered_since is None:
                self.uncovered_since = inp.t
            if inp.t - self.uncovered_since >= UNCOVERED_S - EPS:
                self.target = self.goal

    def _engage(self, trip: Trip, asked: Target | None, target: Target | None, by: Source,
                out: Step) -> None:  # fmt: skip
        self.engaged, self.trip, self.engaged_by = True, trip, by
        self._head_for(asked, target)
        self.status, self.ended, self.shown = Status.DRIVING, Ended.NONE, None
        self.no_route_since = self.driving_since = self.settle_since = None
        self.applied_loop = self.loop
        if by == Source.OWN_CONTROL:
            self.rule.reset()
        self.latch.clear()
        out.engaged = True

    def _engage_own(self, out: Step, by: Source = Source.OWN_CONTROL) -> None:
        self._engage(Trip.NONE, None, None, by, out)

    def _end(self, reason: Ended, out: Step) -> None:
        reached = self.target if reason == Ended.REACHED else None
        self.engaged, self.ended = False, reason
        self.trip, self.status = Trip.NONE, Status.NONE
        self._head_for(None, None)
        self.no_route_since = self.driving_since = self.settle_since = None
        self.shown = None
        if reached is not None:
            self.shown = Shown(Trip.GOTO_THEN_STOP, reached, self.t + c.ARRIVED_S)
        if reason not in (Ended.DRIVER_TAKEOVER, Ended.DISABLED):
            self.latch.set()
        self.rule.reset()
        out.ended = reason

    def _answer_pending(self, result: int, out: Step) -> None:
        if self.pending.nonce is None:
            if result != Ack.APPLIED:
                out.refused = (Ack(result), self.why)
        else:
            out.acks.append([self.pending.nonce, int(result)])
        self.pending = None

    def _apply(self, cmd: Command, inp: Inputs, out: Step) -> int | None:
        """The result, or None while an engage check decides it."""
        drive = self._drive(inp)
        if cmd.name == c.FSD_STANCE:
            if drive in (Drive.TEST, Drive.FAULT, Drive.ESTOP):
                return Ack.NOT_ALLOWED
            self.offense = cmd.args[0]
            return Ack.APPLIED
        if cmd.name == c.FSD_CLEAR:
            if self.pending is not None:
                self.why = "fsd.clear"
                self._answer_pending(Ack.NOT_ALLOWED, out)
            self._clear(inp, out)
            return Ack.APPLIED
        if cmd.name == c.FSD_CANCEL:
            return self._cancel(cmd, inp, out)
        if cmd.name not in (c.FSD_GOTO, c.FSD_ENGAGE):
            raise ValueError(f"{cmd.name} is not an FSD command")
        if cmd.name == c.FSD_ENGAGE and self.engaged:
            return Ack.APPLIED
        if drive not in (Drive.FSD, Drive.HUMAN):
            return Ack.NOT_ALLOWED
        if drive == Drive.HUMAN and (not inp.inputs_ok or self._driven(inp)):
            out.refusals.append((Ack.NOT_ALLOWED, Source.CMD))
            return Ack.NOT_ALLOWED
        if drive == Drive.HUMAN and self._held(inp, out):
            if self.pending is not None and self.pending.source == Source.CMD:
                self.why = f"a newer {cmd.name}"
                self._answer_pending(Ack.NOT_ALLOWED, out)
            return Ack.NOT_ALLOWED
        if self._late(cmd, inp, out):
            return Ack.NOT_ALLOWED
        if drive == Drive.HUMAN:
            self._begin(cmd, inp)
        if cmd.name == c.FSD_ENGAGE:
            return self._start_own(cmd.nonce, inp, out)
        asked = asked_for(cmd)
        target = self._fitted(asked)
        if drive == Drive.HUMAN:
            if self.pending is not None:
                self.why = "a newer fsd.goto"
                self._answer_pending(Ack.NOT_ALLOWED, out)
            self.pending = Pending(cmd.nonce, asked, target, inp.t, self.loop)
            return None
        self.trip = Trip.GOTO_THEN_STOP if self.trip == Trip.GOTO_THEN_STOP else Trip.ERRAND
        self._head_for(asked, target)
        self.shown = None
        self.status = Status.DRIVING if self.planner.route_ok(target) else Status.UNREACHABLE
        self.no_route_since = inp.t if self.status == Status.UNREACHABLE else None
        self.driving_since = self.settle_since = None
        self.applied_loop = self.loop
        return Ack.APPLIED

    def _clear(self, inp: Inputs, out: Step) -> None:
        if self.engaged and self.trip == Trip.ERRAND:
            self.trip, self.status = Trip.NONE, Status.DRIVING
            self._head_for(None, None)
            self.no_route_since = self.driving_since = self.settle_since = None
        elif self.engaged and self.trip == Trip.GOTO_THEN_STOP:
            self._end(Ended.CLEARED, out)
        elif self.shown is not None:
            self.shown = None

    def _engage_control(self, inp: Inputs, out: Step) -> None:
        if self.engaged:
            if self.trip == Trip.GOTO_THEN_STOP:
                self.trip = Trip.ERRAND
            return
        if self._drive(inp) != Drive.HUMAN:
            return
        if not inp.inputs_ok or not self._begin_own():
            out.refusals.append((Ack.NOT_ALLOWED, Source.OWN_CONTROL))
            return
        self.why = self.planner.engage_check(None, Trip.NONE) if self.check_driver else ""
        if self.why:
            out.refusals.append((Ack.ENGAGE_REFUSED, Source.OWN_CONTROL))
            return
        if self.pending is not None:
            self._answer_pending(Ack.NOT_ALLOWED, out)
        self._engage_own(out)

    def _engage_checked(self, inp: Inputs, out: Step) -> None:
        """The driver's own engage control behind the checks of `fsd.goto` from HUMAN, into own
        play. What an ack would say goes in `Step.refused` instead."""
        if self.engaged:
            return
        if self._drive(inp) != Drive.HUMAN or not inp.inputs_ok or self._driven(inp):
            self.why = ("not HUMAN" if self._drive(inp) != Drive.HUMAN
                        else "FSD's inputs are missing" if not inp.inputs_ok
                        else "the driver is driving")  # fmt: skip
            out.refused = (Ack.NOT_ALLOWED, self.why)
            if self._drive(inp) == Drive.HUMAN:
                out.refusals.append((Ack.NOT_ALLOWED, Source.OWN_CONTROL))
            return
        if not self._begin_own():
            out.refused = (Ack.NOT_ALLOWED, self.why)
            out.refusals.append((Ack.NOT_ALLOWED, Source.OWN_CONTROL))
            return
        self._start_own(None, inp, out)

    def _start_own(self, nonce: int | None, inp: Inputs, out: Step) -> int | None:
        """Own play from HUMAN: at once, or None while an engage check decides it."""
        if self.pending is not None:
            self.why = "the driver's own engage control" if nonce is None else "a newer fsd.engage"
            self._answer_pending(Ack.NOT_ALLOWED, out)
        if self.refuses or self.check_driver:
            self.pending = Pending(nonce, None, None, inp.t, self.loop)
            return None
        self._engage_own(out, Source.OWN_CONTROL if nonce is None else Source.CMD)
        return Ack.APPLIED

    def _check_pending(self, inp: Inputs, out: Step) -> None:
        p = self.pending
        own = p.asked is None
        held = p.source == Source.CMD and inp.stick.active
        ready = inp.planner_cycle and self.loop > p.read_loop and not held
        if ready and inp.t - p.read_at >= self.check_latency_s - EPS:
            if own:
                self.why = self.planner.engage_check(None, Trip.NONE)
            else:
                check = self.refuses
                self.why = self.planner.engage_check(p.target, Trip.GOTO_THEN_STOP) if check else ""
            if self.why:
                self._refuse_pending(out)
                return
            self._answer_pending(Ack.APPLIED, out)
            if own:
                self._engage_own(out, p.source)
            else:
                self._engage(Trip.GOTO_THEN_STOP, p.asked, p.target, p.source, out)
        elif inp.t - p.read_at >= c.ENGAGE_CHECK_S - EPS:
            self.why = "no plan within ENGAGE_CHECK_S"
            self._refuse_pending(out)

    def _refuse_pending(self, out: Step) -> None:
        out.refusals.append((Ack.ENGAGE_REFUSED, self.pending.source))
        self._answer_pending(Ack.ENGAGE_REFUSED, out)

    def _route(self, inp: Inputs) -> tuple[Status, float | None, float | None]:
        """This loop's status and NO_ROUTE timer, without changing anything."""
        status = Status.DRIVING if self.planner.route_ok(self.goal) else Status.UNREACHABLE
        since, driving = self.no_route_since, self.driving_since
        if status == Status.UNREACHABLE:
            since = inp.t if since is None else since
            driving = None
        elif since is not None:
            driving = inp.t if driving is None else driving
            if inp.t - driving >= c.NO_ROUTE_RESET_S - EPS:
                since = driving = None
        return status, since, driving

    def _arrival(self, inp: Inputs) -> tuple[bool, float]:
        x, y, yaw, vx, vy, omega = inp.pose
        d = math.hypot(x - self.target.x, y - self.target.y)
        on_it = ok = d <= c.ARRIVE_POS_M + EPS
        still = math.hypot(vx, vy) <= c.STOP_SPEED_MPS and abs(omega) <= c.STOP_OMEGA_RADPS
        if self.target.yaw is not None:
            ok = ok and abs(math.remainder(yaw - self.target.yaw, math.tau)) <= c.ARRIVE_HEADING_RAD
        if self.trip == Trip.GOTO_THEN_STOP:
            ok = ok and still
        if self.refuses:
            return ok, d
        if ok or not (on_it and still):
            self.settle_since = None
        elif self.settle_since is None:
            self.settle_since = inp.t
        elif inp.t - self.settle_since >= c.GOTO_SETTLE_S - EPS:
            self.target = replace(self.target, yaw=math.remainder(yaw, math.tau))
            ok = True
        return ok, d

    def _progress(self, inp: Inputs, out: Step) -> None:
        if self.trip != Trip.NONE and self.loop != self.applied_loop:
            route = self._route(inp)
            if route[0] == Status.UNREACHABLE and (goal := self._fitted(self.asked)) != self.goal:
                self._head_for(self.asked, goal)
                route = self._route(inp)
            self.status, self.no_route_since, self.driving_since = route
            if self.status == Status.UNREACHABLE and (
                inp.t - self.no_route_since >= c.NO_ROUTE_S - EPS
            ):
                self._end(Ended.NO_ROUTE, out)
                return
            self._wait_or_go(inp)
            if self.target != self.goal:
                self.settle_since = None
                if not inp.model_ok:
                    self._end(Ended.GAVE_UP, out)
                return
            arrived, d = self._arrival(inp)
            if self.trip == Trip.GOTO_THEN_STOP and self.refuses:
                if self.settle_since is None and d <= c.ARRIVE_POS_M + EPS:
                    self.settle_since = inp.t
                late = self.settle_since is not None and (
                    inp.t - self.settle_since >= c.GOTO_SETTLE_S - EPS
                )
                if late and not arrived:
                    self._end(Ended.NO_ROUTE, out)
                    return
            if not inp.model_ok:
                self._end(Ended.GAVE_UP, out)
                return
            if arrived and self.trip == Trip.GOTO_THEN_STOP:
                self._end(Ended.REACHED, out)
            elif arrived:
                self.shown = Shown(Trip.ERRAND, self.target, inp.t + c.ARRIVED_S)
                self.trip, self.status = Trip.NONE, Status.DRIVING
                self._head_for(None, None)
                self.no_route_since = self.driving_since = None
            return
        if not inp.model_ok:
            self._end(Ended.GAVE_UP, out)
