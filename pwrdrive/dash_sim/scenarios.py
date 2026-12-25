"""Scripted runs for the dashboard: taps, takeovers, refusals and timeouts at set times.

    uv run python -m pwrdrive.dash_sim --scenario tap-goto

A scenario sets the cycle and, at given times, publishes `/dash/cmd` values as a dashboard would
(on the robot's own NT instance, so they are logged and answered like any other), moves the
driver's sticks, parks robots on a target or makes the safety filter give up.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field

import ntcore
import numpy as np

from pwrdrive.learned_driving.geometry import in_passage, push_to_free

from . import contract as c
from .fsd import Stick

NONCE0 = 2_000_000_000


@dataclass
class At:
    t: float
    do: Callable  # (robot) -> None
    label: str = ""


@dataclass
class Scenario:
    name: str
    cycle: str
    steps: list[At]
    about: str = ""
    refuses: bool = False  # `Options.refuses`
    nonce: int = NONCE0
    done: int = 0
    targets: list[tuple[float, float]] = field(default_factory=list)
    publisher: object = None

    def act(self, robot, t: float) -> None:
        while self.done < len(self.steps) and self.steps[self.done].t <= t + 1e-9:
            step = self.steps[self.done]
            self.done += 1
            step.do(self, robot)

    def send(self, robot, *args) -> int:
        if self.publisher is None:
            topic = robot.inst.getStringArrayTopic(c.CMD)
            self.publisher = topic.publish(ntcore.PubSubOptions(sendAll=True))
        self.nonce += 1
        self.publisher.set([str(robot.boot), str(self.nonce), *map(str, args)])
        return self.nonce


DIRECT = 1.2  # most route cost to a spot per metre of straight line


def _through_a_passage(F, x0: float, y0: float, x1: float, y1: float) -> bool:
    for f in np.linspace(0.0, 1.0, 40):
        x, y = x0 + f * (x1 - x0), y0 + f * (y1 - y0)
        if any(in_passage(F, k, x, y) for k in range(len(F.lane))):
            return True
    return False


def _spot(robot, distance: float, avoid=()) -> tuple[float, float]:
    """A point in the open about `distance` from our robot, clear of the other robots, that it
    can drive to about straight and not through a passage, which version 3 drives badly."""
    w = robot.world
    x0, y0, *_ = w.pose()
    others = [(r.x, r.y) for r in w.others()] + list(avoid)
    best, at = math.inf, None
    for i in range(1, 33):
        for j in range(1, 16):
            x, y = i * w.F.length / 33, j * w.F.width / 16
            open_ = push_to_free(w.F, x, y, w.F.route_radius) == (x, y)
            if not open_ or any(math.hypot(x - a, y - b) < 1.5 for a, b in others):
                continue
            if not w.route_ok(x, y) or w.route_cost(x, y) > DIRECT * math.hypot(x - x0, y - y0):
                continue
            if _through_a_passage(w.F, x0, y0, x, y):
                continue
            miss = abs(math.hypot(x - x0, y - y0) - distance)
            if miss < best:
                best, at = miss, (x, y)
    return at


def tap(distance: float, heading: float | None = None):
    def do(s: Scenario, robot) -> None:
        x, y = _spot(robot, distance)
        s.targets.append((x, y))
        args = [c.cm(x), c.cm(y)] + ([] if heading is None else [c.heading_mrad(heading)])
        s.send(robot, c.FSD_GOTO, *args)

    return do


def send(*args):
    return lambda s, robot: s.send(robot, *args)


def send_as(boot_delta: int, nonce: int | None, *args):
    def do(s: Scenario, robot) -> None:
        if s.publisher is None:
            s.send(robot, c.FSD_CLEAR)
        n = s.nonce if nonce is None else nonce
        s.publisher.set([str(robot.boot + boot_delta), str(n), *map(str, args)])

    return do


def stance(offense: int):
    return send(c.FSD_STANCE, offense)


def clear():
    return send(c.FSD_CLEAR)


def stick(value: Stick, seconds: float):
    def do(s: Scenario, robot) -> None:
        robot.sticks.script.append((robot.t, robot.t + seconds, value))

    return do


def engage():
    return lambda s, robot: robot.engage()


def latency(seconds: float):
    def do(s: Scenario, robot) -> None:
        robot.fsd.check_latency_s = seconds

    return do


BLOCKER = 1


def park_on_target():
    def do(s: Scenario, robot) -> None:
        robot.world.park(BLOCKER, *s.targets[-1])

    return do


def park_aside():
    def do(s: Scenario, robot) -> None:
        x, y = _spot(robot, 4.0, avoid=[s.targets[-1]])
        robot.world.park(BLOCKER, x, y)

    return do


def unpark():
    return lambda s, robot: robot.world.unpark(BLOCKER)


def close_route():
    def do(s: Scenario, robot) -> None:
        robot.world.route_closed = True

    return do


def open_route():
    def do(s: Scenario, robot) -> None:
        robot.world.route_closed = False

    return do


def circle(radius: float):
    def do(s: Scenario, robot) -> None:
        robot.world.circle_m = radius

    return do


def give_up():
    def do(s: Scenario, robot) -> None:
        if robot.world.shield is not None:
            robot.world.shield.states["gave_up"] = 1

    return do


def _tap_goto() -> Scenario:
    return Scenario("tap-goto", "REST:600", [
        At(2.0, tap(3.0), "go-to-then-stop from HUMAN: engage check, then REACHED"),
        At(12.0, tap(3.5, heading=math.pi / 2), "with a heading"),
        At(13.0, stance(60), "stance stored and echoed"),
        At(24.0, tap(3.0)),
        At(25.0, clear(), "CLEARED"),
        At(30.0, tap(3.0)),
        At(31.0, stick(Stick(0.0, 0.3), 0.3), "takeover of a go-to-then-stop trip"),
    ], "REST, hands off: taps engage FSD, drive to the target, stop and hand back")  # fmt: skip


def _errand() -> Scenario:
    return Scenario("errand", "FSD:600", [
        At(3.0, tap(3.0), "ERRAND while FSD drives"),
        At(4.0, stance(-100), "destination unchanged"),
        At(14.0, tap(3.0)),
        At(15.5, clear(), "back to FSD's own play"),
        At(18.0, tap(2.5)),
        At(19.0, stick(Stick(0.0, 0.3), 0.5), "takeover by a hold during an errand"),
    ], "FSD engaged by the driver: taps are errands, then FSD plays on")  # fmt: skip


def _takeovers() -> Scenario:
    return Scenario("takeovers", "REST:600", [
        At(1.0, engage(), "engage by the driver's control"),
        At(4.0, stick(Stick(0.0, 0.12), 2.0), "a stick resting below TAKEOVER_DEFLECT: nothing"),
        At(7.0, stick(Stick(0.0, 0.3), 0.06), "a dip that restarts the hold"),
        At(7.08, stick(Stick(0.0, 0.3), 0.06)),
        At(9.0, stick(Stick(0.2, 0.2), 0.3), "takeover by a hold"),
        At(12.0, engage()),
        At(15.0, stick(Stick(0.0, 0.0, 0.7), 0.2), "takeover by a yank"),
        At(18.0, engage()),
        At(21.0, stick(Stick(button=True), 0.1), "takeover by a driving button"),
        At(24.0, engage()),
        At(26.5, stick(Stick(0.12, 0.0), 5.0), "a stick resting at 12% through the hand-back"),
        At(27.0, give_up(), "SAFETY_GAVE_UP; the no-drift latch holds the robot still"),
    ], "engage by the driver's control and every way of taking over")  # fmt: skip


def _refusals() -> Scenario:
    return Scenario("refusals", "PARKED:3,REST:600", [
        At(1.0, send(c.FSD_GOTO, 1240, 305, 1571), "PARKED: 1"),
        At(1.2, send(c.FSD_GOTO, 4000, 305), "outside the field: 2"),
        At(1.4, send(c.FSD_STANCE, 101), "stance out of range: 2"),
        At(1.6, send(c.FSD_STANCE, 40), "a stance set before the match: 0, and kept"),
        At(4.0, send(c.FSD_GOTO, "12.40", "3.05"), "not integers: 2"),
        At(4.98, stick(Stick(0.4, 0.0), 0.06)),
        At(5.0, tap(3.0), "stick at 40%: 1"),
        At(6.9, close_route()),
        At(7.0, send(c.FSD_GOTO, 462, 403), "no route to anywhere: 6"),
        At(8.0, open_route()),
        At(9.0, latency(0.4)),
        At(9.0, tap(3.0), "no first plan within ENGAGE_CHECK_S: 6"),
        At(10.0, latency(0.0)),
        At(11.0, tap(3.0)),
        At(11.04, stick(Stick(0.0, 0.3), 0.2), "the takeover input during the check: 1"),
        At(13.0, tap(3.0)),
        At(13.02, tap(3.0), "a newer tap during the check: the first is answered 1"),
        At(14.5, clear(), "CLEARED"),
        At(17.0, tap(3.0)),
        At(17.02, clear(), "clear during the check: 1, then 0"),
        At(19.0, send(c.FSD_CLEAR, "x"), "bad arguments: 2"),
        At(19.2, send_as(1, None, c.FSD_CLEAR), "wrong boot_id: 4"),
        At(19.4, send_as(0, None, c.FSD_CLEAR), "a nonce seen before: 1"),
        At(19.6, send("fsd.warp"), "unknown: 3"),
    ], "every refusal of section 11.4, ack 6 included", refuses=True)  # fmt: skip


def _no_route() -> Scenario:
    return Scenario("no-route", "REST:600", [
        At(2.0, tap(3.0)),
        At(3.0, close_route(), "no route to the target: UNREACHABLE, hold"),
        At(4.0, open_route(), "a route for 0.3 s"),
        At(4.3, close_route(), "the timer kept running: NO_ROUTE 2 s after 3.0"),
        At(6.0, open_route()),
        At(9.0, tap(2.5)),
        At(10.0, close_route()),
        At(11.0, open_route(), "a route for 0.8 s resets the timer"),
        At(11.8, close_route(), "NO_ROUTE 2 s after 11.8"),
        At(15.0, open_route()),
    ], "UNREACHABLE and the NO_ROUTE timer, with a route that flickers")  # fmt: skip


def _covered() -> Scenario:
    return Scenario("covered", "REST:600", [
        At(2.0, tap(4.0)),
        At(2.5, park_on_target(), "a robot stands on the target: ours waits beside it"),
        At(5.0, unpark(), "the target clears: REACHED"),
        At(11.0, tap(3.0)),
        At(11.5, park_on_target(), "covered for longer: ours waits on"),
        At(18.0, unpark(), "REACHED"),
    ], "a target another robot stands on")  # fmt: skip


def _settle() -> Scenario:
    return Scenario("settle-timeout", "REST:600", [
        At(1.0, circle(0.08), "the robot circles its target instead of stopping"),
        At(2.0, tap(3.0), "NO_ROUTE GOTO_SETTLE_S after first coming within ARRIVE_POS_M"),
        At(15.0, circle(0.0)),
        At(16.0, tap(3.0), "settles: REACHED"),
    ], "the go-to-then-stop settle timeout", refuses=True)  # fmt: skip


def _gave_up() -> Scenario:
    return Scenario("safety-gave-up", "FSD:600", [
        At(3.0, stance(60)),
        At(6.0, give_up(), "SAFETY_GAVE_UP, stance kept"),
    ], "the safety filter stops and releases FSD")  # fmt: skip


def _auto() -> Scenario:
    return Scenario("auto", "AUTO:20,REST:600", [],
                    "the auto drives without the filter; contact is predicted in AUTO")  # fmt: skip


SCENARIOS = {
    s().name: s
    for s in (_tap_goto, _errand, _takeovers, _refusals, _no_route, _covered, _settle, _gave_up,
              _auto)
}


def scenario(name: str) -> Scenario:
    return SCENARIOS[name]()
