"""Self-driving in the window: who has the robot, what turns it on and off, what is drawn.

Engaging, trips, stance and end reasons are the 2D simulator's own calculator
(`pwrdrive.dash_sim.fsd`), so `/dash/fsd` says here what it says there. The owner's rule replaces
its engage check: an engage is refused only while the robot is disabled, runs its AUTO routine or
has tipped over."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import ntcore
import numpy as np

from pwrdrive.control.flightstick import FlightstickSource
from pwrdrive.control.source import ControlSource
from pwrdrive.control.trigger import Trigger
from pwrdrive.core.sim import WRIST_CMD_TOP, Controls, Sim
from pwrdrive.dash_sim import contract as c
from pwrdrive.dash_sim.commands import Command
from pwrdrive.dash_sim.contract import Ack, Drive, Ended, Source, Trip
from pwrdrive.dash_sim.fsd import FsdController, Inputs, Step, Stick, Target, asked_for
from pwrdrive.dash_sim.stick import TrimState, TrimWheel
from pwrdrive.fakerobot.dash_feed import PRE_MATCH, drive_state

from .crest import Crest
from .field_map import FieldMap
from .lookahead import room_beside, room_for, way_in
from .pilot import DOCK, IN_THE_WAY, STANDS, Pilot
from .rig import apply
from .self_driver import SelfDriver

GHOST_TICKS = 15  # between plans while a person drives
WAIT_M = 1.5  # m between centres at which ours waits for it: clear of it however both are turned
TURN_ROOM = 0.03  # m round the robot, intake out, with which it can stand at a heading
COVERED_M = 0.95  # m between centres: another robot stands on the point
STANDING_MPS = 1.0
NO_WAY_TICKS = 50
WHY = {
    Ended.DRIVER_TAKEOVER: "you are driving",
    Ended.GAVE_UP: "the robot has tipped over",
    Ended.NO_ROUTE: "no way to the point",
    Ended.REACHED: "it is at the point",
    Ended.DISABLED: "the robot is disabled",
    Ended.CLEARED: "the dashboard cleared the trip",
}


class Rules(FsdController):
    """`FsdController` with the owner's rule: an engage in HUMAN always starts at once."""

    def _engage_control(self, inp: Inputs, out: Step) -> None:
        if self._drive(inp) not in (Drive.HUMAN, Drive.FSD):
            out.refusals.append((Ack.NOT_ALLOWED, Source.OWN_CONTROL))
            return
        super()._engage_control(inp, out)

    def _apply(self, cmd: Command, inp: Inputs, out: Step) -> int | None:
        if cmd.name not in (c.FSD_GOTO, c.FSD_ENGAGE) or self.engaged:
            return super()._apply(cmd, inp, out)
        if inp.base != Drive.HUMAN or not inp.inputs_ok or inp.cancel_pressed:
            out.refusals.append((Ack.NOT_ALLOWED, Source.CMD))
            return Ack.NOT_ALLOWED
        if cmd.name == c.FSD_ENGAGE:
            return super()._apply(cmd, inp, out)
        if self._held(inp, out) or self._late(cmd, inp, out):
            return Ack.NOT_ALLOWED
        self._begin(cmd, inp)
        asked = asked_for(cmd)
        self._engage(Trip.GOTO_THEN_STOP, asked, self._fitted(asked), Source.CMD, out)
        return Ack.APPLIED

    def settle(self, base: Drive) -> Ended | None:
        """The tick's step may have ended the match or begun AUTO. What is published with it is of
        after the step, so an end this brings about belongs to the same tick."""
        out = Step()
        if self.engaged and base != Drive.HUMAN:
            self._end(Ended.DISABLED, out)
        drive = Drive.FSD if self.engaged else base
        if drive == Drive.PARKED and self.drive != drive:
            self.offense = 0
        if drive != Drive.HUMAN and self.shown is not None and not self.engaged:
            self.shown = None
        self.drive = drive
        return out.ended


class Routes:
    """What the calculator asks of the planner."""

    def __init__(self, field: FieldMap, robot: int):
        self.field, self.robot = field, robot
        self.state = None
        self._held_off: Target | None = None
        self._no_way = 0  # ticks at rest close to the goal without a way in

    def _here(self) -> tuple[float, float]:
        x, y = self.state.robot_pose[self.robot, :2]
        return float(x), float(y)

    def _turns(self, x: float, y: float, yaw: float | None) -> bool:
        return yaw is None or room_for(self.field.near, x, y, yaw) > TURN_ROOM

    def adjust(self, x: float, y: float, yaw: float | None) -> tuple[float, float]:
        self._held_off, self._no_way = None, 0
        spot = self.field.make_room(x, y, self._here())
        return spot if self._turns(*spot, yaw) else self.field.make_room(x, y, self._here(), True)

    def route_ok(self, target: Target) -> bool:
        at = target.x, target.y
        return self.field.can_get_to(at, self._here()) and self._turns(*at, target.yaw)

    def _standing(self) -> np.ndarray:
        """The poses of the other robots that do not move."""
        still = np.hypot(*self.state.robot_vel[:, :2].T) < STANDING_MPS
        still[self.robot] = False
        return self.state.robot_pose[still].astype(float)

    def _stopped(self) -> bool:
        return bool(np.hypot(*self.state.robot_vel[self.robot, :2]) < STANDS)

    def covered(self, target: Target) -> bool:
        """Also where one that stands close by leaves no room, or once it has kept ours from
        docking, until it is gone."""
        others, to = self._standing(), np.array((target.x, target.y))
        gap = np.hypot(*(others[:, :2] - to).T)
        if (gap < COVERED_M).any():
            return True
        beside = others[gap < IN_THE_WAY]
        if len(beside) and not room_beside(beside, target.x, target.y, target.yaw):
            return True
        close, to = beside[:, :2] - self._here(), to - self._here()
        if len(close) and np.hypot(*to) < DOCK:
            pose = self.state.robot_pose[self.robot].astype(float)
            to_goal = self._stopped() and way_in(others, pose, (target.x, target.y), target.yaw)
            self._no_way = self._no_way + 1 if to_goal is None else 0
            if self._no_way >= NO_WAY_TICKS:
                self._held_off = target
        elif not len(close) and self._held_off == target:
            self._held_off = None
        return self._held_off == target

    def beside(self, target: Target) -> tuple[float, float]:
        return self.field.nearest_room(target.x, target.y, self._here(), True,
                                       self._standing()[:, :2], WAIT_M)  # fmt: skip

    def engage_check(self, target, trip) -> str:
        return ""


MakePilot = Callable[[Sim, FieldMap, int], SelfDriver]


def hand_written(sim: Sim, field: FieldMap, robot: int) -> Pilot:
    return Pilot(sim.config, field, robot)


class Switch:
    """The T key, the flightstick's trim wheel (two presses on, one off, a roll for the stance)
    and the dashboard's commands. Driving by hand takes over by the 2D simulator's rule.

    `make_pilot` makes what drives while self-driving is on."""

    def __init__(self, sim: Sim, robot: int, make_pilot: MakePilot = hand_written):
        self.sim, self.robot = sim, robot
        self.field = FieldMap(sim.model)
        self.pilot = make_pilot(sim, self.field, robot)
        self.crest = Crest(sim.config, self.field)
        self.routes = Routes(self.field, robot)
        self.rules = Rules(self.routes, check_driver=False, refuses=False)
        self.wheel = TrimState(TrimWheel())
        self.trigger = Trigger(sim.config, robot)
        self.inbox: Callable[[], Sequence[Command]] = tuple
        self.step = Step()
        self.asked = self.interrupted = False
        self.wanted = False  # engaged when the simulator was reset: again from the match's start
        self.called_off = False  # the driver's, of `wanted`: a cancel in the next `apply`
        self.human_in_auto = not sim.config.match.strict_auto_lockout
        self.said: list[str] = []
        self._ghosted: int | None = None  # the tick of the last plan made while a person drives

    @property
    def engaged(self) -> bool:
        return self.rules.engaged

    def base(self, state) -> Drive:
        """Who drives while self-driving does not."""
        practice = self.sim.config.match.practice_drive
        return drive_state(int(state.match.match_state), self.human_in_auto, practice)

    def warm_up(self, state) -> None:
        """Compile and load what drives before the match, not at the first engage."""
        self.pilot.warm_up(state)
        self.routes.state = state
        corner = Target(*self.routes.adjust(0.0, 0.0, 0.8), 0.8)
        self.routes.route_ok(corner)
        self.routes.beside(corner)
        others = np.ones((1, 5))
        room_beside(others[:, :3], 0.0, 0.0, None)
        way_in(others, (0.0, 0.0, 0.0), (0.1, 0.1), None)
        way_in(others[:, :3], (0.0, 0.0, 0.0), (0.1, 0.1), None)

    def toggle(self) -> None:
        """Takes effect in the next `apply`."""
        if self.wanted:
            self._call_off()
        else:
            self.asked = not self.asked

    def _call_off(self) -> None:
        self.wanted, self.called_off = False, True

    def reset(self) -> None:
        """The simulator was reset: the plan is of a robot that is no longer there."""
        if not self.engaged:
            self.pilot.disengage()
        self.wanted = self.engaged and self.sim.config.match.practice_drive
        self.interrupted = self.engaged
        self.trigger.reset()
        self.pilot.reset()

    def _stick(self, controls: Controls, source: ControlSource) -> Stick:
        if isinstance(source, FlightstickSource) and not source.on_fallback:
            s = source.raw()
            return Stick(s.x, s.y, s.r)
        # Keys and pads have had their own deadband: any command from them is the driver driving.
        return Stick(*(float(v) for v in np.sign(controls.chassis[self.robot])))

    def _trim(self, source: ControlSource, base: Drive):
        if not isinstance(source, FlightstickSource):
            return self.wheel.step((), 0, None)
        if base == Drive.AUTO:
            source.poll()  # nobody else does, and presses would wait there for TELEOP
        presses = source.presses()
        if self.wanted and any(t is not None for t in presses):
            self._call_off()
        return self.wheel.step(presses, source.notches(), self.rules.started_by)

    def apply(self, controls: Controls, state, source: ControlSource) -> None:
        """Call each tick with the controls the hand-driven sources gave."""
        base = Drive.PARKED if self.interrupted else self.base(state)
        trim, rules = self._trim(source, base), self.rules
        again = self.wanted and base == Drive.HUMAN and int(state.match.match_state) != PRE_MATCH
        engage = trim.engage or again or (self.asked and not rules.engaged)
        cancel = trim.cancel or self.called_off or (self.asked and rules.engaged)
        rules.waiting = self.wanted
        self.wanted = self.wanted and not (again or engage)
        tipped = self.pilot.tipped(state)
        self.routes.state = state
        x, y, yaw = (float(v) for v in state.robot_pose[self.robot])
        vx, vy, omega = (float(v) for v in state.robot_vel[self.robot, [0, 1, 5]])
        inputs = Inputs(
            t=rules.loop * c.LOOP_S + c.LOOP_S,
            base=base,
            stick=self._stick(controls, source),
            pose=(x, y, yaw, vx, vy, omega),
            inputs_ok=rules.engaged or not tipped,
            model_ok=not tipped,
            engage_pressed=engage,
            cancel_pressed=cancel,
            stance_nudge=trim.stance,
            nt_now=ntcore._now(),
        )
        self.asked = self.interrupted = self.called_off = False
        commands = self.inbox()
        self.step = rules.step(inputs, commands)
        self.wanted = self.wanted and not self.step.cancelled
        held = (rules.hands_on or inputs.stick.active) and (self.step.engaged or not rules.engaged)
        goal = any(cmd.name == c.FSD_GOTO for cmd in commands)
        self._tell(base, tipped, cancel, held, goal)
        self._follow_rules(state)
        apply(self.pilot, controls, state)
        self._leave_crest(controls, state)
        self.trigger.apply(controls, state, base, self.pilot.engaged)
        if not rules.engaged:
            controls.chassis[self.robot] *= rules.mask
        self.pilot.commanded(controls, state)

    def _leave_crest(self, controls: Controls, state) -> None:
        """A robot at rest on a crest hangs there whatever its pilot commands, except this."""
        i = self.robot
        if not self.pilot.engaged:
            self.crest.reset()
            return
        x, y, yaw = (float(v) for v in state.robot_pose[i])
        vx, vy = (float(v) for v in state.robot_vel[i, :2])
        if self.crest.hangs(x, y, yaw, math.hypot(vx, vy)):
            controls.chassis[i] = *self.crest.way_off(x, y), 0.0
            controls.wrist_cmd[i] = WRIST_CMD_TOP

    def settle(self, state) -> None:
        """Call after the simulator's step, before anything is published of it."""
        ended = self.rules.settle(self.base(state))
        if ended is not None:
            self.pilot.disengage(WHY[ended])
            self.said.append(f"self-driving OFF: {WHY[ended]}")
        self.pilot.settle(state)

    def take_step(self) -> Step:
        """What the rules answered and refused since the last call."""
        out, self.step = self.step, Step()
        return out

    def _tell(self, base: Drive, tipped: bool, cancel: bool, held: bool, goal: bool) -> None:
        """`held`: the commands of this tick found the robot in the driver's hands. `goal`: one
        of them was a goal."""
        if self.step.ended is not None:
            why = ("you switched it off" if cancel
                   else "the dashboard switched it off" if self.step.cancelled
                   else WHY[self.step.ended])  # fmt: skip
            self.said.append(f"self-driving OFF: {why}")
        if self.step.refusals and not cancel:
            if base == Drive.HUMAN and not tipped:
                why = ("you are driving, centre the stick first" if held
                       else "the dashboard switched it off" if self.step.cancelled
                       else "it was sent before you took over or cancelled" if goal
                       else "the dashboard's command came too late")  # fmt: skip
                self.said.append(f"{'goal' if goal else 'self-driving'} refused: {why}")
            else:
                why = "the robot has tipped over" if tipped and base == Drive.HUMAN else (
                    "AUTO runs its own routine" if base == Drive.AUTO else "the robot is disabled"
                )  # fmt: skip
                self.said.append(f"self-driving refused: {why}")
        if self.step.engaged and self.rules.engaged:
            self.said.append("self-driving ON")

    def _follow_rules(self, state) -> None:
        r, p = self.rules, self.pilot
        if not r.engaged:
            if p.engaged:
                p.disengage()
            return
        if self.step.engaged or not p.engaged:
            p.engage(state)
            self.crest.reset()
        if r.target is None:
            if p.point is not None:
                p.own_play()
        elif p.point is None or p.point.xy != (r.target.x, r.target.y) or p.heading != r.target.yaw:
            p.go_to(r.target.x, r.target.y, r.target.yaw)

    def path(self, state) -> np.ndarray | None:
        """The plan as `/dash/path` has it, None while there is none. While a person drives it is
        the one self-driving would start on if engaged now."""
        if self.engaged:
            self._ghosted = None
        elif self.base(state) != Drive.HUMAN or self.pilot.tipped(state):
            self._ghosted = None
            self.pilot.disengage()
        elif self._ghosted is None or not 0 <= state.tick - self._ghosted < GHOST_TICKS:
            self._ghosted = int(state.tick)
            self.pilot.preview(state)
        else:
            self.pilot.refresh(state)
        if self.pilot.path is None:
            return None
        return self.pilot.ahead(state, c.PATH_POINTS, c.PATH_STEP_S)

    def overlay(self, state) -> dict:
        """The fields of `HudOverlayState` that show it."""
        n = self.rules.offense
        side = "offense" if n > 0 else "defense" if n < 0 else "neutral"
        out = {"fsd_stance": f"STANCE {n:+d} {side}: changes nothing in this build"}
        return out | self.pilot.overlay(state) if self.engaged else out
