"""Self-driving in the window: who has the robot, what turns it on and off, what is drawn."""

from __future__ import annotations

import math

from pwrdrive.control.flightstick import FlightstickSource
from pwrdrive.control.source import ControlSource
from pwrdrive.core.sim import Controls, Sim
from pwrdrive.dash_sim.contract import Source
from pwrdrive.dash_sim.fsd import Stick, TakeoverRule
from pwrdrive.dash_sim.stick import TrimState, TrimWheel

from .field_map import FieldMap
from .pilot import Pilot
from .rig import apply, fire_at_once


class Switch:
    """The T key and the flightstick's trim wheel (two presses on, one off) toggle self-driving;
    driving by hand takes over by the rule the 2D simulator had."""

    def __init__(self, sim: Sim, robot: int, session: bool = False):
        """`session`: a `--fsd` run, in which robots not driving themselves fire at once."""
        self.sim, self.robot, self.session = sim, robot, session
        self.pilot: Pilot | None = None
        self.rule = TakeoverRule()
        self.wheel = TrimState(TrimWheel())
        self.wanted = False
        self.said: list[str] = []

    @property
    def engaged(self) -> bool:
        return self.pilot is not None and self.pilot.engaged

    def toggle(self, state) -> None:
        if self.engaged or self.wanted:
            self.off("off")
        else:
            self.on(state)

    def on(self, state) -> None:
        if self.pilot is None:
            self.pilot = Pilot(self.sim.config, FieldMap(self.sim.model), self.robot)
        why = self.pilot.engage(state)
        self.wanted = False
        self.said.append(f"self-driving refused: {why}" if why else "self-driving ON")
        self.rule.reset()

    def off(self, why: str) -> None:
        self.wanted = False
        if self.engaged:
            self.pilot.disengage(why)
            self.said.append(f"self-driving OFF: {why}")

    def reset(self) -> None:
        """The simulator was reset: the plan is of a robot that is no longer there."""
        self.wanted = self.engaged or self.wanted
        if self.engaged:
            self.pilot.disengage("reset")

    def apply(self, controls: Controls, state, source: ControlSource) -> None:
        """Call each tick with the controls the hand-driven sources gave."""
        x, y, omega = (float(v) for v in controls.chassis[self.robot])
        if isinstance(source, FlightstickSource) and source.reports:
            presses, roll = self.wheel.follow(source.reports)
            source.reports = []
            trim = self.wheel.step(presses, roll, Source.OWN_CONTROL if self.engaged else None)
            if trim.cancel:
                self.off("the wheel was pressed")
            elif trim.engage and not self.engaged:
                self.on(state)
        if isinstance(source, FlightstickSource) and not source.on_fallback:
            s = source.raw()
            taken = self.rule.step(Stick(s.x, s.y, s.r))
        else:
            taken = bool(math.hypot(x, y) or omega)
        if self.engaged and taken:
            self.off("you are driving")
        if self.wanted and int(state.match.match_state) in (1, 2):
            self.on(state)
        was = self.engaged
        if self.session:
            fire_at_once(controls)
        if self.pilot is not None:
            apply(self.pilot, controls, state)
        if was and not self.engaged:
            self.said.append(f"self-driving OFF: {self.pilot.why_off}")

    def overlay(self, state) -> dict:
        """The fields of `HudOverlayState` that show it."""
        if not self.engaged:
            return {}
        p = self.pilot
        speed = math.hypot(*state.robot_vel[self.robot, :2])
        goals = [g for g in (p.goal, p.beyond) if g is not None]
        doing = "" if p.goal is None else f"to {p.goal.kind.value}"
        return {
            "fsd_path": () if p.path is None else tuple(map(tuple, p.path.xy.tolist())),
            "fsd_goals": tuple(
                (g.x, g.y, g.kind.value if k == 0 else f"then {g.kind.value}")
                for k, g in enumerate(goals)
            ),
            "fsd_status": f"SELF-DRIVING {doing}   {speed:.1f} m/s   T = off",
        }
