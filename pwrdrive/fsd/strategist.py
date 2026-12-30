"""Self-driving by the learned strategist v4, which `--fsd` uses unless told otherwise. Trips to a
point stay with the hand-written planner: the strategist chooses cells and cannot stop at one.

Its two files are not published. Without them, or with others, the hand-written planner drives."""

from __future__ import annotations

import math
from pathlib import Path as File

import numpy as np

from . import shifts
from .path import Path, _profile, _resample
from .pilot import Drive, Pilot
from .v4_files import GAINS, V4_1, Unusable, checked, trained_with

FIELDS = ("rebuilt_2026", "rebuilt_2026_v2")
ROBOTS = 6


class Strategist:
    """Makes the pilot of a `Switch`. `said` is what the driver has to be told about it."""

    def __init__(self, folder: File, version: str = V4_1):
        self.folder, self.version, self.said = File(folder), version, []

    def __call__(self, sim, field, robot: int) -> Pilot:
        try:
            return StrategistPilot(sim.config, field, robot, live=self._load(sim, robot))
        except Unusable as exc:
            why = str(exc)
        except SystemExit:
            why = "its files were refused, see above"
        self.said = [f"strategist v4 is OFF: {why}; the hand-written planner drives instead"]
        return Pilot(sim.config, field, robot)

    def _load(self, sim, robot: int):
        config = sim.config
        if config.field_file.stem not in FIELDS:
            raise Unusable(f"it does not know the field {config.field_file.stem}")
        if len(config.robots) != ROBOTS:
            raise Unusable(f"it knows matches of {ROBOTS} robots, not {len(config.robots)}")
        if not config.has_our_intake(robot):
            raise Unusable(f"robot {robot} is not ours (our_intake.robot)")
        if not config.our_shooter.on(robot):
            raise Unusable(f"robot {robot} has not our shooter (our_shooter.enabled)")
        policy, driver = checked(self.folder)
        print(f"strategist {self.version}: loading; the first start compiles for minutes",
              flush=True)  # fmt: skip
        from pwrdrive.strategist import net, stamp
        from pwrdrive.strategist.live import Live

        live = Live(sim, robot, driver, policy, GAINS[self.version])
        found, here = net.stamp_of(policy), stamp.without_forward(live.play.stamp)
        if found is not None and found["field"] != here["field"]:
            self.said = [f"strategist v4 was trained on {found['field']}, this is {here['field']}"]
            here = here | {"field": found["field"]}
        stamp.check(found, trained_with(here, policy), policy)
        return live


class StrategistPilot(Pilot):
    maps_fuel = True

    def __init__(self, *args, live):
        from pwrdrive.strategist.steady import Steady

        super().__init__(*args)
        self.live, self.shown = live, Steady(live)

    def fuel_map(self):
        live, i = self.live, self.robot
        if live.stale or live.look_time is None:
            return None
        heat = live.play.heat
        return live.look_time, heat.amount[0, i], heat.seen[0, i]

    def warm_up(self, state) -> None:
        from pwrdrive.core.sim import Controls

        super().warm_up(state)
        nothing = Controls.zeros(len(state.robot_pose))
        self.live.idle(state, nothing)
        for _ in range(2):
            self._learned_drive(state)
            self.live.commanded(nothing)
            for _ in range(4):
                self.live.after(state)
        self.preview(state)
        self.disengage()
        self.reset()

    def reset(self) -> None:
        self.live.stale = True
        self.shown.forget()

    def engage(self, state) -> str:
        why = super().engage(state)
        self.live.release()
        self.shown.forget()
        return why

    def disengage(self, why: str = "off") -> None:
        super().disengage(why)
        self.live.release()
        self.shown.forget()

    def go_to(self, x: float, y: float, heading: float | None = None) -> None:
        super().go_to(x, y, heading)
        self.live.release()

    def preview(self, state) -> None:
        would = self.shown.preview()
        self.path = None if would is None else self._path_of(would, state)

    refresh = preview  # a tenth of a second later another goal may lead

    def drive(self, state) -> Drive:
        return self._learned_drive(state) if self.point is None else super().drive(state)

    def _path_of(self, live, state) -> Path:
        i = self.robot
        xy, s = _resample(live.way())
        cap = np.full(len(s), float(live.brain.cap[0, i]))
        if live.brain.stop[0, i]:
            cap[-1] = 0.0
        speed = float(np.hypot(*state.robot_vel[i, :2]))
        return Path(xy, s, _profile(xy, s, cap, speed), -1)

    def _learned_drive(self, state) -> Drive:
        live, i = self.live, self.robot
        c = live.command(state)
        self.now = shifts.hub(state.match, self._side)
        if live.phase == 0:
            self.path = self._path_of(live, state)
        aim = tuple(float(v) for v in c.aim[0, i])
        return Drive(*(float(v) for v in c.chassis[0, i]), bool(c.intake[0, i]),
                     bool(c.shoot[0, i]), aim=aim, lift=c.arm[0, i] == 2)  # fmt: skip

    def commanded(self, controls, state) -> None:
        if not self.engaged or self.point is not None:
            self.live.idle(state, controls)
        self.live.commanded(controls)

    def settle(self, state) -> None:
        self.live.after(state)

    def doing(self, state) -> tuple[str, str]:
        if self.point is not None:
            return super().doing(state)
        left = math.ceil(self.now.left)
        why = f"hub on, {left} s left" if self.now.on else f"hub off, back in {left} s"
        return f"v4: {self._aim_of()}", why

    def _aim_of(self) -> str:
        from pwrdrive.strategist import kernel as sk

        fuel = int(self.live.brain.fuel[0, self.robot])
        if fuel == sk.CLOSED:
            return "Driving, intake closed"
        return "Collecting balls to score" if fuel == sk.HUB else "Collecting balls to pass"

    def overlay(self, state) -> dict:
        shown = super().overlay(state)
        if not shown or self.point is not None:
            return shown
        load = self.live.play.heat.load[0, self.robot]
        inside = f"about {load:.0f} balls inside by its own count"
        return shown | {
            "fsd_goals": ((*self.live.goal, self._aim_of().lower()),),
            "fsd_detail": (inside, *shown["fsd_detail"][1:]),
        }
