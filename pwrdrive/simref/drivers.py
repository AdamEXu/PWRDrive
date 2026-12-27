"""The drivers that react to the game: the scripted ones and self-driving, on any simulator."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .api import AUTO_ARM, Command, Frame
from .scenario import Scenario

AUTO = 1
FIELDS = Path(__file__).resolve().parents[2] / "assets" / "field"


def config_of(scenario: Scenario):
    """The simulator settings the drivers expect for these robots, in the box build."""
    from pwrdrive.config.models import Config, MatchRules, RobotEntry

    control = {"fsd": "human", "script": "scripted", "idle": "idle", "schedule": "idle"}
    robots = tuple(
        RobotEntry(
            name=f"robot{i}",
            alliance=r.alliance,
            control=control[r.drive],
            cameras=False,
            auton="idle" if r.auto == "idle" else "scripted:auton_shoot",
            start_pose=tuple(map(float, r.pose)),
        )
        for i, r in enumerate(scenario.robots)
    )
    base = Config(field_file=FIELDS / f"rebuilt_{scenario.field_name}.toml")
    match = dict(practice_mode=True, practice_drive=not scenario.cold, strict_auto_lockout=True,
                 rules=MatchRules(scenario.rules))  # fmt: skip
    which = scenario.ours[0] if len(scenario.ours) == 1 else scenario.ours
    return base.model_copy(
        update=dict(
            robots=robots,
            our_intake=base.our_intake.model_copy(update={"robot": which}),
            our_shooter=base.our_shooter.model_copy(update={"robot": which}),
            match=base.match.model_copy(update=match),
            shooting=base.shooting.model_copy(update={"manual_fire": scenario.trigger}),
            render=base.render.model_copy(update={"meshes": False}),
        )
    )


def as_state(f: Frame, tick: int, left: np.ndarray):
    """The parts of `core.sim.State` that drivers read."""
    n = len(f.pose)
    quat = f.quat
    if quat is None:
        half = f.pose[:, 2] / 2.0
        quat = np.stack((np.cos(half), 0 * half, 0 * half, np.sin(half)), 1)
    vel = np.zeros((n, 6))
    vel[:, [0, 1, 5]] = f.vel
    z = np.zeros(n) if f.z is None else f.z
    return SimpleNamespace(
        tick=tick,
        robot_pose=f.pose,
        robot_vel=vel,
        robot_quat=quat,
        robot_z=z + 0.25,
        robot_last_controls=f.sent,
        robot_hopper=f.held,
        robot_turret=f.turret,
        robot_flywheel_rpm=f.rpm,
        robot_flywheel_sp=f.rpm_set,
        robot_feed_dry=f.feed_dry,
        robot_shot_exit=left,
        robot_path_jammed=f.jammed,
        robot_intake_damage=f.damage,
        robot_intake_destroyed=np.zeros(n, bool) if f.damage is None else f.damage >= 1.0,
        fuel_pos=f.ball_pos,
        fuel_vel=f.ball_vel,
        fuel_owner=f.ball_owner,
        fuel_state=np.minimum(np.where(f.ball_state == 4, 2, f.ball_state), 3),
        match=SimpleNamespace(
            running=f.match_state in (1, 2),
            match_state=f.match_state,
            elapsed=f.elapsed,
            hub_active=f.hub_on,
            game_data=f.game_data,
            match_points=f.points,
            clock=160.0 - f.elapsed,
        ),
    )


class Drivers:
    def __init__(self, scenario: Scenario):
        from pwrdrive.control.scripted import ScriptedSource, build_auton_source

        self.s, self.config = scenario, config_of(scenario)
        rp = self.config.robot_params
        robots = scenario.robots
        self.script = {
            i: ScriptedSource(rp, r.alliance, self.config.field_file)
            for i, r in enumerate(robots)
            if r.drive == "script"
        }
        self.auto = {
            i: build_auton_source("auton_shoot", rp, r.alliance, self.config.field_file)
            for i, r in enumerate(robots)
            if r.auto == "script"
        }
        self.pilots = {}
        if any(r.drive == "fsd" for r in robots):
            from pwrdrive.core.model import build_model
            from pwrdrive.fsd.field_map import FieldMap
            from pwrdrive.fsd.pilot import Pilot

            field = FieldMap(
                build_model(
                    self.config.model_copy(
                        update={
                            "fuel": self.config.fuel.model_copy(
                                update=dict(pool_size=0, depot_count=0, chute_count=0, preload=0)
                            )
                        }
                    )
                )
            )
            self.pilots = {
                i: Pilot(self.config, field, i) for i, r in enumerate(robots) if r.drive == "fsd"
            }
        self.owner: np.ndarray | None = None
        self.engaged = False

    def command(self, cmd: Command, frame: Frame, tick: int) -> None:
        from pwrdrive.control.scripted import observe_from_state

        left = np.zeros(len(frame.pose), bool)
        if self.owner is not None:
            gone = (self.owner >= 0) & (frame.ball_state == 2) & (self.state == 1)
            left[self.owner[gone]] = True
        self.owner, self.state = frame.ball_owner.copy(), frame.ball_state.copy()
        state = as_state(frame, tick, left)
        if self.s.trigger:
            cmd.shoot[:] = True
        source = self.auto if frame.match_state == AUTO else self.script
        for i, src in source.items():
            src.observe(observe_from_state(state, i))
            c = src.poll()
            cmd.chassis[i] = c.vx, c.vy, c.omega
            cmd.intake_active[i], cmd.extake[i] = c.intake_active, c.extake
            cmd.wrist_cmd[i] = AUTO_ARM
        if tick < self.s.engage_tick or frame.match_state == AUTO:
            return
        from pwrdrive.fsd.rig import apply

        for pilot in self.pilots.values():
            if not self.engaged:
                pilot.engage(state)
            apply(pilot, cmd, state)
        self.engaged = True
