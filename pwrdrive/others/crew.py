"""The other robots' drivers on `core.sim`: its `State` in, one command per robot out."""

from __future__ import annotations

import numpy as np

from pwrdrive.config.models import Config, ControlSource
from pwrdrive.control.source import RobotCommand

from .drive import ARM_TOP, BLUE, RED, Command, View, part
from .field import field_map
from .mind import ROLES, deal, mind


class Crew:
    """All of them together: they share one view of the field and are worked out in one call."""

    def __init__(self, config: Config, seed: int):
        n, balls = config.num_robots, config.fuel.pool_size
        self.config, self.seed = config, seed
        self.map, self.mind = field_map(config), mind(1, n)
        self.who = np.array([[r.control == ControlSource.SCRIPTED for r in config.robots]])
        f = np.zeros
        self.view = View(
            pose=f((1, n, 3)), vel=f((1, n, 3)), z=f((1, n)), held=f((1, n), np.int64),
            ball=f((1, balls, 3)), kind=f((1, balls), np.uint8),
            alliance=np.array([[BLUE if r.alliance == "blue" else RED for r in config.robots]]),
            tick=f(1, np.int64), state=f(1, np.int64), elapsed=f(1), dark=f(1, np.int64),
        )  # fmt: skip
        self.command = Command(
            chassis=f((1, n, 3)), intake=f((1, n), bool), extake=f((1, n), bool),
            shoot=f((1, n), bool), arm=f((1, n), np.int8), aim=f((1, n, 2)),
        )  # fmt: skip
        self.reset()

    def reset(self) -> None:
        self.tick = -1
        deal(self.mind, 0, self.view.alliance[0], self.who[0], self.config.others.strength,
             self.seed, self.config.robot_params.max_vel)  # fmt: skip
        part(0, 1, self.map, self.view, self.mind, self.command, self.who & False)
        self.mind.seen[:], self.mind.seen_at[:] = 0.0, -1

    def source(self, robot: int) -> OtherDriver:
        return OtherDriver(self, robot)

    def observe(self, state) -> None:
        if state.tick == self.tick:
            return
        if state.tick < self.tick:
            self.reset()
        self.tick = state.tick
        v, m = self.view, state.match
        v.pose[0], v.vel[0], v.z[0] = state.robot_pose, state.robot_vel[:, [0, 1, 5]], state.robot_z
        v.held[0], v.ball[0], v.kind[0] = state.robot_hopper, state.fuel_pos, state.fuel_state
        v.tick[0], v.state[0], v.elapsed[0] = state.tick, m.match_state, m.elapsed
        v.dark[0] = m.game_data
        part(0, 1, self.map, v, self.mind, self.command, self.who)


class OtherDriver:
    """One robot's share of the crew, as a `ControlSource`."""

    def __init__(self, crew: Crew, robot: int):
        self.crew, self.robot = crew, robot

    @property
    def role(self) -> str:
        return ROLES[self.crew.mind.role[0, self.robot]]

    def observe(self, state) -> None:
        self.crew.observe(state)

    def poll(self) -> RobotCommand:
        c, i = self.crew.command, self.robot
        vx, vy, omega = c.chassis[0, i].tolist()
        x, y = c.aim[0, i].tolist()
        return RobotCommand(
            vx=vx, vy=vy, omega=omega, intake_active=bool(c.intake[0, i]),
            extake=bool(c.extake[0, i]), stow=bool(c.arm[0, i] == ARM_TOP),
            shoot=bool(c.shoot[0, i]), aim=(x, y),
        )  # fmt: skip
