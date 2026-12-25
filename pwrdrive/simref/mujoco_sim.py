"""The reference: this repo's MuJoCo simulator, box build, behind `api.Simulator`."""

from __future__ import annotations

import importlib
import math
import warnings

import mujoco
import numpy as np

from pwrdrive.core.fuel import FuelState
from pwrdrive.core.intake import PathState
from pwrdrive.core.sim import Controls, Sim

from .api import BUMP, FLYING, IN_HUB, INTAKE, ROBOT, STRUCTURE, Command, Frame
from .drivers import config_of
from .scenario import AT_MUZZLE, Scenario

HAS_AIM = hasattr(Controls, "aim")


def altered(config, changes: list[str]):
    """`section.name*1.3` or `section.name=2.0`; `module:NAME*1.2` changes a module's constant for
    the rest of the process."""
    for change in changes:
        times = "*" in change
        path, value = change.split("*" if times else "=")
        value = float(value)
        if ":" in path:
            module, name = path.split(":")
            module = importlib.import_module(module)
            key = f"_simref_{name}"
            if not hasattr(module, key):
                setattr(module, key, getattr(module, name))
            setattr(module, name, getattr(module, key) * value if times else value)
            continue
        section, name = path.split(".")
        part = getattr(config, section)
        old = getattr(part, name)
        new = type(old)(old * value if times else value)
        config = config.model_copy(update={section: part.model_copy(update={name: new})})
    return config


class MujocoSim:
    features = frozenset({"aim"} if HAS_AIM else ())

    def __init__(self, changes: str = ""):
        self.changes = [c for c in changes.split(",") if c]
        self._key, self.sim = None, None

    def _build(self, s: Scenario) -> Sim:
        config = config_of(s)
        full = s.layout == "match"
        if not full:
            n = len(s.balls) + sum(r.held for r in s.robots) + sum(s.waiting) + s.spare
            fuel = dict(pool_size=n, depot_count=0, chute_count=0, preload=0)
            config = config.model_copy(update={"fuel": config.fuel.model_copy(update=fuel)})
        config = altered(config, self.changes)
        key = repr(
            config.model_copy(
                update={
                    "robots": tuple(
                        r.model_copy(update={"start_pose": None}) for r in config.robots
                    )
                }
            )
        )
        if key != self._key:
            self._key, self.sim = key, Sim(config)
            self._touchable()
        return self.sim

    def start(self, s: Scenario) -> Frame:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            sim = self._build(s)
            for i, r in enumerate(s.robots):
                q = sim._qpos_adr[i]
                x, y, yaw = r.pose
                sim._home_qpos[q : q + 2] = x, y
                sim._home_qpos[q + 3 : q + 7] = math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)
            sim.reset(s.seed)
        d, fuel = sim._data, sim.fuel
        self.spare: list[int] = []
        if s.layout != "match":
            self._put_balls(s)
        for i, r in enumerate(s.robots):
            v = sim._qvel_adr[i]
            if any(r.vel):
                d.qvel[v : v + 2], d.qvel[v + 5] = r.vel[:2], r.vel[2]
        mujoco.mj_forward(sim.model, d)
        sim.intake.place_carried(d, sim._robot_pose4(), sim._robot_planar_vel())
        self.stand_z = sim.config.robot_params.robot_height / 2.0
        if s.match == "running":
            sim.start_match()
        elif any(r.held for r in s.robots):
            sim.intake.release_staged(0)
        assert len(fuel.state) == fuel.pool_size
        return self._frame(sim.state())

    def _put_balls(self, s: Scenario) -> None:
        sim, fuel = self.sim, self.sim.fuel
        d = sim._data
        for b, row in enumerate(s.balls):
            fuel._activate_ball(d, b, np.array(row[:3]), np.array(row[3:]))
        b = len(s.balls)
        for i, r in enumerate(s.robots):
            ids = list(range(b, b + r.held))
            for k in ids:
                fuel.capture(d, k, i)
            sim.intake.seed_preload(i, ids, 0)
            b += r.held
        for end, count in enumerate(s.waiting):
            for k in range(b, b + count):
                self._aside(k)
                fuel.chutes[end].append(k)
            b += count
        for k in range(b, fuel.pool_size):
            self._aside(k)
            self.spare.append(k)

    def _aside(self, ball: int) -> None:
        fuel = self.sim.fuel
        fuel._park_ball(self.sim._data, ball)
        fuel.state[ball], fuel.owner[ball] = FuelState.CHUTE_QUEUED, -1

    def _give(self, i: int, where: int) -> None:
        sim, fuel, intake = self.sim, self.sim.fuel, self.sim.intake
        if self.spare:
            b = self.spare.pop(0)
        else:
            lying = np.flatnonzero(fuel.state == FuelState.IN_PLAY)
            if not len(lying):
                return
            b = int(lying[0])
        fuel._park_ball(sim._data, b)
        if where == AT_MUZZLE:
            fuel.state[b], fuel.owner[b] = FuelState.HOPPERED, i
            queue = fuel.hoppers[i]
            at, state = intake._route(i).length, PathState.READY
            if queue:
                at, state = intake._s[queue[-1]] - intake._pitch, PathState.MOVING
            intake._s[b], intake._path_state[b] = at, state
            queue.append(b)
        elif intake._has_room(i):
            fuel.state[b] = FuelState.IN_PLAY
            intake._capture_into_path(sim._data, b, i, sim._tick, sim._rng)
        else:
            self._aside(b)
            self.spare.insert(0, b)

    def step(self, command: Command) -> Frame:
        for i in np.flatnonzero(command.give):
            self._give(int(i), int(command.give[i]))
        c = Controls(
            chassis=command.chassis,
            intake_active=command.intake_active,
            extake=command.extake,
            shoot=command.shoot,
            wrist_cmd=command.wrist_cmd,
        )
        if HAS_AIM:
            c.aim = command.aim
        return self._frame(self.sim.step(c))

    def _frame(self, st) -> Frame:
        m = st.match
        where = st.fuel_state.copy()
        for fl in self.sim.shooting.pending_flights():
            if fl.recirc_tick is not None and where[fl.ball] == FLYING:
                where[fl.ball] = IN_HUB
        began = m.match_state != 0
        return Frame(
            pose=st.robot_pose,
            vel=st.robot_vel[:, [0, 1, 5]],
            ball_pos=st.fuel_pos,
            ball_vel=st.fuel_vel,
            ball_state=where,
            ball_owner=st.fuel_owner,
            z=st.robot_z - self.stand_z,
            quat=st.robot_quat,
            jammed=st.robot_path_jammed,
            rpm=st.robot_flywheel_rpm,
            rpm_set=st.robot_flywheel_sp,
            turret=st.robot_turret,
            wrist=np.array(self.sim._wrist.u),
            damage=st.robot_intake_damage,
            touch=self._touch(),
            sent=st.robot_last_controls,
            feed_dry=st.robot_feed_dry,
            elapsed=m.elapsed if began else np.nan,
            match_state=int(m.match_state),
            game_data=int(m.game_data),
            hub_on=m.hub_active,
            auto_fuel=m.auto_fuel,
            teleop_fuel=m.teleop_fuel,
            fouls=m.foul_points,
            points=m.match_points,
            penalties=self.sim.fouls.count[0].copy(),
        )

    def _touchable(self) -> None:
        m = self.sim.model
        self.robot_of, self.bit = np.full(m.ngeom, -1), np.zeros(m.ngeom, np.uint8)
        self.part = np.zeros(m.ngeom, np.uint8)
        for g in range(m.ngeom):
            name = m.geom(g).name
            if name.startswith("robot") and name.endswith(("_box", "_intake")):
                self.robot_of[g], self.bit[g] = int(name[5 : name.index("_")]), ROBOT
                self.part[g] = INTAKE if name.endswith("_intake") else 0
            elif int(m.geom_bodyid[g]) == 0 and name != "carpet":
                self.bit[g] = BUMP if name.startswith("bump_") else STRUCTURE

    def _touch(self) -> np.ndarray:
        d = self.sim._data
        out = np.zeros(len(self.sim._qpos_adr), np.uint8)
        on = d.contact.dist[: d.ncon] <= 0.0
        g = d.contact.geom[: d.ncon][on]
        for a, b in ((g[:, 0], g[:, 1]), (g[:, 1], g[:, 0])):
            k = (self.robot_of[a] >= 0) & (self.bit[b] > 0)
            np.bitwise_or.at(out, self.robot_of[a[k]], self.bit[b[k]] | self.part[a[k]])
        return out
