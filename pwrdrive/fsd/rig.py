"""The simulator without a window: self-driving on robot 0, the scripted drivers on the rest."""

from __future__ import annotations

import math
import pickle
import warnings
from pathlib import Path

import mujoco
import numpy as np

from pwrdrive.app.cli import _build_auton_sources, _build_sources, _controls_from_sources
from pwrdrive.config import load_config
from pwrdrive.config.models import Alliance, Config
from pwrdrive.control.scripted import ScriptedSource
from pwrdrive.core.model import load_field
from pwrdrive.core.sim import WRIST_CMD_BOTTOM, WRIST_CMD_TOP, Sim

from .field_map import HALF, REACH, FieldMap
from .pilot import Pilot

CONFIG = Path(__file__).resolve().parents[2] / "configs" / "fsd.toml"


def mirrored(config: Config) -> Config:
    """The same match with the alliances swapped: our robot is red."""
    field = load_field(config.field_file)
    other = {Alliance.BLUE: Alliance.RED, Alliance.RED: Alliance.BLUE}
    robots = []
    for r in config.robots:
        start = r.start_pose
        if start is not None:
            x, y, yaw = start
            start = field.length - x, field.width - y, math.remainder(yaw + math.pi, math.tau)
        robots.append(r.model_copy(update={"alliance": other[r.alliance], "start_pose": start}))
    return config.model_copy(update={"robots": tuple(robots)})


def fire_at_once(controls) -> None:
    """configs/fsd.toml has the shooter wait for a trigger, so that self-driving decides when a
    ball leaves. Everyone else holds the trigger down, which is how they always shoot."""
    controls.shoot[:] = True


def apply(pilot: Pilot, controls, state) -> None:
    """Put the self-driving command into this tick's controls."""
    i = pilot.robot
    if not pilot.engaged:
        return
    d = pilot.drive(state)
    controls.chassis[i] = d.vx, d.vy, d.omega
    controls.intake_active[i], controls.shoot[i] = d.intake, d.shoot
    controls.extake[i] = d.extake
    controls.wrist_cmd[i] = WRIST_CMD_TOP if d.lift else WRIST_CMD_BOTTOM
    if controls.aim is None:
        controls.aim = np.full((len(controls.shoot), 2), np.nan)
    controls.aim[i] = d.aim or pilot.hub_xy


class Contacts:
    """What robot 0 touches: one entry per touch, with the closing speed it began at. A touch ends
    after `gap` ticks apart."""

    def __init__(self, sim: Sim, gap: int = 15):
        self.sim, self.gap = sim, gap
        m = sim.model
        self.own, self.what = set(), {}
        for g in range(m.ngeom):
            name, body = m.geom(g).name, int(m.geom_bodyid[g])
            if name in ("robot0_box", "robot0_intake"):
                self.own.add(g)
            elif name.startswith("robot") and name.endswith(("_box", "_intake")):
                self.what[g] = name.split("_")[0]
            elif body == 0 and name != "carpet":
                self.what[g] = name
        self.live: dict[str, int] = {}
        self.touches: list[tuple[int, str, float]] = []

    def step(self, tick: int, before: np.ndarray) -> None:
        """`before`: every robot's velocity before the tick, which contact has not changed yet."""
        data = self.sim._data  # noqa: SLF001
        for k in range(data.ncon):
            con = data.contact[k]
            a, b = int(con.geom1), int(con.geom2)
            if a not in self.own:
                a, b = b, a
            if a not in self.own or b not in self.what or con.dist > 0.0:
                continue
            name = self.what[b]
            if tick - self.live.get(name, -(10**9)) > self.gap:
                n = np.array(con.frame[:2])
                rel = before[0, :2] - (before[int(name[5:]), :2] if name.startswith("robot") else 0)
                self.touches.append((tick, name, float(abs(rel @ n))))
            self.live[name] = tick


class Rig:
    def __init__(self, seed: int, config: Config | None = None):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.config = config or load_config(CONFIG)
            self.sim = Sim(self.config)
            self.state = self.sim.reset(seed)
        self.pilot = Pilot(self.config, FieldMap(self.sim.model))
        self.sources = _build_sources(self.config, None)
        self.autons = _build_auton_sources(self.config)
        self.contacts = Contacts(self.sim)
        self.sim.start_match()

    def hand_to_script(self) -> None:
        """The simulator's own scripted driver takes our robot."""
        entry = self.config.robots[0]
        self.sources[0] = ScriptedSource(self.config.robot_params, str(entry.alliance.value))

    def save(self) -> bytes:
        """The whole world but the pilot, for `load`."""
        return pickle.dumps((self.sim, self.sources, self.autons))

    def load(self, saved: bytes) -> None:
        self.sim, self.sources, self.autons = pickle.loads(saved)
        self.state, self.contacts = self.sim.state(), Contacts(self.sim)

    def step(self) -> None:
        """One 20 ms tick."""
        controls = _controls_from_sources(
            self.sources, self.state, self.config.num_robots, self.autons,
            [True] + [False] * (self.config.num_robots - 1),
        )  # fmt: skip
        fire_at_once(controls)
        apply(self.pilot, controls, self.state)
        before = self.state.robot_vel
        self.state = self.sim.step(controls)
        self.contacts.step(self.state.tick, before)

    def _sunk(self) -> bool:
        """Whether our robot is inside something, which would throw it into the air."""
        m, d = self.sim.model, self.sim._data  # noqa: SLF001
        ours = lambda g: m.geom(g).name.startswith("robot0_")  # noqa: E731
        return any(c.dist < -0.01 and (ours(c.geom1) or ours(c.geom2)) for c in d.contact[: d.ncon])

    def place(self, x: float, y: float, yaw: float, vx: float, vy: float) -> None:
        """Put our robot somewhere else, as low as it stands clear. Balls lying there go where the
        robot was, which is clear of them."""
        sim = self.sim
        q, v = sim._qpos_adr[0], sim._qvel_adr[0]  # noqa: SLF001
        d = sim._data  # noqa: SLF001
        x0, y0, yaw0 = self.state.robot_pose[0]
        balls = sim.fuel.positions(d)
        c, s = math.cos(yaw), math.sin(yaw)
        ox, oy = balls[:, 0] - x, balls[:, 1] - y
        lx, ly = c * ox + s * oy, c * oy - s * ox
        under = (lx > -HALF - 0.1) & (lx < REACH + 0.1) & (np.abs(ly) < HALF + 0.1)
        under &= sim.fuel.state == 0
        c, s = math.cos(yaw0), math.sin(yaw0)
        balls[under, 0] = x0 + c * lx[under] - s * ly[under]
        balls[under, 1] = y0 + s * lx[under] + c * ly[under]
        d.qpos[q + 3 : q + 7] = math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)
        d.qvel[v : v + 6] = vx, vy, 0.0, 0.0, 0.0, 0.0
        for z in (0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.0):
            d.qpos[q : q + 3] = x, y, sim._home_qpos[q + 2] + z  # noqa: SLF001
            mujoco.mj_forward(sim.model, d)
            if not self._sunk():
                break
        self.state = sim.state()
