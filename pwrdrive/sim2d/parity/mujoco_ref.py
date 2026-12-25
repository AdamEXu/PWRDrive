"""Runs parity cases in the MuJoCo simulator (box build) and keeps what happened."""

from __future__ import annotations

import hashlib
import warnings
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

from pwrdrive.config import load_config
from pwrdrive.core.randomize import nominal
from pwrdrive.core.sim import Controls, Sim

from .scenarios import Case

OPEN_LOT = Path(__file__).with_name("open_lot.toml")
REPO = Path(__file__).resolve().parents[3]
FIELD = REPO / "assets" / "field" / "rebuilt_2026_v2.toml"
# The intake goes from its deployed reset pose to the pose it idles at, and the pack settles.
SETTLE = 75
STRUCTURE, ROBOT, INTAKE, BUMP = 1, 2, 4, 8  # what touched, as bits
DOMAIN = (
    "mass", "moi", "wheel_cof", "drive_efficiency", "battery_v_oc", "battery_r_pack", "steer_k",
    "module_angle_offset", "latency_ticks",
)  # fmt: skip


def make_config(starts, *, lot=False, randomize=False, seed=0):
    base = load_config(None)
    robots = tuple(
        base.robots[0].model_copy(
            update=dict(name=f"r{i}", control="idle", auton="idle", cameras=False,
                        start_pose=tuple(float(v) for v in p))
        )
        for i, p in enumerate(starts)
    )  # fmt: skip
    no_balls = dict(pool_size=0, depot_count=0, chute_count=0, preload=0)
    return base.model_copy(
        update=dict(
            robots=robots,
            seed=seed,
            field_file=OPEN_LOT if lot else FIELD,
            fuel=base.fuel.model_copy(update=no_balls),
            match=base.match.model_copy(update={"practice_mode": True}),
            render=base.render.model_copy(update={"meshes": False}),
            dr=base.dr.model_copy(update={"enabled": randomize}),
        )
    )


class Touches:
    """Which of our colliders touch what, looked at in every 4 ms substep."""

    def __init__(self, sim: Sim):
        m = sim.model
        self.data, self.n = sim._data, sim._n  # noqa: SLF001
        self.robot = np.full(m.ngeom, -1)
        self.part = np.zeros(m.ngeom, int)
        self.fixed = np.zeros(m.ngeom, int)
        for g in range(m.ngeom):
            name = m.geom(g).name
            if name.startswith("robot") and name.endswith(("_box", "_intake")):
                self.robot[g] = int(name[5 : name.index("_")])
                self.part[g] = INTAKE if name.endswith("_intake") else 0
            elif int(m.geom_bodyid[g]) == 0 and name != "carpet":
                self.fixed[g] = BUMP if name.startswith("bump_") else STRUCTURE
        self.bits = np.zeros(self.n, np.uint8)
        inner = sim._drivetrain.apply_substep  # noqa: SLF001

        def substep(data, cmd, dt):
            self.look()
            inner(data, cmd, dt)

        sim._drivetrain.apply_substep = substep  # noqa: SLF001

    def look(self):
        d = self.data
        for k in range(d.ncon):
            con = d.contact[k]
            if con.dist > 0.0:
                continue
            for a, b in ((con.geom1, con.geom2), (con.geom2, con.geom1)):
                r = self.robot[a]
                if r < 0:
                    continue
                if self.robot[b] >= 0:
                    self.bits[r] |= ROBOT | self.part[a]
                elif self.fixed[b]:
                    self.bits[r] |= self.fixed[b] | self.part[a]

    def take(self):
        self.look()
        out = self.bits.copy()
        self.bits[:] = 0
        return out


def tilt(quat: np.ndarray) -> np.ndarray:
    """World-z component of each robot's up axis."""
    return 1.0 - 2.0 * (quat[:, 1] ** 2 + quat[:, 2] ** 2)


def run(case: Case) -> dict:
    cfg = make_config(case.start, lot=case.lot, randomize=case.delays, seed=case.seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sim = Sim(cfg)
        sim.reset(cfg.seed)
    drive = sim._drivetrain  # noqa: SLF001
    if case.delays and not case.plants:
        d = nominal(cfg.robot_params, cfg.observation, sim._n)  # noqa: SLF001
        drawn = sim.domain
        plain = replace(
            d, latency_ticks=drawn.latency_ticks, tick_overrun_p=0.02,
            tick_overrun_mean=drawn.tick_overrun_mean, tick_overrun_max=drawn.tick_overrun_max,
        )  # fmt: skip
        sim._apply_mass_properties(plain)  # noqa: SLF001
        drive.set_domain(plain, drive._rng_tick)  # noqa: SLF001
        drive.reset()
    touches = Touches(sim)
    n, T = len(case.start), len(case.commands)
    ctl = Controls.zeros(n)
    for _ in range(SETTLE):
        s = sim.step(ctl)
    touches.take()
    pose, vel = np.empty((T + 1, n, 3)), np.empty((T + 1, n, 3))
    z, up = np.empty((T + 1, n)), np.empty((T + 1, n))
    touch, held, amps = np.zeros((T, n), np.uint8), np.zeros((T, n), bool), np.empty((T, n))

    def note(t, s):
        pose[t], vel[t] = s.robot_pose, s.robot_vel[:, [0, 1, 5]]
        z[t], up[t] = s.robot_z, tilt(s.robot_quat)

    note(0, s)
    for t in range(T):
        ctl.chassis[:] = case.commands[t]
        s = sim.step(ctl)
        note(t + 1, s)
        touch[t] = touches.take()
        held[t] = drive.held_ticks()
        amps[t] = sim.power_state()[0]
    pose[..., 2] = np.unwrap(pose[..., 2], axis=0)
    dom = drive.domain
    return dict(
        pose=pose, vel=vel, z=z, up=up, touch=touch, held=held, amps=amps,
        **{k: np.asarray(getattr(dom, k)) for k in DOMAIN},
    )  # fmt: skip


def stack(results: list[dict]) -> dict:
    """One array per quantity, (cases, ...), robots padded to two with NaN or zero."""
    out = {}
    for k in results[0]:
        rows = [np.asarray(r[k]) for r in results]
        axis = 0 if k in DOMAIN else 1
        full = []
        for a in rows:
            if a.shape[axis] == 1:
                pad = np.full_like(a, np.nan) if a.dtype.kind == "f" else np.zeros_like(a)
                a = np.concatenate((a, pad), axis)
            full.append(a)
        out[k] = np.stack(full)
    return out


def run_all(cases: list[Case], workers: int = 6) -> dict:
    with ProcessPoolExecutor(workers) as pool:
        return stack(list(pool.map(run, cases, chunksize=4)))


def reference(split: str, cases: list[Case], folder: Path | None, workers: int = 6) -> dict:
    """The MuJoCo side of `cases(split)`. With a folder it is run once per set of commands."""
    if folder is None:
        return run_all(cases, workers)
    h = hashlib.sha256(FIELD.read_bytes())
    for c in cases:
        h.update(f"{c.key}{c.lot}{c.delays}{c.plants}{c.seed}".encode())
        h.update(c.start.tobytes() + c.commands.tobytes())
    path = Path(folder) / f"mujoco_{split}_{h.hexdigest()[:12]}.npz"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **run_all(cases, workers))
    with np.load(path) as z:
        return {k: z[k] for k in z.files}
