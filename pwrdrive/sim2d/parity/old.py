"""The 2D simulators that were here before, unchanged, driven through the parity cases: the numpy
`Sim2D` and the numba kernel the learned drivers were trained in."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from pwrdrive.sim2d.field2d import load_field2d
from pwrdrive.sim2d.mechanism2d import CMD_MIDDLE
from pwrdrive.sim2d.params import default_params
from pwrdrive.sim2d.world import Sim2D

from .mujoco_ref import FIELD
from .scenarios import TICKS, Case


def _empty(cases):
    n = len(cases)
    return dict(
        pose=np.full((n, TICKS + 1, 2, 3), np.nan),
        vel=np.full((n, TICKS + 1, 2, 3), np.nan),
        touch=np.zeros((n, TICKS, 2), bool),
    )


def run_sim2d(cases: list[Case], ref: dict) -> dict:
    out = _empty(cases)
    field = load_field2d(FIELD)
    away = np.array([[1.0, 1.0, 0.1, 0.1]], np.float32)  # it cannot run without an obstacle
    lot = replace(field, length=60.0, width=40.0, boxes=away, gates=away[:0], names=("away",),
                  gate_names=())  # fmt: skip
    for i, c in enumerate(cases):
        n = len(c.start)
        base = default_params(command_latency_ticks=int(ref["latency_ticks"][i, 0]))
        if c.plants:
            base = replace(
                base, mass=float(ref["mass"][i, 0]), moi=float(ref["moi"][i, 0]),
                wheel_cof=float(ref["wheel_cof"][i, 0]), steer_k=ref["steer_k"][i, 0].mean(),
            )  # fmt: skip
        sim = Sim2D(1, n, randomizer=None, params=base, field=lot if c.lot else field,
                    start_poses=ref["pose"][i, 0, :n])  # fmt: skip
        s = sim.state
        for t in range(TICKS + 1):
            out["pose"][i, t, :n, :2], out["pose"][i, t, :n, 2] = s.pos[0], s.yaw[0]
            out["vel"][i, t, :n, :2], out["vel"][i, t, :n, 2] = s.vel[0], s.omega[0]
            if t < TICKS:
                sim.step(c.commands[None, t], CMD_MIDDLE)  # the pose MuJoCo idles at
                out["touch"][i, t, :n] = s.contact[0]
    return out


class Arena:
    """One world of `arena_kernel`'s own drive, bump and contact functions, without tasks and
    scoring. Our robot crosses bumps at the speed it is assumed to hold over one; as trained it
    could not cross."""

    def __init__(self, case: Case, ref: dict | None = None):
        """`ref`: one row of the MuJoCo runs, for the start pose, the delays and the plant."""
        from pwrdrive.learned_driving import arena_kernel as ak
        from pwrdrive.learned_driving import contact
        from pwrdrive.learned_driving.arena_config import (
            ArenaConfig, ArenaRandomization, arena_kernel_config,
        )  # fmt: skip
        from pwrdrive.learned_driving.field import REPO_ROOT, load_field

        folder = REPO_ROOT / "assets" / "field"
        self.ak, self.contact = ak, contact
        if case.lot:
            lot = load_field(folder / "open.toml").arrays
            self.F = lot._replace(bound=lot.bound + np.array([0.0, 0.0, 1e3]))
        else:
            self.F = load_field(folder / "rebuilt_2026_v2_plan.toml", bump_mps=1.5).arrays
        self.K = arena_kernel_config(ArenaConfig(), dict.fromkeys(("primary", "driver", "defender"),
                                                                  (1.0,)))  # fmt: skip
        rand = ArenaRandomization.nominal()
        self.work = (np.empty(contact.MAX_CONTACTS, contact.CONTACT), np.empty((6, 4, 2)),
                     np.empty((6, 4, 3)), np.empty((5, 4)))  # fmt: skip
        self.S = np.zeros(1, ak.WORLD)
        self.n = n = len(case.start)
        w = self.S[0]
        w["n"], w["friction"] = n, 0.4
        w["half"], w["q_at"], w["delay"] = 0.4572, -1, 1
        w["plant"] = [getattr(rand, k)[0] for k in (
            "drive_tau", "drive_gain", "accel_a0", "accel_droop", "steer_k", "wheel_cof", "mass",
            "moi",
        )]  # fmt: skip
        start = case.start if ref is None else ref["pose"][0, :n]
        for k, name in enumerate(("x", "y", "yaw")):
            w[name][:n] = np.asarray(start)[:, k]
        if ref is not None:
            w["delay"][:n] = ref["latency_ticks"][:n]
        if case.plants:
            for r in range(n):
                w["plant"][r][4:] = (ref["steer_k"][r].mean(), ref["wheel_cof"][r], ref["mass"][r],
                                     ref["moi"][r])  # fmt: skip
        w["mass"], w["moi"] = w["plant"][:, 6], w["plant"][:, 7]

    def look(self):
        w, n = self.S[0], self.n
        return (np.stack([w[k][:n] for k in ("x", "y", "yaw")], -1),
                np.stack([w[k][:n] for k in ("vx", "vy", "w")], -1))  # fmt: skip

    def step(self, commands):
        """(pose, velocity, touched) of each robot after one tick."""
        cs, V, H, work = self.work
        w, r = self.S[0], self.S[0]
        for i in range(self.n):
            self.ak._send(r, self.K, i, *commands[i])  # noqa: SLF001
        count = self.ak._tracker_tick(r, self.F, self.K, cs, V, H, work)  # noqa: SLF001
        w["tick"] += 1
        touched = np.zeros(self.n, bool)
        for k in range(count):
            if cs[k]["jn"] > 0.0:
                touched[[i for i in (cs[k]["a"], cs[k]["b"]) if i >= 0]] = True
        return *self.look(), touched


def run_arena(cases: list[Case], ref: dict) -> dict:
    out = _empty(cases)
    for i, c in enumerate(cases):
        world, n = Arena(c, {k: v[i] for k, v in ref.items()}), len(c.start)
        out["pose"][i, 0, :n], out["vel"][i, 0, :n] = world.look()
        for t in range(TICKS):
            out["pose"][i, t + 1, :n], out["vel"][i, t + 1, :n], out["touch"][i, t, :n] = world.step(
                c.commands[t]
            )
    return out
