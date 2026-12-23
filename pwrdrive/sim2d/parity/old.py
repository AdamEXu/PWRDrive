"""The 2D simulators that were here before, unchanged, driven through the parity cases: the numpy
`Sim2D` and the numba kernel the learned drivers were trained in."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from pwrdrive.sim2d.field2d import load_field2d
from pwrdrive.sim2d.mechanism2d import CMD_MIDDLE
from pwrdrive.sim2d.params import default_params
from pwrdrive.sim2d.world import Sim2D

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
    field = load_field2d()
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


def run_arena(cases: list[Case], ref: dict) -> dict:
    """`arena_kernel`'s own drive, bump and contact functions, without tasks and scoring. Our robot
    crosses bumps at the speed it is assumed to hold over one; as trained it could not cross."""
    from pwrdrive.learned_driving import arena_kernel as ak
    from pwrdrive.learned_driving.arena_config import ArenaConfig, ArenaRandomization, arena_kernel_config
    from pwrdrive.learned_driving.config import TICK
    from pwrdrive.learned_driving.contact import (
        CONTACT, MAX_CONTACTS, find_contacts, separate, solve_contacts, square,
    )  # fmt: skip
    from pwrdrive.learned_driving.field import REPO_ROOT, load_field

    folder = REPO_ROOT / "assets" / "field"
    field = load_field(folder / "rebuilt_2026_plan.toml", bump_mps=1.5).arrays
    lot = load_field(folder / "open.toml").arrays
    lot = lot._replace(bound=lot.bound + np.array([0.0, 0.0, 1e3]))
    brains = {"primary": (1.0,), "driver": (1.0,), "defender": (1.0,)}
    K = arena_kernel_config(ArenaConfig(), brains)
    rand = ArenaRandomization.nominal()
    plant = [getattr(rand, k)[0] for k in (
        "drive_tau", "drive_gain", "accel_a0", "accel_droop", "steer_k", "wheel_cof", "mass", "moi",
    )]  # fmt: skip
    out = _empty(cases)
    cs, V, H, work = np.empty(MAX_CONTACTS, CONTACT), np.empty((6, 4, 2)), np.empty((6, 4, 3)), \
        np.empty((5, 4))  # fmt: skip
    for i, c in enumerate(cases):
        n, F = len(c.start), lot if c.lot else field
        S = np.zeros(1, ak.WORLD)
        w = S[0]
        w["n"], w["friction"] = n, 0.4
        for r in range(n):
            w["x"][r], w["y"][r], w["yaw"][r] = ref["pose"][i, 0, r]
            w["half"][r], w["plant"][r] = 0.4572, plant
            if c.plants:
                w["plant"][r][4:] = (ref["steer_k"][i, r].mean(), ref["wheel_cof"][i, r],
                                     ref["mass"][i, r], ref["moi"][i, r])  # fmt: skip
            w["mass"][r], w["moi"][r] = w["plant"][r][6], w["plant"][r][7]
            w["delay"][r], w["q_at"][r] = ref["latency_ticks"][i, r], -1
        x, y, yaw, vx, vy, om = (w[k] for k in ("x", "y", "yaw", "vx", "vy", "w"))
        for t in range(TICKS + 1):
            out["pose"][i, t, :n] = np.stack((x[:n], y[:n], yaw[:n]), -1)
            out["vel"][i, t, :n] = np.stack((vx[:n], vy[:n], om[:n]), -1)
            if t == TICKS:
                break
            for r in range(n):
                ak._send(S[0], K, r, *c.commands[t, r])  # noqa: SLF001
                ak._drive(S[0], K, r, work)  # noqa: SLF001
                if F.zone_n.shape[0]:
                    ak._on_bumps(S[0], F, r)  # noqa: SLF001
                square(x[r], y[r], yaw[r], w["half"][r], V[r], H[r])
            count = find_contacts(F, n, x, y, w["half"], V, H, cs)
            solve_contacts(cs, count, TICK, w["friction"], x, y, vx, vy, om, w["mass"], w["moi"])
            x[:n] += vx[:n] * TICK
            y[:n] += vy[:n] * TICK
            yaw[:n] += om[:n] * TICK
            if count:
                separate(F, cs, count, x, y, yaw, w["half"], w["mass"], V, H)
            for k in range(count):
                if cs[k]["jn"] > 0.0:
                    for r in (cs[k]["a"], cs[k]["b"]):
                        if r >= 0:
                            out["touch"][i, t, r] = True
            w["tick"] += 1
    return out
