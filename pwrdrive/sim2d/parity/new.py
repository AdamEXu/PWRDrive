"""`BumperSim` driven through the parity cases, all at once."""

from __future__ import annotations


import numpy as np

from pwrdrive.sim2d.bumpers import BumperSim, load_bump, load_field
from pwrdrive.sim2d.robots import load_robots

from .mujoco_ref import DOMAIN, OPEN_LOT
from .scenarios import TICKS, Case

OURS = "4765 intake idle"
RENAMED = {
    "wheel_cof": "cof", "drive_efficiency": "efficiency", "battery_v_oc": "voc",
    "battery_r_pack": "rpack", "module_angle_offset": "offset", "latency_ticks": "latency",
}  # fmt: skip


def run_new(cases: list[Case], ref: dict, bump=None, table=None) -> dict:
    out = {k: np.full((len(cases), TICKS + 1, 2, 3), np.nan) for k in ("pose", "vel")}
    out["touch"] = np.zeros((len(cases), TICKS, 2), np.uint8)
    table = table or load_robots(names=[OURS])
    fields = {True: load_field(OPEN_LOT), False: load_field(mujoco_bumps=True)}
    for lot in (True, False):
        at = np.array([i for i, c in enumerate(cases) if c.lot == lot], int)
        if not len(at):
            continue
        sim = BumperSim(len(at), 2, field=fields[lot], table=table, randomize=False,
                        bump=bump or load_bump())  # fmt: skip
        start = np.zeros((len(at), 2, 3))
        cmd, held = np.zeros((TICKS, len(at), 2, 3)), np.zeros((TICKS, len(at), 2), np.int64)
        for w, i in enumerate(at):
            n = len(cases[i].start)
            sim.state.n[w] = n
            start[w, :n], cmd[:, w, :n] = cases[i].start, cases[i].commands
            held[:, w, :n] = ref["held"][i, :, :n]
        sim.reset(start, np.zeros(len(at), int), kinds=0)
        for k in DOMAIN:
            v = ref[k][at]
            getattr(sim.plant, RENAMED.get(k, k))[:] = np.where(np.isfinite(v), v, 1)
        sim.state.vbus[:] = sim.plant.voc
        # MuJoCo's robots stand for 75 ticks first, long enough for the pack to settle.
        for _ in range(25):
            sim.step(np.zeros((len(at), 2, 3)), np.zeros((len(at), 2), int))
        there = np.arange(2) < sim.state.n[:, None]
        for t in range(TICKS + 1):
            out["pose"][at, t] = np.where(there[..., None], sim.state.pose, np.nan)
            out["vel"][at, t] = np.where(there[..., None], sim.state.vel, np.nan)
            if t < TICKS:
                sim.step(cmd[t], held[t])
                out["touch"][at, t] = sim.state.touch & 3
    return out


