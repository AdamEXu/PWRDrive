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


def prepare(cases: list[Case], ref: dict, lot: bool, bump, table=None):
    """A simulator standing where MuJoCo's robots stood, after the pack has settled, with the
    commands and overruns to give it: (sim, commands (T, W, 2, 3), held (T, W, 2))."""
    table = table or load_robots(names=[OURS])
    field = load_field(OPEN_LOT) if lot else load_field(mujoco_bumps=True)
    sim = BumperSim(len(cases), 2, field=field, table=table, randomize=False, bump=bump)
    start = np.zeros((len(cases), 2, 3))
    cmd, held = np.zeros((TICKS, len(cases), 2, 3)), np.zeros((TICKS, len(cases), 2), np.int64)
    for w, c in enumerate(cases):
        n = len(c.start)
        sim.state.n[w] = n
        start[w, :n], cmd[:, w, :n] = ref["pose"][w, 0, :n], c.commands
        held[:, w, :n] = ref["held"][w, :, :n]
    sim.reset(start, np.zeros(len(cases), int), kinds=0)
    for k in DOMAIN:
        getattr(sim.plant, RENAMED.get(k, k))[:] = np.where(np.isfinite(ref[k]), ref[k], 1)
    sim.state.vbus[:] = sim.plant.voc
    for _ in range(25):
        sim.step(np.zeros((len(cases), 2, 3)), np.zeros((len(cases), 2), int))
    return sim, cmd, held


def run_new(cases: list[Case], ref: dict, bump=None, table=None) -> dict:
    out = {k: np.full((len(cases), TICKS + 1, 2, 3), np.nan) for k in ("pose", "vel")}
    out["touch"] = np.zeros((len(cases), TICKS, 2), np.uint8)
    for lot in (True, False):
        at = np.array([i for i, c in enumerate(cases) if c.lot == lot], int)
        if not len(at):
            continue
        sim, cmd, held = prepare([cases[i] for i in at], {k: v[at] for k, v in ref.items()}, lot,
                                 bump, table)  # fmt: skip
        there = np.arange(2) < sim.state.n[:, None]
        for t in range(TICKS + 1):
            out["pose"][at, t] = np.where(there[..., None], sim.state.pose, np.nan)
            out["vel"][at, t] = np.where(there[..., None], sim.state.vel, np.nan)
            if t < TICKS:
                sim.step(cmd[t], held[t])
                out["touch"][at, t] = sim.state.touch & 3
    return out
