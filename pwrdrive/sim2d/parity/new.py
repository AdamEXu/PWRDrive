"""`BumperSim` driven through the parity cases, all at once."""

from __future__ import annotations

import numpy as np

from pwrdrive.sim2d.bumpers import IDLE_AMPS, BumperSim, load_field
from pwrdrive.sim2d.robots import load_robots

from .mujoco_ref import DOMAIN, FIELD, OPEN_LOT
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
    field = load_field(OPEN_LOT) if lot else load_field(FIELD)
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


def run_trainer(cases: list[Case], ref: dict) -> dict:
    """The trainers' own `arena_kernel` under `ArenaConfig(physics="mujoco")`, without tasks and
    scoring, on MuJoCo's walls and bumps."""
    from pwrdrive.learned_driving import arena_kernel as ak
    from pwrdrive.learned_driving.arena_config import ArenaConfig, arena_kernel_config
    from pwrdrive.learned_driving.contact import CONTACT, MAX_CONTACTS
    from pwrdrive.learned_driving.field import REPO_ROOT
    from pwrdrive.learned_driving.field import load_field as load_arena_field

    path = REPO_ROOT / "assets/field/rebuilt_2026_v2_plan.toml"
    plan = load_arena_field(path, bump_mps=1.5).arrays
    fields = []
    for f in (load_field(FIELD), load_field(OPEN_LOT)):
        keep = {k: getattr(f, k)[: f.plain] for k in ("solid_v", "solid_h", "solid_n")}
        fields.append(plan._replace(bump_box=f.bumps, **keep))
    brains = {"primary": (1.0,), "driver": (1.0,), "defender": (1.0,)}
    K = arena_kernel_config(ArenaConfig(field_path=path, physics="mujoco"), brains)
    kind = load_robots().index(OURS)
    out = {k: np.full((len(cases), TICKS + 1, 2, 3), np.nan) for k in ("pose", "vel")}
    out["touch"] = np.zeros((len(cases), TICKS, 2), bool)
    cs, V, H, work = np.empty(MAX_CONTACTS, CONTACT), np.empty((6, 4, 2)), np.empty((6, 4, 3)), \
        np.empty((5, 4))  # fmt: skip
    arena = (("b_efficiency", "drive_efficiency"), ("b_steer", "steer_k"), ("b_cof", "wheel_cof"),
             ("b_offset", "module_angle_offset"), ("b_voc", "battery_v_oc"),
             ("b_rpack", "battery_r_pack"), ("b_mass", "mass"), ("b_moi", "moi"))  # fmt: skip
    for i, c in enumerate(cases):
        n = len(c.start)
        S = np.zeros(1, ak.WORLD)
        w = S[0]
        w["n"], w["touch"], w["stouch"], w["tick"] = n, ak.LONG_AGO, ak.LONG_AGO, -25
        w["b_kind"][0], w["b_amps"][0], w["half"] = kind, IDLE_AMPS, 0.4572
        for ours, theirs in arena:
            w[ours][0, :n] = ref[theirs][i, :n]
        w["b_vbus"][0] = w["b_voc"][0]
        w["mass"], w["moi"], w["delay"] = 57.0, 6.4, 0
        for k, name in enumerate(("x", "y", "yaw")):
            w[name][:n] = ref["pose"][i, 0, :n, k]
        w["q_at"] = -1000
        sent = np.zeros((TICKS + 25, n, 3))
        # What MuJoCo's delay and overruns make of the commands, since the arena draws its own.
        for r in range(n):
            queue = [np.zeros(3)] * int(ref["latency_ticks"][i, r])
            now = np.zeros(3)
            for t in range(TICKS):
                if not ref["held"][i, t, r]:
                    queue.append(c.commands[t, r])
                    now = queue.pop(0)
                sent[25 + t, r] = now
        for t in range(-25, TICKS + 1):
            if t >= 0:
                out["pose"][i, t, :n] = np.stack([w[k][:n] for k in ("x", "y", "yaw")], -1)
                out["vel"][i, t, :n] = np.stack([w[k][:n] for k in ("vx", "vy", "w")], -1)
            if t == TICKS:
                break
            for r in range(n):
                ak._send(S[0], K, r, *sent[25 + t, r])  # noqa: SLF001
            ak.physics_tick(S[0], fields[c.lot], K, cs, V, H, work)
            if t >= 0:
                out["touch"][i, t, :n] = (w["b_touch"][0, :n] & 3) != 0
    return out
