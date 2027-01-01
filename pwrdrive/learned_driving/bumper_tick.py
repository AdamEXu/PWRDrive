"""`ArenaConfig.physics = "mujoco"`: the arena's robots moved by `sim2d.physics`, the drivetrain,
contact and bumps measured against MuJoCo, with outlines from the table of real robots.

The arena keeps everything else: its command delays, its rules and scores, its observations.
"""

from __future__ import annotations

import math
import tomllib
from functools import lru_cache
from pathlib import Path

import numpy as np

from pwrdrive.config.models import RobotParams
from pwrdrive.sim2d import physics as ph
from pwrdrive.sim2d.bumpers import IDLE_AMPS, load_bump, motor
from pwrdrive.sim2d.robots import load_robots

from .contact import TOUCH_GAP
from .geometry import njit
from .pose_error import MAX_TAGS, tags
from .sweeps import SWEEP_VALUES, Sweeps

NO_SWEEPS = Sweeps()
BUMP_SHAPE = ("height", "half_top", "lip")
# `rebuilt_2026_plan.toml` does not say. No other season's field has a bump.
OLD_BUMP = (0.16542, 0.05, 0.0)
_RP = RobotParams()
_A0 = _RP.accel_a0 * _RP.mass / _RP.drive_efficiency


def world_fields(n: int) -> list:
    """What a robot needs beside the arena's own fields, with the leading world axis of
    `physics.State` and `physics.Plant`, so that a record's arrays are handed over as they are."""
    f = lambda names, *shape: [(f"b_{k}", "f8", (1, n, *shape)) for k in names.split()]  # noqa: E731
    return [
        *f("pose vel eff", 3), *f("az set_az set_v efficiency steer offset", 4),
        *f("vbus recover hit cof voc rpack amps mass moi"),
        ("b_kind", "i8", (1, n)), ("b_touch", "u1", (1, n)), ("b_brown", "u1", (1, n)),
        ("b_n", "i8", (1,)), ("b_friction", "f8", (1,)),
        # Unused: the arena has its own command delays.
        ("b_queue", "f8", (1, 1, 1, 3)), ("b_whole", "i8", (1, 1)), ("b_flag", "u1", (1, 1)),
        ("b_seed", "u8", (1,)),
    ]  # fmt: skip


MAX_KINDS = 256
_ROW = (MAX_KINDS, ph.MAX_PARTS)
# One record, because numba takes no more than 100 separate arguments into a parallel loop and the
# arena's configuration is close to that. Of a fixed size, so that a longer table of robots does
# not have to be compiled for.
BUMPERS = np.dtype(
    [
        ("on", "i8"), ("detected", "i8"), ("pose_error", "i8"),
        ("sensed_only", "i8"), ("sweeps", "f8", (SWEEP_VALUES,)),
        ("tags", "f8", (MAX_TAGS, 3)), ("n_tags", "i8"), ("touch_gap", "f8"), ("kinds", "i8"),
        ("motor", "f8", (len(ph.Motor._fields),)), ("bump", "f8", (len(ph.BUMP_KEYS),)),
        ("bump_shape", "f8", (len(BUMP_SHAPE),)),
        ("cdf", "f8", (MAX_KINDS,)), ("our_cdf", "f8", (MAX_KINDS,)), ("half", "f8", (MAX_KINDS,)),
        ("mass", "f8", (MAX_KINDS,)), ("moi", "f8", (MAX_KINDS,)),  # NaN: drawn
        ("verts", "f8", (*_ROW, ph.MAX_VERTS, 2)), ("count", "i8", _ROW), ("radius", "f8", _ROW),
        ("soft", "f8", _ROW), ("parts", "i8", (MAX_KINDS,)), ("reach", "f8", (MAX_KINDS,)),
        ("tall", "u1", (MAX_KINDS,)),
    ],
    align=True,
)  # fmt: skip


def _bump_shape(field: str | None) -> tuple[float, ...]:
    raw = {} if field is None else tomllib.loads(Path(field).read_text())
    for z in raw.get("terrain", []):
        if z["kind"] == "bump" and "lip" in z:
            return tuple(z[k] for k in BUMP_SHAPE)
    return OLD_BUMP


@lru_cache(maxsize=16)
def bumper_record(
    on: bool,
    detected: bool,
    table: str | None = None,
    tagged_field: str | None = None,
    sensed_only: bool = False,
    sweeps: Sweeps = NO_SWEEPS,
    *,
    field: str | None = None,
) -> np.ndarray:
    """`tagged_field`: the field file whose tags `pose_error` sees; None switches that off.
    `field`: the one whose bumps are driven over."""
    out = np.zeros(1, BUMPERS)
    r = out[0]
    r["on"], r["detected"], r["touch_gap"] = on, detected, TOUCH_GAP
    r["sensed_only"], r["sweeps"] = sensed_only, sweeps.flat()
    if tagged_field is not None:
        t = tags(tagged_field)
        r["pose_error"], r["n_tags"], r["tags"][: len(t)] = 1, len(t), t
    if not on:
        return out
    t = load_robots(table)
    n = len(t.names)
    if n > MAX_KINDS:
        raise ValueError(f"{n} robots in the table, at most {MAX_KINDS}")
    # A robot's top speed is the arena's to draw, and its commands are clipped to it there.
    r["motor"] = motor()._replace(max_vel=1e9, max_omega=1e9)
    r["bump_shape"] = shape = _bump_shape(field)
    r["bump"], r["kinds"] = load_bump(shape[2]), n
    r["cdf"] = r["our_cdf"] = 1.0
    r["cdf"][: n - 1] = np.cumsum(t.weight)[:-1]
    r["our_cdf"][: n - 1] = np.cumsum(t.ours)[:-1]
    r["half"][:n], r["mass"][:n], r["moi"][:n] = 0.5 * t.size.max(1), t.mass, t.moi
    for k, a in t.shapes._asdict().items():
        r[k][:n] = a
    return out


@njit
def equip(w, B, i, kind, ranges, noise):
    """A real robot's outline and the torque plant for slot `i`, whose mass, inertia and tyres the
    arena has drawn. `ranges` (5, 2): efficiency, module spread, open-circuit voltage, pack
    resistance, module angle error; `noise` (3, 4) in [0, 1]."""
    e, spread, voc, rpack, angle = ranges
    w.b_kind[0, i] = kind
    w.b_touch[0, i] = 0
    w.half[i] = B.half[kind]
    for own, given, slot in ((w.mass, B.mass, 6), (w.moi, B.moi, 7)):
        if not math.isnan(given[kind]):
            own[i] = w.plant[i, slot] = given[kind]
    whole = e[0] + noise[2, 0] * (e[1] - e[0])
    for m in range(4):
        w.b_efficiency[0, i, m] = whole + (2.0 * noise[0, m] - 1.0) * spread[1]
        w.b_offset[0, i, m] = (2.0 * noise[1, m] - 1.0) * math.radians(angle[1])
        w.b_steer[0, i, m] = w.plant[i, 4]
    w.b_voc[0, i] = w.b_vbus[0, i] = voc[0] + noise[2, 1] * (voc[1] - voc[0])
    w.b_rpack[0, i] = rpack[0] + noise[2, 2] * (rpack[1] - rpack[0])
    w.b_amps[0, i] = IDLE_AMPS
    w.b_cof[0, i], w.b_mass[0, i], w.b_moi[0, i] = w.plant[i, 5], w.mass[i], w.moi[i]
    # What a driver is told of its robot's acceleration: the measured value, scaled by this one's
    # drivetrain and mass.
    w.plant[i, 2] = _A0 * whole / w.mass[i]


@njit
def bodies(w, F, B, cs, held=None):
    """Moves every robot one tick under the commands in `w.b_eff` (field axes) and lists the
    contacts in `cs` as `contact.solve_contacts` leaves them; returns how many."""
    n = w.n
    S = ph.State(w.b_pose, w.b_vel, w.b_az, w.b_set_az, w.b_set_v, w.b_queue, w.b_eff, w.b_whole,
                 w.b_flag, w.b_vbus, w.b_brown, w.b_recover, w.b_touch, w.b_hit, w.b_seed,
                 w.b_kind, w.b_n)  # fmt: skip
    P = ph.Plant(w.b_mass, w.b_moi, w.b_cof, w.b_efficiency, w.b_voc, w.b_rpack, w.b_steer,
                 w.b_offset, w.b_whole, w.b_amps, w.b_friction, w.b_friction, w.b_friction,
                 w.b_friction)  # fmt: skip
    q = B.motor
    M = ph.Motor(q[0], q[1], q[2], q[3], q[4], q[5], q[6], q[7], q[8], q[9], q[10], q[11], q[12],
                 q[13], q[14], q[15], q[16], q[17])  # fmt: skip
    Sh = ph.Shapes(B.verts, B.count, B.radius, B.soft, B.parts, B.reach, B.tall)
    Fd = ph.Field(F.solid_v, F.solid_h, F.solid_n, F.solid_n.shape[0], F.bump_box, B.bump_shape[0],
                  B.bump_shape[1], B.bump_shape[2])  # fmt: skip
    crosses = np.ones(n, np.bool_)
    crosses[0] = F.bump_mps > 0.0
    w.b_n[0], w.b_friction[0] = n, w.friction
    for i in range(n):
        S.pose[0, i, 0], S.pose[0, i, 1], S.pose[0, i, 2] = w.x[i], w.y[i], w.yaw[i]
        S.vel[0, i, 0], S.vel[0, i, 1], S.vel[0, i, 2] = w.vx[i], w.vy[i], w.w[i]
        for m in range(4):
            S.az[0, i, m] = w.az[i, m]
        # A missed control tick holds the wheel targets. Repeating the field command
        # would turn the wheels again as the chassis rotates.
        if held is None or not held[i]:
            ph.setpoints(S, M, 0, i, ph.drive_yaw(S, 0, i))
    L = np.empty((min(cs.shape[0], 48), ph.LOG))
    count = ph.substeps(S, P, M, Sh, Fd, B.bump, 0, crosses, B.touch_gap, L)
    for i in range(n):
        w.x[i], w.y[i], w.yaw[i] = S.pose[0, i, 0], S.pose[0, i, 1], S.pose[0, i, 2]
        w.vx[i], w.vy[i], w.w[i] = S.vel[0, i, 0], S.vel[0, i, 1], S.vel[0, i, 2]
        for m in range(4):
            w.az[i, m] = S.az[0, i, m]
    for k in range(count):
        c, o = cs[k], L[k]
        c.a, c.b = max(int(o[0]), -1), int(o[1])
        c.px, c.py, c.nx, c.ny, c.gap = o[2], o[3], o[4], o[5], o[6]
        c.closing, c.push_a, c.push_b = max(o[7], 0.0), o[8], o[9]
        c.line_a, c.line_b, c.line = o[10], o[11], o[10] + o[11]
        c.jn, c.jt = o[12], 0.0
    return count
