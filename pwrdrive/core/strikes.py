"""Where a ball on its arc first meets the field, for both simulators."""

from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np

from pwrdrive.core.ballistics import G
from pwrdrive.jit_cache import nb

njit = nb.njit(cache=True, error_model="numpy")

CLOSE = 5e-4  # m
LIDS = {"red": 0, "blue": 1}


class Parts(NamedTuple):
    """The field's boxes that a flying ball can meet, and which hub's opening each one closes."""

    pos: np.ndarray
    half: np.ndarray
    rot: np.ndarray
    lid: np.ndarray  # one of LIDS, or -1


NONE = Parts(np.zeros((0, 3)), np.zeros((0, 3)), np.zeros((0, 9)), np.zeros(0, np.int64))


def parts(model, above: float) -> Parts:
    """The boxes of the compiled `model` that reach higher than `above`."""
    import mujoco

    pos, half, rot, lid = [], [], [], []
    for g in range(model.ngeom):
        name = model.geom(g).name
        if model.geom_type[g] != mujoco.mjtGeom.mjGEOM_BOX or name.startswith("robot"):
            continue
        if not model.geom_contype[g]:
            continue
        m = np.zeros(9)
        mujoco.mju_quat2Mat(m, model.geom_quat[g])
        at = model.geom_pos[g] + model.body_pos[model.geom_bodyid[g]]
        if at[2] + np.abs(m[6:]) @ model.geom_size[g] <= above:
            continue
        pos.append(at)
        half.append(model.geom_size[g].copy())
        rot.append(m)
        side = name.split("_")[1] if name.startswith("hub_") and "_top" in name else ""
        lid.append(LIDS.get(side, -1))
    return Parts(np.array(pos), np.array(half), np.array(rot), np.array(lid, np.int64))


@njit
def _gap(P, k, x, y, z):
    R, h = P.rot[k], P.half[k]
    dx, dy, dz = x - P.pos[k, 0], y - P.pos[k, 1], z - P.pos[k, 2]
    a = max(abs(R[0] * dx + R[3] * dy + R[6] * dz) - h[0], 0.0)
    b = max(abs(R[1] * dx + R[4] * dy + R[7] * dz) - h[1], 0.0)
    c = max(abs(R[2] * dx + R[5] * dy + R[8] * dz) - h[2], 0.0)
    return math.sqrt(a * a + b * b + c * c)


@njit
def in_hexagon(dx, dy, flat):
    """Whether a point is inside a hexagon with two sides along x, `flat` from its middle."""
    a, b = abs(dx), abs(dy)
    return b <= flat and 0.8660254037844386 * a + 0.5 * b <= flat


@njit
def _over_opening(P, k, x, y, z):
    top = P.pos[k, 2] + P.half[k, 2]
    return z > top and in_hexagon(x - P.pos[k, 0], y - P.pos[k, 1], P.half[k, 1])


@njit
def first_strike(P, x, y, z, u, v, w, radius, open_lid):
    """Share of the way (u, v, w) from (x, y, z) at which a ball touches one of `P`, 2.0 if none.
    `open_lid`: the hub into whose opening it falls, which is open from above only."""
    far = math.sqrt(u * u + v * v + w * w)
    best = 2.0
    for k in range(P.pos.shape[0]):
        h = P.half[k]
        near = radius + far + math.sqrt(h[0] * h[0] + h[1] * h[1] + h[2] * h[2])
        dx, dy, dz = x - P.pos[k, 0], y - P.pos[k, 1], z - P.pos[k, 2]
        if dx * dx + dy * dy + dz * dz > near * near:
            continue
        gone = 0.0
        while gone <= far and gone < best * far:
            s = gone / far if far > 0.0 else 0.0
            at = (x + s * u, y + s * v, z + s * w)
            gap = _gap(P, k, *at) - radius
            if gap < CLOSE:
                if open_lid < 0 or P.lid[k] != open_lid or not _over_opening(P, k, *at):
                    best = min(best, s)
                break
            gone += gap
    return best


@njit
def arc_strike(P, x, y, z, u, v, w, radius, open_lid, dt, down_to):
    """Seconds after launch at which a ball meets one of `P`, -1.0 if it falls below `down_to`."""
    for k in range(10_000):
        s = first_strike(P, x, y, z, u * dt, v * dt, w * dt - 0.5 * G * dt * dt, radius, open_lid)
        if s <= 1.0:
            return (k + s) * dt
        x, y, z = x + u * dt, y + v * dt, z + w * dt - 0.5 * G * dt * dt
        w -= G * dt
        if w < 0.0 and z <= down_to:
            break
    return -1.0
