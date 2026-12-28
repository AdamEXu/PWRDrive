"""Balls that touch nothing but the carpet, solved one by one outside MuJoCo.

Most balls of a match lie or roll on open carpet, and MuJoCo's solver takes them through its whole
constraint machinery on every substep. Such a ball is one contact with four pyramid rows, whose
minimum a few Newton steps in three variables find exactly. `lift` finds these balls, hands MuJoCo
their contact force as `qfrc_applied` and switches their geoms off; `land` undoes that after the
step. The answer is MuJoCo's own to rounding (tests/test_carpet.py). `data.contact` has no entry for
these balls.
"""

from __future__ import annotations

import ctypes
import math

import llvmlite.binding as llvm
import mujoco
import numpy as np
from numba import types

from pwrdrive.core.exact import mujoco_library, njit
from pwrdrive.core.fuel import FuelState, FuelSystem

llvm.add_symbol(
    "mju_quatIntegrate", ctypes.cast(mujoco_library().mju_quatIntegrate, ctypes.c_void_p).value
)
_quat_integrate = types.ExternalFunction(
    "mju_quatIntegrate", types.void(types.voidptr, types.voidptr, types.float64)
)

BALL = np.dtype([(k, "f8") for k in (
    "radius", "mass", "inertia", "damping", "gravity", "friction", "solimp0", "solimp1", "width",
    "stiffness", "damper", "diag", "dt", "cell",
)] + [("q", "i8"), ("v", "i8")])  # fmt: skip

_CLEAR = 1e-3  # m of air around a ball that still counts as touching
_ROUNDS = 30
_MIN_FRICTION = 1e-3  # MuJoCo clamps at 1e-5; rounding in `_solve` grows as 1 / friction**2
_MIN_ITERATIONS = 10  # below about 6, MuJoCo stops short of the minimum `_solve` finds
_IN_PLAY = int(FuelState.IN_PLAY)
_NO_FORCE = (0.0, 0.0, 0.0, True)


@njit
def _solve(n0, a0, b0, m_n, m_t, d, mu, rn, r1, r2):
    """The acceleration (normal, two tangents) that minimises MuJoCo's cost for one pyramidal
    contact, and whether it was found. A row pushes only where its residual is negative."""
    n, a, b = n0, a0, b0
    for _ in range(_ROUNDS):
        e1, e2 = n + mu * a - rn - mu * r1, n - mu * a - rn + mu * r1
        e3, e4 = n + mu * b - rn - mu * r2, n - mu * b - rn + mu * r2
        s1, s2, s3, s4 = int(e1 < 0), int(e2 < 0), int(e3 < 0), int(e4 < 0)
        gn = m_n * (n - n0) + d * (s1 * e1 + s2 * e2 + s3 * e3 + s4 * e4)
        ga = m_t * (a - a0) + d * mu * (s1 * e1 - s2 * e2)
        gb = m_t * (b - b0) + d * mu * (s3 * e3 - s4 * e4)
        haa, hbb = m_t + d * mu * mu * (s1 + s2), m_t + d * mu * mu * (s3 + s4)
        hna, hnb = d * mu * (s1 - s2), d * mu * (s3 - s4)
        hnn = m_n + d * (s1 + s2 + s3 + s4) - hna * hna / haa - hnb * hnb / hbb
        dn = -(gn - hna * ga / haa - hnb * gb / hbb) / hnn
        da, db = -(ga + hna * dn) / haa, -(gb + hnb * dn) / hbb
        rows = ((e1, dn + mu * da), (e2, dn - mu * da), (e3, dn + mu * db), (e4, dn - mu * db))
        same = True
        for e, de in rows:
            same &= (e + de < 0) == (e < 0)
        if same:
            return n + dn, a + da, b + db, True

        slope0 = m_n * (n - n0) * dn + m_t * ((a - a0) * da + (b - b0) * db)
        curve0 = m_n * dn * dn + m_t * (da * da + db * db)
        lo, hi, t = 0.0, math.inf, 1.0
        for _ in range(20):
            slope, curve = slope0 + t * curve0, curve0
            for e, de in rows:
                if e + t * de < 0:
                    slope += d * (e + t * de) * de
                    curve += d * de * de
            if abs(slope) < 1e-14 * (1.0 + abs(slope0)):
                break
            if slope > 0:
                hi = t
            else:
                lo = t
            t -= slope / curve
            if not lo < t < hi:
                t = 0.5 * (lo + hi) if hi < math.inf else 2.0 * lo
        n, a, b = n + t * dn, a + t * da, b + t * db
        if t * t * (dn * dn + da * da + db * db) < 1e-22 * (1.0 + n * n + a * a + b * b):
            return n, a, b, True
    return n, a, b, False


@njit
def _matrix(w, x, y, z):
    s = 1.0 / math.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w * s, x * s, y * s, z * s
    return (1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
            2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
            2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y))  # fmt: skip


@njit
def _force(c, z, r, v):
    """The carpet's push on a ball at height `z`, and whether it is known."""
    dist = z - c.radius
    if dist >= 0.0:
        return _NO_FORCE
    arm = c.radius + 0.5 * dist
    spin_x = r[0] * v[3] + r[1] * v[4] + r[2] * v[5]
    spin_y = r[3] * v[3] + r[4] * v[4] + r[5] * v[5]
    deep = min(-dist / c.width, 1.0)
    bend = 2 * deep * deep if deep <= 0.5 else 1 - 2 * (1 - deep) * (1 - deep)
    imp = c.solimp0 + bend * (c.solimp1 - c.solimp0)
    give = max(1e-15, (1 - imp) / imp * c.diag)
    free_x, free_y = -c.damping * v[0] / c.mass, -c.damping * v[1] / c.mass
    free_z = -c.damping * v[2] / c.mass - c.gravity
    m_t = 1.0 / (1.0 / c.mass + arm * arm / c.inertia)
    n, a, b, found = _solve(
        free_z, free_x, free_y, c.mass, m_t, 1.0 / (2.0 * c.friction * c.friction * give),
        c.friction, -c.damper * v[2] - c.stiffness * imp * dist,
        -c.damper * (v[0] - spin_y * arm), -c.damper * (v[1] + spin_x * arm),
    )  # fmt: skip
    return m_t * (a - free_x), m_t * (b - free_y), c.mass * (n - free_z), found


@njit
def _outline(c, colliders, geom_pos, geom_quat, boxes):
    """Per robot, the box around its colliders in its own frame, grown by a ball."""
    ids, owner, centre, half = colliders
    boxes[:, :3], boxes[:, 3:] = math.inf, -math.inf
    for k in range(len(ids)):
        p, q, box = geom_pos[ids[k]], geom_quat[ids[k]], boxes[owner[k]]
        r = _matrix(q[0], q[1], q[2], q[3])
        for j in range(3):
            at, reach = p[j], c.radius + _CLEAR
            for i in range(3):
                at += r[3 * j + i] * centre[k, i]
                reach += abs(r[3 * j + i]) * half[k, i]
            box[j], box[3 + j] = min(box[j], at - reach), max(box[3 + j], at + reach)


@njit
def _inside(box, x, y, z):
    return box[0] < x < box[3] and box[1] < y < box[4] and box[2] < z < box[5]


@njit
def _near_robot(robots, boxes, qpos, x, y, z):
    for k in range(len(robots)):
        q, box = robots[k], boxes[k]
        dx, dy, dz = x - qpos[q], y - qpos[q + 1], z - qpos[q + 2]
        far = 0.0
        for j in range(3):
            far += max(box[j] * box[j], box[3 + j] * box[3 + j])
        if dx * dx + dy * dy + dz * dz > far:
            continue
        r = _matrix(qpos[q + 3], qpos[q + 4], qpos[q + 5], qpos[q + 6])
        if _inside(box, r[0] * dx + r[3] * dy + r[6] * dz, r[1] * dx + r[4] * dy + r[7] * dz,
                   r[2] * dx + r[5] * dy + r[8] * dz):  # fmt: skip
            return True
    return False


@njit
def _cell(c, grid, x, y):
    return (min(max(int(x / c.cell) + 1, 0), grid.shape[0] - 1),
            min(max(int(y / c.cell) + 1, 0), grid.shape[1] - 1))  # fmt: skip


@njit
def _near_ball(c, head, following, qpos, ball, i, j, x, y, z):
    reach = (2.0 * c.radius + _CLEAR) ** 2
    for ii in range(max(i - 1, 0), min(i + 2, head.shape[0])):
        for jj in range(max(j - 1, 0), min(j + 2, head.shape[1])):
            other = head[ii, jj]
            while other >= 0:
                q = c.q + 7 * other
                away = (qpos[q] - x) ** 2 + (qpos[q + 1] - y) ** 2 + (qpos[q + 2] - z) ** 2
                if other != ball and away < reach:
                    return True
                other = following[other]
    return False


@njit
def lift(c, state, states, balls, robots, colliders, field, scratch):
    qpos, qvel, applied, pushed, contype, conaffinity, geom_pos, geom_quat = state
    geoms, bodies = balls
    walls, walled = field
    alone, quats, head, following, boxes = scratch
    _outline(c, colliders, geom_pos, geom_quat, boxes)
    head[:] = -1
    for b in range(len(geoms)):
        if states[b] == _IN_PLAY:
            i, j = _cell(c, head, qpos[c.q + 7 * b], qpos[c.q + 7 * b + 1])
            following[b], head[i, j] = head[i, j], b
    for b in range(len(geoms)):
        alone[b] = False
        q, v = c.q + 7 * b, c.v + 6 * b
        x, y, z = qpos[q], qpos[q + 1], qpos[q + 2]
        if states[b] != _IN_PLAY or z < 0.5 * c.radius or pushed[bodies[b]].any():
            continue
        i, j = _cell(c, head, x, y)
        if walled[i, j]:
            hit = False
            for k in range(len(walls)):
                hit |= _inside(walls[k], x, y, z)
            if hit:
                continue
        if _near_robot(robots, boxes, qpos, x, y, z):
            continue
        if _near_ball(c, head, following, qpos, b, i, j, x, y, z):
            continue
        r = _matrix(qpos[q + 3], qpos[q + 4], qpos[q + 5], qpos[q + 6])
        fx, fy, fz, found = _force(c, z, r, qvel[v : v + 6])
        if not found:
            continue
        arm = 0.5 * (c.radius + z)
        tx, ty = arm * fy, -arm * fx
        applied[v], applied[v + 1], applied[v + 2] = fx, fy, fz
        applied[v + 3] = r[0] * tx + r[3] * ty
        applied[v + 4] = r[1] * tx + r[4] * ty
        applied[v + 5] = r[2] * tx + r[5] * ty
        contype[geoms[b]] = conaffinity[geoms[b]] = 0
        alone[b] = True
        for k in range(4):
            quats[b, k] = qpos[q + 3 + k]


@njit
def land(c, state, states, balls, robots, colliders, field, scratch):
    qpos, qvel, applied, _, contype, conaffinity, _, _ = state
    alone, quats = scratch[0], scratch[1]
    for b in range(len(alone)):
        if not alone[b]:
            continue
        q, v = c.q + 7 * b + 3, c.v + 6 * b
        # MuJoCo turns a body under an applied torque by the mean of its old and new spin, but one
        # with a contact by the new spin alone.
        for k in range(4):
            qpos[q + k] = quats[b, k]
        _quat_integrate(qpos[q:].ctypes, qvel[v + 3 :].ctypes, c.dt)
        applied[v : v + 6] = 0.0
        contype[balls[0][b]] = conaffinity[balls[0][b]] = 1


def why_not(model: mujoco.MjModel, fuel: FuelSystem, robot_bodies: list[int]) -> str:
    """What about this model `lift` does not know, "" if nothing."""
    if fuel.pool_size == 0:
        return "no balls"
    o, g = model.opt, int(fuel._geom_ids[0])
    imp0, imp1, width = model.geom_solimp[g, :3]
    if (
        o.cone != mujoco.mjtCone.mjCONE_PYRAMIDAL
        or o.integrator != mujoco.mjtIntegrator.mjINT_IMPLICITFAST
        or o.solver != mujoco.mjtSolver.mjSOL_NEWTON
        or o.iterations < _MIN_ITERATIONS
        or o.impratio != 1.0
        or o.enableflags
        or o.disableflags & ~int(mujoco.mjtDisableBit.mjDSBL_WARMSTART)
        or o.gravity[:2].any()
        or o.density
        or o.viscosity
        or o.wind.any()
    ):
        return "solver settings"
    if (
        model.geom_condim[g] != 3
        or model.geom_solref[g, 0] < 2.0 * o.timestep
        or model.geom_solref[g, 1] <= 0.0
        or not model.geom_friction[g, 0] >= _MIN_FRICTION
        or not mujoco.mjMINIMP <= min(imp0, imp1) <= max(imp0, imp1) <= mujoco.mjMAXIMP
        or not width >= 1e-6
        or tuple(model.geom_solimp[g, 3:]) != (0.5, 2.0)
        or model.geom_margin.any()
    ):
        return "the balls' contact"
    colliding = (model.geom_contype | model.geom_conaffinity) != 0
    colliding[fuel._geom_ids] = False
    moving = model.body_weldid[model.geom_bodyid] != 0
    if not np.isin(model.geom_bodyid[colliding & moving], robot_bodies).all():
        return "a collider that moves on its own"
    if (colliding & (model.geom_type == mujoco.mjtGeom.mjGEOM_PLANE)).sum() != 1:
        return "no carpet, or more than one plane"
    return ""


class Carpet:
    """`before` and `after` go around every `mj_step`; compiled callers use `lift` and `land` with
    `args`."""

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData, fuel: FuelSystem,
                 robot_bodies: list[int], robot_qpos: list[int]):  # fmt: skip
        g, b = int(fuel._geom_ids[0]), int(fuel._body_ids[0])
        r, mu = float(model.geom_size[g, 0]), float(model.geom_friction[g, 0])
        (tc, ratio), (lo, hi, width) = model.geom_solref[g], model.geom_solimp[g, :3]
        cell = 2.0 * r + 0.01
        c = np.array([(
            r, model.body_mass[b], model.body_inertia[b, 0], model.dof_damping[fuel._dof0],
            -model.opt.gravity[2], mu, lo, hi, width, 1.0 / (hi * tc * ratio) ** 2,
            2.0 / (hi * tc), model.body_invweight0[b, 0] * (1.0 + mu * mu), model.opt.timestep,
            cell, fuel._qpos0, fuel._dof0,
        )], BALL)[0]  # fmt: skip

        colliding = (model.geom_contype | model.geom_conaffinity) != 0
        colliding[fuel._geom_ids] = False
        moving = model.body_weldid[model.geom_bodyid] != 0
        solid = model.geom_type != mujoco.mjtGeom.mjGEOM_PLANE
        fixed = np.flatnonzero(colliding & ~moving & solid)
        mounted = np.flatnonzero(colliding & moving)
        centre, half = model.geom_aabb[:, :3], model.geom_aabb[:, 3:]
        walls = np.empty((len(fixed), 6))
        for k, w in enumerate(fixed):
            turn = data.geom_xmat[w].reshape(3, 3)
            at, reach = data.geom_xpos[w] + turn @ centre[w], np.abs(turn) @ half[w] + r + _CLEAR
            walls[k] = *(at - reach), *(at + reach)
        plane = np.flatnonzero(colliding & ~solid)[0]
        size = data.geom_xpos[plane] + model.geom_size[plane]
        head = np.empty((int(size[0] / cell) + 3, int(size[1] / cell) + 3), np.int64)
        walled = np.zeros(head.shape, bool)
        for w in walls:
            (i0, j0), (i1, j1) = _cell(c, head, w[0], w[1]), _cell(c, head, w[3], w[4])
            walled[i0 : i1 + 1, j0 : j1 + 1] = True

        self._made_from = model, data, fuel, robot_bodies, robot_qpos
        n, owner = fuel.pool_size, {body: i for i, body in enumerate(robot_bodies)}
        self.args = (
            c,
            (data.qpos, data.qvel, data.qfrc_applied, data.xfrc_applied, model.geom_contype,
             model.geom_conaffinity, model.geom_pos, model.geom_quat),
            fuel.state,
            (fuel._geom_ids.astype(np.int64), fuel._body_ids.astype(np.int64)),
            np.array(robot_qpos, np.int64),
            (mounted, np.array([owner[int(model.geom_bodyid[g])] for g in mounted], np.int64),
             centre[mounted], half[mounted]),
            (walls, walled),
            (np.zeros(n, bool), np.empty((n, 4)), head, np.empty(n, np.int64),
             np.empty((len(robot_qpos), 6))),
        )  # fmt: skip
        self.alone = self.args[-1][0]

    def __reduce__(self):
        """Built anew in a copy, for the reason `Substeps` is."""
        return Carpet, self._made_from

    def before(self) -> None:
        lift(*self.args)

    def after(self) -> None:
        land(*self.args)
