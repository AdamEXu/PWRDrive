"""The physics substeps of a control tick, compiled: the drive's forces, our intake's and `mj_step`
in one call that never takes Python's lock, for which a drawing thread would make it wait.

`SwerveDrivetrain.apply_substep` and `OurIntake.apply_substep` stay the reference. This does their
arithmetic in their order, fused where numpy's libraries fuse on arm64, so that on a Mac the robots
and the balls move the same to the last bit (tests/test_substeps.py). What it does not cover
(`why_not`) runs there.
"""

from __future__ import annotations

import ctypes
import functools
import math
from collections.abc import Iterable

import llvmlite.binding as llvm
import mujoco
import numpy as np
from mujoco.introspect import ast_nodes, structs
from numba import types
from numba.extending import intrinsic

from pwrdrive.core import drivetrain
from pwrdrive.core.carpet import Carpet, land, lift
from pwrdrive.core.drivetrain import (
    _EPS_V,
    _MIN_GROUND_NZ,
    _RAY_GROUPS,
    _RAY_START_H,
    _SUPPORT_TAPER,
    _TREAD_TOUCH,
    SwerveDrivetrain,
)
from pwrdrive.core.exact import fma, mujoco_library, njit, python_hypot, sin
from pwrdrive.core.model import our_roller_pose
from pwrdrive.core.our_intake import OurIntake
from pwrdrive.jit_cache import nb

_SIZES = {"int": 4, "float": 4, "char": 1, "mjtByte": 1, "mjtBool": 1, "mjtNum": 8, "mjtSize": 8,
          "size_t": 8, "uintptr_t": 8, "uint64_t": 8}  # fmt: skip


def _size(kind) -> tuple[int, int]:
    """(size, alignment) of a C type as `mujoco.introspect` describes it."""
    if isinstance(kind, ast_nodes.PointerType):
        return 8, 8
    if isinstance(kind, ast_nodes.ArrayType):
        size, align = _size(kind.inner_type)
        return size * math.prod(kind.extents), align
    if kind.name in _SIZES:
        return _SIZES[kind.name], _SIZES[kind.name]
    return _layout(kind.name)[1:]


@functools.cache
def _layout(struct: str) -> tuple[dict[str, int], int, int]:
    """({field: offset}, size, alignment) of a MuJoCo struct."""
    at, widest, offsets = 0, 1, {}
    for f in structs.STRUCTS[struct].fields:
        size, align = _size(f.type)
        at = -(-at // align) * align
        offsets[f.name] = at
        at, widest = at + size, max(widest, align)
    return offsets, -(-at // widest) * widest, widest


_CON, _CON_SIZE, _ = _layout("mjContact")
CONTACT = np.dtype({
    "names": ["normal", "at", "dim", "g1", "g2", "efc"],
    "formats": [("f8", 3), ("f8", 3), "i4", "i4", "i4", "i4"],
    "offsets": [_CON["frame"], _CON["pos"], _CON["dim"], _CON["geom"], _CON["geom"] + 4,
                _CON["efc_address"]],
    "itemsize": _CON_SIZE,
}, align=True)  # fmt: skip
_NCON, _CONTACTS, _EFC = (_layout("mjData")[0][k] for k in ("ncon", "contact", "efc_force"))


for _name in ("mj_step", "mj_ray", "mju_rotVecQuat", "mju_quat2Mat"):
    llvm.add_symbol(_name, ctypes.cast(getattr(mujoco_library(), _name), ctypes.c_void_p).value)

_P = types.voidptr
_mj_step = types.ExternalFunction("mj_step", types.void(_P, _P))
_mj_ray = types.ExternalFunction(
    "mj_ray", types.float64(_P, _P, _P, _P, _P, types.int32, types.int32, _P, _P)
)
_rot_vec_quat = types.ExternalFunction("mju_rotVecQuat", types.void(_P, _P, _P))
_quat2mat = types.ExternalFunction("mju_quat2Mat", types.void(_P, _P))


@intrinsic
def _pointer(typingctx, address):
    def codegen(context, builder, sig, args):
        return builder.inttoptr(args[0], context.get_value_type(_P))

    return _P(types.int64), codegen


DRIVE = np.dtype([(k, "f8") for k in (
    "rest", "up_floor", "up_full", "up_zero", "cap_scale", "lever", "steer_cap", "steer_dead",
    "kp", "kv", "resistance", "volts_per_mps", "stator", "supply", "alpha", "floor", "recover",
    "recover_s", "ceiling", "lateral", "max_vel", "max_omega", "clamp_vel", "clamp_omega",
)] + [("delay", "i8"), ("first_fuel", "i8"), ("pyramidal", "?"),
      ("drag_at_contact", "?")])  # fmt: skip
ROLLER = np.dtype([(k, "f8") for k in (
    "half_width", "radius", "plate0", "plate1", "plate_radius", "surface_speed", "reverse_speed",
    "force", "mass", "stiffness", "damping", "friction", "centring", "centring_band",
    "plate_stiffness", "ball_r", "m_contact",
)] + [(k, "i8") for k in ("body", "q", "v", "ball_q", "ball_v")])  # fmt: skip


@njit
def _wrap(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


@njit
def _clip(x, lo, hi):
    return min(max(x, lo), hi)


@njit
def _rays(model, data, d, bodies, xpos, xmat, probes, body_of, support):
    down, start = np.array((0.0, 0.0, -1.0)), np.empty(3)
    hit, null = np.zeros(1, np.int32), _pointer(0)
    for i in range(bodies.shape[0]):
        p, r = xpos[bodies[i]], xmat[bodies[i]]
        for k in range(4):
            lx, ly, lz = probes[k]
            start[0] = p[0] + r[0] * lx + r[1] * ly + r[2] * lz
            start[1] = p[1] + r[3] * lx + r[4] * ly + r[5] * lz
            start[2] = p[2] + r[6] * lx + r[7] * ly + r[8] * lz + _RAY_START_H
            far = _mj_ray(model, data, start.ctypes, down.ctypes, _RAY_GROUPS.ctypes, 1, bodies[i],
                          hit.ctypes, null)  # fmt: skip
            if far < 0.0 or hit[0] < 0 or body_of[hit[0]] >= d.first_fuel:
                support[i, k] = 0.0
            else:
                gap = far - _RAY_START_H
                support[i, k] = _clip(1.0 - (gap - _TREAD_TOUCH) / _SUPPORT_TAPER, 0.0, 1.0)


@njit
def _push(c, efc, pyramidal):
    push = 0.0
    if c.efc >= 0:
        for e in range(max(2 * (c.dim - 1), 1) if pyramidal else 1):
            push += efc[c.efc + e]
    return push


@njit
def _note_hits(con, efc, pyramidal, dt, arm, hits, count):
    """`Sim._note_hits`"""
    for k in range(con.shape[0]):
        c = con[k]
        if not (arm[c.g1] or arm[c.g2]):
            continue
        r = 0
        while r < count[0] and not (hits[r, 0] == c.g1 and hits[r, 1] == c.g2):
            r += 1
        if r == len(hits):
            continue
        if r == count[0]:
            count[0] += 1
            hits[r, 0], hits[r, 1], hits[r, 8] = c.g1, c.g2, 0.0
            for j in range(3):
                hits[r, 2 + j], hits[r, 5 + j] = c.normal[j], c.at[j]
        hits[r, 8] += abs(_push(c, efc, pyramidal)) * dt


@njit
def _loads(con, efc, d, bodies, body_of, module, frame, drag_mu, total, touched, wheel, belly,
           drag, drag_at, xipos):  # fmt: skip
    """What `_normal_force` and `_load_share` read off the contacts, in one pass over them."""
    total[:], touched[:], wheel[:], belly[:], drag[:] = 0.0, False, 0.0, 0.0, 0.0
    drag_at[:] = 0.0
    for k in range(con.shape[0]):
        c = con[k]
        a, b = body_of[c.g1], body_of[c.g2]
        if max(a, b) >= d.first_fuel:
            continue
        nz = c.normal[2]
        load, level = abs(_push(c, efc, d.pyramidal) * nz), abs(nz) >= _MIN_GROUND_NZ
        if level:
            for i in range(bodies.shape[0]):
                if a == bodies[i] or b == bodies[i]:
                    touched[i] = True
                    total[i] += load
        m = module[c.g1] if module[c.g1] >= 0 else module[c.g2]
        if m >= 0:
            wheel[m // 4, m % 4] += load
        f, mu = frame[c.g1], drag_mu[c.g2]
        if f < 0:
            f, mu = frame[c.g2], drag_mu[c.g1]
        if f >= 0 and level:
            belly[f] += load
            brake = load * mu
            drag[f] += brake
            if d.drag_at_contact:
                for j in range(3):
                    drag_at[f, j] += brake * (c.at[j] - xipos[bodies[f], j])
    for i in range(bodies.shape[0]):
        for j in range(3):
            drag_at[i, j] /= max(drag[i], 1e-12)


@njit
def _drive(first, dt, d, plant, bank, out, seen, cmd, hold, amps, geometry, bodies, dofs, xpos,
           xmat, qvel, applied, total, touched):  # fmt: skip
    weight, most_normal, tipped, cof, mass, moi, per_amp, voc, rpack, steer, offset = plant
    az, az_cmd, v_cmd, chassis, vbus, brown, recover_t, brownouts, head = bank
    force, slip, az_err, speed_cmd, speed, current, volts_out = out
    vel, omega, clamped, vel_body, yaw_cs, auth, normal, cy, sy, support, cap_m, wheel, belly, \
        share, drag, drag_at = seen  # fmt: skip
    xy, patch = geometry
    length = az_cmd.shape[1]
    if first:
        head[()] += 1
    slot, held = head[()] % length, (head[()] - d.delay) % length
    for i in range(bodies.shape[0]):
        r = xmat[bodies[i]]
        wx, wy, om = qvel[dofs[i]], qvel[dofs[i] + 1], qvel[dofs[i] + 5]
        up = r[8]
        a = _clip((up - d.up_zero) / (d.up_full - d.up_zero), 0.0, 1.0)
        n = 0.0
        if touched[i] or xpos[bodies[i], 2] <= d.rest:
            square = support[i].min() >= 1.0
            floor = weight[i] * up if up >= d.up_floor and square else 0.0
            n = floor if total[i] < floor else min(total[i], most_normal[i])
        h = python_hypot(r[0], r[3])
        c, s = (r[0] / h, r[3] / h) if h > 1e-9 else (1.0, 0.0)
        clamped[i, 0] = _clip(cmd[i, 0], -d.max_vel, d.max_vel)
        clamped[i, 1] = _clip(cmd[i, 1], -d.max_vel, d.max_vel)
        clamped[i, 2] = _clip(cmd[i, 2], -d.max_omega, d.max_omega)
        bx, by = c * wx + s * wy, c * wy - s * wx
        vel[i, 0], vel[i, 1], omega[i], auth[i], normal[i] = wx, wy, om, a, n
        cy[i], sy[i], yaw_cs[i, 0], yaw_cs[i, 1] = c, s, c, s
        vel_body[i, 0], vel_body[i, 1], vel_body[i, 2] = bx, by, om

        quarter = 0.25 * cof[i] * n * d.cap_scale * a
        rest = 0.25 * (1.0 - a) * tipped[i] if n > 0.0 and a < 1.0 else 0.0
        grand = wheel[i, 0] + wheel[i, 1] + wheel[i, 2] + wheel[i, 3] + belly[i]
        share[i] = 0.0 if grand <= 1e-9 else belly[i] / max(grand, 1e-12)
        down = support[i, 0] + support[i, 1] + support[i, 2] + support[i, 3]
        gate = 4.0 * (1.0 - share[i]) / max(down, 1e-12) if down > 1e-9 else 0.0
        for m in range(4):
            cap_m[i, m] = quarter * (support[i, m] * gate) + rest
        cap = cap_m[i, 0] + cap_m[i, 1] + cap_m[i, 2] + cap_m[i, 3]

        if first:
            ex = _clip(a * clamped[i, 0], -d.clamp_vel, d.clamp_vel)
            ey = _clip(a * clamped[i, 1], -d.clamp_vel, d.clamp_vel)
            ew = _clip(a * clamped[i, 2], -d.clamp_omega, d.clamp_omega)
            chassis[i, 0, 0], chassis[i, 0, 1], chassis[i, 0, 2] = ex, ey, ew
            tx, ty = c * ex + s * ey, -s * ex + c * ey
            for m in range(4):
                if hold[i]:
                    az_cmd[i, slot, m] = az_cmd[i, (slot - 1) % length, m]
                    v_cmd[i, slot, m] = v_cmd[i, (slot - 1) % length, m]
                    continue
                mx, my = tx - ew * xy[m, 1], ty + ew * xy[m, 0]
                to, want = math.atan2(my, mx), math.hypot(mx, my)
                if abs(_wrap(to - az[i, m])) > math.pi / 2.0:
                    to, want = _wrap(to + math.pi), -want
                az_cmd[i, slot, m], v_cmd[i, slot, m] = to, want

        vb = vbus[i]
        power = 0.0
        for m in range(4):
            err = _wrap(az_cmd[i, held, m] - az[i, m])
            turn = err * (1.0 - math.exp(-steer[i, m] * dt))
            turn = _clip(turn, -(d.steer_cap * dt), d.steer_cap * dt)
            if abs(err) < d.steer_dead:
                turn = 0.0
            az[i, m] = _wrap(az[i, m] + turn)
            theta = az[i, m] + offset[i, m]
            ca, sa = math.cos(theta), sin(theta)
            gx, gy = bx - om * xy[m, 1], by + om * xy[m, 0]
            roll, side = gx * ca + gy * sa, gy * ca - gx * sa

            want, inv = v_cmd[i, held, m], 1.0 / d.resistance
            bemf = d.volts_per_mps * roll
            volts = _clip(d.kv * want + d.kp * (want - roll), -vb, vb)
            amp = _clip((volts - bemf) * inv, -d.stator, d.stator)
            volts, limit = bemf + amp * d.resistance, d.supply * vb
            if amp * volts > limit:
                sign = 1.0 if amp > 0.0 else -1.0
                e = bemf * sign
                root = sign * (-e + math.sqrt(e * e + 4.0 * d.resistance * limit)) * (0.5 * inv)
                amp = _clip(root, -d.stator, d.stator)
                volts = bemf + amp * d.resistance
            if brown[i]:
                amp = 0.0
            power += amp * volts

            grip = cof[i] * (cap_m[i, m] / cof[i])
            along, across = per_amp[i, m] * amp, -d.lateral * side
            push = _clip(along, -grip, grip)
            left = math.sqrt(max(grip * grip - push * push, 0.0))
            pull = _clip(across, -left, left)
            force[i, m, 0], force[i, m, 1] = push * ca - pull * sa, push * sa + pull * ca
            slip[i, m] = push != along or pull != across
            az_err[i, m], speed_cmd[i, m], speed[i, m], current[i, m] = err, want, roll, amp

        load = power / max(vb, 1e-6) + (0.0 if brown[i] else amps[i])
        goal = _clip(voc[i] - rpack[i] * load, 0.0, d.ceiling)
        volts_out[i] = vb
        vbus[i] += d.alpha * (goal - vb)
        if not brown[i] and vbus[i] < d.floor:
            brown[i] = True
            brownouts[i] += 1
        above = vbus[i] >= d.recover
        recover_t[i] = recover_t[i] + dt if above else 0.0
        if above and recover_t[i] >= d.recover_s:
            brown[i] = False

        fx = fy = tx = ty = tz = 0.0
        for m in range(4):
            px, py = force[i, m, 0], force[i, m, 1]
            qx, qy = c * px - s * py, s * px + c * py
            lx, ly, lz = patch[m]
            ax = fma(r[2], lz, r[0] * lx) + r[1] * ly
            ay = fma(r[5], lz, r[3] * lx) + r[4] * ly
            a_z = fma(r[8], lz, r[6] * lx) + r[7] * ly
            fx, fy = fx + qx, fy + qy
            tx, ty, tz = tx + a_z * qy, ty + a_z * qx, tz + (ax * qy - ay * qx)
        size, twist, most = math.hypot(fx, fy), abs(tz), cap * d.lever
        scale = min(cap / max(size, 1e-12) if size > cap else 1.0,
                    most / max(twist, 1e-12) if twist > most else 1.0)  # fmt: skip
        fx, fy, tx, ty, tz = fx * scale, fy * scale, -tx * scale, ty * scale, tz * scale
        brake = drag[i] * a if n > 0.0 else 0.0
        if brake > 0.0:
            fast = math.hypot(wx, wy)
            f = min(brake, mass[i] * fast / dt) / max(fast, _EPS_V)
            qx, qy = -f * wx, -f * wy
            ax, ay, a_z = drag_at[i]
            fx, fy = fx + qx, fy + qy
            tx, ty, tz = tx - a_z * qy, ty + a_z * qx, tz + (ax * qy - ay * qx)
            t = min(brake * d.lever, moi[i] * abs(om) / dt)
            tz -= t * om / max(abs(om), _EPS_V)
        w = applied[bodies[i]]
        w[0], w[1], w[2], w[3], w[4], w[5] = fx, fy, 0.0, tx, ty, tz


@njit
def _dot(a0, a1, a2, b0, b1, b2):
    return fma(a2, b2, fma(a1, b1, a0 * b0))


@njit
def _to_body(r, x, y, z):
    """`(x, y, z) @ r`"""
    return (_dot(x, y, z, r[0], r[3], r[6]), _dot(x, y, z, r[1], r[4], r[7]),
            _dot(x, y, z, r[2], r[5], r[8]))  # fmt: skip


@njit
def _to_world(r, x, y, z):
    """`r @ (x, y, z)`"""
    return (r[0] * x + r[1] * y + r[2] * z, r[3] * x + r[4] * y + r[5] * z,
            r[6] * x + r[7] * y + r[8] * z)  # fmt: skip


@njit
def _rows_to_world(r, x, y, z, last):
    """A row of `rows @ r.T`, whose last one of an odd number is not fused."""
    if last:
        return _to_world(r, x, y, z)
    return (_dot(x, y, z, r[0], r[1], r[2]), _dot(x, y, z, r[3], r[4], r[5]),
            _dot(x, y, z, r[6], r[7], r[8]))  # fmt: skip


@njit
def _cross(a, b):
    return a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]


@njit
def _block(a, lo, n):
    if n < 8:
        out = 0.0
        for k in range(lo, lo + n):
            out += a[k]
        return out
    r = a[lo : lo + 8].copy()
    whole = n - n % 8
    for k in range(8, whole):
        r[k % 8] += a[lo + k]
    out = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]))
    for k in range(whole, n):
        out += a[lo + k]
    return out


@njit
def _halves(a, lo, n):
    if n <= 128:
        return _block(a, lo, n)
    half = n // 2 - n // 2 % 8
    return _block(a, lo, half) + _block(a, lo + half, n - half)


@njit
def _sum(a):
    """`np.sum`, which adds eight at a time and halves long arrays; up to 480. Numba cannot cache
    a function that calls itself."""
    n = len(a)
    if n <= 128:
        return _block(a, 0, n)
    half = n // 2 - n // 2 % 8
    return _halves(a, 0, half) + _halves(a, half, n - half)


@njit
def _spin_up(c, speed, drive, load, dt):
    want = drive * (c.surface_speed if drive >= 0.0 else c.reverse_speed)
    push = _clip(c.mass * (want - speed[0]) / dt, -c.force, c.force)
    speed[0] += (push - load) * dt / c.mass


@njit
def _let_go(pushed, applied):
    """`OurIntake.let_go`"""
    for k in range(pushed[-1]):
        applied[pushed[k]] = 0.0
    pushed[-1] = 0


@njit
def _roller(c, dt, drive, centre, axis, near, ball_bodies, speed, pushed, qpos, qvel, xipos,
            applied):  # fmt: skip
    """`OurIntake.apply_substep`. `pushed[-1]`: how many of the bodies in it were pushed last."""
    p0, r = qpos[c.q : c.q + 3], np.empty(9)
    _quat2mat(r.ctypes, qpos[c.q + 3 :].ctypes)
    ids, pos, count = np.empty(len(near), np.int64), np.empty((len(near), 3)), 0
    for b in near:
        q = c.ball_q + 7 * b
        x, y, z = _to_body(r, qpos[q] - p0[0], qpos[q + 1] - p0[1], qpos[q + 2] - p0[2])
        if 0.3 < x < 0.8 and abs(y) < c.half_width + 0.12:
            ids[count] = b
            pos[count, 0], pos[count, 1], pos[count, 2] = x, y, z
            count += 1
    if count == 0:
        _spin_up(c, speed, drive, 0.0, dt)
        return
    ids, pos = ids[:count], pos[:count]
    base_v, base_w = _to_body(r, *_three(qvel, c.v)), _three(qvel, c.v + 3)
    vel, spin, world = np.empty((count, 3)), np.empty((count, 3)), np.empty(3)
    for k in range(count):
        v = c.ball_v + 6 * ids[k]
        vel[k, 0], vel[k, 1], vel[k, 2] = _to_body(r, *_three(qvel, v))
        _rot_vec_quat(world.ctypes, qvel[v + 3 :].ctypes, qpos[c.ball_q + 7 * ids[k] + 3 :].ctypes)
        spin[k, 0], spin[k, 1], spin[k, 2] = _to_body(r, world[0], world[1], world[2])

    force, torque = np.zeros((count, 3)), np.zeros((count, 3))
    work, load = np.zeros(3 * count), 0.0
    n, off, any_hit = np.empty((count, 3)), np.empty(3), False
    deep = np.empty(count)
    for k in range(count):
        for j in range(3):
            off[j] = pos[k, j] - centre[j]
        along = _clip(off[0] * axis[0] + off[1] * axis[1] + off[2] * axis[2], -c.half_width,
                      c.half_width)  # fmt: skip
        for j in range(3):
            off[j] -= along * axis[j]
        dist = math.sqrt(off[0] * off[0] + off[1] * off[1] + off[2] * off[2])
        for j in range(3):
            n[k, j] = off[j] / max(dist, 1e-9)
        deep[k] = c.radius + c.ball_r - dist
        any_hit |= deep[k] > 0.0
    if any_hit:
        for k in range(count):
            if deep[k] <= 0.0:
                continue
            m = n[k]
            at = (pos[k, 0] - c.ball_r * m[0], pos[k, 1] - c.ball_r * m[1],
                  pos[k, 2] - c.ball_r * m[2])  # fmt: skip
            swing, wheel = _cross(base_w, at), _cross(axis, m)
            side = _clip(-pos[k, 1] / c.centring_band, -1.0, 1.0)
            arm = (-c.ball_r * m[0], -c.ball_r * m[1], -c.ball_r * m[2])
            own = _cross(spin[k], arm)
            closing, slide = 0.0, 0.0
            for j in range(3):
                body = base_v[j] + swing[j]
                closing += (vel[k, j] - body) * m[j]
                off[j] = body + speed[0] * (wheel[j] + c.centring * side * axis[j])
                off[j] -= vel[k, j] + own[j]
                slide += off[j] * m[j]
            for j in range(3):
                off[j] -= slide * m[j]
            press = max(c.stiffness * deep[k] - c.damping * closing, 0.0)
            rate = math.sqrt(off[0] * off[0] + off[1] * off[1] + off[2] * off[2])
            grip = min(c.friction * press, 0.5 * c.m_contact * rate / dt)
            for j in range(3):
                off[j] = grip * off[j] / max(rate, 1e-9)
                force[k, j] = press * m[j] + off[j]
                work[3 * k + j] = off[j] * wheel[j]
            torque[k, 0], torque[k, 1], torque[k, 2] = _cross(arm, off)
        load = _sum(work)

    for y in (-c.half_width, c.half_width):
        for k in range(count):
            gx, gy = pos[k, 0] - _clip(pos[k, 0], c.plate0, c.plate1), pos[k, 1] - y
            dist = math.sqrt(gx * gx + gy * gy)
            into = c.plate_radius + c.ball_r - dist
            if into > 0.0 and pos[k, 2] < centre[2] + c.radius + c.ball_r:
                mx, my = gx / max(dist, 1e-9), gy / max(dist, 1e-9)
                closing = (vel[k, 0] - base_v[0]) * mx + (vel[k, 1] - base_v[1]) * my
                press = max(c.plate_stiffness * into - c.damping * closing, 0.0)
                force[k, 0] += press * mx
                force[k, 1] += press * my

    _spin_up(c, speed, drive, load, dt)
    hit = [k for k in range(count) if abs(force[k, 0]) + abs(force[k, 1]) + abs(force[k, 2]) > 0.0]
    if len(hit) == 0:
        return
    com = _to_body(r, *_minus(xipos[c.body], p0))
    fx = fy = fz = tx = ty = tz = 0.0
    mx = my = mz = 0.0
    for j, k in enumerate(hit):
        body, last = ball_bodies[ids[k]], len(hit) % 2 == 1 and j == len(hit) - 1
        f, t, w = force[k], torque[k], applied[body]
        push, twirl = _rows_to_world(r, *_three(f, 0), last), _rows_to_world(r, *_three(t, 0), last)
        for i in range(3):
            w[i] += push[i]
            w[3 + i] += twirl[i]
        pushed[j] = body
        turn = _cross((pos[k, 0] - com[0], pos[k, 1] - com[1], pos[k, 2] - com[2]), f)
        fx, fy, fz = fx + f[0], fy + f[1], fz + f[2]
        mx, my, mz = mx + turn[0], my + turn[1], mz + turn[2]
        tx, ty, tz = tx + t[0], ty + t[1], tz + t[2]
    pushed[-1] = len(hit)
    w, back = applied[c.body], _to_world(r, fx, fy, fz)
    twist = _to_world(r, mx + tx, my + ty, mz + tz)
    for j in range(3):
        w[j] -= back[j]
        w[3 + j] -= twist[j]


@njit
def _three(a, k):
    return a[k], a[k + 1], a[k + 2]


@njit
def _minus(a, b):
    return a[0] - b[0], a[1] - b[1], a[2] - b[2]


@njit
def _run(model, data, steps, move, first, dt, d, c, geoms, drive, roller, state,
         total, touched, probes, struck, carpet):  # fmt: skip
    ncon = nb.carray(_pointer(data + _NCON), (1,), np.int32)
    at = nb.carray(_pointer(data + _CONTACTS), (1,), np.int64)
    efc_at = nb.carray(_pointer(data + _EFC), (1,), np.int64)
    qpos, qvel, xpos, xmat, xipos, applied = state
    body_of, module, frame, drag_mu = geoms
    plant, bank, out, seen, cmd, hold, amps, geometry, bodies, dofs = drive
    turning, centre, axis, near, near_at, ball_bodies, speed, pushed = roller
    m, p = _pointer(model), _pointer(data)
    for k in range(steps):
        con = nb.carray(_pointer(at[0]), (ncon[0],), CONTACT)
        efc = nb.carray(_pointer(efc_at[0]), (1 << 30,), np.float64)
        start = first and k == 0
        if start:
            _rays(m, p, d, bodies, xpos, xmat, probes, body_of, seen[9])
        _loads(con, efc, d, bodies, body_of, module, frame, drag_mu, total, touched, seen[11],
               seen[12], seen[14], seen[15], xipos)  # fmt: skip
        _drive(start, dt, d, plant, bank, out, seen, cmd, hold, amps, geometry, bodies, dofs, xpos,
               xmat, qvel, applied, total, touched)  # fmt: skip
        for i in range(len(c)):
            _let_go(pushed[i], applied)
        for i in range(len(c)):
            _roller(c[i], dt, turning[i], centre[i], axis[i], near[near_at[i] : near_at[i + 1]],
                    ball_bodies, speed[i : i + 1], pushed[i], qpos, qvel, xipos,
                    applied)  # fmt: skip
        if move:
            if carpet is not None:
                lift(*carpet)
            _mj_step(m, p)
            if carpet is not None:
                land(*carpet)
            con = nb.carray(_pointer(at[0]), (ncon[0],), CONTACT)
            efc = nb.carray(_pointer(efc_at[0]), (1 << 30,), np.float64)
            _note_hits(con, efc, d.pyramidal, dt, *struck)


def why_not(drive: SwerveDrivetrain) -> str:
    """What about this drivetrain only the reference does, "" if nothing."""
    p = drive._p
    if not drive._module or p.drive_law != "torque":
        return "the chassis tracker"
    if drive._rp.load_transfer_grip:
        return "load transfer in the friction circle"
    if p.drive_ki or not p.steer_optimize or np.ndim(p.steer_delay_ticks):
        return "an integral gain, unoptimized steering or a steer delay per robot"
    return ""


_MJ_RAY, _STEP_MODULES = mujoco.mj_ray, drivetrain.step_modules


def hooked(drive: SwerveDrivetrain) -> bool:
    """Whether a probe has put itself in the reference's place and has to see its calls."""
    replaced = mujoco.mj_ray is not _MJ_RAY or drivetrain.step_modules is not _STEP_MODULES
    return replaced or "apply_substep" in vars(drive)


class Substeps:
    """Stands in for the loop over `apply_substep` and `mj_step` in `Sim.step`. All state stays
    where the reference keeps it, so either can take the next tick."""

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData, drive: SwerveDrivetrain,
                 ours: Iterable[OurIntake], struck: tuple, carpet: Carpet | None):  # fmt: skip
        self.struck = struck
        self.model, self.data, self.drive, self.ours = model, data, drive, tuple(ours)
        self.carpet = carpet
        self.bodies = np.array(drive._body_ids, np.int64)
        self.dofs = np.array(drive._dof_adr, np.int64)
        self.geoms = (np.array(model.geom_bodyid, np.int64), drive._geom_module,
                      drive._geom_frame, drive._geom_drag_mu)  # fmt: skip
        self.total, self.touched = np.zeros(len(self.bodies)), np.zeros(len(self.bodies), bool)
        self.state = (data.qpos, data.qvel, data.xpos, data.xmat, data.xipos, data.xfrc_applied)
        n = len(self.ours)
        self.speed, self.turning = np.zeros(n), np.zeros(n)
        self.centre, self.axis = np.zeros((n, 3)), np.zeros((n, 3))
        self.near_at = np.zeros(n + 1, np.int64)
        fuel = self.ours[0]._fuel if self.ours else None
        self.pushed = np.zeros((n, fuel.pool_size + 1 if fuel else 1), np.int64)
        self.ball_bodies = np.array(fuel.ball_bodies if fuel else (), np.int64)
        self.c = np.array([self._roller_of(o) for o in self.ours], ROLLER)
        self._domain = None

    def __reduce__(self):
        """Built anew in a copy: pickle would turn the views of `mjData` into arrays of their own,
        which MuJoCo neither reads nor writes."""
        return Substeps, (
            self.model, self.data, self.drive, self.ours, self.struck, self.carpet
        )  # fmt: skip

    @staticmethod
    def _roller_of(ours: OurIntake) -> tuple:
        c, fuel = ours.c, ours._fuel
        return (
            c.half_width, c.roller_radius, *c.plate_x, c.plate_radius, c.surface_speed,
            c.reverse_speed, c.roller_force, c.roller_mass, c.stiffness, c.damping,
            c.friction, c.centring, c.centring_band, c.plate_stiffness, ours._r,
            ours._m_contact, ours._body, ours._q, ours._v, fuel.qpos_slice(0).start,
            fuel.dof_slice(0).start,
        )  # fmt: skip

    @staticmethod
    def readable(data: mujoco.MjData) -> bool:
        """Whether `mjData` is laid out as `mujoco.introspect` says. Needs a contact."""
        word = lambda at, kind: kind.from_address(data._address + at).value  # noqa: E731
        c = data.contact
        first = word(_CONTACTS, ctypes.c_int64)
        return (
            data.ncon > 0
            and word(_NCON, ctypes.c_int32) == data.ncon
            and first == c.dist.ctypes.data
            and first + _CON["geom"] == c.geom.ctypes.data
            and first + _CON["efc_address"] == c.efc_address.ctypes.data
            and c.dist.strides[0] == _CON_SIZE
            and word(_EFC, ctypes.c_int64) == data.efc_force.ctypes.data
        )

    def _adopt(self, dt: float) -> None:
        """Parameters that a reset may draw anew."""
        drive, p, rp = self.drive, self.drive._p, self.drive._rp
        n = len(self.bodies)
        kp, _, kv = p.gains_per_mps
        per_wheel = lambda x: np.array(np.broadcast_to(x, (n, 4)), float)  # noqa: E731
        per_robot = lambda x: np.array(np.broadcast_to(x, (n,)), float)  # noqa: E731
        self.d = np.array([(
            drive._rest_z + drive._ground_tol, drive._up_floor, drive._up_full, drive._up_zero,
            rp.traction_cap_scale, rp.module_lever_arm, p.steer_rate_cap, p.steer_deadband, kp, kv,
            p.motor_resistance, p.volts_per_mps, p.drive_stator_limit, p.drive_supply_limit,
            min(1.0, dt / max(p.battery_tau, dt)), p.battery_v_floor, p.battery_v_recover,
            p.battery_recover_s, p.battery_v_ceiling, p.module_lat_kp, rp.max_vel, rp.max_omega,
            p.max_vel, p.max_omega, int(p.steer_delay_ticks), drive._first_fuel_body,
            self.model.opt.cone == mujoco.mjtCone.mjCONE_PYRAMIDAL, drive._drag_at_contact,
        )], DRIVE)[0]  # fmt: skip
        plant = (
            drive._weight, drive._normal_ceiling, drive._tipped_drag, drive._wheel_cof,
            drive._mass, drive._moi, per_wheel(p.force_per_amp), per_robot(p.battery_v_oc),
            per_robot(p.battery_r_pack), per_wheel(p.steer_k), per_wheel(p.angle_offset),
        )  # fmt: skip
        b, o = drive._bank, drive._out
        self.parts = (
            plant,
            (b.azimuth, b.azimuth_cmd, b.speed_cmd, b.chassis_cmd, b.vbus, b.browned_out,
             b.recover_t, b.brownout_count, b.head),
            (o.force_body, o.slip, o.azimuth_error, o.wheel_speed_cmd, o.wheel_speed,
             o.stator_current, o.bus_voltage),
            (drive._m_vel, drive._m_omega, drive._cmd_vel, drive._m_vel_body, drive._m_yaw_cs,
             drive._m_auth, drive._m_normal, drive._m_cy, drive._m_sy, drive._m_support,
             drive._f_cap_m, drive._wheel_nz, drive._frame_nz, drive._frame_share,
             drive._frame_drag, drive._frame_drag_at),
        )  # fmt: skip
        self._domain = p

    def run(self, cmd: np.ndarray, dt: float, steps: int, move: bool = True) -> None:
        """`steps` substeps under the commands `cmd`; without `move` only their forces, for a
        caller that steps MuJoCo itself."""
        drive = self.drive
        if self._domain is not drive._p:
            self._adopt(dt)
        for i, ours in enumerate(self.ours):
            balls, held = ours._near, ours._pushed
            self.turning[i], self.speed[i] = ours._drive, ours.speed
            self.near_at[i + 1] = self.near_at[i] + len(balls)
            self.pushed[i, : len(held)], self.pushed[i, -1] = held, len(held)
            if len(balls):
                self.centre[i], self.axis[i] = our_roller_pose(ours.c, ours._wrist_u, ours._box_hz)
        near = np.concatenate([_NONE, *(o._near for o in self.ours)])
        _run(
            self.model._address, self.data._address, steps, move, drive._substep_i == 0, dt,
            self.d, self.c, self.geoms,
            (*self.parts, cmd, drive._hold_mask, drive._accessory_a, (drive._p.module_xy,
             drive._patch_m), self.bodies, self.dofs),
            (self.turning, self.centre, self.axis, near, self.near_at, self.ball_bodies, self.speed,
             self.pushed),
            self.state, self.total, self.touched, drive._probe_modules, self.struck,
            None if self.carpet is None else self.carpet.args,
        )  # fmt: skip
        drive._substep_i += steps
        for i, ours in enumerate(self.ours):
            ours.speed = float(self.speed[i])
            ours._pushed = self.pushed[i, : self.pushed[i, -1]].copy()


_NONE = np.zeros(0, np.int64)
