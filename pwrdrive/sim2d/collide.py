"""Batched planar collision: square-OBB robots against world AABBs and each other.

Every robot bumper box is a 0.9144 m SQUARE, so SAT needs only 4 candidate axes and the
circumscribed radius is the constant 0.6466 m. Response is sequential impulses with
split-impulse position correction — no penalty springs, which would need a dt this
simulator cannot afford.

Broad phase against the static field reduces to picking, per robot, the single most
overlapping box. At <= 6 robots per world there is no spatial structure worth building.
"""

from __future__ import annotations

import numpy as np

from .dynamics import FLOAT


def _obb_axes(yaw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    c = np.cos(yaw)
    s = np.sin(yaw)
    return np.stack((c, s), -1), np.stack((-s, c), -1)


def _sat_obb_aabb(
    pos: np.ndarray, u: np.ndarray, v: np.ndarray, h: float, box: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Square OBB vs world AABB. Returns (depth, normal, hit).

    `box` is (..., 4) [cx, cy, hx, hy]. `depth > 0` means penetrating; the normal points
    from the box toward the robot.
    """
    d = pos - box[..., :2]
    bh = box[..., 2:4]
    best_depth = np.full(d.shape[:-1], np.inf, FLOAT)
    best_n = np.zeros_like(d)

    for axis in (
        np.array([1.0, 0.0], FLOAT),
        np.array([0.0, 1.0], FLOAT),
        u,
        v,
    ):
        ax = np.broadcast_to(axis, d.shape)
        proj_r = h * (np.abs(ax[..., 0] * u[..., 0] + ax[..., 1] * u[..., 1])
                      + np.abs(ax[..., 0] * v[..., 0] + ax[..., 1] * v[..., 1]))
        proj_b = bh[..., 0] * np.abs(ax[..., 0]) + bh[..., 1] * np.abs(ax[..., 1])
        sep = d[..., 0] * ax[..., 0] + d[..., 1] * ax[..., 1]
        overlap = proj_r + proj_b - np.abs(sep)
        take = overlap < best_depth
        best_depth = np.where(take, overlap, best_depth)
        sgn = np.where(sep < 0.0, FLOAT(-1.0), FLOAT(1.0))
        best_n = np.where(take[..., None], ax * sgn[..., None], best_n)

    return best_depth, best_n, best_depth > 0.0


def _sat_obb_obb(
    pa: np.ndarray, ua: np.ndarray, va: np.ndarray,
    pb: np.ndarray, ub: np.ndarray, vb: np.ndarray, h: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Square OBB vs square OBB. Normal points from B toward A."""
    d = pa - pb
    best_depth = np.full(d.shape[:-1], np.inf, FLOAT)
    best_n = np.zeros_like(d)
    for ax in (ua, va, ub, vb):
        r_a = h * (np.abs(ax[..., 0] * ua[..., 0] + ax[..., 1] * ua[..., 1])
                   + np.abs(ax[..., 0] * va[..., 0] + ax[..., 1] * va[..., 1]))
        r_b = h * (np.abs(ax[..., 0] * ub[..., 0] + ax[..., 1] * ub[..., 1])
                   + np.abs(ax[..., 0] * vb[..., 0] + ax[..., 1] * vb[..., 1]))
        sep = d[..., 0] * ax[..., 0] + d[..., 1] * ax[..., 1]
        overlap = r_a + r_b - np.abs(sep)
        take = overlap < best_depth
        best_depth = np.where(take, overlap, best_depth)
        sgn = np.where(sep < 0.0, FLOAT(-1.0), FLOAT(1.0))
        best_n = np.where(take[..., None], ax * sgn[..., None], best_n)
    return best_depth, best_n, best_depth > 0.0


def _support_point(pos: np.ndarray, u: np.ndarray, v: np.ndarray, h: float, n: np.ndarray):
    """Deepest vertex of the square OBB along -n (the contact point)."""
    du = n[..., 0] * u[..., 0] + n[..., 1] * u[..., 1]
    dv = n[..., 0] * v[..., 0] + n[..., 1] * v[..., 1]
    return pos - h * np.sign(du)[..., None] * u - h * np.sign(dv)[..., None] * v


def _apply_impulse(vel, omega, r, n, jn, jt, inv_m, inv_i):
    t = np.stack((-n[..., 1], n[..., 0]), -1)
    imp = jn[..., None] * n + jt[..., None] * t
    vel += imp * inv_m[..., None]
    omega += (r[..., 0] * imp[..., 1] - r[..., 1] * imp[..., 0]) * inv_i


class ContactSolver:
    """Sequential-impulse contact resolution over (W, R) robots.

    Static contacts are Gauss-Seidel (one static per robot per iteration); robot-robot
    pairs are Jacobi within an iteration, which converges fine at <= 6 robots because
    pairs rarely share a body.
    """

    def __init__(self, worlds: int, robots: int, field, sp, *, gates: bool = True):
        self.w = worlds
        self.r = robots
        self.h = float(sp.bumper / 2.0)
        self.rc = float(sp.robot_radius)
        self.restitution = FLOAT(sp.restitution)
        self.mu = FLOAT(sp.bumper_friction)
        self.iters = int(sp.solver_iterations)
        self.beta = FLOAT(sp.position_beta)
        self.max_corr = FLOAT(sp.max_position_correction)
        self.boxes = field.boxes  # (K, 4)
        self.gate_boxes = field.gates if gates else np.zeros((0, 4), FLOAT)
        self.bounds = field.bounds
        self.pairs = np.array(
            [(i, j) for i in range(robots) for j in range(i + 1, robots)], np.intp
        ).reshape(-1, 2)

    def _inside_gate(self, pos) -> np.ndarray:
        """(W, R) — robot CENTRE within a trench clear span. A robot already inside cannot
        be pushed out by the span becoming solid, so this is what makes the gate a one-way
        door instead of an ejector."""
        if self.gate_boxes.size == 0:
            return np.zeros(pos.shape[:2], bool)
        d = np.abs(pos[..., None, :] - self.gate_boxes[:, :2])
        return np.all(d <= self.gate_boxes[:, 2:4], axis=-1).any(-1)

    def _static_candidates(self, pos, passable):
        """(W, R, 4) the single most-overlapping static box per robot, plus its validity.

        Trench gates are solid for a robot that is not stowed and transparent for one that
        is — a DISCRETE boolean, never a physics approximation of a 0.5652 m ceiling.
        """
        boxes = self.boxes
        all_boxes = boxes if self.gate_boxes.size == 0 else np.concatenate((boxes, self.gate_boxes))
        d = np.abs(pos[..., None, :] - all_boxes[:, :2])
        gap = np.maximum(d - all_boxes[:, 2:4], 0.0)
        rough = self.rc - np.hypot(gap[..., 0], gap[..., 1])
        if self.gate_boxes.size:
            n_gate = self.gate_boxes.shape[0]
            transparent = passable[..., None] & np.ones(n_gate, bool)
            rough[..., -n_gate:] = np.where(transparent, FLOAT(-1e9), rough[..., -n_gate:])
        k = np.argmax(rough, axis=-1)
        return all_boxes[k], np.take_along_axis(rough, k[..., None], -1)[..., 0] > 0.0

    def solve(self, pos, yaw, vel, omega, inv_m, inv_i, may_pass) -> tuple[np.ndarray, np.ndarray]:
        """Resolve contacts in place. Returns (touched, inside_gate), both (W, R) bool."""
        touched = np.zeros(pos.shape[:2], bool)
        inside = self._inside_gate(pos)
        box, near = self._static_candidates(pos, may_pass | inside)
        for _ in range(self.iters):
            u, v = _obb_axes(yaw)
            depth, n, hit = _sat_obb_aabb(pos, u, v, self.h, box)
            hit &= near
            touched |= hit
            self._resolve_static(pos, vel, omega, u, v, n, depth, hit, inv_m, inv_i)
            self._resolve_walls(pos, vel, omega, u, v, inv_m, inv_i, touched)
            if self.pairs.size:
                touched |= self._resolve_pairs(pos, yaw, vel, omega, inv_m, inv_i)
        return touched, inside

    def _correction(self, depth, hit) -> np.ndarray:
        raw = self.beta * np.maximum(depth - 0.001, 0.0)
        return np.where(hit, np.minimum(raw, self.max_corr), 0.0)

    def _resolve_static(self, pos, vel, omega, u, v, n, depth, hit, inv_m, inv_i):
        p_c = _support_point(pos, u, v, self.h, n)
        r = p_c - pos
        vp = vel + np.stack((-omega * r[..., 1], omega * r[..., 0]), -1)
        vn = vp[..., 0] * n[..., 0] + vp[..., 1] * n[..., 1]
        rn = r[..., 0] * n[..., 1] - r[..., 1] * n[..., 0]
        k_n = inv_m + rn * rn * inv_i
        jn = np.where(hit & (vn < 0.0), -(1.0 + self.restitution) * vn / k_n, 0.0)

        t = np.stack((-n[..., 1], n[..., 0]), -1)
        vt = vp[..., 0] * t[..., 0] + vp[..., 1] * t[..., 1]
        rt = r[..., 0] * t[..., 1] - r[..., 1] * t[..., 0]
        k_t = inv_m + rt * rt * inv_i
        jt = np.clip(-vt / k_t, -self.mu * jn, self.mu * jn)
        _apply_impulse(vel, omega, r, n, jn, jt, inv_m, inv_i)
        pos += self._correction(depth, hit)[..., None] * n

    def _resolve_walls(self, pos, vel, omega, u, v, inv_m, inv_i, touched):
        """Perimeter as an analytic clamp on the OBB's world-AABB extent."""
        ext_x = self.h * (np.abs(u[..., 0]) + np.abs(v[..., 0]))
        ext_y = self.h * (np.abs(u[..., 1]) + np.abs(v[..., 1]))
        x0, y0, x1, y1 = self.bounds
        for lo, hi, ext, ax in ((x0, x1, ext_x, 0), (y0, y1, ext_y, 1)):
            over_lo = lo + ext - pos[..., ax]
            over_hi = pos[..., ax] - (hi - ext)
            pen = np.maximum(over_lo, over_hi)
            sgn = np.where(over_lo > over_hi, FLOAT(1.0), FLOAT(-1.0))
            hit = pen > 0.0
            touched |= hit
            vn = vel[..., ax] * sgn
            j = np.where(hit & (vn < 0.0), -(1.0 + self.restitution) * vn / inv_m, 0.0)
            vel[..., ax] += j * sgn * inv_m
            pos[..., ax] += np.where(hit, np.minimum(self.beta * pen, self.max_corr), 0.0) * sgn

    def _resolve_pairs(self, pos, yaw, vel, omega, inv_m, inv_i):
        ia, ib = self.pairs[:, 0], self.pairs[:, 1]
        pa, pb = pos[:, ia], pos[:, ib]
        ua, va = _obb_axes(yaw[:, ia])
        ub, vb = _obb_axes(yaw[:, ib])
        depth, n, hit = _sat_obb_obb(pa, ua, va, pb, ub, vb, self.h)
        hit &= np.hypot(pa[..., 0] - pb[..., 0], pa[..., 1] - pb[..., 1]) < 2.0 * self.rc

        p_a = _support_point(pa, ua, va, self.h, -n)
        p_b = _support_point(pb, ub, vb, self.h, n)
        p_c = 0.5 * (p_a + p_b)
        ra, rb = p_c - pa, p_c - pb
        ima, imb = inv_m[:, ia], inv_m[:, ib]
        iia, iib = inv_i[:, ia], inv_i[:, ib]
        vpa = vel[:, ia] + np.stack((-omega[:, ia] * ra[..., 1], omega[:, ia] * ra[..., 0]), -1)
        vpb = vel[:, ib] + np.stack((-omega[:, ib] * rb[..., 1], omega[:, ib] * rb[..., 0]), -1)
        rel = vpa - vpb
        vn = rel[..., 0] * n[..., 0] + rel[..., 1] * n[..., 1]
        rna = ra[..., 0] * n[..., 1] - ra[..., 1] * n[..., 0]
        rnb = rb[..., 0] * n[..., 1] - rb[..., 1] * n[..., 0]
        k_n = ima + imb + rna * rna * iia + rnb * rnb * iib
        jn = np.where(hit & (vn < 0.0), -(1.0 + self.restitution) * vn / k_n, 0.0)

        t = np.stack((-n[..., 1], n[..., 0]), -1)
        vt = rel[..., 0] * t[..., 0] + rel[..., 1] * t[..., 1]
        rta = ra[..., 0] * t[..., 1] - ra[..., 1] * t[..., 0]
        rtb = rb[..., 0] * t[..., 1] - rb[..., 1] * t[..., 0]
        k_t = ima + imb + rta * rta * iia + rtb * rtb * iib
        jt = np.clip(-vt / k_t, -self.mu * jn, self.mu * jn)

        imp = jn[..., None] * n + jt[..., None] * t
        corr = self._correction(depth, hit)[..., None] * n
        for k in range(self.pairs.shape[0]):
            a, b = int(ia[k]), int(ib[k])
            vel[:, a] += imp[:, k] * ima[:, k, None]
            vel[:, b] -= imp[:, k] * imb[:, k, None]
            omega[:, a] += (ra[:, k, 0] * imp[:, k, 1] - ra[:, k, 1] * imp[:, k, 0]) * iia[:, k]
            omega[:, b] -= (rb[:, k, 0] * imp[:, k, 1] - rb[:, k, 1] * imp[:, k, 0]) * iib[:, k]
            pos[:, a] += 0.5 * corr[:, k]
            pos[:, b] -= 0.5 * corr[:, k]
        return np.zeros(pos.shape[:2], bool) | _scatter_any(hit, ia, ib, pos.shape[:2])


def _scatter_any(hit: np.ndarray, ia, ib, shape) -> np.ndarray:
    out = np.zeros(shape, bool)
    for k in range(len(ia)):
        out[:, int(ia[k])] |= hit[:, k]
        out[:, int(ib[k])] |= hit[:, k]
    return out
