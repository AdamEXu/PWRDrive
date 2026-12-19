"""The hand-written controller a learned policy has to beat.

Global layer: the shortest path around the fixed structures, from the same routing graph
the environment uses. Local layer: sampling-based predictive control. Each decision it rolls
out a few hundred two-phase plans (hold one velocity for a while, then head for the target
along the global path) through a model of the drivetrain, predicts the other
robots at constant velocity from their last sighting, and takes the cheapest plan. The
rollout uses the simulator's own swerve force law at its nominal constants; the episode's
true plant, command delay and wheel angles stay hidden from it, as they are from a policy.

It sees only the observation vector plus the field map, and it carries no state.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, fields
from typing import NamedTuple

import numba as nb
import numpy as np

from pwrdrive.config.models import RobotParams

from .config import MAX_OTHERS
from .env import DEFAULT_THREADS, EnvSpec, thread_limit
from .field import NAV_MAX, FieldArrays
from .geometry import line_free, njit, push_to_free, route, route_table, structure_gap, wrap
from .kernel import (
    ACCEL_SCALE,
    N_OTHER_OBS,
    OBS_LIMITS,
    OBS_OTHERS,
    OBS_POS,
    OBS_PREV,
    OBS_TARGET,
    OBS_TARGET_YAW,
    OBS_VEL,
    OBS_YAW,
    OMEGA_SCALE,
    TARGET_SCALE,
    VEL_SCALE,
    body_accel,
)

_RP = RobotParams()


@dataclass(frozen=True, slots=True)
class BaselineConfig:
    headings: int = 16
    horizon_s: float = 1.6
    step_s: float = 0.04
    lag_s: float = 0.04  # command delay the rollout assumes
    brake: float = 4.0  # m/s^2, deceleration planned for at the target
    pos_gain: float = 3.0  # 1/s, approach speed per metre close to the target
    lead_s: float = 0.15  # s, steer from where the robot will be, to damp the steering lag
    yaw_gain: float = 4.0  # 1/s
    yaw_accel: float = 9.0  # rad/s^2, deceleration planned for at the target heading
    max_turn: float = 4.0  # rad/s
    other_radius: float = 0.60  # m, between a bumper square's inscribed and corner radius
    robot_margin: float = 0.20  # m of gap below which another robot costs
    margin_growth: float = 0.12  # m of extra margin per second of prediction
    structure_margin: float = 0.08
    hit_cost: float = 30.0
    margin_cost: float = 0.3
    discount_s: float = 1.2  # how fast predicted contact loses weight with lead time
    switch_cost: float = 0.10
    yaw_cost: float = 0.30  # metres of path one radian of heading error is worth
    end_cost: float = 1.0  # weight of the path left at the end of the horizon
    detour_speed: float = 0.5  # m/s, robots slower than this are routed around
    detour_radius: float = 1.10  # m, centre distance that route keeps from them


class _Params(NamedTuple):
    headings: int
    horizon_s: float
    step_s: float
    lag_s: float
    brake: float
    pos_gain: float
    lead_s: float
    yaw_gain: float
    yaw_accel: float
    max_turn: float
    other_radius: float
    robot_margin: float
    margin_growth: float
    structure_margin: float
    hit_cost: float
    margin_cost: float
    discount_s: float
    switch_cost: float
    yaw_cost: float
    end_cost: float
    detour_speed: float
    detour_radius: float
    plant: np.ndarray  # nominal plant for `body_accel`; a0 is replaced by the observed limit
    module_offset: float


def _params(c: BaselineConfig) -> _Params:
    return _Params(
        **{f.name: getattr(c, f.name) for f in fields(BaselineConfig)},
        plant=np.array(
            [
                _RP.drive_tau,
                _RP.drive_gain,
                _RP.accel_a0,
                _RP.accel_droop,
                _RP.steer_k,
                _RP.wheel_cof,
                _RP.mass,
                _RP.moi,
            ]
        ),
        module_offset=float(_RP.module_offset),
    )


@njit
def _square_to_disc(dx, dy, yaw, half, radius):
    """Gap between a square at the origin and a disc at (dx, dy)."""
    c, s = math.cos(yaw), math.sin(yaw)
    a = abs(dx * c + dy * s) - half
    b = abs(dy * c - dx * s) - half
    if a > 0.0 and b > 0.0:
        return math.hypot(a, b) - radius
    return max(a, b) - radius


@njit
def _turn_rate(P, err, limit):
    w = min(P.yaw_gain * abs(err), math.sqrt(2.0 * P.yaw_accel * abs(err)), P.max_turn, limit)
    return math.copysign(w, err)


@njit
def _go_to(P, x, y, vx, vy, wx, wy, tail, vmax):
    """Velocity toward a waypoint with enough room left to stop at the end of the path,
    which runs `tail` metres past the waypoint."""
    dx, dy = wx - x - vx * P.lead_s, wy - y - vy * P.lead_s
    d = math.hypot(dx, dy)
    dist = d + tail
    if d < 1e-6:
        return 0.0, 0.0
    v = min(vmax, math.sqrt(2.0 * P.brake * dist), P.pos_gain * dist)
    return v * dx / d, v * dy / d


@njit
def _add_octagon(h, i, x, y, r):
    for k in range(8):
        a = 0.25 * math.pi * (k + 0.5)
        h[i, k, 0], h[i, k, 1] = math.cos(a), math.sin(a)
        h[i, k, 2] = h[i, k, 0] * x + h[i, k, 1] * y + r


@njit
def _route_around(F, P, gx, gy, ox, oy, slow):
    """The field with slow robots added as routing obstacles, and its distance table.

    Falls back to the bare field when the robots seal off the goal.
    """
    base = F.grown_n.shape[0]
    count = 0
    for j in range(slow.shape[0]):
        count += slow[j]
    grown_h = np.zeros((base + count, max(F.grown_h.shape[1], 8), 3))
    grown_n = np.zeros(base + count, np.int64)
    nav = np.empty((F.nav.shape[0] + 8 * count, 2))
    nav[: F.nav.shape[0]] = F.nav
    grown_h[:base, : F.grown_h.shape[1]] = F.grown_h
    grown_n[:base] = F.grown_n
    at, m = base, F.nav.shape[0]
    corner = (P.detour_radius + 0.01) / math.cos(math.pi / 8)
    for j in range(slow.shape[0]):
        if slow[j]:
            _add_octagon(grown_h, at, ox[j], oy[j], P.detour_radius)
            grown_n[at] = 8
            at += 1
            for k in range(8):
                nav[m, 0] = ox[j] + corner * math.cos(0.25 * math.pi * k)
                nav[m, 1] = oy[j] + corner * math.sin(0.25 * math.pi * k)
                m += 1
    kept = 0
    for i in range(m):
        x, y = nav[i, 0], nav[i, 1]
        ok = True
        for k in range(F.bound.shape[0]):
            if F.bound[k, 0] * x + F.bound[k, 1] * y > F.bound[k, 2] - F.route_radius + 1e-9:
                ok = False
        for q in range(base + count):
            inside = True
            for k in range(grown_n[q]):
                if grown_h[q, k, 0] * x + grown_h[q, k, 1] * y >= grown_h[q, k, 2]:
                    inside = False
                    break
            ok = ok and not inside
        if ok:
            nav[kept, 0], nav[kept, 1] = x, y
            kept += 1
    nav = nav[:kept].copy()
    G = FieldArrays(
        F.length, F.width, F.bound, F.poly_v, F.poly_h, F.poly_n, F.edges, F.edge_n,
        F.route_radius, grown_h, grown_n, nav, F.nav_d,
    )  # fmt: skip

    # Dijkstra from the goal, testing visibility only where it could shorten a path.
    table = np.full(max(kept, 1), 1e9)
    closed = np.zeros(max(kept, 1), np.bool_)
    px, py = push_to_free(G, gx, gy, F.route_radius)
    for i in range(kept):
        if line_free(G, nav[i, 0], nav[i, 1], px, py):
            table[i] = math.hypot(nav[i, 0] - gx, nav[i, 1] - gy)
    for _ in range(kept):
        near, i = 1e9, -1
        for q in range(kept):
            if not closed[q] and table[q] < near:
                near, i = table[q], q
        if i < 0:
            break
        closed[i] = True
        for q in range(kept):
            d = near + math.hypot(nav[i, 0] - nav[q, 0], nav[i, 1] - nav[q, 1])
            if (
                not closed[q]
                and d < table[q]
                and line_free(G, nav[i, 0], nav[i, 1], nav[q, 0], nav[q, 1])
            ):
                table[q] = d
    return G, table


@njit
def _plan(F, P, o, max_omega, action):
    x0, y0 = o[OBS_POS] * F.length, o[OBS_POS + 1] * F.width
    yaw0 = math.atan2(o[OBS_YAW + 1], o[OBS_YAW])
    vx0, vy0 = o[OBS_VEL] * VEL_SCALE, o[OBS_VEL + 1] * VEL_SCALE
    w0 = o[OBS_VEL + 2] * OMEGA_SCALE
    gx, gy = x0 + o[OBS_TARGET] * TARGET_SCALE, y0 + o[OBS_TARGET + 1] * TARGET_SCALE
    err0 = math.atan2(o[OBS_TARGET_YAW + 1], o[OBS_TARGET_YAW])
    vmax, a0, half = o[OBS_LIMITS] * VEL_SCALE, o[OBS_LIMITS + 1] * ACCEL_SCALE, o[OBS_LIMITS + 2]
    px, py, pw = o[OBS_PREV] * vmax, o[OBS_PREV + 1] * vmax, o[OBS_PREV + 2] * max_omega

    n = 0
    ox, oy = np.empty(MAX_OTHERS), np.empty(MAX_OTHERS)
    ovx, ovy, age = np.empty(MAX_OTHERS), np.empty(MAX_OTHERS), np.empty(MAX_OTHERS)
    for j in range(MAX_OTHERS):
        q = OBS_OTHERS + j * N_OTHER_OBS
        if o[q] < 0.5:
            continue
        age[n] = o[q + 5]
        ovx[n], ovy[n] = o[q + 3] * VEL_SCALE + vx0, o[q + 4] * VEL_SCALE + vy0
        if math.hypot(ovx[n], ovy[n]) < 0.15:
            ovx[n] = ovy[n] = 0.0
        ox[n] = x0 + o[q + 1] * TARGET_SCALE + ovx[n] * age[n]
        oy[n] = y0 + o[q + 2] * TARGET_SCALE + ovy[n] * age[n]
        n += 1

    slow = np.zeros(n, np.int64)
    for j in range(n):
        slow[j] = math.hypot(ovx[j], ovy[j]) < P.detour_speed
    G, table = _route_around(F, P, gx, gy, ox, oy, slow)
    path0, wx0, wy0 = route(G, table, x0, y0, gx, gy)
    if path0 > 1e8:
        slow[:] = 0
        G, table = _route_around(F, P, gx, gy, ox, oy, slow)
        path0, wx0, wy0 = route(G, table, x0, y0, gx, gy)

    # Rolling wheels point along the ground velocity of their corner, which is as much as
    # this observation says about wheel angles. At a crawl assume the last command's.
    tau, gain, _, droop, steer_k, cof, mass, moi = P.plant
    plant = (tau, gain, a0, droop, steer_k, cof, mass, moi)
    az0, az = np.empty(4), np.empty(4)
    c0, s0 = math.cos(yaw0), math.sin(yaw0)
    for i in range(4):
        rx = P.module_offset if i < 2 else -P.module_offset
        ry = P.module_offset if i % 2 == 0 else -P.module_offset
        mx, my = c0 * vx0 + s0 * vy0 - w0 * ry, -s0 * vx0 + c0 * vy0 + w0 * rx
        if math.hypot(mx, my) < 0.15:
            mx, my = c0 * px + s0 * py - pw * ry, -s0 * px + c0 * py + pw * rx
        az0[i] = math.atan2(my, mx)

    steps = int(round(P.horizon_s / P.step_s))
    dt = P.step_s
    ahead_cost = 1.0 / steps
    direct = math.atan2(wy0 - y0, wx0 - x0)
    tail0 = path0 - math.hypot(wx0 - x0, wy0 - y0)
    best, bx, by, bw = 1e18, 0.0, 0.0, 0.0
    # Plans 0-3 follow the path at a fraction of full speed, plan 4 stops first, the rest
    # hold one velocity and then rejoin the path. Each is tried turning now and turning later.
    total = 5 + 2 * P.headings * 3
    for c in range(2 * total):
        turn_now = c < total
        c = c % total
        hold, cvx, cvy, cap = 0.0, 0.0, 0.0, vmax
        if c < 4:
            cap = vmax * (1.0 - 0.22 * c)
        elif c == 4:
            hold = 0.6
        else:
            q = c - 5
            ang = direct + 2.0 * math.pi * (q % P.headings) / P.headings
            level = (q // P.headings) % 3
            speed = vmax * (1.0 if level == 0 else 0.6 if level == 1 else 0.3)
            hold = 0.32 if q < 3 * P.headings else 0.8
            cvx, cvy = speed * math.cos(ang), speed * math.sin(ang)

        x, y, yaw, vx, vy, w = x0, y0, yaw0, vx0, vy0, w0
        az[:] = az0
        cost, left = 0.0, path0
        first_x = first_y = first_w = 0.0
        ux = uy = uw = 0.0
        wx, wy, tail = wx0, wy0, tail0
        follow = hold == 0.0
        for k in range(steps):
            t = k * dt
            if k % 2 == 0:
                if k % 8 == 6 or (not follow and t >= hold - 1e-9):
                    d, wx, wy = route(G, table, x, y, gx, gy)
                    tail = d - math.hypot(wx - x, wy - y)
                    follow = t >= hold - 1e-9
                err = wrap(err0 - (yaw - yaw0))
                uw = _turn_rate(P, err, max_omega) if turn_now or t >= 0.4 else 0.0
                if follow:
                    ux, uy = _go_to(P, x, y, vx, vy, wx, wy, tail, cap)
                else:
                    ux, uy = cvx, cvy
                if k == 0:
                    first_x, first_y, first_w = ux, uy, uw
                    cost = P.switch_cost * math.hypot(ux - px, uy - py) / vmax
            late = t + 1e-9 < P.lag_s
            ex, ey, ew = (px, py, pw) if late else (ux, uy, uw)
            cs, sn = math.cos(yaw), math.sin(yaw)
            ax, ay, alpha = body_accel(
                plant, P.module_offset, dt,
                cs * ex + sn * ey, -sn * ex + cs * ey, ew,
                cs * vx + sn * vy, -sn * vx + cs * vy, w, az,
            )  # fmt: skip
            vx += (cs * ax - sn * ay) * dt
            vy += (sn * ax + cs * ay) * dt
            w += alpha * dt
            x += vx * dt
            y += vy * dt
            yaw += w * dt

            ahead = t + dt
            left = tail + math.hypot(wx - x, wy - y)
            cost += ahead_cost * (left + P.yaw_cost * abs(wrap(err0 - (yaw - yaw0))))
            weight = math.exp(-ahead / P.discount_s)
            gap = structure_gap(F, x, y, yaw, half)
            if gap < P.structure_margin:
                cost += P.margin_cost * (1.0 - max(gap, 0.0) / P.structure_margin) * weight
                if gap < 0.0:
                    cost += 3.0 * P.hit_cost + (steps - 1 - k) * ahead_cost * left
                    break
            hit = False
            for j in range(n):
                rx, ry = ox[j] + ovx[j] * ahead - x, oy[j] + ovy[j] * ahead - y
                if abs(rx) > 2.2 or abs(ry) > 2.2:
                    continue
                gap = _square_to_disc(rx, ry, yaw, half, P.other_radius)
                moving = min(math.hypot(ovx[j], ovy[j]), 1.0)
                margin = P.robot_margin + P.margin_growth * moving * (ahead + age[j])
                if gap < margin:
                    cost += P.margin_cost * (1.0 - max(gap, 0.0) / margin) * weight
                    if gap < 0.0:
                        cost += P.hit_cost * weight
                        hit = True
            if hit:
                cost += (steps - 1 - k) * ahead_cost * left
                break
            if cost > best:
                break
        cost += P.end_cost * left
        if cost < best:
            best, bx, by, bw = cost, first_x, first_y, first_w

    action[0], action[1], action[2] = bx / vmax, by / vmax, bw / max_omega


@nb.njit(parallel=True, cache=True, error_model="numpy")
def _act_batch(F, P, obs, active, max_omega, actions):
    for i in nb.prange(obs.shape[0]):
        if not active[i]:
            continue
        _plan(F, P, obs[i].astype(np.float64), max_omega, actions[i])


class Baseline:
    """Shortest path plus sampling-based predictive avoidance."""

    def __init__(
        self,
        spec: EnvSpec,
        config: BaselineConfig | None = None,
        threads: int = DEFAULT_THREADS,
    ):
        self.spec = spec
        self.threads = threads
        self._p = _params(config or BaselineConfig())

    def act(self, obs: np.ndarray, active: np.ndarray | None = None) -> np.ndarray:
        out = np.zeros((len(obs), 3), np.float32)
        with thread_limit(self.threads):
            _act_batch(
                self.spec.field.arrays,
                self._p,
                np.ascontiguousarray(obs, np.float32),
                np.ones(len(obs), bool) if active is None else active,
                self.spec.max_omega,
                out,
            )
        return out


class PathFollower:
    """The global layer alone: follows the shortest path and ignores other robots. It shows
    how much of a result comes from avoidance."""

    def __init__(self, spec: EnvSpec, threads: int = DEFAULT_THREADS):
        self.spec = spec
        self._p = _params(BaselineConfig())

    def act(self, obs: np.ndarray, active: np.ndarray | None = None) -> np.ndarray:
        out = np.zeros((len(obs), 3), np.float32)
        _follow_batch(
            self.spec.field.arrays, self._p, np.ascontiguousarray(obs, np.float32),
            self.spec.max_omega, out,
        )  # fmt: skip
        return out


@nb.njit(cache=True, error_model="numpy")
def _follow_batch(F, P, obs, max_omega, actions):
    table = np.empty(NAV_MAX)
    for i in range(obs.shape[0]):
        o = obs[i].astype(np.float64)
        x, y = o[OBS_POS] * F.length, o[OBS_POS + 1] * F.width
        gx, gy = x + o[OBS_TARGET] * TARGET_SCALE, y + o[OBS_TARGET + 1] * TARGET_SCALE
        vmax = o[OBS_LIMITS] * VEL_SCALE
        route_table(F, gx, gy, table)
        dist, wx, wy = route(F, table, x, y, gx, gy)
        vx, vy = o[OBS_VEL] * VEL_SCALE, o[OBS_VEL + 1] * VEL_SCALE
        tail = dist - math.hypot(wx - x, wy - y)
        vx, vy = _go_to(P, x, y, vx, vy, wx, wy, tail, vmax)
        err = math.atan2(o[OBS_TARGET_YAW + 1], o[OBS_TARGET_YAW])
        actions[i, 0], actions[i, 1] = vx / vmax, vy / vmax
        actions[i, 2] = _turn_rate(P, err, max_omega) / max_omega
