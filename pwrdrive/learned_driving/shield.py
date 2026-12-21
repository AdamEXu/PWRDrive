"""A safety filter between any driver and the drivetrain: it keeps our robot off structures and
off robots that stand still, and changes nothing else.

Every decision it rolls the driver's command forward through a model of the drivetrain, from
what the observation shows: the commands still on their way, `latency_s` of them, then the new
command for one decision, then full braking. The command passes if that keeps a margin to every
structure and every parked robot; braking is always available against things that stand still,
so a robot that only ever takes such commands never drives into one. Otherwise it takes the
cheapest command that passes, from: the same command slower, turned aside, the hand-written
planner's route-following command, and a stop. Cheapest means closest to what the driver wanted,
with a bonus for progress along the route. Moving robots are left to the driver: contact with
them is allowed, and being hit is not our crash.

When the robot makes no progress while being corrected, the planner's command drives for a
while, still filtered. When nothing passes for `give_up_s`, the filter says it gave up.

    shield = Shield(field.arrays)
    safe, kinds = shield.filter(obs, actions)      # (N, ARENA_OBS_SIZE), (N, 3)
"""

from __future__ import annotations

import math
from collections import namedtuple
from dataclasses import dataclass, fields
from enum import IntEnum
from typing import NamedTuple

import numba as nb
import numpy as np

from pwrdrive.config.models import RobotParams

from .arena_config import MAX_ROBOTS
from .arena_kernel import OBS_HINT, OBS_PAST, OBS_TRACKS, TRACK_SIZE
from .baseline import ARENA_BASELINE, _go_to, _square_to_disc
from .baseline import _params as planner_params
from .config import TICK, EnvConfig
from .geometry import boundary_gap, clip, closest_on_obstacle, njit, obstacle_gap, wrap
from .kernel import (
    ACCEL_SCALE,
    OBS_LIMITS,
    OBS_POS,
    OBS_PREV,
    OBS_TIME,
    OBS_VEL,
    OBS_YAW,
    OMEGA_SCALE,
    TARGET_SCALE,
    VEL_SCALE,
    body_accel_into,
)

_RP = RobotParams()
HISTORY = 4


class Intervention(IntEnum):
    NONE = 0
    SLOWED = 1
    STEERED = 2
    FALLBACK_PLANNER = 3
    STOPPED = 4


NONE, SLOWED, STEERED, FALLBACK, STOPPED = (int(k) for k in Intervention)


@dataclass(frozen=True, slots=True)
class ShieldConfig:
    latency_s: float = 0.2
    horizon_s: float = 2.0
    step_s: float = 0.04
    margin: float = 0.06  # m of bumper gap kept to structures and parked robots
    margin_growth: float = 0.04  # m more per second ahead, for model error
    hold_s: float = 0.16  # how long a command is assumed to last before braking can start
    slow_speed: float = 0.0  # m/s; below it only contact itself fails, not the margin
    headway_s: float = 0.05  # m more per m/s of speed, for the plant's unknowns
    cof: float = 0.95  # tire friction the rollout assumes: the low end of the range brakes
    # too curved, the middle too short
    robot_radius: float = 0.62  # m, a parked robot as a disc
    still_s: float = 0.5  # standing this long, a robot counts as parked
    still_speed: float = 0.3  # m/s
    progress: float = 0.3  # cost per unit of normalized velocity along the route
    steady: float = 0.15  # cost per unit of normalized change from the last command
    stuck_s: float = 1.0  # corrected this long without 0.3 m of progress: the planner drives
    fallback_s: float = 2.0
    give_up_s: float = 3.0


ShieldParams = namedtuple(
    "ShieldParams",
    (*(f.name for f in fields(ShieldConfig)), "period", "max_omega", "module_offset", "plant"),
)


def _params(c: ShieldConfig, period: float, max_omega: float):
    return ShieldParams(
        **{f.name: getattr(c, f.name) for f in fields(ShieldConfig)},
        period=float(period),
        max_omega=float(max_omega),
        module_offset=float(EnvConfig().module_offset),
        plant=np.array(
            [_RP.drive_tau, _RP.drive_gain, _RP.accel_a0, _RP.accel_droop, _RP.steer_k, c.cof,
             _RP.mass, _RP.moi]
        ),  # fmt: skip
    )


STATE = np.dtype(
    [
        ("last", "f8", (3,)),  # command sent last decision, normalized
        ("best_path", "f8"),  # shortest route length seen since the last progress
        ("since_best", "f8"),  # seconds since then
        ("corrected", "f8"),  # of which seconds corrected
        ("fallback", "f8"),  # seconds left of the planner driving
        ("blocked", "f8"),  # seconds in a row with no command passing
        ("gave_up", "i8"),
        ("kind", "i8"),  # `Intervention` of the last decision
        ("unsafe", "i8"),  # 1 if even the command taken did not pass
        ("gap", "f8"),  # m from our bumpers to the nearest structure or parked robot
        ("az", "f8", (4,)),  # wheel azimuths, steered through the commands sent
        ("wheels", "i8"),  # 1 once `az` holds an estimate
    ],
    align=True,
)
SLOW = np.array([1.0, 0.75, 0.5, 0.3, 0.15])
TURNS = np.radians(np.array([20.0, -20.0, 40.0, -40.0, 60.0, -60.0, 90.0, -90.0, 120.0, -120.0,
                             150.0, -150.0, 180.0]))  # fmt: skip
SPEEDS = np.array([1.0, 0.6, 0.3])
N_CANDIDATES = 2 * len(SLOW) + len(TURNS) * len(SPEEDS) + 3
MAX_NEAR = 64
CREEP = 1e-3  # m/s: braking by commanding this along the motion keeps the wheels where they are


class Body(NamedTuple):
    x: float
    y: float
    yaw: float
    vx: float
    vy: float
    w: float
    vmax: float
    a0: float
    half: float


@njit
def _body(F, o):
    return Body(
        o[OBS_POS] * F.length,
        o[OBS_POS + 1] * F.width,
        math.atan2(o[OBS_YAW + 1], o[OBS_YAW]),
        o[OBS_VEL] * VEL_SCALE,
        o[OBS_VEL + 1] * VEL_SCALE,
        o[OBS_VEL + 2] * OMEGA_SCALE,
        max(o[OBS_LIMITS] * VEL_SCALE, 0.5),
        o[OBS_LIMITS + 1] * ACCEL_SCALE,
        o[OBS_LIMITS + 2],
    )


@njit
def _sent(P, o, b, hist):
    """Commands sent at the last HISTORY decisions, newest first, in m/s and rad/s."""
    for k in range(HISTORY):
        q = OBS_PREV if k == 0 else OBS_PAST + 6 * (k - 1) + 3
        hist[k, 0], hist[k, 1] = o[q] * b.vmax, o[q + 1] * b.vmax
        hist[k, 2] = o[q + 2] * P.max_omega


@njit
def _parked(P, o, robots):
    """Robots that stand still, as (x, y) relative to us and a radius grown by their sigma."""
    n = 0
    for r in range(MAX_ROBOTS - 1):
        q = OBS_TRACKS + r * TRACK_SIZE
        if o[q] < 0.5 or 2.0 * o[q + 9] < P.still_s:
            continue
        if math.hypot(o[q + 5], o[q + 6]) * VEL_SCALE > P.still_speed:
            continue
        robots[n, 0], robots[n, 1] = o[q + 1] * TARGET_SCALE, o[q + 2] * TARGET_SCALE
        robots[n, 2] = P.robot_radius + o[q + 8]
        n += 1
    return n


@njit
def _near(F, P, b, near):
    reach = b.vmax * P.horizon_s + 2.0 * b.half + 0.5
    n = 0
    for k in range(F.poly_n.shape[0]):
        lo_x = hi_x = F.poly_v[k, 0, 0]
        lo_y = hi_y = F.poly_v[k, 0, 1]
        for v in range(F.poly_n[k]):
            lo_x, hi_x = min(lo_x, F.poly_v[k, v, 0]), max(hi_x, F.poly_v[k, v, 0])
            lo_y, hi_y = min(lo_y, F.poly_v[k, v, 1]), max(hi_y, F.poly_v[k, v, 1])
        dx = max(lo_x - b.x, b.x - hi_x, 0.0)
        dy = max(lo_y - b.y, b.y - hi_y, 0.0)
        if math.hypot(dx, dy) < reach and n < MAX_NEAR:
            near[n] = k
            n += 1
    return n


@njit
def _gap(F, x, y, yaw, half, near, n_near, robots, n_rob, ox, oy):
    g = boundary_gap(F, x, y, yaw, half)
    for k in range(n_near):
        g = min(g, obstacle_gap(F, near[k], x, y, yaw, half))
    for j in range(n_rob):
        rx, ry = ox + robots[j, 0] - x, oy + robots[j, 1] - y
        if abs(rx) < 3.0 and abs(ry) < 3.0:
            g = min(g, _square_to_disc(rx, ry, yaw, half, robots[j, 2]))
    return g


@njit
def _wheels(P, b, hist, az):
    """Wheel azimuths, which the observation leaves out: along each module's ground velocity
    when it rolls, else along the newest command."""
    c, s = math.cos(b.yaw), math.sin(b.yaw)
    bx, by = c * b.vx + s * b.vy, -s * b.vx + c * b.vy
    ux, uy = c * hist[0, 0] + s * hist[0, 1], -s * hist[0, 0] + c * hist[0, 1]
    r = P.module_offset
    for i in range(4):
        rx = r if i < 2 else -r
        ry = r if i % 2 == 0 else -r
        mx, my = bx - b.w * ry, by + b.w * rx
        if math.hypot(mx, my) < 0.1:
            mx, my = ux - hist[0, 2] * ry, uy + hist[0, 2] * rx
        az[i] = math.atan2(my, mx) if math.hypot(mx, my) > 1e-6 else 0.0


@njit
def _steer_wheels(P, b, hist, st, work):
    """Carry the wheel azimuths through the decision just past: they turn toward whatever
    command was arriving then, whatever the robot did. Rolling wheels then pull them toward
    their own ground velocity, since the delay is only assumed."""
    c, s = math.cos(b.yaw), math.sin(b.yaw)
    ticks = int(round(P.period / TICK))
    plant = (P.plant[0], P.plant[1], b.a0, P.plant[3], P.plant[4], P.plant[5], P.plant[6],
             P.plant[7])  # fmt: skip
    for k in range(ticks):
        t = -P.period + k * TICK
        j = min(max(int(math.ceil((P.latency_s - t) / P.period - 1e-9)) - 1, 0), HISTORY - 1)
        ex, ey = hist[j, 0], hist[j, 1]
        body_accel_into(plant, P.module_offset, TICK, c * ex + s * ey, -s * ex + c * ey,
                        hist[j, 2], 0.0, 0.0, 0.0, st.az, work)  # fmt: skip
    bx, by = c * b.vx + s * b.vy, -s * b.vx + c * b.vy
    r = P.module_offset
    for i in range(4):
        rx = r if i < 2 else -r
        ry = r if i % 2 == 0 else -r
        mx, my = bx - b.w * ry, by + b.w * rx
        err = wrap(math.atan2(my, mx) - st.az[i])
        if abs(err) > 0.5 * math.pi:
            err = wrap(err + math.pi)
        st.az[i] = wrap(st.az[i] + 0.3 * min(math.hypot(mx, my), 1.0) * err)


@njit
def _slack(F, P, b, cmd, hist, az0, near, n_near, robots, n_rob, gap0, work, early):
    """Least room left, in m beyond the margin, to a structure or a parked robot along the plan:
    the commands on their way, `cmd` for a decision, then braking. Only from when `cmd` arrives,
    since nothing can change what happens before. Negative means it fails; `early` returns at
    the first failure."""
    plant = (P.plant[0], P.plant[1], b.a0, P.plant[3], P.plant[4], P.plant[5], P.plant[6],
             P.plant[7])  # fmt: skip
    az = az0.copy()
    x, y, yaw, vx, vy, w = b.x, b.y, b.yaw, b.vx, b.vy, b.w
    dt = P.step_s
    steps = int(round(P.horizon_s / dt))
    hold_until = P.latency_s + P.hold_s
    floor = gap0 - 0.03
    worst = 1e9
    for k in range(steps):
        t = k * dt
        if t < P.latency_s - 1e-9:
            j = min(int(math.ceil((P.latency_s - t) / P.period - 1e-9)) - 1, HISTORY - 1)
            ex, ey, ew = hist[j, 0], hist[j, 1], hist[j, 2]
        elif t < hold_until - 1e-9:
            ex, ey, ew = cmd[0], cmd[1], cmd[2]
        else:
            speed = math.hypot(vx, vy)
            if speed < 0.03 and abs(w) < 0.05:
                break
            ex, ey, ew = CREEP * vx / speed, CREEP * vy / speed, 0.0
        c, s = math.cos(yaw), math.sin(yaw)
        ax, ay, alpha = body_accel_into(
            plant, P.module_offset, dt, c * ex + s * ey, -s * ex + c * ey, ew,
            c * vx + s * vy, -s * vx + c * vy, w, az, work,
        )  # fmt: skip
        vx += (c * ax - s * ay) * dt
        vy += (s * ax + c * ay) * dt
        w += alpha * dt
        x += vx * dt
        y += vy * dt
        yaw += w * dt
        speed = math.hypot(vx, vy)
        need = P.margin + P.margin_growth * (t + dt) + P.headway_s * speed
        if speed < P.slow_speed:
            need = 0.0
        need = min(need, floor)
        if t + dt < P.latency_s - 1e-9:
            continue
        room = _gap(F, x, y, yaw, b.half, near, n_near, robots, n_rob, b.x, b.y) - need
        worst = min(worst, room)
        if early and worst < 0.0:
            break
    return worst


@njit
def _route_command(F, R, b, o):
    """The planner's global layer: along the shortest route, slowing to stop at the target."""
    ux, uy = o[OBS_HINT], o[OBS_HINT + 1]
    leg = o[OBS_HINT + 2] * TARGET_SCALE
    tail = max(o[OBS_HINT + 3] * 10.0 - leg, 0.0)
    return _go_to(R, b.x, b.y, b.vx, b.vy, b.x + ux * leg, b.y + uy * leg, tail, b.vmax)


@njit
def _normalize(P, b, a, out):
    ax, ay = clip(a[0], -1.0, 1.0), clip(a[1], -1.0, 1.0)
    size = max(math.hypot(ax, ay), 1.0)
    out[0], out[1] = ax / size * b.vmax, ay / size * b.vmax
    out[2] = clip(a[2], -1.0, 1.0) * P.max_omega


@njit
def shield_one(F, P, R, o, a, st, out, planner):
    """Filter one normalized command `a` (3,) into `out`; returns the `Intervention`. `R` is
    the planner's parameters."""
    b = _body(F, o)
    if o[OBS_TIME] > 1.0 - 1e-6:
        st.last[:] = 0.0
        st.best_path = 1e9
        st.since_best = st.corrected = st.fallback = st.blocked = 0.0
        st.gave_up = st.wheels = 0
    hist = np.empty((HISTORY, 3))
    _sent(P, o, b, hist)
    robots = np.empty((MAX_ROBOTS, 3))
    n_rob = _parked(P, o, robots)
    near = np.empty(MAX_NEAR, np.int64)
    n_near = _near(F, P, b, near)
    work = np.empty((5, 4))
    if st.wheels:
        _steer_wheels(P, b, hist, st, work)
    else:
        _wheels(P, b, hist, st.az)
        st.wheels = 1
    az = st.az.copy()
    gap0 = _gap(F, b.x, b.y, b.yaw, b.half, near, n_near, robots, n_rob, b.x, b.y)

    path = o[OBS_HINT + 3] * 10.0
    if path < st.best_path - 0.3 or path > st.best_path + 1.0:
        st.best_path, st.since_best, st.corrected = path, 0.0, 0.0
    else:
        st.since_best += P.period
    if np.isfinite(planner[0]):
        rx, ry = planner[0] * b.vmax, planner[1] * b.vmax
    else:
        rx, ry = _route_command(F, R, b, o)
    want = np.empty(3)
    _normalize(P, b, a, want)
    fallback = st.fallback > 0.0
    if fallback:
        st.fallback -= P.period
        want[0], want[1] = rx, ry

    kind = FALLBACK if fallback else NONE
    st.gap = gap0
    if _slack(F, P, b, want, hist, az, near, n_near, robots, n_rob, gap0, work, True) >= 0.0:
        chosen = want
        st.blocked = 0.0
        st.unsafe = 0
    else:
        cands = np.zeros((N_CANDIDATES, 3))
        kinds = np.zeros(N_CANDIDATES, np.int64)
        m = 0
        for f in SLOW:
            for spin in (1.0, 0.0):
                if f == 1.0 and spin == 1.0:
                    continue
                cands[m, 0], cands[m, 1], cands[m, 2] = want[0] * f, want[1] * f, want[2] * spin
                kinds[m] = SLOWED if f < 1.0 else STEERED
                m += 1
        speed = max(math.hypot(want[0], want[1]), 0.4 * b.vmax)
        base = math.atan2(want[1], want[0]) if math.hypot(want[0], want[1]) > 0.05 else (
            math.atan2(ry, rx))  # fmt: skip
        for turn in TURNS:
            for f in SPEEDS:
                cands[m, 0] = speed * f * math.cos(base + turn)
                cands[m, 1] = speed * f * math.sin(base + turn)
                kinds[m] = STEERED
                m += 1
        cands[m, 0], cands[m, 1] = rx, ry
        kinds[m] = FALLBACK
        m += 1
        cands[m, 0], cands[m, 1], cands[m, 2] = 0.5 * rx, 0.5 * ry, 0.0
        kinds[m] = FALLBACK
        m += 1
        speed = math.hypot(b.vx, b.vy)
        if speed > 1e-3:
            cands[m, 0], cands[m, 1] = CREEP * b.vx / speed, CREEP * b.vy / speed
        kinds[m] = STOPPED
        m += 1
        cost = np.empty(m)
        ux, uy = o[OBS_HINT], o[OBS_HINT + 1]
        lx, ly = st.last[0] * b.vmax, st.last[1] * b.vmax
        for i in range(m):
            dev = math.hypot(cands[i, 0] - want[0], cands[i, 1] - want[1])
            steady = math.hypot(cands[i, 0] - lx, cands[i, 1] - ly)
            along = cands[i, 0] * ux + cands[i, 1] * uy
            spin = 0.3 * abs(cands[i, 2] - want[2]) / P.max_omega
            cost[i] = (dev + P.steady * steady - P.progress * along) / b.vmax + spin
        order = np.argsort(cost)
        pick = -1
        for i in order:
            if _slack(F, P, b, cands[i], hist, az, near, n_near, robots, n_rob, gap0, work,
                      True) >= 0.0:  # fmt: skip
                pick = i
                break
        safe = pick >= 0
        if not safe:
            best, pick = -1e18, m - 1
            for i in range(m - 1, -1, -1):
                room = _slack(F, P, b, cands[i], hist, az, near, n_near, robots, n_rob, gap0,
                              work, False)  # fmt: skip
                if room > best + 0.01:
                    best, pick = room, i
        chosen = cands[pick]
        kind = kinds[pick]
        st.unsafe = 0 if safe else 1
        st.blocked = 0.0 if safe else st.blocked + P.period
        if st.blocked >= P.give_up_s:
            st.gave_up = 1
        st.corrected += P.period
    if not fallback and st.since_best >= P.stuck_s and st.corrected >= 0.5 * st.since_best:
        st.fallback = P.fallback_s
        st.since_best, st.corrected = 0.0, 0.0
    out[0], out[1] = chosen[0] / b.vmax, chosen[1] / b.vmax
    out[2] = chosen[2] / P.max_omega
    st.last[0], st.last[1], st.last[2] = out[0], out[1], out[2]
    st.kind = kind
    return kind


@njit
def _limit(ux, uy, nx, ny, room, vn_now, brake, latency):
    """Cut the velocity toward a surface `room` m away to what can still stop before it."""
    room -= max(vn_now, 0.0) * latency
    top = math.sqrt(2.0 * brake * max(room, 0.0))
    vn = ux * nx + uy * ny
    if vn > top:
        ux -= (vn - top) * nx
        uy -= (vn - top) * ny
    return ux, uy


@njit
def barrier_one(F, P, o, a, st, out):
    """The alternative to `shield_one`: a barrier-function speed limit toward every nearby
    structure and parked robot, with no rollout."""
    b = _body(F, o)
    robots = np.empty((MAX_ROBOTS, 3))
    n_rob = _parked(P, o, robots)
    near = np.empty(MAX_NEAR, np.int64)
    n_near = _near(F, P, b, near)
    want = np.empty(3)
    _normalize(P, b, a, want)
    ux, uy = want[0], want[1]
    brake = 0.8 * min(b.a0, P.cof * 9.81)
    c, s = math.cos(b.yaw), math.sin(b.yaw)
    for _ in range(3):
        for k in range(F.bound.shape[0]):
            nx, ny = F.bound[k, 0], F.bound[k, 1]
            reach = b.half * (abs(nx * c + ny * s) + abs(ny * c - nx * s))
            room = F.bound[k, 2] - nx * b.x - ny * b.y - reach - P.margin
            ux, uy = _limit(ux, uy, nx, ny, room, b.vx * nx + b.vy * ny, brake, P.latency_s)
        for q in range(n_near):
            dx, dy = closest_on_obstacle(F, near[q], b.x, b.y)
            d = max(math.hypot(dx, dy), 1e-6)
            nx, ny = dx / d, dy / d
            room = obstacle_gap(F, near[q], b.x, b.y, b.yaw, b.half) - P.margin
            ux, uy = _limit(ux, uy, nx, ny, room, b.vx * nx + b.vy * ny, brake, P.latency_s)
        for j in range(n_rob):
            rx, ry = robots[j, 0], robots[j, 1]
            d = max(math.hypot(rx, ry), 1e-6)
            nx, ny = rx / d, ry / d
            room = _square_to_disc(rx, ry, b.yaw, b.half, robots[j, 2]) - P.margin
            ux, uy = _limit(ux, uy, nx, ny, room, b.vx * nx + b.vy * ny, brake, P.latency_s)
    before, after = math.hypot(want[0], want[1]), math.hypot(ux, uy)
    kind = NONE
    if math.hypot(ux - want[0], uy - want[1]) > 0.05:
        if after < 0.1:
            kind = STOPPED
        elif ux * want[0] + uy * want[1] > 0.985 * before * after:
            kind = SLOWED
        else:
            kind = STEERED
    out[0], out[1], out[2] = ux / b.vmax, uy / b.vmax, want[2] / P.max_omega
    st.last[0], st.last[1], st.last[2] = out[0], out[1], out[2]
    st.kind = kind
    return kind


@nb.njit(parallel=True, cache=True, error_model="numpy")
def _shield_batch(F, P, R, obs, actions, active, states, out, kinds, barrier, planner):
    for i in nb.prange(obs.shape[0]):
        if active[i] and barrier:
            kinds[i] = barrier_one(F, P, obs[i].astype(np.float64),
                                   actions[i].astype(np.float64), states[i], out[i])  # fmt: skip
        elif active[i]:
            kinds[i] = shield_one(F, P, R, obs[i].astype(np.float64), actions[i].astype(np.float64),
                                  states[i], out[i], planner[i].astype(np.float64))  # fmt: skip
        else:
            out[i] = 0.0
            kinds[i] = 0


class Shield:
    """One filter state per row of the batch; a row restarts by itself with its observation's
    task clock, as the planner's tracks do."""

    def __init__(
        self,
        field,
        config: ShieldConfig | None = None,
        *,
        period: float = 0.08,
        max_omega: float = EnvConfig().max_omega,
        barrier: bool = False,
    ):
        self.field = field
        self.barrier = barrier
        self.config = config or ShieldConfig()
        self.params = _params(self.config, period, max_omega)
        self.planner = planner_params(ARENA_BASELINE)
        self.states = np.zeros(0, STATE)

    def reset(self, n: int) -> None:
        self.states = np.zeros(n, STATE)
        self.states["best_path"] = 1e9

    def filter(
        self,
        obs: np.ndarray,
        actions: np.ndarray,
        active: np.ndarray | None = None,
        planner: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """`planner` (N, 3), the planner's commands, takes the place of its route-following
        command where it is finite."""
        n = len(obs)
        if len(self.states) != n:
            self.reset(n)
        out = np.zeros((n, 3), np.float32)
        kinds = np.zeros(n, np.int64)
        _shield_batch(
            self.field,
            self.params,
            self.planner,
            np.ascontiguousarray(obs, np.float32),
            np.ascontiguousarray(actions, np.float32),
            np.ones(n, bool) if active is None else np.asarray(active, bool),
            self.states,
            out,
            kinds,
            self.barrier,
            np.full((n, 3), np.nan, np.float32) if planner is None else planner.astype(np.float32),
        )
        return out, kinds
