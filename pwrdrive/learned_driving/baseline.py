"""The hand-written controller a learned policy has to beat.

Global layer: the shortest path around the fixed structures, from the same routing graph
the environment uses. Local layer: sampling-based predictive control. Each decision it rolls
out a few hundred two-phase plans (hold one velocity for a while, then head for the target
along the global path) through a model of the drivetrain, predicts the other
robots at constant velocity from a Kalman-filtered track, and takes the cheapest plan. The
rollout uses the simulator's own swerve force law at its nominal constants; the episode's
true plant, command delay and wheel angles stay hidden from it, as they are from a policy.

It sees only the observation vector plus the field map. The tracks are its only memory; they
restart by themselves when an episode does.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, fields
from typing import NamedTuple

import numpy as np

from pwrdrive.config.models import RobotParams
from pwrdrive.jit_cache import nb

from .config import MAX_OTHERS
from .env import DEFAULT_THREADS, EnvSpec, thread_limit
from .field import NAV_MAX, FieldArrays
from .geometry import (
    clip,
    in_lane,
    in_lane_box,
    keepout_gap,
    leg_cost,
    line_free,
    njit,
    push_to_free,
    route,
    route_table,
    wrap,
)
from .kernel import (
    ACCEL_SCALE,
    N_OTHER_OBS,
    OBS_LIMITS,
    OBS_OTHERS,
    OBS_POS,
    OBS_PREV,
    OBS_TARGET,
    OBS_TARGET_YAW,
    OBS_TIME,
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
    """Constants found by `tune_baseline` on training seeds."""

    headings: int = 16
    horizon_s: float = 1.6
    step_s: float = 0.04
    lag_s: float = 0.034  # command delay the rollout assumes
    brake: float = 4.0  # m/s^2, deceleration planned for at the target
    pos_gain: float = 2.1  # 1/s, approach speed per metre close to the target
    lead_s: float = 0.0  # s, steer from where the robot will be, to damp the steering lag
    yaw_gain: float = 2.5  # 1/s
    yaw_accel: float = 8.8  # rad/s^2, deceleration planned for at the target heading
    max_turn: float = 3.5  # rad/s
    other_radius: float = 0.66  # m, between a bumper square's inscribed and corner radius
    robot_margin: float = 0.20  # m of gap below which another robot costs
    margin_growth: float = 0.12  # m of extra margin per second of prediction
    stale_growth: float = 1.2  # m of extra margin per second since the last sighting
    structure_margin: float = 0.09
    hit_cost: float = 77.0
    margin_cost: float = 1.2
    discount_s: float = 1.2  # how fast predicted contact loses weight with lead time
    switch_cost: float = 0.10
    yaw_cost: float = 0.30  # metres of path one radian of heading error is worth
    end_cost: float = 1.0  # weight of the path left at the end of the horizon
    detour_speed: float = 0.5  # m/s, robots slower than this are routed around
    detour_radius: float = 1.29  # m, centre distance that route keeps from them
    track_accel: float = 4.0  # m/s^2, how hard the tracker expects others to manoeuvre
    track_pos_sigma: float = 0.044  # m, assumed sighting error
    track_vel_sigma: float = 0.15  # m/s
    wheel_trust: float = 0.5  # weight of the observed velocity in the wheel-angle estimate
    track_gate: float = 0.8  # m, farthest a sighting may land from its track
    # Per (m/s)^2 of predicted impact. Above zero a plan may touch other robots and is stopped by
    # them; at zero a touch ends the plan at `hit_cost`, as it ends a version 1 episode.
    impact_cost: float = 0.0


# For the arena, where contact is priced by speed and commands arrive up to 260 ms late: found by
# `tune_baseline --arena` on training seeds against the training behaviours.
ARENA_BASELINE = BaselineConfig(
    horizon_s=1.077,
    lag_s=0.092,
    brake=1.5,
    pos_gain=1.457,
    yaw_gain=1.37,
    yaw_accel=12.137,
    max_turn=3.307,
    other_radius=0.718,
    robot_margin=0.05,
    margin_growth=0.0,
    stale_growth=0.626,
    structure_margin=0.135,
    hit_cost=96.931,
    margin_cost=1.786,
    discount_s=2.677,
    switch_cost=0.0,
    yaw_cost=0.271,
    end_cost=0.2,
    detour_speed=1.46,
    detour_radius=1.323,
    track_accel=3.801,
    track_pos_sigma=0.129,
    track_vel_sigma=0.05,
    wheel_trust=0.297,
    impact_cost=4.738,
)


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
    stale_growth: float
    structure_margin: float
    hit_cost: float
    margin_cost: float
    discount_s: float
    switch_cost: float
    yaw_cost: float
    end_cost: float
    detour_speed: float
    detour_radius: float
    track_accel: float
    track_pos_sigma: float
    track_vel_sigma: float
    wheel_trust: float
    track_gate: float
    impact_cost: float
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


SENT = 4
TRACK = np.dtype(
    [
        ("n", "i8"),
        ("x", "f8", (MAX_OTHERS, 4)),  # x, y, vx, vy
        ("p", "f8", (MAX_OTHERS, 3)),  # per-axis covariance: pos, cross, vel
        ("age", "f8", (MAX_OTHERS,)),
        ("az", "f8", (4,)),  # dead-reckoned wheel azimuths
        ("sent", "f8", (SENT, 3)),  # commands possibly still on their way, newest first
    ],
    align=True,
)


@njit
def _track(P, o, x0, y0, vx0, vy0, T, dt):
    """Kalman-filter the other robots. Sightings carry no identity, so each is matched to
    the nearest prediction; one that matches nothing starts a new track."""
    if o[OBS_TIME] > 1.0 - 1e-6:
        T.n = 0
    old = T.x.copy()
    old_p = T.p.copy()
    old_n = T.n
    q = P.track_accel**2
    for i in range(old_n):
        old[i, 0] += old[i, 2] * dt
        old[i, 1] += old[i, 3] * dt
        a, b, c = old_p[i, 0], old_p[i, 1], old_p[i, 2]
        old_p[i, 0] = a + 2.0 * dt * b + dt * dt * c + 0.25 * dt**4 * q
        old_p[i, 1] = b + dt * c + 0.5 * dt**3 * q
        old_p[i, 2] = c + dt * dt * q
    taken = np.zeros(MAX_OTHERS, np.bool_)
    T.n = 0
    for j in range(MAX_OTHERS):
        k = OBS_OTHERS + j * N_OTHER_OBS
        if o[k] < 0.5:
            continue
        age = o[k + 5]
        vx, vy = o[k + 3] * VEL_SCALE + vx0, o[k + 4] * VEL_SCALE + vy0
        x = x0 + o[k + 1] * TARGET_SCALE
        y = y0 + o[k + 2] * TARGET_SCALE
        best, at = P.track_gate, -1
        for i in range(old_n):
            d = math.hypot(old[i, 0] - x - vx * age, old[i, 1] - y - vy * age)
            if not taken[i] and d < best + 3.0 * age:
                best, at = d, i
        n = T.n
        T.n += 1
        T.age[n] = age
        rp, rv = P.track_pos_sigma**2, P.track_vel_sigma**2
        if at < 0:
            T.x[n, 0], T.x[n, 1], T.x[n, 2], T.x[n, 3] = x + vx * age, y + vy * age, vx, vy
            T.p[n, 0], T.p[n, 1], T.p[n, 2] = rp, 0.0, rv
            continue
        taken[at] = True
        T.x[n] = old[at]
        T.p[n] = old_p[at]
        if age > 1e-6:
            continue
        a, b, c = old_p[at, 0], old_p[at, 1], old_p[at, 2]
        det = (a + rp) * (c + rv) - b * b
        k00, k01 = (a * (c + rv) - b * b) / det, (b * (a + rp) - a * b) / det
        k10, k11 = (b * (c + rv) - b * c) / det, (c * (a + rp) - b * b) / det
        for axis in range(2):
            ep = (x if axis == 0 else y) - old[at, axis]
            ev = (vx if axis == 0 else vy) - old[at, 2 + axis]
            T.x[n, axis] += k00 * ep + k01 * ev
            T.x[n, 2 + axis] += k10 * ep + k11 * ev
        T.p[n, 0] = (1.0 - k00) * a - k01 * b
        T.p[n, 1] = (1.0 - k00) * b - k01 * c
        T.p[n, 2] = (1.0 - k11) * c - k10 * b


@njit
def _add_octagon(h, i, x, y, r):
    for k in range(8):
        a = 0.25 * math.pi * (k + 0.5)
        h[i, k, 0], h[i, k, 1] = math.cos(a), math.sin(a)
        h[i, k, 2] = h[i, k, 0] * x + h[i, k, 1] * y + r


LANE_LOOK_S = 1.0  # s ahead at its velocity: near a passage, it turns square to it
LANE_NEAR_M = 1.5  # m to a waypoint on a lane: near a passage
LANE_MOVING = 0.5  # m/s; slower, only being on a lane counts


@njit
def _near_lane(F, x, y, vx, vy, wx, wy):
    """Whether the robot should be square to a passage: on its lane, or driving into it within
    LANE_LOOK_S or toward a waypoint on it close by. Slow beside one, as when docking, it need
    not be."""
    for k in range(F.lane.shape[0]):
        if in_lane(F, k, x, y):
            return True
    if math.hypot(vx, vy) < LANE_MOVING:
        return False
    if _on_lane(F, x, y) or _on_lane(F, x + vx * LANE_LOOK_S, y + vy * LANE_LOOK_S):
        return True
    return math.hypot(wx - x, wy - y) < LANE_NEAR_M and _on_lane(F, wx, wy)


@njit
def _off_square(yaw):
    return (yaw + 0.25 * math.pi) % (0.5 * math.pi) - 0.25 * math.pi


@njit
def _square_err(F, yaw, goal_yaw, gx, gy):
    """How far to turn to be square: to the nearest square heading, or to the one nearest the
    target's heading when the target is in a passage, where a square robot cannot turn round."""
    if _on_lane(F, gx, gy):
        return wrap(goal_yaw - _off_square(goal_yaw) - yaw)
    return -_off_square(yaw)


LANE_GAIN = 4.0  # 1/s toward the middle of a lane, across it
LANE_SIDE_MPS = 1.0  # most speed across a lane
LANE_LEAD_S = 0.15  # s: steer across from where it will be, against the steering lag
LANE_HOLD_M = 0.6  # m short of a passage's mouth where it waits until it is on the lane


@njit
def _follow(F, P, x, y, vx, vy, wx, wy, tail, vmax):
    """`_go_to`, except in front of or inside a passage, where it drives along the lane and
    steers to the lane's middle, or across to a waypoint inside the lane, as it goes. Off the
    lane, it goes no nearer the passage's mouth until it is across on the lane."""
    for k in range(F.lane.shape[0]):
        if not in_lane_box(F, k, x, y):
            continue
        b = F.lane[k]
        along_x = b[2] - b[0] >= b[3] - b[1]
        a, a_to, v_a = (x, wx, vx) if along_x else (y, wy, vy)
        s, s_to, v_s = (y, wy, vy) if along_x else (x, wx, vx)
        lo, hi = (b[1], b[3]) if along_x else (b[0], b[2])
        a_lo, a_hi = (b[0], b[2]) if along_x else (b[1], b[3])
        if abs(a_to - a) < 0.3:
            break
        ahead = a_to - a - v_a * P.lead_s
        dist = abs(ahead) + tail
        speed = min(vmax, math.sqrt(2.0 * P.brake * dist), P.pos_gain * dist)
        aim = clip(s_to, lo, hi) if a_lo + 1e-6 < a_to < a_hi - 1e-6 else 0.5 * (lo + hi)
        side = clip(LANE_GAIN * (aim - s - v_s * LANE_LEAD_S), -LANE_SIDE_MPS, LANE_SIDE_MPS)
        along = math.copysign(math.sqrt(max(speed * speed - side * side, 0.0)), ahead)
        if not lo <= s <= hi:
            mouth = a_lo + b[8] if ahead > 0.0 else a_hi - b[8]
            room = abs(mouth - a) - LANE_HOLD_M
            along = math.copysign(min(abs(along), max(room, 0.0) * P.pos_gain), along)
        return (along, side) if along_x else (side, along)
    return _go_to(P, x, y, vx, vy, wx, wy, tail, vmax)


@njit
def _on_lane(F, x, y):
    for k in range(F.lane.shape[0]):  # noqa: SIM110  numba has no any()
        if in_lane_box(F, k, x, y):
            return True
    return False


@njit
def _route_around(F, gx, gy, ox, oy, slow, radius):
    """The field with slow robots added as routing obstacles, and its distance table."""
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
    corner = (radius + 0.01) / math.cos(math.pi / 8)
    for j in range(slow.shape[0]):
        if slow[j]:
            _add_octagon(grown_h, at, ox[j], oy[j], radius)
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
        lane_end = i < F.nav.shape[0] and _on_lane(F, x, y)
        for k in range(F.bound.shape[0]):
            if F.bound[k, 0] * x + F.bound[k, 1] * y > F.bound[k, 2] - F.route_radius + 1e-9:
                ok = ok and lane_end
        for q in range(base if lane_end else 0, base + count):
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
        F.length, F.width, F.solid_v, F.solid_h, F.solid_n, F.bump_box,
        F.bound, F.poly_v, F.poly_h, F.poly_n, F.edges, F.edge_n,
        F.route_radius, grown_h, grown_n, nav, F.nav_d, F.zone_v, F.zone_h, F.zone_n, F.lane,
        F.bump_mps, F.other_mps, F.route_mps, F.route_accel, F.nav_shut, F.gap,
    )  # fmt: skip

    # Dijkstra from the goal, testing visibility only where it could shorten a path.
    table = np.full(max(kept, 1), 1e9)
    closed = np.zeros(max(kept, 1), np.bool_)
    px, py = push_to_free(G, gx, gy, F.route_radius)
    for i in range(kept):
        if line_free(G, nav[i, 0], nav[i, 1], px, py):
            table[i] = leg_cost(G, nav[i, 0], nav[i, 1], gx, gy)
    for _ in range(kept):
        near, i = 1e9, -1
        for q in range(kept):
            if not closed[q] and table[q] < near:
                near, i = table[q], q
        if i < 0:
            break
        closed[i] = True
        for q in range(kept):
            d = near + leg_cost(G, nav[i, 0], nav[i, 1], nav[q, 0], nav[q, 1])
            if (
                not closed[q]
                and d < table[q]
                and line_free(G, nav[i, 0], nav[i, 1], nav[q, 0], nav[q, 1])
            ):
                table[q] = d
    return G, table


@njit
def _track_wheels(P, plant, T, vx, vy, yaw, w, px, py, pw, period, first):
    """Estimate the wheel angles, which the observation leaves out: steer them through the
    last command, then trust the ground velocity of any corner that is really rolling."""
    c, s = math.cos(yaw), math.sin(yaw)
    bx, by = c * vx + s * vy, -s * vx + c * vy
    if first:
        T.az[:] = 0.0
    else:
        ux, uy = c * px + s * py, -s * px + c * py
        for _ in range(2):
            body_accel(plant, P.module_offset, 0.5 * period, ux, uy, pw, bx, by, w, T.az)
    for i in range(4):
        rx = P.module_offset if i < 2 else -P.module_offset
        ry = P.module_offset if i % 2 == 0 else -P.module_offset
        mx, my = bx - w * ry, by + w * rx
        speed = math.hypot(mx, my)
        err = wrap(math.atan2(my, mx) - T.az[i])
        if abs(err) > 0.5 * math.pi:
            err = wrap(err + math.pi)
        T.az[i] = wrap(T.az[i] + P.wheel_trust * min(speed, 1.0) * err)


@njit
def _plan(F, P, o, max_omega, period, T, action):
    x0, y0 = o[OBS_POS] * F.length, o[OBS_POS + 1] * F.width
    yaw0 = math.atan2(o[OBS_YAW + 1], o[OBS_YAW])
    vx0, vy0 = o[OBS_VEL] * VEL_SCALE, o[OBS_VEL + 1] * VEL_SCALE
    w0 = o[OBS_VEL + 2] * OMEGA_SCALE
    gx, gy = x0 + o[OBS_TARGET] * TARGET_SCALE, y0 + o[OBS_TARGET + 1] * TARGET_SCALE
    err0 = math.atan2(o[OBS_TARGET_YAW + 1], o[OBS_TARGET_YAW])
    vmax, a0, half = o[OBS_LIMITS] * VEL_SCALE, o[OBS_LIMITS + 1] * ACCEL_SCALE, o[OBS_LIMITS + 2]
    px, py, pw = o[OBS_PREV] * vmax, o[OBS_PREV + 1] * vmax, o[OBS_PREV + 2] * max_omega

    _track(P, o, x0, y0, vx0, vy0, T, period)
    n = T.n
    ox, oy, ovx, ovy, age = T.x[:, 0], T.x[:, 1], T.x[:, 2].copy(), T.x[:, 3].copy(), T.age
    for j in range(n):
        if math.hypot(ovx[j], ovy[j]) < 0.15:
            ovx[j] = ovy[j] = 0.0

    slow = np.zeros(n, np.int64)
    for j in range(n):
        slow[j] = math.hypot(ovx[j], ovy[j]) < P.detour_speed
    # A wide berth can close a gap the robot fits through, so narrow it before giving up on
    # routing around the robots at all.
    tight = half + P.other_radius + 0.02
    for attempt in range(4):
        if attempt == 3:
            slow[:] = 0
        radius = P.detour_radius + 0.5 * attempt * (min(tight, P.detour_radius) - P.detour_radius)
        G, table = _route_around(F, gx, gy, ox, oy, slow, radius)
        path0, wx0, wy0 = route(G, table, x0, y0, gx, gy)
        if path0 < 1e8:
            break
    # The target can sit closer to a standing robot than the margins allow; they must not
    # charge more there than arriving is worth.
    room = np.full(n, 1e9)
    for j in range(n):
        if slow[j] or math.hypot(ovx[j], ovy[j]) < P.detour_speed:
            room[j] = max(
                _square_to_disc(ox[j] - gx, oy[j] - gy, yaw0 + err0, half, P.other_radius), 0.02
            )

    first = o[OBS_TIME] > 1.0 - 1e-6
    if first:
        T.sent[:] = 0.0
    for k in range(SENT - 1, 0, -1):
        T.sent[k] = T.sent[k - 1]
    T.sent[0, 0], T.sent[0, 1], T.sent[0, 2] = px, py, pw

    tau, gain, _, droop, steer_k, cof, mass, moi = P.plant
    plant = (tau, gain, a0, droop, steer_k, cof, mass, moi)
    az = np.empty(4)
    acted = T.sent[min(int(P.lag_s / period), SENT - 1)]
    _track_wheels(
        P, plant, T, vx0, vy0, yaw0, w0, acted[0], acted[1], acted[2], period, first
    )  # fmt: skip
    az0 = T.az.copy()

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
                if F.lane.shape[0] and _near_lane(F, x, y, vx, vy, wx, wy):
                    err = _square_err(F, yaw, yaw0 + err0, gx, gy)
                uw = _turn_rate(P, err, max_omega) if turn_now or t >= 0.4 else 0.0
                if follow:
                    ux, uy = _follow(F, P, x, y, vx, vy, wx, wy, tail, cap)
                else:
                    ux, uy = cvx, cvy
                if k == 0:
                    first_x, first_y, first_w = ux, uy, uw
                    cost = P.switch_cost * math.hypot(ux - px, uy - py) / vmax
            ex, ey, ew = ux, uy, uw
            if t + 1e-9 < P.lag_s:
                old = T.sent[min(int((P.lag_s - t - 1e-9) / period), SENT - 1)]
                ex, ey, ew = old[0], old[1], old[2]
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
            gap = keepout_gap(F, x, y, yaw, half)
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
                margin = P.robot_margin + P.margin_growth * moving * ahead
                margin = min(margin + P.stale_growth * age[j], room[j])
                if gap < margin:
                    cost += P.margin_cost * (1.0 - max(gap, 0.0) / margin) * weight
                    if gap < 0.0 and P.impact_cost > 0.0:
                        d = max(math.hypot(rx, ry), 1e-6)
                        closing = ((vx - ovx[j]) * rx + (vy - ovy[j]) * ry) / d
                        if closing > 0.0:
                            cost += P.impact_cost * max(closing - 0.25, 0.0) ** 2 * weight
                            vx -= closing * rx / d
                            vy -= closing * ry / d
                    elif gap < 0.0:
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
def _act_batch(F, P, obs, active, max_omega, period, tracks, actions):
    for i in nb.prange(obs.shape[0]):
        if not active[i]:
            continue
        _plan(F, P, obs[i].astype(np.float64), max_omega, period, tracks[i], actions[i])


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
        self._tracks = np.zeros(0, TRACK)

    def act(self, obs: np.ndarray, active: np.ndarray | None = None) -> np.ndarray:
        if len(obs) != len(self._tracks):
            self._tracks = np.zeros(len(obs), TRACK)
        out = np.zeros((len(obs), 3), np.float32)
        with thread_limit(self.threads):
            _act_batch(
                self.spec.field.arrays,
                self._p,
                np.ascontiguousarray(obs, np.float32),
                np.ones(len(obs), bool) if active is None else active,
                self.spec.max_omega,
                self.spec.decision_dt,
                self._tracks,
                out,
            )
        return out

    def forget(self, rows: np.ndarray) -> None:
        """Drop the tracks of these rows, for rows the planner has not seen for a while."""
        if len(self._tracks):
            self._tracks["n"][rows] = 0


class PathFollower:
    """The global layer alone: follows the shortest path and ignores other robots.

    A floor, not a measure of what avoidance is worth: without the predictive layer it also
    clips structure corners at speed, in nearly half of the empty-field episodes."""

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
