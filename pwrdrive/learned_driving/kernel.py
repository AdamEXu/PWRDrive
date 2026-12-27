"""The per-environment simulation, compiled with numba and run in parallel over the batch.

Every environment is one `STATE` record with its own random stream, so results do not depend
on the thread count or on which other environments share the batch.

The robot under test runs the force law of `pwrdrive.dynamics.swerve` (drive_law="tracker")
written out as scalar code; `tests/test_learned_driving.py` holds the two together. The other
robots are acceleration-limited holonomic bodies.
"""

from __future__ import annotations

import math

import numpy as np

from pwrdrive.jit_cache import nb

from .config import CMD_RING, MAX_OTHERS, RAND_NAMES, TICK
from .field import NAV_MAX
from .geometry import (
    clip,
    closest_on_obstacle,
    njit,
    push_to_free,
    ray_distance,
    robot_gap,
    route,
    route_table,
    structure_gap,
    wrap,
)

N_RAYS = 16
RAY_REACH = 5.0  # m
N_NEAR = 3
N_OTHER_OBS = 6

# Observation layout. Axes are the field's, not the robot's, to match the action.
OBS_POS = 0  # x, y as a fraction of the field, 0..1
OBS_YAW = 2  # cos, sin
OBS_VEL = 4  # vx, vy / VEL_SCALE, omega / OMEGA_SCALE
OBS_TARGET = 7  # target minus position, / TARGET_SCALE
OBS_TARGET_FINE = 9  # the same clipped to +-1 m
OBS_TARGET_YAW = 11  # cos, sin of target heading minus heading
OBS_TIME = 13  # fraction of the time limit left
OBS_PREV = 14  # previous action
OBS_LIMITS = 17  # max speed / VEL_SCALE, launch acceleration / 10, half size
OBS_GAP = 20  # bumper-to-structure gap, clipped to 1 m
OBS_RAYS = 21  # N_RAYS distances / RAY_REACH, ray k at 2 pi k / N_RAYS
OBS_NEAR = OBS_RAYS + N_RAYS  # N_NEAR obstacles nearest first: dx, dy to surface / RAY_REACH
OBS_OTHERS = OBS_NEAR + 2 * N_NEAR  # MAX_OTHERS nearest first, N_OTHER_OBS each:
#   present, dx, dy / TARGET_SCALE, relative vx, vy / VEL_SCALE, seconds since last seen
OBS_SIZE = OBS_OTHERS + MAX_OTHERS * N_OTHER_OBS
VEL_SCALE = 4.0
OMEGA_SCALE = 8.0
TARGET_SCALE = 5.0
ACCEL_SCALE = 10.0

PARKED, WANDERER, CROSSER, BLOCKER = 0, 1, 2, 3

R = {name: i for i, name in enumerate(RAND_NAMES)}
R_MAX_SPEED, R_HALF, R_TAU, R_GAIN = (
    R["max_speed"], R["half_size"], R["drive_tau"], R["drive_gain"],
)  # fmt: skip
R_A0, R_DROOP, R_STEER, R_COF = (
    R["accel_a0"], R["accel_droop"], R["steer_k"], R["wheel_cof"],
)  # fmt: skip
R_MASS, R_MOI, R_DELAY = R["mass"], R["moi"], R["command_delay"]
R_POS_SIG, R_VEL_SIG, R_DROP, R_DROP_S = (
    R["other_pos_sigma"], R["other_vel_sigma"], R["dropout_start"], R["dropout_seconds"],
)  # fmt: skip

STEER_RATE_CAP = 6.11
STEER_DEADBAND = 0.026
GRAVITY = 9.81

STATE = np.dtype(
    [
        ("rng", "u8"),
        ("seed", "u8"),
        ("scenario", "i8"),
        ("outcome", "i8"),
        ("tick", "i8"),
        # robot under test
        ("x", "f8"),
        ("y", "f8"),
        ("yaw", "f8"),
        ("vx", "f8"),
        ("vy", "f8"),
        ("w", "f8"),
        ("az", "f8", (4,)),
        ("cmd", "f8", (CMD_RING, 3)),
        ("head", "i8"),
        ("prev", "f8", (3,)),
        # per-episode plant and sensor draw
        ("max_speed", "f8"),
        ("half", "f8"),
        ("tau", "f8"),
        ("gain", "f8"),
        ("a0", "f8"),
        ("droop", "f8"),
        ("steer_k", "f8"),
        ("cof", "f8"),
        ("mass", "f8"),
        ("moi", "f8"),
        ("delay", "i8"),
        ("pos_sigma", "f8"),
        ("vel_sigma", "f8"),
        ("drop_p", "f8"),
        # task
        ("tx", "f8"),
        ("ty", "f8"),
        ("tyaw", "f8"),
        ("table", "f8", (NAV_MAX,)),
        ("path", "f8"),
        ("wx", "f8"),
        ("wy", "f8"),
        ("path0", "f8"),
        # other robots
        ("n", "i8"),
        ("ox", "f8", (MAX_OTHERS,)),
        ("oy", "f8", (MAX_OTHERS,)),
        ("oyaw", "f8", (MAX_OTHERS,)),
        ("ovx", "f8", (MAX_OTHERS,)),
        ("ovy", "f8", (MAX_OTHERS,)),
        ("ow", "f8", (MAX_OTHERS,)),
        ("ohalf", "f8", (MAX_OTHERS,)),
        ("okind", "i8", (MAX_OTHERS,)),
        ("ospeed", "f8", (MAX_OTHERS,)),
        ("oaccel", "f8", (MAX_OTHERS,)),
        ("oyields", "i8", (MAX_OTHERS,)),
        ("ogx", "f8", (MAX_OTHERS,)),
        ("ogy", "f8", (MAX_OTHERS,)),
        ("otable", "f8", (MAX_OTHERS, NAV_MAX)),
        ("owx", "f8", (MAX_OTHERS,)),
        ("owy", "f8", (MAX_OTHERS,)),
        ("otail", "f8", (MAX_OTHERS,)),
        ("owait", "f8", (MAX_OTHERS,)),
        # what the robot believes about them
        ("sx", "f8", (MAX_OTHERS,)),
        ("sy", "f8", (MAX_OTHERS,)),
        ("svx", "f8", (MAX_OTHERS,)),
        ("svy", "f8", (MAX_OTHERS,)),
        ("sage", "f8", (MAX_OTHERS,)),
        ("sdrop", "f8", (MAX_OTHERS,)),
        # episode record
        ("ret", "f8"),
        ("travel", "f8"),
        ("min_gap", "f8"),
        ("hit_speed", "f8"),
        ("hit_closing", "f8"),
    ],
    align=True,
)


# --- random numbers (splitmix64) ------------------------------------------------------


@njit
def _mix(z):
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return z ^ (z >> np.uint64(31))


@njit
def _rnd(e):
    e.rng = e.rng + np.uint64(0x9E3779B97F4A7C15)
    return (_mix(e.rng) >> np.uint64(11)) * (1.0 / 9007199254740992.0)


@njit
def _uni(e, lo, hi):
    return lo + (hi - lo) * _rnd(e)


@njit
def _draw(e, K, i):
    return _uni(e, K.rand[i, 0], K.rand[i, 1])


@njit
def _normal(e):
    u = max(_rnd(e), 1e-300)
    return math.sqrt(-2.0 * math.log(u)) * math.cos(2.0 * math.pi * _rnd(e))


@njit
def _int(e, lo, hi):
    """Uniform integer in [lo, hi]."""
    return min(int(lo + (hi - lo + 1) * _rnd(e)), hi)


# --- reset ----------------------------------------------------------------------------


@njit
def _free_point(e, F, radius):
    """Uniform point whose disc of `radius` clears the structures."""
    x, y = 0.5 * F.length, 0.25 * F.width
    for _ in range(200):
        x, y = _uni(e, 0.0, F.length), _uni(e, 0.0, F.width)
        if structure_gap(F, x, y, 0.0, 0.0) >= radius:
            break
    return x, y


@njit
def _sample_target(e, F, K):
    beside = _rnd(e) < K.near_structure_targets
    for attempt in range(400):
        if beside and attempt < 200:
            k = _int(e, 0, F.edges.shape[0] - 1)
            t = _rnd(e)
            off = e.half + K.target_clearance + 0.15 * _rnd(e)
            x = F.edges[k, 0] + t * (F.edges[k, 2] - F.edges[k, 0]) + off * F.edge_n[k, 0]
            y = F.edges[k, 1] + t * (F.edges[k, 3] - F.edges[k, 1]) + off * F.edge_n[k, 1]
            yaw = math.atan2(F.edge_n[k, 1], F.edge_n[k, 0]) + 0.5 * math.pi * _int(e, 0, 3)
        else:
            x, y = _uni(e, 0.0, F.length), _uni(e, 0.0, F.width)
            yaw = _uni(e, -math.pi, math.pi)
        if (
            structure_gap(F, x, y, yaw, e.half) >= K.target_clearance - 1e-9
            and math.hypot(x - e.x, y - e.y) >= K.min_travel
        ):
            e.tx, e.ty, e.tyaw = x, y, wrap(yaw)
            return True
    return False


@njit
def _placement_ok(e, F, j, x, y, yaw, ego_gap):
    h = e.ohalf[j]
    if structure_gap(F, x, y, yaw, h) < 0.02:
        return False
    if robot_gap(e.x, e.y, e.yaw, e.half, x, y, yaw, h) < ego_gap:
        return False
    if robot_gap(e.tx, e.ty, e.tyaw, e.half, x, y, yaw, h) < 0.30:
        return False
    for i in range(j):
        if robot_gap(e.ox[i], e.oy[i], e.oyaw[i], e.ohalf[i], x, y, yaw, h) < 0.10:
            return False
    return True


@njit
def _set_goal(e, F, j, x, y):
    e.ogx[j], e.ogy[j] = push_to_free(F, x, y, F.route_radius)
    route_table(F, e.ogx[j], e.ogy[j], e.otable[j])


@njit
def _wander_goal(e, F, j):
    x, y = e.ox[j], e.oy[j]
    for _ in range(50):
        x, y = _free_point(e, F, F.route_radius)
        if math.hypot(x - e.tx, y - e.ty) > 1.6 and math.hypot(x - e.ox[j], y - e.oy[j]) > 1.5:
            break
    _set_goal(e, F, j, x, y)


@njit
def _plan_crossing(e, F, j, place):
    """Aim robot `j` across the remaining path, timed to meet the robot under test there.

    With `place` the crosser is also put at its starting point; returns False if that point
    is unusable.
    """
    dx, dy = e.wx - e.x, e.wy - e.y
    leg = math.hypot(dx, dy)
    # Crossing closer than this would be running over a robot that has not moved yet.
    if leg < 2.2:
        if not place:
            _wander_goal(e, F, j)
        return not place
    f = max(_uni(e, 0.35, 0.85), 1.7 / leg)
    mx, my = e.x + f * dx, e.y + f * dy
    speed = 0.8 * e.max_speed
    eta = max(f * leg / speed + 0.4 + _uni(e, -0.4, 0.4), 0.2)
    if place:
        ang = (
            math.atan2(dy, dx)
            + (0.5 * math.pi if _rnd(e) < 0.5 else -0.5 * math.pi)
            + _uni(e, -0.7, 0.7)
        )
        back = min(e.ospeed[j] * eta, 5.0)
        for _ in range(12):
            sx, sy = mx - back * math.cos(ang), my - back * math.sin(ang)
            if structure_gap(F, sx, sy, 0.0, 0.0) >= F.route_radius:
                break
            back *= 0.85
        if back < 1.2 or not _placement_ok(e, F, j, sx, sy, e.oyaw[j], 0.6):
            return False
        e.ox[j], e.oy[j] = sx, sy
        e.ow[j] = _uni(e, -1.5, 1.5)
    else:
        ang = math.atan2(my - e.oy[j], mx - e.ox[j])
        back = math.hypot(mx - e.ox[j], my - e.oy[j])
    e.owait[j] = max(eta - back / e.ospeed[j], 0.0)
    through = _uni(e, 2.0, 4.0)
    _set_goal(e, F, j, mx + through * math.cos(ang), my + through * math.sin(ang))
    return True


@njit
def _place_other(e, F, K, j, kind):
    e.okind[j] = kind
    e.ohalf[j] = _uni(e, K.other_half_lo, K.other_half_hi)
    e.ospeed[j] = _uni(e, K.other_speed_lo, K.other_speed_hi)
    e.oaccel[j] = _uni(e, 3.0, 7.0)
    e.oyields[j] = 1 if _rnd(e) < 0.5 else 0
    e.ovx[j] = e.ovy[j] = e.ow[j] = e.owait[j] = 0.0
    e.oyaw[j] = _uni(e, -math.pi, math.pi)
    if kind == BLOCKER:
        e.ospeed[j] = _uni(e, K.blocker_speed_lo, K.blocker_speed_hi) * e.max_speed
    if kind == CROSSER:
        for _ in range(30):
            if _plan_crossing(e, F, j, True):
                return True
        e.okind[j] = kind = WANDERER
    on_path = kind == PARKED and _rnd(e) < 0.5
    gap = 0.4 if kind == PARKED else 0.8
    for attempt in range(200):
        if on_path and attempt < 60:
            f = _uni(e, 0.2, 0.9)
            x = e.x + f * (e.wx - e.x) + 0.5 * _normal(e)
            y = e.y + f * (e.wy - e.y) + 0.5 * _normal(e)
        elif kind == BLOCKER and attempt < 100:
            f = _uni(e, 0.4, 1.0)
            x = e.x + f * (e.wx - e.x) + _normal(e)
            y = e.y + f * (e.wy - e.y) + _normal(e)
        else:
            x, y = _uni(e, 0.0, F.length), _uni(e, 0.0, F.width)
        if kind != PARKED:
            x, y = push_to_free(F, x, y, F.route_radius)
        if _placement_ok(e, F, j, x, y, e.oyaw[j], gap):
            e.ox[j], e.oy[j] = x, y
            if kind == WANDERER:
                _wander_goal(e, F, j)
                e.ow[j] = _uni(e, -1.5, 1.5)
            return True
    return False


@njit
def reset_one(e, F, K, seed, scenario):
    e.rng = _mix(np.uint64(seed) ^ np.uint64(0x5851F42D4C957F2D))
    e.seed = np.uint64(seed)
    pick = _rnd(e)
    if scenario < 0:
        scenario = 0
        while scenario < K.scenario_cdf.shape[0] - 1 and pick >= K.scenario_cdf[scenario]:
            scenario += 1
    e.scenario = scenario
    e.outcome = 0
    e.tick = 0

    e.max_speed = _draw(e, K, R_MAX_SPEED)
    e.half = _draw(e, K, R_HALF)
    e.tau = _draw(e, K, R_TAU)
    e.gain = _draw(e, K, R_GAIN)
    e.a0 = _draw(e, K, R_A0)
    e.droop = _draw(e, K, R_DROOP)
    e.steer_k = _draw(e, K, R_STEER)
    e.cof = _draw(e, K, R_COF)
    e.mass = _draw(e, K, R_MASS)
    e.moi = _draw(e, K, R_MOI)
    e.delay = _int(e, int(K.rand[R_DELAY, 0]), int(K.rand[R_DELAY, 1]))
    e.pos_sigma = _draw(e, K, R_POS_SIG)
    e.vel_sigma = _draw(e, K, R_VEL_SIG)
    e.drop_p = _draw(e, K, R_DROP)

    e.vx = e.vy = e.w = 0.0
    e.az[:] = _uni(e, -math.pi, math.pi)
    e.cmd[:] = 0.0
    e.prev[:] = 0.0
    e.head = 0
    while True:
        e.x, e.y = _uni(e, 0.0, F.length), _uni(e, 0.0, F.width)
        e.yaw = _uni(e, -math.pi, math.pi)
        if structure_gap(F, e.x, e.y, e.yaw, e.half) >= 0.15 and _sample_target(e, F, K):
            break
    route_table(F, e.tx, e.ty, e.table)
    e.path, e.wx, e.wy = route(F, e.table, e.x, e.y, e.tx, e.ty)
    e.path0 = e.path

    e.n = 0
    if scenario == 0:
        want = 0
    elif scenario == 3:
        want = _int(e, 1, 3)
    elif scenario == 4:
        want = _int(e, 1, 2)
    elif scenario == 5:
        want = MAX_OTHERS
    else:
        want = _int(e, 1, MAX_OTHERS)
    blockers = 0
    for _ in range(want):
        kind = scenario - 1
        if scenario == 5:
            kind = _int(e, PARKED, BLOCKER)
            if kind == BLOCKER:
                blockers += 1
                if blockers > 2:
                    kind = WANDERER
        if _place_other(e, F, K, e.n, kind):
            e.n += 1

    e.sage[:] = 0.0
    e.sdrop[:] = 0.0
    _sense(e, K, True)
    e.ret = e.travel = e.hit_speed = e.hit_closing = 0.0
    e.min_gap = 10.0


# --- sensing and observation ----------------------------------------------------------


@njit
def _sense(e, K, first):
    dt = TICK * K.decision_ticks
    for j in range(e.n):
        if not first:
            if e.sdrop[j] <= 0.0 and _rnd(e) < e.drop_p:
                e.sdrop[j] = _draw(e, K, R_DROP_S)
            if e.sdrop[j] > 0.0:
                e.sdrop[j] -= dt
                e.sage[j] += dt
                continue
        e.sx[j] = e.ox[j] + e.pos_sigma * _normal(e)
        e.sy[j] = e.oy[j] + e.pos_sigma * _normal(e)
        e.svx[j] = e.ovx[j] + e.vel_sigma * _normal(e)
        e.svy[j] = e.ovy[j] + e.vel_sigma * _normal(e)
        e.sage[j] = 0.0


@njit
def observe(F, o, body, task, limits, prev, skip, n, sx, sy, svx, svy, sage):
    """Write one robot's observation. `body` is (x, y, yaw, vx, vy, w), `task` (tx, ty, tyaw,
    share of the time left), `limits` (max speed, launch acceleration, half size). The last
    arrays are its sightings of robots 0..n-1, of which `skip` is left out."""
    x, y, yaw, vx, vy, w = body
    tx, ty, tyaw, time_left = task
    o[OBS_POS], o[OBS_POS + 1] = x / F.length, y / F.width
    o[OBS_YAW], o[OBS_YAW + 1] = math.cos(yaw), math.sin(yaw)
    o[OBS_VEL], o[OBS_VEL + 1] = vx / VEL_SCALE, vy / VEL_SCALE
    o[OBS_VEL + 2] = w / OMEGA_SCALE
    dx, dy = tx - x, ty - y
    o[OBS_TARGET], o[OBS_TARGET + 1] = dx / TARGET_SCALE, dy / TARGET_SCALE
    o[OBS_TARGET_FINE] = clip(dx, -1.0, 1.0)
    o[OBS_TARGET_FINE + 1] = clip(dy, -1.0, 1.0)
    o[OBS_TARGET_YAW] = math.cos(tyaw - yaw)
    o[OBS_TARGET_YAW + 1] = math.sin(tyaw - yaw)
    o[OBS_TIME] = time_left
    for k in range(3):
        o[OBS_PREV + k] = prev[k]
    max_speed, a0, half = limits
    o[OBS_LIMITS] = max_speed / VEL_SCALE
    o[OBS_LIMITS + 1] = a0 / ACCEL_SCALE
    o[OBS_LIMITS + 2] = half
    o[OBS_GAP] = clip(structure_gap(F, x, y, yaw, half), -1.0, 1.0)
    for k in range(N_RAYS):
        a = 2.0 * math.pi * k / N_RAYS
        o[OBS_RAYS + k] = ray_distance(F, x, y, math.cos(a), math.sin(a), RAY_REACH) / RAY_REACH

    count = F.poly_n.shape[0]
    used = 0
    for rank in range(N_NEAR):
        best, at, bx, by = 1e18, -1, 1.0, 1.0
        for i in range(min(count, 63)):
            if used >> i & 1:
                continue
            cx, cy = closest_on_obstacle(F, i, x, y)
            d = cx * cx + cy * cy
            if d < best:
                best, at, bx, by = d, i, cx / RAY_REACH, cy / RAY_REACH
        if at >= 0:
            used |= 1 << at
        o[OBS_NEAR + 2 * rank], o[OBS_NEAR + 2 * rank + 1] = bx, by

    used = 0
    for rank in range(MAX_OTHERS):
        best, at = 1e18, -1
        for j in range(n):
            if j != skip and not used >> j & 1:
                d = (sx[j] - x) ** 2 + (sy[j] - y) ** 2
                if d < best:
                    best, at = d, j
        q = OBS_OTHERS + rank * N_OTHER_OBS
        if at < 0:
            o[q : q + N_OTHER_OBS] = 0.0
            continue
        used |= 1 << at
        o[q] = 1.0
        o[q + 1] = (sx[at] - x) / TARGET_SCALE
        o[q + 2] = (sy[at] - y) / TARGET_SCALE
        o[q + 3] = (svx[at] - vx) / VEL_SCALE
        o[q + 4] = (svy[at] - vy) / VEL_SCALE
        o[q + 5] = sage[at]


@njit
def write_obs(e, F, K, o):
    observe(
        F,
        o,
        (e.x, e.y, e.yaw, e.vx, e.vy, e.w),
        (e.tx, e.ty, e.tyaw, 1.0 - e.tick / K.timeout_ticks),
        (e.max_speed, e.a0, e.half),
        e.prev,
        -1,
        e.n,
        e.sx,
        e.sy,
        e.svx,
        e.svy,
        e.sage,
    )


# --- dynamics -------------------------------------------------------------------------


@njit
def body_accel(plant, r, dt, ux, uy, uw, bx, by, w, az):
    """Swerve force law for one step: body-frame command and velocity to body acceleration.

    `plant` is (tau, gain, a0, droop, steer_k, wheel_cof, mass, moi), `r` the module offset.
    Advances the four wheel azimuths in `az` in place.
    """
    return body_accel_into(plant, r, dt, ux, uy, uw, bx, by, w, az, np.empty((5, 4)))


@njit
def body_accel_into(plant, r, dt, ux, uy, uw, bx, by, w, az, work):
    """`body_accel` with (5, 4) scratch space supplied, for loops where allocating shows."""
    tau, gain, a0, droop, steer_k, cof, mass, moi = plant
    sum_r2 = 8.0 * r * r
    quarter = 0.25 * mass
    k = quarter / tau
    blend = 1.0 - math.exp(-steer_k * dt)
    most = STEER_RATE_CAP * dt
    slip_x, slip_y, ca, sa, roll = work[0], work[1], work[2], work[3], work[4]
    mean_x = mean_y = yaw_slip = 0.0
    for i in range(4):
        rx = r if i < 2 else -r
        ry = r if i % 2 == 0 else -r
        mx, my = ux - uw * ry, uy + uw * rx
        speed = math.hypot(mx, my)
        err = wrap(math.atan2(my, mx) - az[i])
        if abs(err) > 0.5 * math.pi:
            err = wrap(err + math.pi)
            speed = -speed
        if abs(err) >= STEER_DEADBAND:
            az[i] = wrap(az[i] + clip(err * blend, -most, most))
        ca[i], sa[i] = math.cos(az[i]), math.sin(az[i])
        gx, gy = bx - w * ry, by + w * rx
        roll[i] = gx * ca[i] + gy * sa[i]
        slip_x[i] = gain * speed * ca[i] - gx
        slip_y[i] = gain * speed * sa[i] - gy
        mean_x += 0.25 * slip_x[i]
        mean_y += 0.25 * slip_y[i]
        yaw_slip += (rx * slip_y[i] - ry * slip_x[i]) / sum_r2

    q = dt / tau
    g_t = (1.0 - math.exp(-q)) / q - 1.0
    q = dt * k * sum_r2 / moi
    g_w = (1.0 - math.exp(-q)) / q - 1.0
    grip = cof * quarter * GRAVITY
    fx = fy = torque = 0.0
    for i in range(4):
        rx = r if i < 2 else -r
        ry = r if i % 2 == 0 else -r
        dx = k * (slip_x[i] + g_t * mean_x - g_w * yaw_slip * ry)
        dy = k * (slip_y[i] + g_t * mean_y + g_w * yaw_slip * rx)
        along = dx * ca[i] + dy * sa[i]
        side = -dx * sa[i] + dy * ca[i]
        motor = quarter * max(a0 - droop * math.copysign(1.0, along) * roll[i], 0.0)
        cap = min(motor, grip)
        along = clip(along, -cap, cap)
        cap = math.sqrt(max(grip * grip - along * along, 0.0))
        side = clip(side, -cap, cap)
        px, py = along * ca[i] - side * sa[i], along * sa[i] + side * ca[i]
        fx += px
        fy += py
        torque += rx * py - ry * px
    return fx / mass, fy / mass, torque / moi


@njit
def drive_tick(e, K, cx, cy, cw):
    """One 50 Hz tick of the robot under test: delay, steering lag, tire and motor limits."""
    e.head = (e.head + 1) % CMD_RING
    e.cmd[e.head, 0], e.cmd[e.head, 1], e.cmd[e.head, 2] = cx, cy, cw
    at = (e.head - e.delay) % CMD_RING
    c, s = math.cos(e.yaw), math.sin(e.yaw)
    plant = (e.tau, e.gain, e.a0, e.droop, e.steer_k, e.cof, e.mass, e.moi)
    ax, ay, alpha = body_accel(
        plant,
        K.module_offset,
        TICK,
        c * e.cmd[at, 0] + s * e.cmd[at, 1],
        -s * e.cmd[at, 0] + c * e.cmd[at, 1],
        e.cmd[at, 2],
        c * e.vx + s * e.vy,
        -s * e.vx + c * e.vy,
        e.w,
        e.az,
    )
    e.vx += (c * ax - s * ay) * TICK
    e.vy += (s * ax + c * ay) * TICK
    e.w += alpha * TICK
    e.x += e.vx * TICK
    e.y += e.vy * TICK
    e.yaw = wrap(e.yaw + e.w * TICK)


@njit
def plan_others(e, F):
    """Refresh the route waypoints once per decision; they move slowly."""
    for j in range(e.n):
        if e.okind[j] == WANDERER or e.okind[j] == CROSSER:
            dist, e.owx[j], e.owy[j] = route(F, e.otable[j], e.ox[j], e.oy[j], e.ogx[j], e.ogy[j])
            e.otail[j] = dist - math.hypot(e.owx[j] - e.ox[j], e.owy[j] - e.oy[j])


@njit
def _steer_toward(e, j, speed):
    """Desired velocity of robot `j` along its route, and the distance left."""
    dx, dy = e.owx[j] - e.ox[j], e.owy[j] - e.oy[j]
    d = math.hypot(dx, dy)
    dist = d + e.otail[j]
    v = min(speed, math.sqrt(2.0 * 0.7 * e.oaccel[j] * max(dist - 0.1, 0.0)))
    if d < 1e-6:
        return 0.0, 0.0, dist
    return v * dx / d, v * dy / d, dist


@njit
def _block(F, K, e, j):
    """Velocity toward a station between the robot under test and where it is going, never
    so close to the target that it is sealed off. A second blocker takes a deeper station."""
    dx, dy = e.wx - e.x, e.wy - e.y
    leg = math.hypot(dx, dy)
    if leg > 1e-6:
        depth = 0
        for i in range(j):
            depth += e.okind[i] == BLOCKER
        ahead = min(K.blocker_lead + 1.5 * depth, 0.6 * max(leg, 1.0))
        gx, gy = e.x + dx / leg * ahead, e.y + dy / leg * ahead
        tx, ty = gx - e.tx, gy - e.ty
        near = math.hypot(tx, ty)
        if near < 1.5:
            if near < 1e-6:
                tx, ty, near = e.ox[j] - e.tx, e.oy[j] - e.ty, 1.0
                near = max(math.hypot(tx, ty), 1e-6)
            gx, gy = e.tx + tx / near * 1.5, e.ty + ty / near * 1.5
        e.ogx[j], e.ogy[j] = push_to_free(F, gx, gy, F.route_radius)
    dx, dy = e.ogx[j] - e.ox[j], e.ogy[j] - e.oy[j]
    d = math.hypot(dx, dy)
    if d < 1e-6:
        return 0.0, 0.0
    v = min(e.ospeed[j], 3.0 * d)
    return v * dx / d, v * dy / d


@njit
def _hold_off(K, e, j, vx, vy):
    """Remove closing speed a blocker could not brake away before touching."""
    rx, ry = e.x - e.ox[j], e.y - e.oy[j]
    gap = math.hypot(rx, ry)
    if 1e-6 < gap < 4.0:
        closing = (vx * rx + vy * ry) / gap
        allowed = math.sqrt(2.0 * 0.6 * e.oaccel[j] * max(gap - K.blocker_standoff, 0.0))
        if closing > allowed:
            vx -= (closing - allowed) * rx / gap
            vy -= (closing - allowed) * ry / gap
    return vx, vy


@njit
def others_tick(e, F, K):
    for j in range(e.n):
        kind = e.okind[j]
        if kind == PARKED:
            continue
        vx = vy = 0.0
        if e.owait[j] > 0.0:
            e.owait[j] -= TICK
        elif kind == BLOCKER:
            vx, vy = _block(F, K, e, j)
        else:
            vx, vy, dist = _steer_toward(e, j, e.ospeed[j])
            if dist < 0.25:
                if kind == CROSSER:
                    _plan_crossing(e, F, j, False)
                else:
                    _wander_goal(e, F, j)
                    e.owait[j] = _uni(e, 0.0, 1.0)
                e.owx[j], e.owy[j], e.otail[j] = e.ox[j], e.oy[j], 1.0
            speed = math.hypot(vx, vy)
            if kind == WANDERER and e.oyields[j] and speed > 1e-3:
                rx, ry = e.x - e.ox[j], e.y - e.oy[j]
                ahead = (rx * vx + ry * vy) / speed
                aside = abs(rx * vy - ry * vx) / speed
                if 0.0 < ahead < 1.4 + speed * speed / (2.0 * e.oaccel[j]) and aside < 1.1:
                    vx = vy = 0.0
        for i in range(e.n):
            if i != j:
                rx, ry = e.ox[j] - e.ox[i], e.oy[j] - e.oy[i]
                d = math.hypot(rx, ry)
                if 1e-6 < d < 1.6:
                    vx += 4.0 * (1.6 - d) * rx / d
                    vy += 4.0 * (1.6 - d) * ry / d
        if kind == BLOCKER:
            vx, vy = _hold_off(K, e, j, vx, vy)
        speed = math.hypot(vx, vy)
        if speed > e.ospeed[j]:
            vx, vy = vx * e.ospeed[j] / speed, vy * e.ospeed[j] / speed
        dx, dy = vx - e.ovx[j], vy - e.ovy[j]
        d = math.hypot(dx, dy)
        step = min(d, max(d / 0.1 * TICK, 0.0), e.oaccel[j] * TICK)
        if d > 1e-9:
            e.ovx[j] += dx / d * step
            e.ovy[j] += dy / d * step
        x, y = e.ox[j] + e.ovx[j] * TICK, e.oy[j] + e.ovy[j] * TICK
        nx, ny = push_to_free(F, x, y, F.route_radius)
        if kind == BLOCKER:
            after = math.hypot(nx - e.x, ny - e.y)
            if after < min(K.blocker_standoff, math.hypot(e.ox[j] - e.x, e.oy[j] - e.y)):
                nx, ny = e.ox[j], e.oy[j]
        if nx != x or ny != y:
            e.ovx[j], e.ovy[j] = (nx - e.ox[j]) / TICK, (ny - e.oy[j]) / TICK
            lim = math.hypot(e.ovx[j], e.ovy[j])
            if lim > e.ospeed[j]:
                e.ovx[j] *= e.ospeed[j] / lim
                e.ovy[j] *= e.ospeed[j] / lim
        e.ox[j], e.oy[j] = nx, ny
        e.oyaw[j] = wrap(e.oyaw[j] + e.ow[j] * TICK)


# --- step -----------------------------------------------------------------------------


@njit
def _robot_gap_min(e):
    gap, at = 10.0, -1
    for j in range(e.n):
        if abs(e.ox[j] - e.x) > 3.0 or abs(e.oy[j] - e.y) > 3.0:
            continue
        g = robot_gap(e.x, e.y, e.yaw, e.half, e.ox[j], e.oy[j], e.oyaw[j], e.ohalf[j])
        if g < gap:
            gap, at = g, j
    return gap, at


@njit
def _potential(e, K):
    """Shaping is the drop in this, so no loop of states can collect it twice."""
    near = math.exp(-e.path / K.r_heading_fade)
    return K.r_progress * e.path + K.r_heading * near * abs(wrap(e.tyaw - e.yaw))


@njit
def world_tick(e, F, K, x0, y0):
    """The rest of a tick once the robot has moved from (x0, y0): the others move, then
    contact, arrival and the clock are judged. Returns the gap to the nearest robot."""
    others_tick(e, F, K)
    e.tick += 1
    e.travel += math.hypot(e.x - x0, e.y - y0)
    struct = structure_gap(F, e.x, e.y, e.yaw, e.half) < 0.0
    gap, at = _robot_gap_min(e)
    e.min_gap = min(e.min_gap, gap)
    if struct or gap < 0.0:
        e.outcome = 4 if struct and gap < 0.0 else 2 if struct else 3
        e.hit_speed = math.hypot(e.vx, e.vy)
        if gap < 0.0:
            rx, ry = e.ox[at] - e.x, e.oy[at] - e.y
            e.hit_closing = ((e.vx - e.ovx[at]) * rx + (e.vy - e.ovy[at]) * ry) / max(
                math.hypot(rx, ry), 1e-6
            )
    elif (
        math.hypot(e.tx - e.x, e.ty - e.y) <= K.arrive_pos
        and abs(wrap(e.tyaw - e.yaw)) <= K.arrive_yaw
        and math.hypot(e.vx, e.vy) <= K.arrive_speed
        and abs(e.w) <= K.arrive_omega
    ):
        e.outcome = 1
    elif e.tick >= K.timeout_ticks:
        e.outcome = 5
    return gap


@njit
def end_decision(e, F, K, ax, ay, aw):
    e.prev[0], e.prev[1], e.prev[2] = ax, ay, aw
    e.path, e.wx, e.wy = route(F, e.table, e.x, e.y, e.tx, e.ty)
    _sense(e, K, False)


@njit
def step_one(e, F, K, action):
    """Advance one decision; returns the reward. A finished episode is left untouched."""
    if e.outcome != 0:
        return 0.0
    ax, ay = clip(action[0], -1.0, 1.0), clip(action[1], -1.0, 1.0)
    aw = clip(action[2], -1.0, 1.0)
    size = math.hypot(ax, ay)
    if size > 1.0:
        ax, ay = ax / size, ay / size
    cx, cy, cw = ax * e.max_speed, ay * e.max_speed, aw * K.max_omega
    before = _potential(e, K)
    gap = 10.0
    plan_others(e, F)
    for _ in range(K.decision_ticks):
        x0, y0 = e.x, e.y
        drive_tick(e, K, cx, cy, cw)
        gap = world_tick(e, F, K, x0, y0)
        if e.outcome != 0:
            break
    end_decision(e, F, K, ax, ay, aw)

    reward = (
        before
        - _potential(e, K)
        + K.r_time
        + K.r_proximity * clip(1.0 - gap / K.r_proximity_range, 0.0, 1.0)
    )
    if e.outcome == 1:
        reward += K.r_arrive
    elif 2 <= e.outcome <= 4:
        reward += K.r_collide
    elif e.outcome == 5:
        reward += K.r_timeout
    e.ret += reward
    return reward


_BLANK = np.zeros(1, STATE)


@nb.njit(parallel=True, cache=True, error_model="numpy")
def reset_batch(S, F, K, mask, seeds, scenarios, obs):
    for i in nb.prange(S.shape[0]):
        if mask[i]:
            S[i] = _BLANK[0]
            reset_one(S[i], F, K, seeds[i], scenarios[i])
            write_obs(S[i], F, K, obs[i])


@nb.njit(parallel=True, cache=True, error_model="numpy")
def step_batch(S, F, K, actions, obs, reward, terminated):
    for i in nb.prange(S.shape[0]):
        e = S[i]
        reward[i] = step_one(e, F, K, actions[i])
        terminated[i] = e.outcome != 0
        write_obs(e, F, K, obs[i])


@nb.njit(parallel=True, cache=True, error_model="numpy")
def autoreset_batch(S, F, K, obs, final_obs, ended, seed_span):
    """Copy finished environments' last observation and record out, then start new ones."""
    for i in nb.prange(S.shape[0]):
        e = S[i]
        if e.outcome != 0:
            final_obs[i] = obs[i]
            ended[i] = S[i]
            # Striding by the batch width keeps every environment on its own seeds.
            nxt = (e.seed + np.uint64(S.shape[0])) % np.uint64(seed_span)
            S[i] = _BLANK[0]
            reset_one(e, F, K, nxt, -1)
            write_obs(e, F, K, obs[i])
