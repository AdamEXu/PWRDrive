"""Which other robots our robot knows of, and how well: what `fakerobot.robot_sight` and
`robot_tracks` make of the four cameras, in compiled code for many worlds.

A robot is seen where a camera's view reaches its bumpers past structures and other robots, by the
same chance per frame as there. Seen, its track strays as far as the real tracker's does; unseen,
it runs on at a dying speed and is given up. A robot without a track is told to nobody: the driver,
the safety filter, ordinary steering and the strategist all read the same tracks.

Nothing on the robot feels a touch. That it is against another robot, and for how long one of them
has been pinned, is worked out from its commands, its believed speed, the jolts of its IMU and these
tracks (`feel`): a touch without a push or a jolt, or with a robot it has no track of, is not known.

Left out: false robots, two tracks for one robot, a track that changes over to another robot,
colours not read yet."""

from __future__ import annotations

import math
from collections import namedtuple

import numpy as np

from pwrdrive.config.models import RobotParams, RobotSightConfig
from pwrdrive.fuel_map import geometry as fg
from pwrdrive.fuel_map.fast import _normal, _uniform
from pwrdrive.learned_driving import arena_kernel as ak
from pwrdrive.learned_driving import pose_error as pe
from pwrdrive.learned_driving.config import TICK
from pwrdrive.learned_driving.geometry import structure_gap
from pwrdrive.learned_driving.kernel import (
    MAX_OTHERS,
    N_OTHER_OBS,
    OBS_OTHERS,
    TARGET_SCALE,
    VEL_SCALE,
)
from pwrdrive.sim2d import physics as ph

njit = fg.njit

_ROBOT = RobotParams()
MASS, COF, EFFICIENCY = float(_ROBOT.mass), float(_ROBOT.wheel_cof), float(_ROBOT.drive_efficiency)

SPOTS = np.array([-0.4, -0.2, 0.0, 0.2, 0.4])  # m across a robot, where its bumper is looked for
BUMPER_Z = 0.12
BESIDE = 0.85  # m from our centre: a track nearer than this is held off (`robot_tracks.OURS`)
FAR = 1000.0  # m, where a robot without a track is kept
NOWHERE = (-60.0, -60.0)  # the same for the hand-written strategy
# Typical error of a track just seen, by distance: 15 minutes of the real tracker.
RANGES = np.array([1.0, 3.0, 5.0, 7.0, 9.5])
ERRORS = np.array([0.30, 0.23, 0.31, 0.42, 0.51])
MEDIAN = 1.177  # of the length of a pair of unit normals
SLOW, SLOW_TAU = 0.94, 0.8  # share of the error that lasts, and for how long (s)
SPEED_ERROR, SPEED_TAU = 0.7, 0.3  # m/s, s
PARKED_ERROR = 0.25  # m/s, of the speed of a robot that stands
GROWS = 0.85  # m/s, how fast an unseen robot's place gets uncertain

DELAY = 3  # ticks from a command to the wheels as far as it knows, that of `setup.REAL`
DRIVE_ERROR = 0.1  # ASSUMED, one sigma: how far its drive's strength is from what it reckons with
LET_GO_S, PUSH = 0.15, 0.15  # s, m/s: what moves it by this much more or less than its wheels do
JOLT, JOLT_NOISE = 14.0, 1.5  # m/s^2 beyond what its wheels do, and ASSUMED noise of the IMU
WIDE = 0.87  # m between the centres of two robots flat against each other
NEAR, TOWARD = 0.65, 0.5  # m more than that, and cosine off the push, for a track to be the cause
TOUCHING_S = 0.3
SLOW_MPS, TRACK_SLOW_MPS = 0.5, 0.8  # a pinned robot is slower, by its own speed and by a track
BY_WALL, BY_WALL_TRACK = 0.2, 0.7  # m, the same for a structure beside it
PROBE = 0.1  # m
# When the safety filter lets an opponent go. A referee counts a robot as pinned that another one
# presses on in the open too, after 1 s of that, and goes on until they are 72 in apart (G418,
# `core.fouls`). `pin` above is the narrower count the learned policies were trained with.
PRESS_M, PRESS_MPS = 1.25, 0.8  # between centres; the track's speed
FELT_M, FELT_MPS = 1.65, 1.2  # the same while it feels a touch: tracks are 0.3 m and 0.7 m/s off
PRESS_TAU, PRESS_LEAK = 0.3, 0.25  # s the track is smoothed over; how fast the count runs back
LET_GO, COUNTED = 0.5, 1.0  # s pressed on: until it backs off, and until a pin is taken to run
OFF_M, CLEAR_M = 1.65, 0.2  # m between centres that end the first; m past 72 in for the second
CLEAR_S, GIVE_UP_S = 3.2, 8.0
FREE, OFF, CLEAR = range(3)  # `leave`

DRIVER, FILTER, STEERING, STRATEGIST, OWN = range(5)
USERS = ("driver", "filter", "steering", "strategist", "own")

# `real`: which of USERS are given these tracks, and with OWN whether steering, the lockout and the
# aim use the robot's own estimate of its place. The others get what the driver was trained with.
# `trust`: sigma shown to the driver and to the filter at most, and the oldest track of each.
# `rough`, `stray`: the errors of the tracks and of its own pose as multiples of the usual ones,
# which the robot is not told: its `sigma` is that of the usual errors at the distance it measured.
Tracks = namedtuple(
    "Tracks",
    "on real trust cams static core body rng known hits lost err blind at age sigma still slow "
    "plain_at plain_age plain_sigma plain_still plain_slow plain_seen seen rough stray limits "
    "imu drive sent model was push touch pin pinned hold held apart origin "
    "lets press beside leave left spot",
)
# `touch`: seconds since it felt robot j. `pin`: seconds it has pinned j, `pinned`: j has pinned it.
# `hold`, `held`, `apart`, `origin`: what the two counts are made from, [.., 0] of `pin`.
# `press`: seconds it has pressed on j. `beside`: j's smoothed distance and velocity, and seconds
# since it drove at j. `leave`: FREE, OFF or CLEAR of j; `left`: for how long, and how long clear.
# `spot`: where the two were when the pin began.
P_MAX, HALF_PX, MIN_PX, REACH, HITS, TENTATIVE, TAU, AGE, SIGMA, DARK_RATE, DARK_S = range(11)
ALL = (True,) * len(USERS)
TRUST = (0.3, 0.3, 1.5, 0.6)


def limits(c: RobotSightConfig) -> np.ndarray:
    return np.array(
        [c.p_max, c.half_strength_px, c.min_width_px, c.max_range, c.confirm_hits, c.tentative_s,
         c.coast_tau, c.drop_age, c.drop_sigma, c.blackout_rate, sum(c.blackout_s) / 2]
    )  # fmt: skip


def tracks(on: bool, config, worlds: int, robots: int, half, static, core: float,
           real=ALL, trust=TRUST, lets: bool = False) -> Tracks:  # fmt: skip
    from pwrdrive.fakerobot.robot_sight import camera_layout

    r, f = (worlds, robots, robots), np.zeros
    return Tracks(
        on=np.array([on]), real=np.array(real, bool), trust=np.array(trust, float),
        cams=camera_layout(config.robot_sight.forward_camera), static=static, core=core,
        body=np.array([*half[:2], config.robot_params.robot_height], float),
        rng=f((worlds, robots, 1), np.uint64), known=f(r, bool), hits=f(r), lost=f(r),
        err=f((*r, 4)), blind=f(r), at=f((*r, 4)), age=f(r), sigma=f(r), still=f(r),
        slow=f((*r, 2)), plain_at=f((*r, 4)), plain_age=f(r), plain_sigma=f(r), plain_still=f(r),
        plain_slow=f((*r, 2)), plain_seen=f((*r, 4)), seen=f(r),
        rough=np.ones((worlds, robots)), stray=np.ones((worlds, robots)),
        limits=limits(config.robot_sight), imu=f((worlds, robots, 1), np.uint64),
        drive=np.ones((worlds, robots)), sent=f((worlds, robots, DELAY + 1, 3)),
        model=f((worlds, robots, 2)),
        was=f((worlds, robots, 2)), push=f((worlds, robots, 2)), touch=np.full(r, ak.LONG_AGO),
        pin=f(r), pinned=f(r), hold=f(r), held=f(r), apart=f((*r, 2)), origin=f((*r, 2, 4)),
        lets=np.array([lets]), press=f(r), beside=np.full((*r, 4), FAR), leave=f(r, np.int64),
        left=f((*r, 2)), spot=f((*r, 4)),
    )  # fmt: skip


def about() -> dict:
    """The settings by which contact is felt, for `stamp`."""
    return dict(
        model=(DELAY, DRIVE_ERROR), push=(LET_GO_S, PUSH), jolt=(JOLT, JOLT_NOISE),
        near=(WIDE, NEAR, TOWARD, TOUCHING_S), slow=(SLOW_MPS, TRACK_SLOW_MPS),
        wall=(BY_WALL, BY_WALL_TRACK, PROBE),
    )  # fmt: skip


def forget(T: Tracks, worlds, rng) -> None:
    for a in (T.known, T.hits, T.lost, T.blind, T.age, T.still, T.slow, T.sent, T.model, T.was,
              T.push, T.pin, T.pinned, T.hold, T.held, T.apart, T.press,
              T.leave, T.left):  # fmt: skip
        a[worlds] = 0
    T.beside[worlds] = FAR
    T.touch[worlds] = ak.LONG_AGO
    T.at[worlds] = 0.0
    T.at[worlds, ..., :2] = FAR
    T.err[worlds] = rng.normal(size=T.err[worlds].shape)
    T.rng[worlds] = rng.integers(0, 2**63, T.rng[worlds].shape, np.uint64)
    T.drive[worlds] = np.clip(1.0 + DRIVE_ERROR * T.err[worlds][:, :, 0, 0], 0.7, 1.3)
    T.imu[worlds] = T.rng[worlds] ^ np.uint64(0x9E3779B97F4A7C15)


@njit
def look(T, v, K, w, i, fresh):
    ak._look(v, K, i, fresh)
    if fresh:
        for k in (pe.SLIP, pe.HIT, pe.V_SIGMA, pe.V_BIAS, pe.GYRO, pe.V_YAW):
            v.e_par[i, k] *= T.stray[w, i]


# --- seeing ---------------------------------------------------------------------------------


@njit
def _hides(box, ox, oy, oz, x, y, z):
    """Whether a box stands in the line from a camera down to a point."""
    c, s = math.cos(box[4]), math.sin(box[4])
    ax, ay = ox - box[0], oy - box[1]
    dx, dy = x - ox, y - oy
    px, py = c * ax + s * ay, -s * ax + c * ay
    vx, vy = c * dx + s * dy, -s * dx + c * dy
    vx = vx if abs(vx) > 1e-9 else 1e-9
    vy = vy if abs(vy) > 1e-9 else 1e-9
    t0, t1 = (-box[2] - px) / vx, (box[2] - px) / vx
    s0, s1 = (-box[3] - py) / vy, (box[3] - py) / vy
    near = max(min(t0, t1), min(s0, s1), 0.0)
    far = min(max(t0, t1), max(s0, s1), 1.0)
    return near < far and oz + far * (z - oz) < box[5]


@njit
def _pixels(T, S, n, w, i, j, reach):
    """The most bumper of robot `j`, in pixels across, that a camera of robot `i` shows."""
    x, y, yaw = S.pose[w, i]
    xj, yj = S.pose[w, j, 0], S.pose[w, j, 1]
    d = max(math.hypot(xj - x, yj - y), 1e-6)
    if d > reach + 0.5:
        return 0.0
    ax, ay = -(yj - y) / d, (xj - x) / d
    c, s = math.cos(yaw), math.sin(yaw)
    best, box = 0.0, np.empty(6)
    for q in range(T.cams.shape[0]):
        cx, cy, cz, turn, wide, tall, focal = T.cams[q]
        ox, oy = x + c * cx - s * cy, y + s * cx + c * cy
        way = yaw + turn
        fx, fy = math.cos(way), math.sin(way)
        shown, deep = 0, 0.0
        for off in SPOTS:
            px, py = xj + off * ax, yj + off * ay
            ahead = (px - ox) * fx + (py - oy) * fy
            aside = (py - oy) * fx - (px - ox) * fy
            if ahead < 0.05 or abs(aside) > ahead * math.tan(0.5 * wide):
                continue
            if cz - BUMPER_Z > ahead * math.tan(0.5 * tall):
                continue
            hidden = False
            for k in range(T.static.shape[0]):
                if _hides(T.static[k], ox, oy, cz, px, py, BUMPER_Z):
                    hidden = True
                    break
            for k in range(n):
                if hidden:
                    break
                if k in (i, j):
                    continue
                box[0], box[1], box[4] = S.pose[w, k]
                box[2], box[3], box[5] = T.body[0], T.body[1], min(fg.BUMPER_TOP, T.body[2])
                hidden = _hides(box, ox, oy, cz, px, py, BUMPER_Z)
                box[2], box[3], box[5] = T.core * T.body[0], T.core * T.body[1], T.body[2]
                hidden |= _hides(box, ox, oy, cz, px, py, BUMPER_Z)
            if not hidden:
                shown += 1
                deep += ahead
        if shown:
            deep /= shown
            best = max(best, shown / len(SPOTS) * 2.0 * T.body[1] * focal / max(deep, 0.5))
    return best


# --- the tracks -------------------------------------------------------------------------------


@njit
def _strays(d):
    return np.interp(d, RANGES, ERRORS) / MEDIAN


@njit
def follow(T, S, v, w, i, dt):
    """Robot `i`'s tracks one decision on. The same draws are made whatever it sees."""
    rng, n, L, rough = T.rng[w, i], v.n, T.limits, T.rough[w, i]
    o = v.e_seen[i]
    for j in range(n):
        if j == i:
            continue
        e, t = T.err[w, i, j], T.at[w, i, j]
        for q in range(4):
            keep = math.exp(-dt / (SLOW_TAU if q < 2 else SPEED_TAU))
            e[q] = keep * e[q] + math.sqrt(1.0 - keep * keep) * _normal(rng)
        g0, g1, dark, first, second = (
            _normal(rng), _normal(rng), _uniform(rng), _uniform(rng), _uniform(rng))  # fmt: skip
        T.blind[w, i, j] = max(T.blind[w, i, j] - dt, 0.0)
        if dark < L[DARK_RATE] * dt:
            T.blind[w, i, j] = L[DARK_S]
        px = _pixels(T, S, n, w, i, j, L[REACH])
        p = (
            L[P_MAX] * px / (px + L[HALF_PX])
            if px >= L[MIN_PX] and T.blind[w, i, j] <= 0.0
            else 0.0
        )
        seen = (first < p) + (second < p)
        T.seen[w, i, j] = px
        T.lost[w, i, j] = 0.0 if seen else T.lost[w, i, j] + dt
        if not T.known[w, i, j]:
            T.hits[w, i, j] = 0.0 if T.lost[w, i, j] > L[TENTATIVE] else T.hits[w, i, j] + seen
            if T.hits[w, i, j] < L[HITS]:
                continue
            T.known[w, i, j] = True
            T.still[w, i, j] = 0.0
            T.slow[w, i, j, :] = 0.0
        if seen:
            dx, dy = v.x[j] - v.x[i], v.y[j] - v.y[i]
            size = rough * _strays(math.hypot(dx, dy))
            fast = math.sqrt(1.0 - SLOW * SLOW)
            v.sx[i, j] = v.x[j] + size * (SLOW * e[0] + fast * g0)
            v.sy[i, j] = v.y[j] + size * (SLOW * e[1] + fast * g1)
            speed = math.hypot(v.vx[j], v.vy[j])
            off = rough * (PARKED_ERROR + (SPEED_ERROR - PARKED_ERROR) * min(speed, 1.0))
            v.svx[i, j], v.svy[i, j] = v.vx[j] + off * e[2], v.vy[j] + off * e[3]
            pe.relocate(v, i, j)
            t[0], t[1], t[2], t[3] = v.sx[i, j], v.sy[i, j], v.svx[i, j], v.svy[i, j]
            T.age[w, i, j] = 0.0
            T.sigma[w, i, j] = _strays(math.hypot(v.sx[i, j] - o[0], v.sy[i, j] - o[1]))
        else:
            keep = math.exp(-dt / L[TAU])
            for q in range(2):
                t[q] += L[TAU] * (1.0 - keep) * t[2 + q]
                t[2 + q] *= keep
            T.age[w, i, j] += dt
            T.sigma[w, i, j] += GROWS * dt
            if T.age[w, i, j] >= L[AGE] or T.sigma[w, i, j] > L[SIGMA]:
                T.known[w, i, j], T.hits[w, i, j] = False, 0.0
                t[0] = t[1] = FAR
                t[2] = t[3] = 0.0
                continue
        gap = math.hypot(t[0] - o[0], t[1] - o[1])
        if gap < BESIDE:
            k = BESIDE / max(gap, 1e-6)
            t[0], t[1] = o[0] + k * (t[0] - o[0]), o[1] + k * (t[1] - o[1])
        for q in range(2):
            T.slow[w, i, j, q] += 0.5 * dt * (t[2 + q] - T.slow[w, i, j, q])
        speed = math.hypot(t[2], t[3])
        if speed < ak.STILL_SPEED:
            T.still[w, i, j] = min(T.still[w, i, j] + dt, 2.0)
        elif speed > 2.0 * ak.STILL_SPEED:
            T.still[w, i, j] = 0.0


# --- contact ------------------------------------------------------------------------------------


@njit
def _toward(T, w, i, ox, oy, ux, uy):
    """The nearest tracked robot beside the robot at (ox, oy) in the direction (ux, uy), or -1."""
    best, at = WIDE + NEAR, -1
    for j in range(T.known.shape[2]):
        if j == i or not T.known[w, i, j] or T.age[w, i, j] > T.trust[2]:
            continue
        dx, dy = T.at[w, i, j, 0] - ox, T.at[w, i, j, 1] - oy
        d = math.hypot(dx, dy)
        if d < best and dx * ux + dy * uy > TOWARD * d:
            best, at = d, j
    return at


@njit
def _boxed_in(T, v, F, w, i, who, o, near):
    """`arena_kernel._trapped` for robot `who`, itself or a tracked one, by the drawn field and by
    where the robots around it are believed to be."""
    x, y, yaw = (o[0], o[1], o[2]) if who == i else (T.at[w, i, who, 0], T.at[w, i, who, 1], 0.0)
    gap, free = structure_gap(F, x, y, yaw, v.half[i]), 0
    for k in range(32):
        ux, uy = ak._FREE_DIRECTIONS[k]
        ok = gap > near or structure_gap(
            F, x + PROBE * ux, y + PROBE * uy, yaw, v.half[i]) > gap - 0.1 * PROBE  # fmt: skip
        for j in range(v.n):
            if not ok:
                break
            if j == who or (j != i and (not T.known[w, i, j] or T.age[w, i, j] > T.trust[2])):
                continue
            px, py = (o[0], o[1]) if j == i else (T.at[w, i, j, 0], T.at[w, i, j, 1])
            dx, dy = px - x, py - y
            d = math.hypot(dx, dy)
            ok = d > WIDE + NEAR or ux * dx + uy * dy <= 0.1 * d
        free += ok
    return free <= 7


@njit
def _count(T, v, K, w, i, j, q, count, hold, on, o):
    """One tick of a pin as `arena_kernel._judge_pins` counts it, by the tracks."""
    hold[j] = hold[j] + TICK if on else max(hold[j] - TICK, 0.0)
    t, s = T.at[w, i, j], T.origin[w, i, j, q]
    if count[j] <= 0.0:
        if hold[j] >= K.pin_recognise_s:
            count[j], T.apart[w, i, j, q] = hold[j], 0.0
            s[0], s[1], s[2], s[3] = o[0], o[1], t[0], t[1]
        return
    gone = not T.known[w, i, j] or T.age[w, i, j] > T.trust[2]
    if (
        gone
        or math.hypot(o[0] - s[0], o[1] - s[1]) >= K.pin_distance
        or math.hypot(t[0] - s[2], t[1] - s[3]) >= K.pin_distance
        or math.hypot(t[0] - o[0], t[1] - o[1]) - WIDE >= K.pin_distance
    ):
        T.apart[w, i, j, q] += TICK
        if T.apart[w, i, j, q] > K.pin_clear_s:
            count[j] = hold[j] = 0.0
        return
    T.apart[w, i, j, q] = 0.0
    count[j] += TICK


@njit
def _press(T, v, K, w, i, j, o):
    """One tick of how long robot `i` has pressed on opponent `j`, and whether it is to leave it."""
    t, b, left, s = T.at[w, i, j], T.beside[w, i, j], T.left[w, i, j], T.spot[w, i, j]
    lost = not T.known[w, i, j] or T.age[w, i, j] > T.trust[2]
    b[3] += TICK
    if lost:
        b[0], on = FAR, False
    else:
        dx, dy = t[0] - o[0], t[1] - o[1]
        d = math.hypot(dx, dy)
        k = TICK / PRESS_TAU if b[0] < 0.5 * FAR else 1.0
        b[0] += k * (d - b[0])
        b[1] += k * (t[2] - b[1])
        b[2] += k * (t[3] - b[2])
        if T.sent[w, i, 0, 0] * dx + T.sent[w, i, 0, 1] * dy > 0.05 * d:
            b[3] = 0.0
        felt = T.touch[w, i, j] < TOUCHING_S
        far, fast = (FELT_M, FELT_MPS) if felt else (PRESS_M, PRESS_MPS)
        on = b[0] < far and math.hypot(b[1], b[2]) < fast and (felt or b[3] < TOUCHING_S)
    T.press[w, i, j] = T.press[w, i, j] + TICK if on else max(
        T.press[w, i, j] - PRESS_LEAK * TICK, 0.0)  # fmt: skip
    if T.leave[w, i, j] == FREE:
        if T.press[w, i, j] < LET_GO or not on:
            return
        T.leave[w, i, j], left[0], left[1] = OFF, 0.0, 0.0
    left[0] += TICK
    if T.leave[w, i, j] == OFF:
        if T.press[w, i, j] >= COUNTED:
            T.leave[w, i, j], left[0], left[1] = CLEAR, 0.0, 0.0
            s[0], s[1], s[2], s[3] = o[0], o[1], t[0], t[1]
        elif lost or b[0] > OFF_M:
            T.leave[w, i, j] = FREE
        return
    away = K.pin_distance + CLEAR_M
    if (
        lost
        or b[0] - WIDE >= away
        or math.hypot(o[0] - s[0], o[1] - s[1]) >= away
        or math.hypot(t[0] - s[2], t[1] - s[3]) >= away
    ):
        left[1] += TICK
    else:
        left[1] = 0.0
    if left[1] > CLEAR_S or left[0] > GIVE_UP_S:
        T.leave[w, i, j], T.press[w, i, j] = FREE, 0.0


@njit
def _pull(M, az, volts, sent, o, vx, vy):
    """The acceleration that the wheels should give it at (vx, vy), as `physics._drive` has it, from
    the command and the readings of its steering and battery."""
    c, s = math.cos(o[2]), math.sin(o[2])
    ex, ey = c * sent[0] + s * sent[1], -s * sent[0] + c * sent[1]
    bx, by = c * vx + s * vy, -s * vx + c * vy
    cap, fx, fy = 0.25 * COF * MASS * ph.G, 0.0, 0.0
    for m in range(4):
        rx, ry = M.arm * (1 if m < 2 else -1), M.arm * (1 if m % 2 == 0 else -1)
        ux, uy = ex - sent[2] * ry, ey + sent[2] * rx
        want = math.hypot(ux, uy)
        if abs(ph.wrap(math.atan2(uy, ux) - az[m])) > 0.5 * math.pi:
            want = -want
        ca, sa = math.cos(az[m]), math.sin(az[m])
        gx, gy = bx - o[5] * ry, by + o[5] * rx
        roll, side = gx * ca + gy * sa, gy * ca - gx * sa
        bemf = M.volts_per_mps * roll
        put = ph.clip(M.kv * want + M.kp * (want - roll), -volts, volts)
        amps = ph.clip((put - bemf) / M.resistance, -M.stator, M.stator)
        most = M.supply * volts
        if amps * (bemf + amps * M.resistance) > most:
            way = 1.0 if amps > 0.0 else -1.0
            root = math.sqrt(bemf * bemf + 4.0 * M.resistance * most)
            amps = ph.clip(0.5 * (way * root - bemf) / M.resistance, -M.stator, M.stator)
        along = ph.clip(EFFICIENCY * M.newton_per_amp * amps, -cap, cap)
        rest = math.sqrt(max(cap * cap - along * along, 0.0))
        across = ph.clip(-M.lateral * side, -rest, rest)
        fx, fy = fx + along * ca - across * sa, fy + along * sa + across * ca
    return (c * fx - s * fy) / MASS, (s * fx + c * fy) / MASS


@njit
def feel(T, v, F, K, M, S, w, i, cmd, turned):
    """One tick of what robot `i` makes of its contacts, after the command `cmd`, which is in the
    field's frame; `turned`: its alliance's is the other way round. Read of the truth are only its
    change of speed, as its IMU has it, and the angles of its wheels and the battery's voltage."""
    if not T.on[0]:
        return
    rng, o, sent, model = T.imu[w, i], v.e_out[i, v.tick % pe.RING], T.sent[w, i], T.model[w, i]
    push, was, touch = T.push[w, i], T.was[w, i], T.touch[w, i]
    for k in range(DELAY, 0, -1):
        sent[k] = sent[k - 1]
    s = -1.0 if turned else 1.0
    sent[0, 0], sent[0, 1], sent[0, 2] = s * cmd[0], s * cmd[1], cmd[2]
    mx, my = model
    if not S.brown[w, i]:
        for _ in range(ph.SUBSTEPS):
            ax, ay = _pull(M, S.az[w, i], S.vbus[w, i], sent[DELAY], o, mx, my)
            mx, my = mx + T.drive[w, i] * ax * ph.DT, my + T.drive[w, i] * ay * ph.DT
    jx = (mx - model[0] - v.vx[i] + was[0]) / TICK + JOLT_NOISE * _normal(rng)
    jy = (my - model[1] - v.vy[i] + was[1]) / TICK + JOLT_NOISE * _normal(rng)
    was[0], was[1] = v.vx[i], v.vy[i]
    model[0] = mx + TICK / LET_GO_S * (o[3] - mx)
    model[1] = my + TICK / LET_GO_S * (o[4] - my)
    push[0], push[1] = model[0] - o[3], model[1] - o[4]
    touch += TICK
    for size, least, x, y in (
        (math.hypot(jx, jy), JOLT, jx, jy), (math.hypot(push[0], push[1]), PUSH, push[0], push[1]),
    ):  # fmt: skip
        if size > least:
            j = _toward(T, w, i, o[0], o[1], x / size, y / size)
            if j >= 0:
                touch[j] = 0.0
    slow, felt = math.hypot(o[3], o[4]) < SLOW_MPS, False
    for j in range(v.n):
        felt |= v.team[j] != v.team[i] and touch[j] < TOUCHING_S
    stuck = felt and slow and _boxed_in(T, v, F, w, i, i, o, BY_WALL)
    caught = False
    for j in range(v.n):
        if v.team[j] == v.team[i]:
            continue
        near = touch[j] < TOUCHING_S
        _count(T, v, K, w, i, j, 1, T.pinned[w, i], T.held[w, i], stuck and near, o)
        still = near and math.hypot(T.at[w, i, j, 2], T.at[w, i, j, 3]) < TRACK_SLOW_MPS
        still = still and _boxed_in(T, v, F, w, i, j, o, BY_WALL_TRACK)
        _count(T, v, K, w, i, j, 0, T.pin[w, i], T.hold[w, i], still, o)
        if still:
            T.pinned[w, i, j] = T.held[w, i, j] = 0.0
        caught |= stuck and near
        if T.lets[0]:
            _press(T, v, K, w, i, j, o)
    if caught:
        T.pin[w, i] = 0.0
        T.hold[w, i] = 0.0


@njit
def swap_contacts(T, v, w, i):
    """Exchange the true contacts of robot `i` in the arena's record with those it felt. Around
    everything that tells it of them."""
    if not T.on[0]:
        return
    for j in range(v.n):
        if j != i:
            v.touch[i, j], T.touch[w, i, j] = T.touch[w, i, j], v.touch[i, j]
            v.pin[i, j], T.pin[w, i, j] = T.pin[w, i, j], v.pin[i, j]
            v.pin[j, i], T.pinned[w, i, j] = T.pinned[w, i, j], v.pin[j, i]


# --- who is told what ---------------------------------------------------------------------------


@njit
def keep_plain(T, v, w, i):
    for j in range(v.n):
        for q in range(4):
            T.plain_at[w, i, j, q] = v.track[i, j, q]
        T.plain_age[w, i, j], T.plain_sigma[w, i, j] = v.sage[i, j], v.cov[i, j, 0]
        T.plain_still[w, i, j] = v.still[i, j]
        T.plain_slow[w, i, j, 0], T.plain_slow[w, i, j, 1] = v.slow[i, j, 0], v.slow[i, j, 1]
        T.plain_seen[w, i, j, 0], T.plain_seen[w, i, j, 1] = v.sx[i, j], v.sy[i, j]
        T.plain_seen[w, i, j, 2], T.plain_seen[w, i, j, 3] = v.svx[i, j], v.svy[i, j]


@njit
def _plain(T, v, w, i, j):
    for q in range(4):
        v.track[i, j, q] = T.plain_at[w, i, j, q]
    v.sage[i, j], v.cov[i, j, 0] = T.plain_age[w, i, j], T.plain_sigma[w, i, j]
    v.still[i, j] = T.plain_still[w, i, j]
    v.slow[i, j, 0], v.slow[i, j, 1] = T.plain_slow[w, i, j, 0], T.plain_slow[w, i, j, 1]
    v.sx[i, j], v.sy[i, j] = T.plain_seen[w, i, j, 0], T.plain_seen[w, i, j, 1]
    v.svx[i, j], v.svy[i, j] = T.plain_seen[w, i, j, 2], T.plain_seen[w, i, j, 3]


@njit
def tell_plain(T, v, w, i):
    for j in range(v.n):
        if j != i:
            _plain(T, v, w, i, j)


@njit
def tell(T, v, w, i, user):
    """Puts the tracks that `user` is given into the arena's record. Without `on` they are there."""
    if not T.on[0]:
        return
    real = T.real[user]
    most = T.trust[1 if user == FILTER else 0]
    oldest = T.trust[3 if user == FILTER else 2]
    for j in range(v.n):
        if j == i:
            continue
        if real:
            t, show = T.at[w, i, j], T.known[w, i, j] and T.age[w, i, j] <= oldest
            for q in range(4):
                v.track[i, j, q] = t[q] if show else (FAR if q < 2 else 0.0)
            v.sx[i, j], v.sy[i, j] = v.track[i, j, 0], v.track[i, j, 1]
            v.svx[i, j], v.svy[i, j] = v.track[i, j, 2], v.track[i, j, 3]
            v.sage[i, j], v.still[i, j] = T.age[w, i, j], T.still[w, i, j] if show else 0.0
            v.cov[i, j, 0] = min(T.sigma[w, i, j], most) ** 2
            v.slow[i, j, 0], v.slow[i, j, 1] = T.slow[w, i, j, 0], T.slow[w, i, j, 1]
        else:
            _plain(T, v, w, i, j)


@njit
def lost(v, i, j):
    return v.track[i, j, 0] > 0.5 * FAR


@njit
def blank(o):
    """No robot in place of those without a track, which are the last of the rows."""
    far = 0.25 * FAR / TARGET_SCALE
    for k in range(MAX_OTHERS):
        q = OBS_OTHERS + k * N_OTHER_OBS
        if o[q + 1] > far:
            o[q : q + N_OTHER_OBS] = 0.0
    for k in range(ak.MAX_ROBOTS - 1):
        q = ak.OBS_TRACKS + k * ak.TRACK_SIZE
        if o[q + 1] > far:
            o[q : q + ak.TRACK_SIZE] = 0.0


@njit
def own(T, v, i, now):
    """The robot's own state as it knows it, to be handed to `pose_error.swap` before and after;
    `now`: carried on to this tick, as shots and the lockout need it."""
    if not T.on[0] or not T.real[OWN]:
        return np.array([v.x[i], v.y[i], v.yaw[i], v.vx[i], v.vy[i], v.w[i]])
    if now:
        return v.e_out[i, v.tick % pe.RING].copy()
    return v.e_seen[i].copy()


@njit
def for_filter(T, v, w, i, x, y, limit, o):
    """The rows of the others that the safety filter reads, with what it is given of them."""
    if not T.on[0]:
        return
    tell(T, v, w, i, FILTER)
    r = 0
    for j in range(v.n):
        if j == i:
            continue
        q = ak.OBS_TRACKS + r * ak.TRACK_SIZE
        r += 1
        o[q : q + ak.TRACK_SIZE] = 0.0
        if lost(v, i, j):
            continue
        t = v.track[i, j]
        o[q] = 1.0
        o[q + 1], o[q + 2] = (t[0] - x) / TARGET_SCALE, (t[1] - y) / TARGET_SCALE
        o[q + 5], o[q + 6] = t[2] / VEL_SCALE, t[3] / VEL_SCALE
        o[q + 8], o[q + 9] = math.sqrt(max(v.cov[i, j, 0], 0.0)), 0.5 * v.still[i, j]
        o[q + 12] = 1.0 if v.team[j] != v.team[i] else 0.0
        o[q + 18] = min(T.pin[w, i, j] / limit, 3.0)
