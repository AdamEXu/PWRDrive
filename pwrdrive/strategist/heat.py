"""The fuel our robot knows of: yellow in its cameras' images, put on the floor. No list of balls.

Each robot has a map fixed to the field, in balls a cell, made by `fuel_map.fast`: what a camera
sees goes where its line of sight meets the carpet, by the pose the robot believes in. So a ball in
the air, on a bump, in a robot or on a pile lands too far away, and balls close together merge.
A cell empties when a camera looks at it and sees no yellow; one out of sight fades. What an image
shows is what was there when it was taken, `sight.FAULTS["lag_s"]` and up to a frame ago.

Added here: a ball missed in one image is missed in the next ones too, the balls that show in other
robots, and that only robots with a track (`tracks`) are known to hide the floor. Images are laid
out by the pitch and roll that an IMU would give, and the height that the field's drawing has where
the robot believes it is.

Nothing on the robot counts the balls in it. `load` is a guess: the preload, then yellow that the
lowered intake was driven over and shots felt in the wheel speed (`kernel.feel`), both of late."""

from __future__ import annotations

import math
from collections import namedtuple
from types import SimpleNamespace

import numpy as np

from pwrdrive.fuel_map import fast
from pwrdrive.fuel_map import geometry as fg
from pwrdrive.fuel_map.config import RAMP, WHEELS, field_bumps, load
from pwrdrive.jit_cache import nb
from pwrdrive.learned_driving import pose_error as pe
from pwrdrive.sim2d import match_game as mg
from pwrdrive.sim2d import match_physics as mp

from . import sight

njit = fg.njit

FPS = 24.0  # of the cameras on the robot: 21 to 28
PAST = 8  # ticks, longer than the oldest image that is still used
MISSED_S = 1.5  # how long a ball that is missed stays missed
REST_Z = 0.25  # m, `State.robot_z` on the flat
# Ticks before the one it aims in. On the robot the drive motors send every 20 ms and the gyro every
# 10, out of step with the loop, so half of that on average, and 3 to 4 ms more.
WHEELS_AGE, GYRO_AGE = 0.7, 0.5
LITTLE = 0.35  # balls: less yellow than this around a place is not gone for
GONE = 0.2  # balls: less than this and what the robot went for is no longer there
FRESH_S = 0.25  # a cell looked at this short a while ago is in sight
HELD_MOST = 0.2  # m, half the width of the yellow seen in another robot at most
TILT_BIAS, TILT_NOISE = 0.3, 0.3  # degrees, one sigma: ASSUMED, of a match and of a look
INTAKE = (0.36, 0.76)  # m ahead of the robot's centre: where yellow is taken in, with half a cell
# Fitted to four matches of the hand-written strategy.
STAYS_S, PER_YELLOW, PER_SHOT = 1.0, 0.65, 0.65
FULL = 5.0  # balls in our lane

Heat = namedtuple(
    "Heat",
    "on k cams static core body strength mount rng fresh prev_pose prev_est prev_balls patches "
    "shows amount seen out load fired salt past stood noted tilt bumps",
)


def _settings(gain: float | None):
    c = load().but(fps=FPS)
    return c if gain is None else c.but(gain=gain)


def about(gain: float | None = None) -> dict:
    """The settings of the cameras and of the guess, for `stamp`."""
    c = _settings(gain)
    return dict(
        faults=sight.FAULTS, fps=c.fps, range=c.max_range, cell=c.memory_cell, gain=c.gain,
        fade=c.fade, pile=c.pile_depth, least=(c.min_run, c.min_size, c.gap),
        cameras=c.cameras.round(4).tolist(), list=(sight.MISSED, sight.MEMORY_S, sight.GAIN),
        missed_s=MISSED_S, held=HELD_MOST, tilt=(TILT_BIAS, TILT_NOISE),
        guess=(INTAKE, STAYS_S, PER_YELLOW, PER_SHOT, FULL),
    )  # fmt: skip


def heat(on: bool, worlds: int, robots: int, balls: int, half, height: float, static,
         cameras: str, field, forward: bool = False,
         gain: float | None = None) -> Heat:  # fmt: skip
    cfg, r, f = _settings(gain), (worlds, robots), np.zeros
    if not on:
        worlds = r = (0, robots)
    cams = sight.camera_rows(cfg, forward) if cameras == sight.CAMERAS[0] else cfg.cameras[:0]
    return Heat(
        on=np.array([on]), k=fast.settings(cfg), cams=cams, static=static, core=fg.ROBOT_CORE,
        body=np.array([*half[:2], height], float), strength=f((*r, fast.STRENGTHS)),
        mount=f((*r, len(cams), 2)), rng=f((*r, 1), np.uint64), fresh=np.ones(r, bool),
        prev_pose=f((*r, 6)), prev_est=f((*r, 6)), prev_balls=f((*r, balls, 3), np.float32),
        patches=f((*r, fast.PATCHES + robots - 1, 4)), shows=f((*r, robots - 1), bool),
        amount=f((*r, *cfg.shape), np.float32), seen=f((*r, *cfg.shape), np.float32),
        out=f((*r, 2, 1, 1), np.float32), load=f(r), fired=f(r, np.int64),
        salt=f(r, np.int64), past=f((r[0], PAST, balls, 4), np.float32),
        stood=f((r[0], PAST, robots, 3)), noted=np.full(r[0], -1, np.int64),
        tilt=f((*r, 3)), bumps=field_bumps(field),
    )  # fmt: skip


def forget(H: Heat, worlds, rng) -> None:
    if not H.on[0]:
        return
    r = (len(worlds), H.load.shape[1])
    H.strength[worlds] = fast.draw_strengths(rng, r[0] * r[1], sight.FAULTS).reshape(
        *r, -1)  # fmt: skip
    H.rng[worlds] = rng.integers(0, 2**63, (*r, 1), np.uint64)
    H.salt[worlds] = rng.integers(0, 2**31, r)
    H.fresh[worlds], H.noted[worlds] = True, -1
    H.tilt[worlds, :, :2] = math.radians(TILT_BIAS) * rng.normal(size=(*r, 2))
    H.tilt[worlds, :, 2] = math.radians(TILT_NOISE)
    for a in (H.amount, H.seen, H.load, H.fired):
        a[worlds] = 0


# --- seeing ---------------------------------------------------------------------------------


@njit
def note(H, S, B, G, w):
    """Where every ball and robot is at this tick, for the images that show it later."""
    if not H.on[0]:
        return
    tick, last = G.tick[w], H.noted[w]
    k = tick % PAST
    if last >= 0 and last < tick < last + PAST:
        for t in range(last + 1, tick):
            H.past[w, t % PAST] = H.past[w, last % PAST]
            H.stood[w, t % PAST] = H.stood[w, last % PAST]
    for b in range(B.state.shape[1]):
        p, state = H.past[w, k, b], B.state[w, b]
        p[0] = B.pos[w, b, 0] if state in (mp.FIELD, mp.FLYING, mp.HELD) else np.nan
        p[1], p[2] = B.pos[w, b, 1], B.pos[w, b, 2]
        p[3] = B.owner[w, b] if state == mp.HELD else -1.0
    H.stood[w, k] = S.pose[w]
    if last < 0 or not last <= tick < last + PAST:
        for t in range(PAST):
            H.past[w, t], H.stood[w, t] = H.past[w, k], H.stood[w, k]
    H.noted[w] = tick


@njit
def _missed(salt, b, t, chance):
    """Whether ball `b` is missed at `t` (s): the same answer for `MISSED_S`."""
    k = (b * 7919 + 13) % 97 / 97.0
    x = np.uint64(salt + b * 104729 + int(t / MISSED_S + k) * 15485863)
    x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return float((x ^ (x >> np.uint64(31))) >> np.uint64(11)) / 9007199254740992.0 < chance


@njit
def turned(F, a, x, y, yaw):
    """A pose of the alliance's own frame in that of the field, or back."""
    if a == mg.RED:
        return F.length - x, F.width - y, yaw + math.pi
    return x, y, yaw


@njit
def riding(bumps, x, y, yaw):
    """The height of a robot whose four wheels stand on the drawn bumps."""
    c, s, z = math.cos(yaw), math.sin(yaw), 0.0
    for u in (-WHEELS, WHEELS):
        for q in (-WHEELS, WHEELS):
            px, py, high = x + c * u - s * q, y + s * u + c * q, 0.0
            for k in range(bumps.shape[0]):
                bx, by, half, crest = bumps[k]
                if abs(py - by) <= half:
                    high = max(high, crest - abs(px - bx) * math.tan(RAMP))
            z += 0.25 * high
    return z


@njit
def _believed(H, w, v, F, a, i, estimated, pose, out):
    out[:] = pose
    if estimated:
        o, t, rng = v.e_out[i, v.tick % pe.RING], H.tilt[w, i], H.rng[w, i]
        out[fg.P_X], out[fg.P_Y], out[fg.P_YAW] = turned(F, a, o[0], o[1], o[2])
        out[fg.P_PITCH] += t[0] + t[2] * fast._normal(rng)
        out[fg.P_ROLL] += t[1] + t[2] * fast._normal(rng)
        out[fg.P_Z] = riding(H.bumps, out[fg.P_X], out[fg.P_Y], out[fg.P_YAW])


@njit
def aim_by(v, G, w, i):
    """What the shooter knows of the robot, which aims on board: its pose, the speeds of its wheels
    and their yaw rate, each as old as its sensor's last message, and the flat's height."""
    s, e, g = -1.0 if G.alliance[w, i] == mg.RED else 1.0, v.e_err[i], G.gauge[w, i]
    now, was = v.e_out[i, v.tick % pe.RING], v.e_out[i, (v.tick - 1) % pe.RING]
    G.perr[w, i, 0] = s * (e[0] + WHEELS_AGE * (was[0] - now[0]))
    G.perr[w, i, 1] = s * (e[1] + WHEELS_AGE * (was[1] - now[1]))
    G.perr[w, i, 2] = e[2] + GYRO_AGE * pe.wrap(was[2] - now[2])
    G.gauged[w, i] = True
    g[0] = REST_Z
    g[1] = s * (now[3] + WHEELS_AGE * (was[3] - now[3]))
    g[2] = s * (now[4] + WHEELS_AGE * (was[4] - now[4]))
    g[3] = now[5] + WHEELS_AGE * (was[5] - now[5])


@njit
def _show(H, past, others, w, i, x, y):
    """The yellow of the balls in other robots, for those that can be looked into: as wide and high
    as they are seen from (x, y), where one behind another does not show."""
    n = others.shape[0]
    low, high = np.full((n, 2), 1e9), np.full((n, 2), -1e9)
    for b in range(past.shape[0]):
        k = int(past[b, 3])
        if math.isnan(past[b, 0]) or k < 0 or k == i:
            continue
        j = k - (k > i)
        dx, dy = x - others[j, 0], y - others[j, 1]
        aside = (past[b, 1] - others[j, 1]) * dx - (past[b, 0] - others[j, 0]) * dy
        aside /= max(math.hypot(dx, dy), 1e-6)
        low[j, 0], high[j, 0] = min(low[j, 0], aside), max(high[j, 0], aside)
        low[j, 1], high[j, 1] = min(low[j, 1], past[b, 2]), max(high[j, 1], past[b, 2])
    for j in range(n):
        p = H.patches[w, i, fast.PATCHES + j]
        p[0] = 1.0 if H.shows[w, i, j] and high[j, 0] >= low[j, 0] else 0.0
        if p[0]:
            p[1] = 0.5 * (low[j, 0] + high[j, 0]) / H.body[1]
            p[2] = 0.5 * (low[j, 1] + high[j, 1])
            wide = max(high[j, 0] - low[j, 0], high[j, 1] - low[j, 1])
            p[3] = min(fg.BALL_R + 0.5 * wide, HELD_MOST)


@njit
def _hiding(H, X, F, a, w, i, n, others, out):
    """The structures, and the robots where our robot thinks they are. Returns how many boxes."""
    q = H.static.shape[0]
    out[:q] = H.static
    if not X.on[0]:
        fg.robot_boxes(others, H.core, out[q:])
        return q + 2 * others.shape[0]
    for j in range(n):
        if j == i or not X.known[w, i, j]:
            continue
        x, y, _ = turned(F, a, X.at[w, i, j, 0], X.at[w, i, j, 1], 0.0)
        for share, tall in ((1.0, min(fg.BUMPER_TOP, H.body[2])), (H.core, H.body[2])):
            out[q, 0], out[q, 1], out[q, 4], out[q, 5] = x, y, 0.0, tall
            out[q, 2], out[q, 3] = share * H.body[0], share * H.body[1]
            q += 1
    return q


@nb.njit(cache=True, nogil=True, error_model="numpy")
def look_part(W, first, every, S, T, D, B, G, H, X, V, F, A, estimated, dt, who):
    """One look round with every camera of the robots `who`, and what each guesses it holds."""
    many, shape, cols = B.state.shape[1], H.amount.shape[2:], fg.OCC_COLS
    robots = S.pose.shape[1]
    scratch = (
        np.zeros(cols, np.int64), np.zeros((cols, fg.OCC_MAX)), np.zeros((cols, fg.OCC_MAX)),
        np.zeros((cols, fast.RUNS, 2)), np.zeros(cols, np.int64), np.zeros(shape, np.float32),
        np.zeros(shape, np.float32), np.zeros((3, 3)), np.zeros(3), np.zeros((3, 3)), np.zeros(3),
        np.zeros(fg.CAM_SIZE), np.zeros((H.static.shape[0] + 2 * (robots - 1), 6)), np.zeros(6),
        np.zeros(6),
    )  # fmt: skip
    shown = np.empty((many, 3), np.float32)
    pose, est, near_far = np.zeros(6), np.zeros(6), (fast.S_NEAR, fast.S_FAR)
    others = np.zeros((robots - 1, 6))
    hiding = np.zeros((H.static.shape[0] + 2 * robots, 6))
    s = np.zeros(fast.STRENGTHS)
    for w in range(first, S.pose.shape[0], every):
        if not who[w].any():
            continue
        n, now, newest = S.n[w], G.tick[w] * mg.TICK, G.tick[w] % PAST
        goes = G.running[w] and not G.paused[w] and G.clock[w] >= 0
        auto = G.running[w] and mg.state_of(G, w) == mg.AUTO
        note(H, S, B, G, w)
        past = H.past[w]
        for i in range(n):
            if not who[w, i]:
                continue
            a, reach = G.alliance[w, i], H.k[fast.K_RANGE]
            v = V[w, a]
            sight._pose(S, T, D, w, i, 0.0, pose)
            _believed(H, w, v, F, a, i, estimated, pose, est)
            s[:] = H.strength[w, i]
            low, high = s[near_far[0]], s[near_far[1]]
            s[near_far[0]] = s[near_far[1]] = 0.0
            shown[:] = 0.0
            then = (newest - fast.ticks_ago(s[fast.S_LAG] + 0.5 / H.k[fast.K_FPS], PAST)) % PAST
            for b in range(many):
                at = past[newest if math.isnan(past[then, b, 0]) else then, b]
                d = math.hypot(at[0] - pose[0], at[1] - pose[1])
                if d < reach + 1.0:
                    chance = low + (high - low) * min(d / reach, 1.0)
                    if _missed(H.salt[w, i], b, now, chance):
                        shown[b, 0] = np.nan
            others[:] = 0.0
            for j in range(n - 1):
                k = j + (j >= i)
                x, y, yaw = H.stood[w, then, k]
                others[j, 0], others[j, 1] = x, y
                others[j, 2], others[j, 3] = H.body[0], H.body[1]
                others[j, 4], others[j, 5] = yaw, H.body[2]
            _show(H, past[then], others[: n - 1], w, i, pose[0], pose[1])
            fresh = H.fresh[w, i]
            many_boxes = _hiding(H, X, F, a, w, i, n, others, hiding)
            fast._world(
                H.k, H.cams, H.static, s, H.mount[w, i], H.rng[w, i], H.prev_pose[w, i],
                H.prev_est[w, i], H.prev_balls[w, i], fresh, H.patches[w, i], H.amount[w, i],
                H.seen[w, i], shown, pose, est, others, hiding[:many_boxes], dt, H.out[w, i],
                scratch, past, newest,
            )  # fmt: skip
            if fresh:
                for j in range(robots - 1):
                    H.shows[w, i, j] = H.patches[w, i, fast.PATCHES + j, 0] > 0.0
                H.fresh[w, i] = False
            if auto and G.auto_idle[w, i]:  # it sits AUTO out: its mechanism is off, and it knows
                H.fired[w, i] = A.felt[w, i]
                continue
            vx, vy = S.vel[w, i, 0], S.vel[w, i, 1]
            if estimated:
                vx, vy = v.e_seen[i, 3], v.e_seen[i, 4]
            _guess(H, w, i, est, math.hypot(vx, vy), A.open[w, i], A.felt[w, i],
                   goes and G.readied[w, i] != mg.STOWED, dt)  # fmt: skip


@njit
def _guess(H, w, i, est, speed, open_, felt, goes, dt):
    """The balls in the robot, from its commands, the shots it felt and the map. They go through it
    without a stop while its shooter runs, so a shot tells of others around it. `goes`: it runs."""
    shots = max(felt - H.fired[w, i], 0)
    H.fired[w, i] = felt
    took = _sweep(H, w, i, est, speed * dt) if open_ else 0.0
    load = H.load[w, i] * math.exp(-dt / STAYS_S) if goes else H.load[w, i]
    H.load[w, i] = min(load + PER_YELLOW * took + PER_SHOT * shots, FULL)


@njit
def _sweep(H, w, i, est, went):
    amount, size = H.amount[w, i], H.k[fast.K_MCELL]
    x, y, c, s = est[0], est[1], math.cos(est[2]), math.sin(est[2])
    r0, c0, took = int((y - 1.0) / size), int((x - 1.0) / size), 0.0
    for p in range(max(r0, 0), min(r0 + int(2.0 / size) + 2, amount.shape[0])):
        for q in range(max(c0, 0), min(c0 + int(2.0 / size) + 2, amount.shape[1])):
            dx, dy = (q + 0.5) * size - x, (p + 0.5) * size - y
            ahead, aside = c * dx + s * dy, c * dy - s * dx
            if INTAKE[0] - went < ahead < INTAKE[1] and abs(aside) < H.body[1]:
                took += amount[p, q]
                amount[p, q] = 0.0
    return took


# --- what is made of the map ----------------------------------------------------------------


@njit
def around(H, w, i, x, y):
    """(balls in the nine cells around a point of the field, the middle of them)."""
    amount, size = H.amount[w, i], H.k[fast.K_MCELL]
    r, c = int(y / size), int(x / size)
    m = sx = sy = 0.0
    for p in range(max(r - 1, 0), min(r + 2, amount.shape[0])):
        for q in range(max(c - 1, 0), min(c + 2, amount.shape[1])):
            g = amount[p, q]
            m, sx, sy = m + g, sx + g * (q + 0.5), sy + g * (p + 0.5)
    if m <= 0.0:
        return 0.0, x, y
    return m, sx / m * size, sy / m * size


@njit
def most_in(H, w, i, x0, y0, x1, y1):
    """(whether there is yellow to go for in a rectangle of the field, the place with most)."""
    size, best, bx, by = H.k[fast.K_MCELL], LITTLE, 0.0, 0.0
    for p in range(max(int(y0 / size), 0), min(int(y1 / size) + 1, H.amount.shape[2])):
        for q in range(max(int(x0 / size), 0), min(int(x1 / size) + 1, H.amount.shape[3])):
            x, y = (q + 0.5) * size, (p + 0.5) * size
            if x0 <= x <= x1 and y0 <= y <= y1 and H.amount[w, i, p, q] > 0.05:
                m, mx, my = around(H, w, i, x, y)
                if m > best:
                    best, bx, by = m, min(max(mx, x0), x1), min(max(my, y0), y1)
    return best > LITTLE, bx, by


@njit
def by_cell(H, F, w, i, a, cells_x, cells_y, balls, share):
    """For the strategist's cells, in the alliance's own frame: balls in each, and how much of it
    is in sight."""
    size, fresh = H.k[fast.K_MCELL], math.exp(-FRESH_S / H.k[fast.K_FADE])
    balls[:], share[:] = 0.0, 0.0
    count = np.zeros(balls.shape[0])
    for p in range(H.amount.shape[2]):
        for q in range(H.amount.shape[3]):
            x, y, _ = turned(F, a, (q + 0.5) * size, (p + 0.5) * size, 0.0)
            cx = min(max(int(x * cells_x / F.length), 0), cells_x - 1)
            cy = min(max(int(y * cells_y / F.width), 0), cells_y - 1)
            c = cx * cells_y + cy
            balls[c] += H.amount[w, i, p, q]
            share[c] += H.seen[w, i, p, q] > fresh
            count[c] += 1.0
    share /= np.maximum(count, 1.0)


@njit
def _heaps(H, w, i, out):
    """The map as points, heaviest places first, one for each ball it seems to hold."""
    left, size, n = H.amount[w, i].copy(), H.k[fast.K_MCELL], 0
    rows, cols = left.shape
    sums = np.zeros((rows, cols))
    for p in range(rows):
        for q in range(cols):
            if left[p, q] > 0.02:
                sums[max(p - 1, 0) : p + 2, max(q - 1, 0) : q + 2] += left[p, q]
    while n < out.shape[0]:
        k = int(sums.argmax())
        p, q = k // cols, k % cols
        if sums[p, q] < LITTLE:
            break
        m = sx = sy = 0.0
        for a in range(max(p - 1, 0), min(p + 2, rows)):
            for b in range(max(q - 1, 0), min(q + 2, cols)):
                g = left[a, b]
                m, sx, sy = m + g, sx + g * (b + 0.5), sy + g * (a + 0.5)
                left[a, b] = 0.0
        for a in range(max(p - 2, 0), min(p + 3, rows)):
            for b in range(max(q - 2, 0), min(q + 3, cols)):
                sums[a, b] = left[max(a - 1, 0) : a + 2, max(b - 1, 0) : b + 2].sum()
        if m <= 0.0:
            continue
        for _ in range(max(int(round(m)), 1)):
            if n < out.shape[0]:
                out[n, 0], out[n, 1] = sx / m * size, sy / m * size
                n += 1
    return n


def known(H: Heat, state, i: int, w: int = 0):
    """`state` with the map in place of the balls, and the guess in place of what is in the robot,
    for the hand-written strategy, which reads a list."""
    pos = np.full((len(state.fuel_state), 3), -50.0)
    n = _heaps(H, w, i, pos)
    pos[:n, 2] = fg.BALL_R
    hopper = np.zeros_like(state.robot_hopper)
    hopper[i] = round(H.load[w, i])
    return SimpleNamespace(**{
        **vars(state), "fuel_pos": pos, "fuel_vel": np.zeros((len(pos), 3)),
        "fuel_state": np.where(np.arange(len(pos)) < n, 0, 3), "robot_hopper": hopper,
    })  # fmt: skip


__all__ = ["Heat", "around", "by_cell", "forget", "heat", "known", "look_part", "most_in"]
