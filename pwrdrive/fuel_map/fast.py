"""The fuel grid without images, for training: true balls in, the grid the real pipeline gives out.

    sim = FastFuelMap(load(), worlds, balls=80, robots=5, static=field_occluders(), seed=0)
    grid = sim.step(balls, pose, pose_estimate, robots, dt, reset)    # (worlds, 2, size, size)

Each ball is projected into 120 columns per camera, cut by what stands in front of it, and joined
with the balls it touches in the image. Those stretches of yellow go through the same code as the
real ones. So wrong ranges for balls in the air, smeared piles and hidden balls come out of the
geometry, and only the camera's own faults are drawn at random, with strengths fixed per world.

`step_worlds` is the plain function under the class: arrays in, arrays out, numba and numpy only.
Use `numba.set_num_threads`, as the trainer does, to choose the threads.
"""

from __future__ import annotations

import math
import tomllib

import numpy as np

from pwrdrive.jit_cache import nb

from .geometry import (
    BALL_R,
    C_CX,
    C_CY,
    C_F,
    C_H,
    C_PITCH,
    C_U0,
    C_U1,
    C_W,
    C_YAW,
    CAM_SIZE,
    OCC_COLS,
    OCC_MAX,
    ROBOT_CORE,
    camera_frame,
    deposit,
    first_row,
    hidden_below,
    mark_visible,
    njit,
    occlusion,
    robot_boxes,
    to_camera,
    view,
    window,
)

NAMES = (
    "lag_s", "clock_error_s", "mount_error_deg", "edge_px", "miss_near", "miss_far", "image_drop",
    "shade", "exposure_s", "robot_yellow", "floor_yellow", "robots_known",
    "robot_core",
)  # fmt: skip
(
    S_LAG, S_CLOCK, S_MOUNT, S_EDGE, S_NEAR, S_FAR, S_DROP,
    S_SHADE, S_EXPOSURE, S_ROBOT, S_FLOOR, S_KNOWN,
    S_CORE,
) = range(len(NAMES))  # fmt: skip
STRENGTHS = len(NAMES)
PATCHES = 4  # yellow things lying about per world, at most
RUNS = 12  # stretches of yellow per column
BLUR_MASKED = 0.5  # share of a blurred pixel that must be fuel for the colour rule to pass
PAST_S = 0.02  # s between two rows of `past`
MAX_BALL_SPEED = 12.0  # m/s, faster is a ball put somewhere else

(
    K_CELL, K_SIZE, K_MCELL, K_RANGE, K_PILE, K_MIN_SIZE, K_MIN_RUN, K_GAP, K_GAIN, K_FADE, K_FPS,
    K_ROBOT_AXES, K_LENGTH, K_WIDTH,
) = range(14)  # fmt: skip


@njit
def _uniform(rng):
    rng[0] += np.uint64(0x9E3779B97F4A7C15)
    z = rng[0]
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    z = z ^ (z >> np.uint64(31))
    return float(z >> np.uint64(11)) * (1.0 / 9007199254740992.0)


@njit
def _normal(rng):
    return math.sqrt(-2.0 * math.log(1.0 - _uniform(rng))) * math.cos(2 * math.pi * _uniform(rng))


@njit
def ticks_ago(age, most):
    return min(int(age / PAST_S + 0.5), most - 1)


@njit
def _add_run(runs, n, c, top, bottom, gap):
    """Joins [top, bottom] into column c's stretches."""
    k = 0
    while k < n[c]:
        if top <= runs[c, k, 1] + gap and bottom >= runs[c, k, 0] - gap:
            top, bottom = min(top, runs[c, k, 0]), max(bottom, runs[c, k, 1])
            n[c] -= 1
            runs[c, k, 0], runs[c, k, 1] = runs[c, n[c], 0], runs[c, n[c], 1]
            k = 0
        else:
            k += 1
    if n[c] < runs.shape[1]:
        runs[c, n[c], 0], runs[c, n[c], 1] = top, bottom
        n[c] += 1


@njit
def _paint(x, y, z, r, cam, m, o, occ, occ_depth, occ_top, runs, n, gap, smear, shade, reach, rng):
    """One sphere into the columns of a camera."""
    if (x - o[0]) ** 2 + (y - o[1]) ** 2 > reach * reach:
        return
    a, b, d = to_camera(m, o, x, y, z)
    if d < r + 0.02:
        return
    cols = occ.shape[0]
    pitch = cam[C_W] / cols
    f, cx = cam[C_F], cam[C_CX]
    reach_x = r * math.sqrt(a * a + d * d) / (d * d - r * r) * d
    lo, hi = max(cam[C_U0], f * (a - reach_x) / d + cx), min(cam[C_U1], f * (a + reach_x) / d + cx)
    if hi <= lo:
        return
    size = 2.0 * r / d
    cut = BLUR_MASKED * smear / size
    if cut >= 1.0:
        return
    keep = math.sqrt(1.0 - cut * cut)
    level = (o[2] - z) / d
    first = (-0.5 - cam[C_CY]) / f
    last = (cam[C_H] - 0.5 - cam[C_CY]) / f
    kk = a * a + b * b + d * d - r * r
    for c in range(max(0, int(lo / pitch)), min(cols, int(hi / pitch) + 1)):
        xn = ((c + 0.5) * pitch - cx) / f
        p = a * xn + d
        qa = kk - b * b
        qc = (1.0 + xn * xn) * kk - p * p
        disc = b * b * p * p - qa * qc
        if disc <= 0.0:
            continue
        mid, half = b * p / qa, math.sqrt(disc) / qa * keep
        top, bottom = mid - half, mid + half * (1.0 - 4.0 * shade * _uniform(rng))
        bottom = min(bottom, last, hidden_below(occ, occ_depth, occ_top, c, d) - level + mid)
        top = max(top, first)
        if bottom - top > 1.0 / f:
            _add_run(runs, n, c, top, bottom, gap)


@njit
def _world(
    k, cams, static, strength, mount, rng, prev_pose, prev_est, prev_balls, fresh, patches,
    amount, seen, balls, pose, estimate, robots, known, dt, out, scratch, past, newest,
):  # fmt: skip
    """`known`: the boxes that the robot itself thinks hide the floor; none: by `robots_known`.
    `past` (ticks, balls, 4): where each ball was, x NaN where there was none, and who held it, -1
    for nobody, as a ring whose row `newest` is now. With it `balls` only says which are missed;
    empty, they are taken to have come from `prev_balls` in a straight line."""
    (occ, occ_depth, occ_top, runs, n_runs, new, looked, m, o, me, oe, cam, boxes, pt, pe) = scratch
    s = strength
    if fresh:
        prev_pose[:], prev_est[:] = pose, estimate
        prev_balls[:] = balls
        amount[:] = 0.0
        seen[:] = 0.0
        for c in range(mount.shape[0]):
            mount[c, 0] = math.radians(s[S_MOUNT]) * _normal(rng)
            mount[c, 1] = math.radians(s[S_MOUNT]) * _normal(rng)
        for q in range(PATCHES):
            patches[q, 0] = _uniform(rng) * k[K_LENGTH]
            patches[q, 1] = _uniform(rng) * k[K_WIDTH]
            patches[q, 2] = 0.05 + 0.3 * _uniform(rng)
            patches[q, 3] = 0.03 + 0.09 * _uniform(rng)
        for q in range(robots.shape[0]):
            patches[PATCHES + q, 0] = 1.0 if _uniform(rng) < s[S_ROBOT] else 0.0
            patches[PATCHES + q, 1] = _uniform(rng) - 0.5
            patches[PATCHES + q, 2] = 0.2 + 0.35 * _uniform(rng)
            patches[PATCHES + q, 3] = 0.05 + 0.13 * _uniform(rng)
        n_patches = 0
        for _ in range(PATCHES):
            n_patches += _uniform(rng) * PATCHES < s[S_FLOOR]
        for q in range(n_patches, PATCHES):
            patches[q, 3] = 0.0
    keep = math.exp(-dt / k[K_FADE])
    for i in range(amount.shape[0]):
        for j in range(amount.shape[1]):
            amount[i, j] *= keep
            seen[i, j] *= keep
    images = max(1.0, dt * k[K_FPS])
    gain = 1.0 - (1.0 - k[K_GAIN]) ** images
    rate = 1.0 / dt
    n_static = static.shape[0]
    boxes[:n_static] = static
    robot_boxes(robots, s[S_CORE], boxes[n_static:])
    mcell, reach = k[K_MCELL], k[K_RANGE]
    own = np.empty(1, np.uint64)
    turn = (pose[2] - prev_pose[2] + math.pi) % (2.0 * math.pi) - math.pi
    for c in range(cams.shape[0]):
        if _uniform(rng) < s[S_DROP]:
            continue
        age = s[S_LAG] + _uniform(rng) / k[K_FPS]
        back = age * rate
        wrong = (age - s[S_CLOCK]) * rate
        for q in range(6):
            dp, de = pose[q] - prev_pose[q], estimate[q] - prev_est[q]
            if 2 <= q <= 4:
                dp = (dp + math.pi) % (2.0 * math.pi) - math.pi
                de = (de + math.pi) % (2.0 * math.pi) - math.pi
            pt[q] = pose[q] - back * dp
            pe[q] = estimate[q] - wrong * de
        cam[:] = cams[c]
        cam[C_PITCH] += mount[c, 0]
        cam[C_YAW] += mount[c, 1]
        camera_frame(cam, pt, m, o)
        camera_frame(cams[c], pe, me, oe)
        occlusion(cam, m, o, boxes, occ, occ_depth, occ_top)
        n_runs[:] = 0
        f = cam[C_F]
        gap = k[K_GAP] / f
        smear = abs(turn) * rate * s[S_EXPOSURE]
        limit = reach + 1.5
        # Each ball has its own draws: one that is hidden must not change how the others look.
        start = rng[0]
        _uniform(rng)
        for b in range(balls.shape[0]):
            x = balls[b, 0]
            if math.isnan(x):
                continue
            y, z = balls[b, 1], balls[b, 2]
            if past.shape[0]:
                was = past[(newest - ticks_ago(age, past.shape[0])) % past.shape[0], b]
                if math.isnan(was[0]) or was[3] >= 0.0:
                    continue
                x, y, z = was[0], was[1], was[2]
            else:
                dx, dy, dz = x - prev_balls[b, 0], y - prev_balls[b, 1], z - prev_balls[b, 2]
                if dx * dx + dy * dy + dz * dz < (MAX_BALL_SPEED * dt) ** 2:
                    x, y, z = x - back * dx, y - back * dy, max(BALL_R, z - back * dz)
            ex, ey = x - o[0], y - o[1]
            r2 = ex * ex + ey * ey
            if r2 > limit * limit or ex * m[0, 2] + ey * m[1, 2] < 0.0:
                continue
            own[0] = start + np.uint64(b + 1) * np.uint64(0xD1B54A32D192ED03)
            miss = s[S_NEAR] + (s[S_FAR] - s[S_NEAR]) * min(1.0, math.sqrt(r2) / reach)
            if _uniform(own) < miss:
                continue
            _paint(
                x, y, z, BALL_R, cam, m, o, occ, occ_depth, occ_top, runs, n_runs,
                gap, smear, s[S_SHADE], limit, own,
            )  # fmt: skip
        for q in range(PATCHES):
            if patches[q, 3] > 0.0:
                _paint(
                    patches[q, 0], patches[q, 1], patches[q, 2], patches[q, 3], cam, m, o,
                    occ, occ_depth, occ_top, runs, n_runs, gap, smear, 0.0, limit, rng,
                )  # fmt: skip
        for q in range(robots.shape[0]):
            p = PATCHES + q
            if patches[p, 0] == 0.0 or robots[q, 5] <= 0.0:
                continue
            dx, dy = o[0] - robots[q, 0], o[1] - robots[q, 1]
            d = math.hypot(dx, dy)
            if d < 0.8:
                continue
            half = 1.35 * max(robots[q, 2], robots[q, 3])
            sway = patches[p, 1] * robots[q, 3]
            x = robots[q, 0] + (dx * half - dy * sway) / d
            y = robots[q, 1] + (dy * half + dx * sway) / d
            _paint(
                x, y, patches[p, 2], patches[p, 3], cam, m, o, occ, occ_depth, occ_top,
                runs, n_runs, gap, smear, 0.0, limit, rng,
            )  # fmt: skip
        i0, i1, j0, j1 = window(cams[c], me, oe, 0.0, 0.0, mcell, amount.shape, reach)
        new[i0:i1, j0:j1] = 0.0
        looked[i0:i1, j0:j1] = 0.0
        pitch = cam[C_W] / OCC_COLS
        horizon = (first_row(cams[c], me) - 0.5 - cam[C_CY]) / f
        for q in range(OCC_COLS):
            xn = ((q + 0.5) * pitch - cam[C_CX]) / f
            for j in range(n_runs[q]):
                top = max(horizon, runs[q, j, 0] + s[S_EDGE] / f * _normal(rng))
                bottom = runs[q, j, 1] + s[S_EDGE] / f * _normal(rng)
                if (bottom - top) * f >= k[K_MIN_RUN]:
                    deposit(
                        new, 0.0, 0.0, mcell, me, oe, xn, top, bottom, pitch / f,
                        reach, k[K_PILE], k[K_MIN_SIZE],
                    )  # fmt: skip
        if known.shape[0]:
            occlusion(cams[c], me, oe, known, occ, occ_depth, occ_top)
        elif s[S_KNOWN] <= 1.0:
            occlusion(cams[c], me, oe, static, occ, occ_depth, occ_top)
        mark_visible(looked, 0.0, 0.0, mcell, cams[c], me, oe, occ, occ_depth, occ_top, reach, 1.0)
        for i in range(i0, i1):
            for j in range(j0, j1):
                if looked[i, j] > 0.0 or new[i, j] > 0.0:
                    g = gain if seen[i, j] > 0.05 else 1.0
                    amount[i, j] += g * (new[i, j] - amount[i, j])
                    seen[i, j] = 1.0
    prev_pose[:], prev_est[:] = pose, estimate
    prev_balls[:] = balls
    yaw = estimate[2] if k[K_ROBOT_AXES] else 0.0
    view(amount, seen, 0.0, 0.0, mcell, estimate[0], estimate[1], yaw, k[K_CELL], out)


@nb.njit(cache=True, error_model="numpy", parallel=True)
def step_worlds(
    k, cams, static, strength, mount, rng, prev_pose, prev_est, prev_balls, fresh, patches,
    amount, seen, balls, pose, estimate, robots, dt, out, parts,
):  # fmt: skip
    """One step of every world. All but `k`, `cams`, `static`, `dt` have the worlds first.

    Read: `balls` (W, B, 3) with NaN where there is none, `pose` and `estimate` (W, 6), `robots`
    (W, R, 6) as boxes with height 0 where there is none, `fresh` (W,) for worlds just reset.
    Written: `out` (W, 2, size, size) and the state, which is everything between. `parts` is how
    many chunks the threads share.
    """
    worlds = balls.shape[0]
    for part in nb.prange(parts):
        shape = amount.shape[1:]
        nobody, nowhere = np.zeros((0, 6)), np.zeros((0, 0, 4), np.float32)
        scratch = (
            np.zeros(OCC_COLS, np.int64), np.zeros((OCC_COLS, OCC_MAX)),
            np.zeros((OCC_COLS, OCC_MAX)), np.zeros((OCC_COLS, RUNS, 2)),
            np.zeros(OCC_COLS, np.int64), np.zeros(shape, np.float32), np.zeros(shape, np.float32),
            np.zeros((3, 3)), np.zeros(3), np.zeros((3, 3)), np.zeros(3), np.zeros(CAM_SIZE),
            np.zeros((static.shape[0] + 2 * robots.shape[1], 6)), np.zeros(6), np.zeros(6),
        )  # fmt: skip
        for w in range(part * worlds // parts, (part + 1) * worlds // parts):
            _world(
                k, cams, static, strength[w], mount[w], rng[w : w + 1], prev_pose[w], prev_est[w],
                prev_balls[w], fresh[w], patches[w], amount[w], seen[w], balls[w], pose[w],
                estimate[w], robots[w], nobody, dt, out[w], scratch, nowhere, 0,
            )  # fmt: skip


def ranges(path) -> dict[str, tuple[float, float]]:
    with open(path, "rb") as fh:
        return {n: tuple(v) for n, v in tomllib.load(fh)["random"].items()}


def draw_strengths(rng: np.random.Generator, worlds: int, limits: dict) -> np.ndarray:
    lo, hi = np.array([limits[n] for n in NAMES]).T
    return rng.uniform(lo, hi, (worlds, STRENGTHS))


CLEAN = {
    **{n: (0.0, 0.0) for n in NAMES},
    "robot_core": (ROBOT_CORE, ROBOT_CORE),
    "robots_known": (2.0, 2.0),
}


def settings(cfg) -> np.ndarray:
    return np.array(
        [
            *(cfg.cell, cfg.size, cfg.memory_cell, cfg.max_range, cfg.pile_depth),
            *(cfg.min_size, cfg.min_run, cfg.gap, cfg.gain, cfg.fade, cfg.fps),
            *(cfg.axes == "robot", *cfg.field),
        ],
        np.float64,
    )


class FastFuelMap:
    """Holds the state between steps. `cfg` is any object with `FuelMapConfig`'s fields."""

    def __init__(self, cfg, worlds, *, balls, robots, static=None, limits=None, seed=0):
        if limits is None:
            from .config import DEFAULT

            limits = ranges(DEFAULT)
        self.cfg, self.limits, self.worlds = cfg, limits, worlds
        self.random = np.random.default_rng(seed)
        self.static = np.zeros((0, 6)) if static is None else np.asarray(static, np.float64)
        self.k = settings(cfg)
        w = worlds
        self.strength = np.zeros((w, STRENGTHS))
        self.mount = np.zeros((w, len(cfg.cameras), 2))
        self.rng = self.random.integers(0, 2**63, w, dtype=np.uint64)
        self.prev_pose, self.prev_estimate = np.zeros((w, 6)), np.zeros((w, 6))
        self.prev_balls = np.zeros((w, balls, 3), np.float32)
        self.patches = np.zeros((w, PATCHES + robots, 4))
        self.amount = np.zeros((w, *cfg.shape), np.float32)
        self.seen = np.zeros((w, *cfg.shape), np.float32)
        self.out = np.zeros((w, 2, cfg.size, cfg.size), np.float32)
        self.first = True

    def step(self, balls, pose, estimate, robots, dt, reset=None):
        """The returned array is overwritten by the next step."""
        fresh = np.zeros(self.worlds, bool) if reset is None else np.asarray(reset, bool).copy()
        if self.first:
            fresh[:] = True
            self.first = False
        if fresh.any():
            self.strength[fresh] = draw_strengths(self.random, int(fresh.sum()), self.limits)
        step_worlds(
            self.k, self.cfg.cameras, self.static, self.strength, self.mount, self.rng,
            self.prev_pose, self.prev_estimate, self.prev_balls, fresh, self.patches,
            self.amount, self.seen, np.asarray(balls, np.float32), np.asarray(pose, np.float64),
            np.asarray(estimate, np.float64), np.asarray(robots, np.float64), float(dt), self.out,
            min(self.worlds, 4 * nb.get_num_threads()),
        )  # fmt: skip
        return self.out
