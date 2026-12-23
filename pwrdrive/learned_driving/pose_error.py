"""`ArenaConfig.pose_error`: a robot driven by a brain sees where its estimator puts it, never where
it is. Physics, rules and rewards keep the true state.

The estimator is the real robot's (`docs/ground_truth/backend_recon.md`): wheel odometry corrected
by an extended Kalman filter from tags within 5 m, with its own noise settings. Its error against
the truth is what is simulated: odometry that drifts with distance, more on a bump and after a hit;
corrections that are late, noisier with tag distance and speed, and pull harder the longer none has
come; nothing at all while no tag is in view. What is published is late on top of that.

MEASURED ranges are from the four robot logs of 2026-08-08 (two), "actuallog" and 2026-10-14, or
from `DomainRandomization`, which gives the logs behind each. ASSUMED ones have no data behind them.
SIZED ones cannot be read from a log, but together they make the published pose stray from odometry
as far as it does there: in 0.1 s of moving at 0.5 to 2 m/s, a 95th percentile of 0.026 m in October
and 0.10 to 0.16 m in August.
"""

from __future__ import annotations

import json
import math
import tomllib
from functools import lru_cache
from pathlib import Path

import numpy as np

from .geometry import njit, wrap
from .kernel import _rnd, _uni

REPO = Path(__file__).resolve().parents[2]
TAGS_2026 = REPO / "assets" / "field" / "2026-rebuilt-welded.json"
RING = 32  # ticks of history
MAX_TAGS = 96
TICK = 0.02

# Robot code, `src/config/pos_extrapolator`: process and measurement variances, the tag limit and
# the four cameras' headings.
Q_XY, Q_YAW = 0.001**2, (math.pi / 640) ** 2
R_XY, R_YAW = 0.02**2, (math.pi / 9) ** 2
TAG_REACH = 5.0
CAMERAS = np.radians([45.0, -52.904, 135.0, 225.0])
HALF_VIEW = math.radians(35.0)  # ASSUMED
TAG_SLANT = math.cos(math.radians(70.0))  # ASSUMED: a tag seen from further round is not read
FIRM = 1.2 * 9.81 * TICK  # m/s in a tick; more than tyres can do, so a hit

FIELDS = (
    "pose_lag", "pose_scale", "pose_slip", "pose_bump_slip", "pose_hit", "pose_gyro_bias",
    "pose_vision_lag", "pose_vision_period", "pose_vision_sigma", "pose_vision_distance",
    "pose_vision_speed", "pose_vision_yaw", "pose_vision_bias", "pose_vision_wild", "pose_blind",
    "pose_blind_s", "pose_vel_noise", "pose_gyro_noise", "pose_start",
)  # fmt: skip
(LAG, SCALE, SLIP, BUMP_SLIP, HIT, GYRO, V_LAG, V_PERIOD, V_SIGMA, V_DIST, V_SPEED, V_YAW, V_BIAS,
 V_WILD, BLIND, BLIND_S, VEL, OMEGA, START) = range(len(FIELDS))  # fmt: skip


def world_fields(n: int) -> list:
    return [
        ("e_par", "f8", (n, len(FIELDS))),
        ("e_err", "f8", (n, 3)),  # estimate less truth
        ("e_errs", "f8", (n, RING, 3)), ("e_out", "f8", (n, RING, 6)),
        ("e_prev", "f8", (n, 6)), ("e_var", "f8", (n, 2)), ("e_bias", "f8", (n, 3)),
        ("e_tag", "i8", (n,)), ("e_dark", "f8", (n,)),
        ("e_seen", "f8", (n, 6)),  # x, y, yaw, vx, vy, omega: all a brain is told
        # The route pricing that goes with the estimate, where the kernel has one.
        ("e_plane", "i8", (n,)), ("e_palt", "i8", (n,)),
        ("e_ppath", "f8", (n,)), ("e_pwait", "f8", (n,)),
    ]  # fmt: skip


@lru_cache(maxsize=64)
def tags(field_path: str) -> np.ndarray:
    """(T, 3) x, y and facing. 2026's are the real ones, also where its structures have been moved
    a little. ASSUMED for every other field: one in the middle of each face of each structure."""
    raw = tomllib.loads(Path(field_path).read_text())
    if str(raw.get("name", "")).startswith("rebuilt_2026"):
        out = []
        for t in json.loads(TAGS_2026.read_text())["tags"]:
            p, q = t["pose"]["translation"], t["pose"]["rotation"]["quaternion"]
            facing = math.atan2(2 * (q["W"] * q["Z"] + q["X"] * q["Y"]),
                                1 - 2 * (q["Y"] ** 2 + q["Z"] ** 2))  # fmt: skip
            out.append((p["x"], p["y"], facing))
        return np.array(out)
    from .field import _UNITS, _obstacle_vertices

    out = []
    for o in raw.get("obstacles", []):
        v = _obstacle_vertices(o, _UNITS[raw["units"]])
        for a, b in zip(v, np.roll(v, -1, 0), strict=True):
            d = b - a
            out.append((*(0.5 * (a + b)), math.atan2(-d[0], d[1])))
    return np.array(out[:MAX_TAGS]).reshape(-1, 3)


@njit
def _gauss(w):
    return math.sqrt(-2.0 * math.log(1.0 - _rnd(w))) * math.cos(2.0 * math.pi * _rnd(w))


@njit
def start(w, i, rand):
    """Draw robot `i`'s estimator from `rand` (FIELDS, 2) and begin with a history of standing
    where it was put, moving as it was."""
    p = w.e_par[i]
    for k in range(len(FIELDS)):
        p[k] = _uni(w, rand[k, 0], rand[k, 1])
    p[LAG], p[V_LAG] = round(p[LAG]), round(p[V_LAG])
    p[V_PERIOD] = max(round(p[V_PERIOD]), 1.0)
    p[GYRO] *= 1.0 if _rnd(w) < 0.5 else -1.0
    e = w.e_err[i]
    e[0], e[1], e[2] = p[START] * _gauss(w), p[START] * _gauss(w), 0.5 * p[START] * _gauss(w)
    w.e_var[i, 0], w.e_var[i, 1] = math.sqrt(Q_XY * R_XY), math.sqrt(Q_YAW * R_YAW)
    w.e_tag[i], w.e_dark[i] = -1, 0.0
    for back in range(RING):
        at = (w.tick - back) % RING
        t = back * TICK
        o = w.e_out[i, at]
        o[0] = w.x[i] - t * w.vx[i] + e[0]
        o[1] = w.y[i] - t * w.vy[i] + e[1]
        o[2] = wrap(w.yaw[i] - t * w.w[i] + e[2])
        o[3], o[4], o[5] = w.vx[i], w.vy[i], w.w[i]
        for k in range(3):
            w.e_errs[i, at, k] = e[k]
        _add_noise(w, i, o)
    _remember(w, i)
    look(w, i)


@njit
def _remember(w, i):
    q = w.e_prev[i]
    q[0], q[1], q[2], q[3], q[4], q[5] = w.x[i], w.y[i], w.yaw[i], w.vx[i], w.vy[i], w.w[i]


@njit
def _add_noise(w, i, o):
    """Turns true velocities into the estimator's: wheel speeds in the heading it believes."""
    p, a = w.e_par[i], w.e_err[i, 2]
    c, s = math.cos(a) * p[SCALE], math.sin(a) * p[SCALE]
    vx, vy = o[3], o[4]
    o[3] = c * vx - s * vy + p[VEL] * _gauss(w)
    o[4] = s * vx + c * vy + p[VEL] * _gauss(w)
    o[5] += p[GYRO] + p[OMEGA] * _gauss(w)


@njit
def look(w, i):
    """What the robot is told now: the estimate as it was `pose_lag` ticks ago."""
    o = w.e_out[i, (w.tick - int(w.e_par[i, LAG])) % RING]
    for k in range(6):
        w.e_seen[i, k] = o[k]


@njit
def _nearest_tag(tags, n, x, y, yaw):
    best, at = TAG_REACH, -1
    for k in range(n):
        dx, dy = tags[k, 0] - x, tags[k, 1] - y
        d = math.hypot(dx, dy)
        if d >= best or d < 1e-6:
            continue
        if -(dx * math.cos(tags[k, 2]) + dy * math.sin(tags[k, 2])) < TAG_SLANT * d:
            continue
        bearing = math.atan2(dy, dx) - yaw
        for c in range(4):
            if abs(wrap(bearing - CAMERAS[c])) < HALF_VIEW:
                best, at = d, k
                break
    return at, best


@njit
def follow(w, i, tags, n_tags, on_bump):
    """One tick of the estimator, after the robot has moved and `w.tick` has counted."""
    p, e, q, var = w.e_par[i], w.e_err[i], w.e_prev[i], w.e_var[i]
    dx, dy = w.x[i] - q[0], w.y[i] - q[1]
    moved = math.hypot(dx, dy)
    c, s = p[SCALE] * math.cos(e[2]), p[SCALE] * math.sin(e[2])
    slip = p[SLIP] * math.sqrt(moved) * (p[BUMP_SLIP] if on_bump else 1.0)
    jolt = max(math.hypot(w.vx[i] - q[3], w.vy[i] - q[4]) - FIRM, 0.0)
    loose = math.hypot(slip, p[HIT] * jolt)
    e[0] += c * dx - s * dy - dx + loose * _gauss(w)
    e[1] += s * dx + c * dy - dy + loose * _gauss(w)
    e[2] = wrap(e[2] + p[GYRO] * TICK)
    var[0] += Q_XY
    var[1] += Q_YAW
    at = w.tick % RING
    for k in range(3):
        w.e_errs[i, at, k] = e[k]

    if w.e_dark[i] > 0.0:
        w.e_dark[i] -= TICK
    elif _rnd(w) < p[BLIND] * TICK:
        w.e_dark[i] = p[BLIND_S] * (0.25 + 1.5 * _rnd(w))
    if w.e_dark[i] <= 0.0 and (w.tick + i) % int(p[V_PERIOD]) == 0:
        k, d = _nearest_tag(tags, n_tags, w.x[i], w.y[i], w.yaw[i])
        if k >= 0:
            b = w.e_bias[i]
            if k != w.e_tag[i]:
                w.e_tag[i] = k
                b[0], b[1] = p[V_BIAS] * _gauss(w), p[V_BIAS] * _gauss(w)
                b[2] = 0.5 * p[V_BIAS] * _gauss(w)
            grow = 1.0 + p[V_DIST] * d * d + p[V_SPEED] * math.hypot(w.vx[i], w.vy[i])
            if _rnd(w) < p[V_WILD]:
                grow *= 10.0
            then = w.e_errs[i, (w.tick - int(p[V_LAG])) % RING]
            gain, turn = var[0] / (var[0] + R_XY), var[1] / (var[1] + R_YAW)
            sigma = p[V_SIGMA] * grow
            e[0] += gain * (b[0] + sigma * _gauss(w) - then[0])
            e[1] += gain * (b[1] + sigma * _gauss(w) - then[1])
            e[2] = wrap(e[2] + turn * (b[2] + p[V_YAW] * grow * _gauss(w) - then[2]))
            var[0] *= 1.0 - gain
            var[1] *= 1.0 - turn

    o = w.e_out[i, at]
    for k in range(3):
        w.e_errs[i, at, k] = e[k]
    o[0], o[1], o[2] = w.x[i] + e[0], w.y[i] + e[1], wrap(w.yaw[i] + e[2])
    o[3], o[4], o[5] = w.vx[i], w.vy[i], w.w[i]
    _add_noise(w, i, o)
    _remember(w, i)


@njit
def relocate(w, i, j):
    """A sighting of robot `j` is made relative to the viewer, so on the field it lands where the
    viewer's own estimate puts it."""
    o = w.e_seen[i]
    a = o[2] - w.yaw[i]
    c, s = math.cos(a), math.sin(a)
    dx, dy = w.sx[i, j] - w.x[i], w.sy[i, j] - w.y[i]
    du, dv = w.svx[i, j] - w.vx[i], w.svy[i, j] - w.vy[i]
    w.sx[i, j], w.sy[i, j] = o[0] + c * dx - s * dy, o[1] + s * dx + c * dy
    w.svx[i, j], w.svy[i, j] = o[3] + c * du - s * dv, o[4] + s * du + c * dv


@njit
def swap(w, i, held):
    """Exchange the state `held` (6,) with the robot's own."""
    held[0], w.x[i] = w.x[i], held[0]
    held[1], w.y[i] = w.y[i], held[1]
    held[2], w.yaw[i] = w.yaw[i], held[2]
    held[3], w.vx[i] = w.vx[i], held[3]
    held[4], w.vy[i] = w.vy[i], held[4]
    held[5], w.w[i] = w.w[i], held[5]
