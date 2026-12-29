"""Which balls our robot knows of: those its cameras saw a short while ago, about where it saw them.

The cameras, what hides the floor from them, their delay and mounting errors are `fuel_map`'s. That
package gives a grid; here each ball is projected by itself, so that code which goes for a ball can
do without true positions. Left out: false balls, and a ball taken for another one."""

from __future__ import annotations

import math
from collections import namedtuple
from types import SimpleNamespace

import numpy as np

from pwrdrive.fuel_map import geometry as fg
from pwrdrive.fuel_map.config import DEFAULT, FIELD_FILE, field_occluders, load
from pwrdrive.fuel_map.fast import _normal, _uniform, ranges
from pwrdrive.jit_cache import nb
from pwrdrive.sim2d import match_game as mg
from pwrdrive.sim2d import match_physics as mp

njit = fg.njit

# The robot's four cameras are monochrome, which cannot tell a ball by its yellow, and nothing on it
# looks for balls. The strategist is trained as if colour cameras stood in their places; as fitted
# it knows only where the balls are laid out.
CAMERAS = ("assumed colour cameras", "as fitted")
FITTED = len(load().cameras)  # of the robot as it is
MEMORY_S = 3.0
# Share of the balls on a flat floor that `fuel_map` misses at 0 m and at its range, with the
# strengths it draws for training.
MISSED = (0.07, 0.29)
GAIN = 0.5  # of a new sighting against what was believed
SAME = 0.4  # m
ON_FLOOR = 0.3  # m
REACH = 0.64  # m from the robot's centre to the front of its lowered intake
# From exposure to the robot, of the four real cameras (2026-10-14): 43 to 56 ms, 95% within 65. A
# frame is up to 1 / `fps` older when it is used, which `_uniform` adds.
FAULTS = ranges(DEFAULT) | {"lag_s": (0.03, 0.07)}
DRAWN = ("lag_s", "clock_error_s", "mount_error_deg", "edge_px", "image_drop")
LAG, CLOCK, MOUNT, EDGE, DROP = range(len(DRAWN))

# `at`: the tick of the last sighting, -1 for a ball not known of. Positions in the field's frame.
Sight = namedtuple("Sight", "on x y at draw mount rng cams static reach fps core body memory")


def camera_rows(cfg, forward: bool) -> np.ndarray:
    """The cameras of the fuel map, with `forward` the hypothetical forward one after them."""
    if not forward:
        return cfg.cameras
    from pwrdrive.render.cameras import FORWARD_LENS, FORWARD_MOUNT

    row = cfg.cameras[cfg.names.index(FORWARD_LENS)].copy()
    row[: len(FORWARD_MOUNT)] = FORWARD_MOUNT
    return np.vstack((cfg.cameras, row))


def sight(on: bool, worlds: int, robots: int, balls: int, half, height: float, seed: int,
          cameras: str = CAMERAS[0], field=FIELD_FILE, forward: bool = False) -> Sight:  # fmt: skip
    if cameras not in CAMERAS:
        raise ValueError(f"{cameras!r} is none of {CAMERAS}")
    cfg, r = load(), (worlds, robots)
    cams = camera_rows(cfg, forward)
    rng = np.random.default_rng(seed)
    E = Sight(
        on=np.array([on]), x=np.zeros((*r, balls)), y=np.zeros((*r, balls)),
        at=np.full((*r, balls), -1, np.int64), draw=np.zeros((*r, len(DRAWN))),
        mount=np.zeros((*r, len(cams), 2)), rng=np.zeros((*r, 1), np.uint64),
        cams=cams, static=field_occluders(field), fps=float(cfg.fps),
        reach=float(cfg.max_range) if cameras == CAMERAS[0] else 0.0,
        core=fg.ROBOT_CORE, body=np.array([*half[:2], height], float),
        memory=round(MEMORY_S / mg.TICK),
    )  # fmt: skip
    forget(E, np.arange(worlds), rng)
    return E


def forget(E: Sight, worlds, rng) -> None:
    """A new match: nothing is known, and the cameras' errors are drawn again."""
    E.at[worlds] = -1
    limits, r = FAULTS, (len(worlds), E.at.shape[1])
    for k, name in enumerate(DRAWN):
        E.draw[worlds, :, k] = rng.uniform(*limits[name], r)
    sigma = np.radians(E.draw[worlds, :, MOUNT])[..., None, None]
    E.mount[worlds, :, :FITTED] = sigma * rng.normal(size=(*r, FITTED, 2))
    E.rng[worlds] = rng.integers(0, 2**63, (*r, 1), np.uint64)
    if len(E.cams) > FITTED:  # drawn apart, so that all else is as in the match without it
        own = np.random.default_rng(E.rng[worlds].ravel())
        E.mount[worlds, :, FITTED:] = sigma * own.normal(size=(*r, len(E.cams) - FITTED, 2))


@njit
def ball(E, B, w, i, b):
    """(whether robot `i` knows of ball `b` on the floor, x, y)."""
    if E.on[0]:
        return E.at[w, i, b] >= 0, E.x[w, i, b], E.y[w, i, b]
    lies = B.state[w, b] == mp.FIELD and B.pos[w, b, 2] < ON_FLOOR
    return lies, B.pos[w, b, 0], B.pos[w, b, 1]


@njit
def _pose(S, T, D, w, i, back, out):
    """The robot's pose as `fuel_map` takes it, `back` s ago."""
    q = T.quat[w, i]
    a, x, y, z = q[0], q[1], q[2], q[3]
    out[fg.P_X] = S.pose[w, i, 0] - back * S.vel[w, i, 0]
    out[fg.P_Y] = S.pose[w, i, 1] - back * S.vel[w, i, 1]
    out[fg.P_YAW] = S.pose[w, i, 2] - back * S.vel[w, i, 2]
    out[fg.P_PITCH] = math.asin(min(max(2.0 * (a * y - z * x), -1.0), 1.0))
    out[fg.P_ROLL] = math.atan2(2.0 * (a * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    out[fg.P_Z] = T.pos[w, i, 2] - D.rest


@njit
def _shows(cam, m, o, view, x, y, z, reach):
    """(whether a ball there is in the image and nothing hides it, its image point)."""
    if (x - o[0]) ** 2 + (y - o[1]) ** 2 > reach * reach:
        return False, 0.0, 0.0
    a, b, d = fg.to_camera(m, o, x, y, z)
    if d < 0.1:
        return False, 0.0, 0.0
    u, v = cam[fg.C_F] * a / d + cam[fg.C_CX], cam[fg.C_F] * b / d + cam[fg.C_CY]
    if not (cam[fg.C_U0] <= u < cam[fg.C_U1] and 0.0 <= v < cam[fg.C_H]):
        return False, 0.0, 0.0
    c = min(int(u * fg.OCC_COLS / cam[fg.C_W]), fg.OCC_COLS - 1)
    if (o[2] - z) / d > fg.hidden_below(*view, c, d):
        return False, 0.0, 0.0
    return True, a / d, b / d


@nb.njit(cache=True, nogil=True, error_model="numpy")
def look_part(W, first, every, S, T, D, B, G, E, who):
    """One look round with every camera of the robots `who`."""
    n_cams, balls = E.cams.shape[0], B.state.shape[1]
    view = (np.zeros(fg.OCC_COLS, np.int64), np.zeros((fg.OCC_COLS, fg.OCC_MAX)),
            np.zeros((fg.OCC_COLS, fg.OCC_MAX)))  # fmt: skip
    m, o, me, oe = np.zeros((3, 3)), np.zeros(3), np.zeros((3, 3)), np.zeros(3)
    was, thought, cam = np.zeros(6), np.zeros(6), np.zeros(fg.CAM_SIZE)
    for w in range(first, S.pose.shape[0], every):
        n = S.n[w]
        boxes = np.zeros((E.static.shape[0] + 2 * (n - 1), 6))
        boxes[: E.static.shape[0]] = E.static
        others = np.empty((n - 1, 6))
        for i in range(n):
            if not who[w, i]:
                continue
            rng, s = E.rng[w, i], E.draw[w, i]
            for j in range(n - 1):
                k = j + (j >= i)
                others[j, 0], others[j, 1] = S.pose[w, k, 0], S.pose[w, k, 1]
                others[j, 2], others[j, 3] = E.body[0], E.body[1]
                others[j, 4], others[j, 5] = S.pose[w, k, 2], E.body[2]
            fg.robot_boxes(others, E.core, boxes[E.static.shape[0] :])
            seen, empty = np.zeros(balls, np.bool_), np.zeros(balls, np.bool_)
            for c in range(n_cams):
                if _uniform(rng) < s[DROP]:
                    continue
                age = s[LAG] + _uniform(rng) / E.fps
                _pose(S, T, D, w, i, age, was)
                _pose(S, T, D, w, i, age - s[CLOCK], thought)
                cam[:] = E.cams[c]
                cam[fg.C_PITCH] += E.mount[w, i, c, 0]
                cam[fg.C_YAW] += E.mount[w, i, c, 1]
                fg.camera_frame(cam, was, m, o)
                fg.camera_frame(E.cams[c], thought, me, oe)
                fg.occlusion(cam, m, o, boxes, *view)
                blur = s[EDGE] / math.sqrt(2.0) / cam[fg.C_F]
                for b in range(balls):
                    lies = B.state[w, b] == mp.FIELD and B.pos[w, b, 2] < ON_FLOOR
                    if lies and not seen[b]:
                        x = B.pos[w, b, 0] - age * B.vel[w, b, 0]
                        y = B.pos[w, b, 1] - age * B.vel[w, b, 1]
                        shows, xn, yn = _shows(cam, m, o, view, x, y, B.pos[w, b, 2], E.reach)
                        far = math.hypot(x - o[0], y - o[1]) / E.reach
                        if shows and _uniform(rng) >= MISSED[0] + far * (MISSED[1] - MISSED[0]):
                            xn, yn = xn + blur * _normal(rng), yn + blur * _normal(rng)
                            d = fg.to_plane(me, oe, xn, yn, fg.BALL_R)
                            if 0.0 < d * math.sqrt(1.0 + xn * xn) <= E.reach:
                                seen[b] = True
                                _believe(E, w, i, b, G.tick[w],
                                         oe[0] + d * (me[0, 0] * xn + me[0, 1] * yn + me[0, 2]),
                                         oe[1] + d * (me[1, 0] * xn + me[1, 1] * yn + me[1, 2])
                                         )  # fmt: skip
                    if E.at[w, i, b] >= 0 and not seen[b]:
                        x, y = E.x[w, i, b], E.y[w, i, b]
                        gone = not lies or (
                            math.hypot(B.pos[w, b, 0] - x, B.pos[w, b, 1] - y) > SAME)  # fmt: skip
                        empty[b] |= gone and _shows(cam, m, o, view, x, y, fg.BALL_R, E.reach)[0]
            _drop(S, E, G.tick[w], w, i, seen, empty)


@njit
def _believe(E, w, i, b, tick, x, y):
    if E.at[w, i, b] >= 0 and math.hypot(E.x[w, i, b] - x, E.y[w, i, b] - y) < SAME:
        x = E.x[w, i, b] + GAIN * (x - E.x[w, i, b])
        y = E.y[w, i, b] + GAIN * (y - E.y[w, i, b])
    E.x[w, i, b], E.y[w, i, b], E.at[w, i, b] = x, y, tick


@njit
def _drop(S, E, tick, w, i, seen, empty):
    """Forget what is too old, what is not where it was, and what the robot stands on or has
    taken in."""
    x, y, yaw = S.pose[w, i]
    c, s = math.cos(yaw), math.sin(yaw)
    for b in range(seen.shape[0]):
        if E.at[w, i, b] < 0 or seen[b]:
            continue
        dx, dy = E.x[w, i, b] - x, E.y[w, i, b] - y
        ahead, aside = c * dx + s * dy, c * dy - s * dx
        under = -E.body[0] < ahead < REACH - 0.1 and abs(aside) < E.body[1]
        if empty[b] or under or tick - E.at[w, i, b] > E.memory:
            E.at[w, i, b] = -1


def known(E: Sight, state, i: int, w: int = 0):
    """`state` with only the balls robot `i` knows of, for code that reads all of them."""
    there = E.at[w, i] >= 0
    pos = np.full((len(there), 3), -50.0)
    pos[there] = np.column_stack((E.x[w, i], E.y[w, i], np.full(len(there), fg.BALL_R)))[there]
    return SimpleNamespace(**{
        **vars(state), "fuel_pos": pos, "fuel_vel": np.zeros((len(there), 3)),
        "fuel_state": np.where(there, 0, 3),
    })  # fmt: skip
