"""Version 2's controllers: one network for drivers, one for defenders, both on the arena's
observation. Everything they remember is in that observation, so they keep no state.

    P=pwrdrive.learned_driving
    uv run python -m $P.arena_eval $P.arena_policy:driver --opponents $P.arena_policy:defender

runs `runs/learned_driving/v2/driver.npz`, or the checkpoint named by PWRDRIVE_DRIVER; `defender`
and PWRDRIVE_DEFENDER likewise. Inference is plain numpy; the trainer runs the same functions on
MLX arrays.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from . import policy as v1
from .arena_config import MAX_ROBOTS
from .arena_kernel import (
    ARENA_OBS_SIZE,
    OBS_CAST,
    OBS_HINT,
    OBS_KEEPOUT,
    OBS_PAST,
    OBS_ROUTE,
    OBS_TRACKS,
    TRACK_SIZE,
)
from .env import EnvSpec
from .field import REPO_ROOT
from .kernel import OBS_OTHERS, TARGET_SCALE, VEL_SCALE

CHECKPOINTS = REPO_ROOT / "runs" / "learned_driving" / "v2"

# Version 1's inputs come first, in its order, so that its weights can be carried over. Versions
# 2 and 3 stop there; version 4 adds the bumper casts, version 5 the casts that see closed bumps
# and the nearest passage lane, version 6 the passage on the route, who holds it and the route
# with that priced in. A checkpoint's input scales say which it is.
V3_COLUMNS = np.r_[0:OBS_OTHERS, OBS_PAST:OBS_TRACKS, OBS_HINT:OBS_PAST]
EGO_COLUMNS = np.r_[V3_COLUMNS, OBS_CAST:ARENA_OBS_SIZE]
V3_EGO_SIZE = len(V3_COLUMNS)
V4_EGO_SIZE = V3_EGO_SIZE + OBS_KEEPOUT - OBS_CAST
V5_EGO_SIZE = V3_EGO_SIZE + OBS_ROUTE - OBS_CAST
TRACK_SHARED = [0, 1, 2, 3, 4, 7]
TRACK_NEW = [c for c in range(TRACK_SIZE) if c not in TRACK_SHARED]
EGO_SIZE = len(EGO_COLUMNS)
TRACK_FEATURES = v1.OTHER_SIZE + len(TRACK_NEW)
WIDTHS = (512, 256, 128)
ENTITY_WIDTH = 128


def encounter(xp, x, y, vx, vy):
    """`policy.encounter` for either array library."""
    d = xp.maximum(xp.sqrt(x * x + y * y), 1e-3)
    speed = xp.sqrt(vx * vx + vy * vy) + 0.05
    ux, uy = x / d, y / d
    closest = xp.clip(-(x * vx + y * vy) / (speed * speed), 0.0, 2.0)
    cx, cy = x + vx * closest, y + vy * closest
    return xp.stack(
        [
            ux,
            uy,
            xp.clip(x, -2.0, 2.0),
            xp.clip(y, -2.0, 2.0),
            xp.minimum(xp.exp((1.0 - d) / 0.5), 2.0),
            -(ux * vx + uy * vy) / VEL_SCALE,
            xp.clip((x * vy - y * vx) / speed, -2.0, 2.0),
            closest,
            xp.minimum(xp.sqrt(cx * cx + cy * cy), 3.0),
        ],
        -1,
    )


def features(xp, obs, ego_size: int = EGO_SIZE):
    """Arena observations (N, ARENA_OBS_SIZE) as network inputs: ego, and one row per track."""
    ego = obs[:, xp.array(EGO_COLUMNS[:ego_size])]
    t = obs[:, OBS_TRACKS:OBS_CAST].reshape(-1, MAX_ROBOTS - 1, TRACK_SIZE)
    x, y, vx, vy = t[..., 1], t[..., 2], t[..., 3], t[..., 4]
    s, v = TARGET_SCALE, VEL_SCALE
    close = encounter(xp, x * s, y * s, vx * v, vy * v) * t[..., :1]
    return ego, xp.concatenate([t[..., xp.array(TRACK_SHARED)], close, t[..., xp.array(TRACK_NEW)]], -1)  # noqa: E501 # fmt: skip


def mean_action(xp, net, mean, std, obs):
    ego, tracks = features(xp, obs, mean.shape[0])
    return v1.forward(xp, net, v1.normalize(xp, ego, mean, std), tracks)


def _overlay(fresh, old, rows, cols):
    """`fresh` weights, except that outputs `cols` compute exactly what they did in `old`."""
    w = fresh.copy()
    w[:, cols] = 0.0
    w[np.ix_(rows, cols)] = old
    return w


def widen(old: dict, rng: np.random.Generator) -> dict:
    """Version 1's policy network with version 2's inputs and widths. It behaves the same until
    training finds a use for what is new."""
    net = init_net(rng, EGO_SIZE, TRACK_FEATURES, 3, 0.0)
    e, context = v1.ENTITY_WIDTH, len(v1.CONTEXT)
    rows = np.r_[0 : v1.OTHER_SIZE, TRACK_FEATURES : TRACK_FEATURES + context]
    cols = np.arange(e)
    net["e0w"] = _overlay(net["e0w"], old["e0w"], rows, cols)
    net["e1w"] = _overlay(net["e1w"], old["e1w"], cols, cols)
    net["e0b"][cols], net["e1b"][cols] = old["e0b"], old["e1b"]
    pooled = EGO_SIZE + np.arange(e)
    rows = np.r_[0 : v1.EGO_SIZE, pooled, pooled + ENTITY_WIDTH]
    for i, width in enumerate(v1.WIDTHS):
        cols = np.arange(width)
        net[f"t{i}w"] = _overlay(net[f"t{i}w"], old[f"t{i}w"], rows, cols)
        net[f"t{i}b"][cols] = old[f"t{i}b"]
        rows = cols
    net["outw"] = _overlay(net["outw"], old["outw"], rows, np.arange(3))
    net["outb"] = old["outb"].copy()
    return net


def add_casts(net: dict, at: int, count: int) -> dict:
    """A network with `count` more ego inputs from row `at` of its first layer, which it ignores
    until training finds a use for them."""
    out = dict(net)
    w = np.asarray(net["t0w"])
    out["t0w"] = np.insert(w, [at] * count, 0.0, axis=0).astype(np.float32)
    return out


def init_net(rng: np.random.Generator, ego: int, entity: int, out: int, gain: float) -> dict:
    return v1.init_net(rng, ego, entity, out, gain, widths=WIDTHS, entity_width=ENTITY_WIDTH)


class ArenaPolicy:
    def __init__(self, checkpoint: str | Path):
        with np.load(checkpoint) as f:
            self.net = {k[3:]: f[k] for k in f.files if k.startswith("pi/")}
            self.mean, self.std = f["norm/mean"][:EGO_SIZE], f["norm/std"][:EGO_SIZE]
        if self.mean.shape[0] not in (V3_EGO_SIZE, V4_EGO_SIZE, V5_EGO_SIZE, EGO_SIZE):
            raise ValueError(f"{checkpoint} has {self.mean.shape[0]} inputs")

    def act(self, obs: np.ndarray, active: np.ndarray) -> np.ndarray:
        out = np.zeros((len(obs), 3), np.float32)
        if active.any():
            out[active] = mean_action(np, self.net, self.mean, self.std, obs[active])
        return np.clip(out, -1.0, 1.0)


def driver(spec: EnvSpec) -> ArenaPolicy:
    return ArenaPolicy(os.environ.get("PWRDRIVE_DRIVER", CHECKPOINTS / "driver.npz"))


def defender(spec: EnvSpec) -> ArenaPolicy:
    return ArenaPolicy(os.environ.get("PWRDRIVE_DEFENDER", CHECKPOINTS / "defender.npz"))
