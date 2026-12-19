"""The learned controller: its network, its short memory and how to load a checkpoint.

    uv run python -m pwrdrive.learned_driving.evaluate pwrdrive.learned_driving.policy:learned

runs `runs/learned_driving/best.npz`, or the checkpoint named by PWRDRIVE_POLICY. Inference
is plain numpy; the trainer runs the same `forward` on MLX arrays.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from .env import EnvSpec
from .field import REPO_ROOT
from .kernel import (
    N_OTHER_OBS,
    OBS_LIMITS,
    OBS_OTHERS,
    OBS_PREV,
    OBS_SIZE,
    OBS_TARGET,
    OBS_TIME,
    OBS_VEL,
    TARGET_SCALE,
    VEL_SCALE,
)

DEFAULT_CHECKPOINT = REPO_ROOT / "runs" / "learned_driving" / "best.npz"

HISTORY = 3  # earlier decisions whose own velocity and action the policy still sees
_MOTION = [OBS_VEL, OBS_VEL + 1, OBS_VEL + 2, OBS_PREV, OBS_PREV + 1, OBS_PREV + 2]
EGO_SIZE = OBS_OTHERS + HISTORY * len(_MOTION)
OTHER_SIZE = N_OTHER_OBS + 9
CONTEXT = [OBS_VEL, OBS_VEL + 1, OBS_TARGET, OBS_TARGET + 1, OBS_LIMITS]
WIDTHS = (256, 256, 128)
ENTITY_WIDTH = 64


def encounter(x, y, vx, vy):
    """What matters for a near miss, from relative position (m) and velocity (m/s): (..., 9).
    The raw observation is scaled for the whole field, so bumper distances are tiny in it."""
    d = np.maximum(np.hypot(x, y), 1e-3)
    speed = np.hypot(vx, vy) + 0.05
    ux, uy = x / d, y / d
    closest = np.clip(-(x * vx + y * vy) / speed**2, 0.0, 2.0)
    return np.stack(
        [
            ux,
            uy,
            np.clip(x, -2.0, 2.0),
            np.clip(y, -2.0, 2.0),
            np.minimum(np.exp((1.0 - d) / 0.5), 2.0),
            -(ux * vx + uy * vy) / VEL_SCALE,
            np.clip((x * vy - y * vx) / speed, -2.0, 2.0),
            closest,
            np.minimum(np.hypot(x + vx * closest, y + vy * closest), 3.0),
        ],
        -1,
    )


class Memory:
    """Splits observations into (ego, others) and appends the robot's own recent motion,
    from which the hidden wheel angles, delay and drivetrain can partly be inferred."""

    def __init__(self, n: int):
        self.past = np.zeros((n, HISTORY, len(_MOTION)), np.float32)

    def __call__(self, obs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        self.past[obs[:, OBS_TIME] >= 1.0] = 0.0
        n = len(obs)
        ego = np.concatenate((obs[:, :OBS_OTHERS], self.past.reshape(n, -1)), 1)
        others = obs[:, OBS_OTHERS:OBS_SIZE].reshape(n, -1, N_OTHER_OBS)
        x, y = others[..., 1] * TARGET_SCALE, others[..., 2] * TARGET_SCALE
        vx, vy = others[..., 3] * VEL_SCALE, others[..., 4] * VEL_SCALE
        close = encounter(x, y, vx, vy) * others[..., :1]
        others = np.concatenate((others, close), -1, dtype=np.float32)
        self.past[:, 1:] = self.past[:, :-1].copy()
        self.past[:, 0] = obs[:, _MOTION]
        return ego, others


def init_net(
    rng: np.random.Generator,
    ego: int,
    entity: int,
    out: int,
    gain: float,
    widths: tuple[int, ...] = WIDTHS,
    entity_width: int = ENTITY_WIDTH,
) -> dict:
    def layer(name: str, a: int, b: int, g: float) -> dict:
        q, _ = np.linalg.qr(rng.standard_normal((max(a, b), min(a, b))))
        w = q if a >= b else q.T
        return {f"{name}w": (g * w).astype(np.float32), f"{name}b": np.zeros(b, np.float32)}

    g = 2.0**0.5
    p = layer("e0", entity + len(CONTEXT), entity_width, g)
    p |= layer("e1", entity_width, entity_width, g)
    size = ego + 2 * entity_width
    for i, width in enumerate(widths):
        p |= layer(f"t{i}", size, width, g)
        size = width
    return p | layer("out", size, out, gain)


def forward(xp, p: dict, ego, entities):
    """Network output. `ego` is normalized; `entities` is (N, M, D) with a 0/1 presence flag
    first, pooled so that neither their order nor their number matters."""

    def elu(x):
        return xp.where(x > 0, x, xp.exp(xp.minimum(x, 0)) - 1)

    n, m, _ = entities.shape
    ctx = xp.broadcast_to(ego[:, None, xp.array(CONTEXT)], (n, m, len(CONTEXT)))
    h = xp.concatenate([entities, ctx], -1)
    h = elu(h @ p["e0w"] + p["e0b"])
    h = elu(h @ p["e1w"] + p["e1b"]) * entities[:, :, :1]
    x = xp.concatenate([ego, h.max(1), h.sum(1) / m], -1)
    for i in range(sum(k[0] == "t" and k[-1] == "w" for k in p)):
        x = elu(x @ p[f"t{i}w"] + p[f"t{i}b"])
    return x @ p["outw"] + p["outb"]


def normalize(xp, x, mean, std):
    return xp.clip((x - mean) / std, -8.0, 8.0)


class LearnedPolicy:
    def __init__(self, checkpoint: str | Path):
        with np.load(checkpoint) as f:
            self.net = {k[3:]: f[k] for k in f.files if k.startswith("pi/")}
            self.mean = f["norm/mean"][:EGO_SIZE]
            self.std = f["norm/std"][:EGO_SIZE]
        self.memory: Memory | None = None

    def act(self, obs: np.ndarray, active: np.ndarray) -> np.ndarray:
        if self.memory is None:
            self.memory = Memory(len(obs))
        ego, others = self.memory(obs)
        ego = normalize(np, ego, self.mean, self.std)
        return np.clip(forward(np, self.net, ego, others), -1.0, 1.0).astype(np.float32)


def learned(spec: EnvSpec) -> LearnedPolicy:
    return LearnedPolicy(os.environ.get("PWRDRIVE_POLICY", DEFAULT_CHECKPOINT))
