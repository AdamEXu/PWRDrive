"""Fits the bump's parameters to MuJoCo crossings. `python -m pwrdrive.sim2d.parity --fit-bump`.

An evolution strategy over `physics.BUMP_KEYS`: every candidate drives the "fit" crossings from the
start with the same commands, and is scored on where, how fast and which way round the robot is at
every tick until it touches a structure, which is not the bump's doing.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from pwrdrive.jit_cache import nb
from pwrdrive.sim2d import physics as ph
from pwrdrive.sim2d.bumpers import BUMP_FIT

from .mujoco_ref import reference
from .new import prepare
from .scenarios import TICKS, cases

NAMES = (
    "bump_slow", "bump_medium", "bump_fast", "bump_diagonal_slow", "bump_diagonal_medium",
    "bump_diagonal_fast", "bump_any_way",
)  # fmt: skip
VARIANTS = 28
#            start  scale  low   high
RANGES = {
    "up": (1.0, 0.2, 0.0, 3.0), "down": (1.0, 0.2, 0.0, 3.0),
    "strike": (0.04, 0.02, 0.0, 0.5), "strike_2": (0.15, 0.1, 0.0, 1.0),
    "crest": (0.02, 0.02, 0.0, 0.5), "fly_v": (1.2, 0.3, 0.3, 4.0),
    "fly_k": (1.0, 0.4, 0.0, 10.0), "fly_from": (-0.42, 0.08, -0.8, 0.0),
    "fly_to": (0.0, 0.08, -0.4, 0.6), "fly_far": (0.1, 0.05, 0.0, 0.4),
    "belly_at": (0.06, 0.01, 0.02, 0.09), "belly_span": (0.01, 0.005, 0.002, 0.08),
    "belly_lag": (0.1, 0.05, -0.3, 0.3), "drag": (0.15, 0.05, 0.0, 1.0),
    "grip": (0.8, 0.2, 0.0, 1.0), "twist": (0.7, 0.2, 0.0, 2.0),
}  # fmt: skip


@nb.njit(parallel=True, cache=True, error_model="numpy")
def _score(S, P, M, Sh, F, B, n_cases, cmd, held, pose, vel, until, out):
    """Writes the mean loss per (candidate, case) to `out`; world w is case w % n_cases of candidate w // n_cases."""
    for w in nb.prange(S.pose.shape[0]):
        k = w % n_cases
        total = 0.0
        for t in range(until[k]):
            ph.tick(S, P, M, Sh, F, B[w // n_cases], w, cmd[t, k], held[t, k])
            dx, dy = S.pose[w, 0, 0] - pose[k, t + 1, 0], S.pose[w, 0, 1] - pose[k, t + 1, 1]
            a = ph.wrap(S.pose[w, 0, 2] - pose[k, t + 1, 2])
            ux, uy = S.vel[w, 0, 0] - vel[k, t + 1, 0], S.vel[w, 0, 1] - vel[k, t + 1, 1]
            total += math.hypot(dx, dy) + 0.5 * abs(a) + 0.3 * math.hypot(ux, uy)
        out[w] = total / max(until[k], 1)


def fit(folder: Path | None, *, generations: int = 160, population: int = 24, seed: int = 0) -> dict:
    todo = cases("fit", NAMES, VARIANTS)
    ref = reference("fit", todo, folder)
    hit = (ref["touch"][:, :, 0] & 3) != 0
    until = np.where(hit.any(1), hit.argmax(1), TICKS).astype(np.int64)
    n = len(todo)
    many = {k: np.concatenate([v] * population) for k, v in ref.items()}
    sim, cmd, held = prepare(todo * population, many, False, np.zeros(len(ph.BUMP_KEYS)))
    saved = [a.copy() for a in sim.state]
    pose, vel = ref["pose"][:, :, 0], ref["vel"][:, :, 0]
    x0, scale, low, high = np.array([RANGES[k] for k in ph.BUMP_KEYS]).T

    def score(xs):
        for a, b in zip(sim.state, saved, strict=True):
            a[...] = b
        s = np.empty(n * population)
        _score(sim.state, sim.plant, sim.motor, sim.table.shapes, sim.field, xs, n,
                   cmd[:, :n], held[:, :n], pose, vel, until, s)  # fmt: skip
        # The mean of what most crossings do: a few that end up stuck in one simulator and not in
        # the other must not decide the rest.
        return np.minimum(s.reshape(population, n), 0.5).mean(1)

    rng = np.random.default_rng(seed)
    d, mu = len(x0), population // 2
    weight = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1))
    weight /= weight.sum()
    eff = 1.0 / (weight**2).sum()
    cs, cc = (eff + 2) / (d + eff + 5), (4 + eff / d) / (d + 4 + 2 * eff / d)
    c1 = 2 / ((d + 1.3) ** 2 + eff)
    cmu = min(1 - c1, 2 * (eff - 2 + 1 / eff) / ((d + 2) ** 2 + eff))
    damp, chi = 1 + cs, math.sqrt(d) * (1 - 1 / (4 * d) + 1 / (21 * d * d))
    mean, sigma, C, ps, pc = np.zeros(d), 0.6, np.eye(d), np.zeros(d), np.zeros(d)
    to_real = lambda z: np.clip(x0 + scale * z, low, high)  # noqa: E731
    before = float(score(np.tile(to_real(mean), (population, 1)))[0])
    best, at = before, to_real(mean)
    for g in range(generations):
        e, Q = np.linalg.eigh(C)
        root = Q * np.sqrt(np.maximum(e, 1e-12))
        steps = rng.standard_normal((population, d)) @ root.T
        xs = to_real(mean + sigma * steps)
        s = score(xs)
        order = np.argsort(s)
        if s[order[0]] < best:
            best, at = float(s[order[0]]), xs[order[0]]
        step = weight @ steps[order[:mu]]
        mean = mean + sigma * step
        ps = (1 - cs) * ps + math.sqrt(cs * (2 - cs) * eff) * (Q @ ((Q.T @ step) / np.sqrt(np.maximum(e, 1e-12))))
        pc = (1 - cc) * pc + math.sqrt(cc * (2 - cc) * eff) * step
        top = steps[order[:mu]]
        C = (1 - c1 - cmu) * C + c1 * np.outer(pc, pc) + cmu * (top.T * weight) @ top
        sigma *= math.exp((np.linalg.norm(ps) / chi - 1) * cs / damp)
        if g % 20 == 0:
            print(f"generation {g:3d}  loss {best:.4f}  sigma {sigma:.3f}", flush=True)
    return {
        "made_by": "python -m pwrdrive.sim2d.parity --fit-bump",
        "crossings": n, "loss_before": round(before, 4), "loss": round(best, 4),
        "parameters": {k: round(float(v), 5) for k, v in zip(ph.BUMP_KEYS, at, strict=True)},
    }  # fmt: skip


def write(found: dict, path: Path = BUMP_FIT) -> None:
    path.write_text(json.dumps(found, indent=1) + "\n")
