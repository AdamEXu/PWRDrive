"""Vector-env surface over `Sim2D`.

Dependency-free on purpose: gymnasium is not a project dependency, and the batched step
signature below is what a Gymnasium `VectorEnv` adapter would forward to anyway.

The action is the SAME action space as the 3D sim: field-relative (vx, vy, omega) in
physical units, plus a discrete intake command. Actions arrive normalized to [-1, 1] and
are scaled by the envelope, so a policy never has to know the caps.
"""

from __future__ import annotations

import numpy as np

from . import obs as obs_mod
from .dynamics import FLOAT
from .world import Sim2D

ACTION_DIM = 3


class Sim2DVecEnv:
    def __init__(self, worlds: int = 1024, robots: int = 1, *, horizon: int = 1000, **kwargs):
        self.sim = Sim2D(worlds=worlds, robots=robots, **kwargs)
        self.horizon = int(horizon)
        self.t = np.zeros(worlds, np.int32)
        self._obs = np.empty((worlds, robots, obs_mod.DIM), FLOAT)
        # Gymnasium's final_observation contract: `step` returns the TERMINAL observation,
        # and the post-reset one is parked here for the next rollout to start from. Value
        # bootstrapping reads the terminal state; returning the reset state instead
        # silently trains the critic on a discontinuity.
        self.reset_obs = np.empty_like(self._obs)

    @property
    def num_worlds(self) -> int:
        return self.sim.w

    def reset(self, seed: int | None = None) -> np.ndarray:
        self.sim.reset(seed)
        self.t[...] = 0
        return obs_mod.observe(self.sim, self._obs)

    def step(
        self, action: np.ndarray, intake_cmd: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        p = self.sim.p
        a = np.clip(np.asarray(action, FLOAT), -1.0, 1.0)
        cmd = np.empty_like(a)
        cmd[..., :2] = a[..., :2] * p.max_vel
        cmd[..., 2] = a[..., 2] * p.max_omega
        self.sim.step(cmd, intake_cmd)
        self.t += 1
        done = self.t >= self.horizon
        terminal = obs_mod.observe(self.sim, self._obs)
        contact = self.sim.state.contact.copy()
        if done.any():
            self.sim.reset_worlds(done)
            self.t[done] = 0
            obs_mod.observe(self.sim, self.reset_obs)
        return terminal, contact, done
