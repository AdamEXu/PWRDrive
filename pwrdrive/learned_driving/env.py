"""`DriveEnv`: the batched tap-to-drive environment.

    env = DriveEnv(1024, split="train")
    obs = env.reset(seed=0)
    obs, reward, terminated, truncated, info = env.step(actions)

`actions` is (N, 3) in [-1, 1]: field-relative vx and vy as a fraction of the robot's own
speed cap (the pair is scaled back onto the unit disc) and turn rate as a fraction of
`max_omega`. The observation layout is the `OBS_*` constants in `kernel`.

The returned arrays are buffers the next `step` overwrites; copy what must outlive it.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np

from pwrdrive.jit_cache import nb

from . import kernel
from .config import SEED_RANGES, EnvConfig, Scenario, kernel_config, open_seeds
from .field import FieldMap, load_field

DEFAULT_THREADS = 6


@dataclass(frozen=True, slots=True)
class EnvSpec:
    """What a controller may know besides its observations: the field map, the decision
    period and the limits that scale its actions."""

    field: FieldMap
    decision_dt: float
    max_omega: float
    obs_size: int = kernel.OBS_SIZE
    action_size: int = 3


@contextmanager
def thread_limit(threads: int):
    before = nb.get_num_threads()
    nb.set_num_threads(max(1, min(int(threads), nb.config.NUMBA_NUM_THREADS)))
    try:
        yield
    finally:
        nb.set_num_threads(before)


class DriveEnv:
    def __init__(
        self,
        num_envs: int,
        config: EnvConfig | None = None,
        *,
        split: str = "train",
        autoreset: bool | None = None,
        threads: int = DEFAULT_THREADS,
    ):
        """`split` fixes which seeds are legal. Training environments restart themselves
        with fresh training seeds; evaluation environments freeze when an episode ends."""
        if split not in SEED_RANGES:
            raise ValueError(f"split must be one of {tuple(SEED_RANGES)}")
        self.autoreset = split == "train" if autoreset is None else bool(autoreset)
        if self.autoreset and split != "train":
            raise ValueError("autoreset draws training seeds; use it only with split='train'")
        self.num_envs = int(num_envs)
        self.config = config or EnvConfig()
        self.split = split
        self.threads = int(threads)
        self.field = load_field(self.config.field_path)
        self.spec = EnvSpec(self.field, self.config.decision_dt, self.config.max_omega)
        self._k = kernel_config(self.config)
        n = self.num_envs
        self.state = np.zeros(n, kernel.STATE)
        self._ended = np.zeros(n, kernel.STATE)
        self._obs = np.zeros((n, kernel.OBS_SIZE), np.float32)
        self._final_obs = np.zeros_like(self._obs)
        self._reward = np.zeros(n, np.float32)
        self._terminated = np.zeros(n, bool)
        self._truncated = np.zeros(n, bool)
        self._ready = False

    def reset(
        self,
        seed: int | None = None,
        *,
        seeds: np.ndarray | None = None,
        scenarios: np.ndarray | Scenario | None = None,
    ) -> np.ndarray:
        """Start every environment. Pass `seed` for a training stream or `seeds` (N,) to
        pick exact episodes; `scenarios` fixes the scenario type of these first episodes,
        while autoreset always draws from `EnvConfig.scenario_weights`."""
        n = self.num_envs
        lo, hi = SEED_RANGES[self.split]
        if seeds is None:
            if self.split != "train":
                raise ValueError("evaluation splits need explicit seeds; see seeds_for")
            base = int(np.random.SeedSequence(0 if seed is None else seed).generate_state(1)[0])
            seeds = lo + (base + np.arange(n, dtype=np.uint64)) % (hi - lo)
        seeds = np.array(np.broadcast_to(seeds, (n,)), np.uint64)
        open_seeds(self.split, seeds)
        kinds = np.array(np.broadcast_to(-1 if scenarios is None else scenarios, (n,)), np.int64)
        if kinds.max() >= len(Scenario):
            raise ValueError("unknown scenario")
        with thread_limit(self.threads):
            kernel.reset_batch(
                self.state, self.field.arrays, self._k, np.ones(n, bool), seeds, kinds, self._obs
            )
        self._ready = True
        return self._obs

    def step(
        self, actions: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]:
        """Advance one decision period.

        Every ending is `terminated`, the time limit included: the clock is observed and
        running out is penalized, so there is nothing to bootstrap. `truncated` is always
        False. `info` holds `done`, the `final_obs` of finished environments (with autoreset
        `obs` already belongs to the next episode) and `episodes`, the finished episodes'
        STATE records.
        """
        if not self._ready:
            raise RuntimeError("call reset() before step()")
        a = np.ascontiguousarray(actions, np.float32)
        if a.shape != (self.num_envs, 3):
            raise ValueError(f"actions must be ({self.num_envs}, 3), got {a.shape}")
        if not np.isfinite(a).all():
            raise ValueError("actions must be finite")
        F = self.field.arrays
        with thread_limit(self.threads):
            kernel.step_batch(self.state, F, self._k, a, self._obs, self._reward, self._terminated)
            done = self._terminated.copy()
            if self.autoreset:
                if done.any():
                    lo, hi = SEED_RANGES["train"]
                    kernel.autoreset_batch(
                        self.state, F, self._k, self._obs, self._final_obs, self._ended, hi - lo
                    )
                episodes, final_obs = self._ended[done], self._final_obs
            else:
                episodes, final_obs = self.state[done], self._obs
        info = {"done": done, "final_obs": final_obs, "episodes": episodes}
        return self._obs, self._reward, self._terminated, self._truncated, info
