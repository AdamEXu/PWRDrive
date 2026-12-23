"""`ArenaEnv`: many worlds of up to six robots, any of which may be driven by a policy.

    env = ArenaEnv(512)
    env.set_brains(defender=(0.5, 0.25, 0.25))   # the learner, then pool members 1 and 2
    pool = OpponentPool(env.spec, [member_1, member_2])
    obs = env.reset(seed=0)
    while training:
        actions = learner(obs)                    # any value where env.brain != 0
        pool.act(obs, env.brain, actions)         # fills in the rest
        obs, reward, terminated, truncated, info = env.step(actions)

Arrays are (worlds, MAX_ROBOTS, ...). `env.brain` says who drives a robot: 0 the learner, k >= 1
pool member k, -1 a script or an empty slot. `env.role` is its `Role`. Both change when a world
restarts. Slot 0 is the primary robot and always a driver; the world ends with its task. Another
driver that finishes is `terminated` and gets a new target in the same world. When the world ends
under a robot whose own task is still open it is `truncated`: bootstrap from `info["final_obs"]`
and `info["final_privileged"]`, since `privileged()` already describes the next world.

See `arena_config` for the rules, the rewards and what training must not touch.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Protocol

import numpy as np

from pwrdrive.sim2d.outlines import Detections, Outlines, outlines
from pwrdrive.sim2d.robots import load_robots

from . import arena_kernel as ak
from . import kernel
from .arena_config import (
    HELD_OUT_BEHAVIOURS,
    HELD_OUT_SPLITS,
    MAX_ROBOTS,
    ArenaConfig,
    Lineup,
    arena_kernel_config,
)
from .config import SEED_RANGES, open_seeds
from .env import DEFAULT_THREADS, DriveEnv, EnvSpec, thread_limit
from .field import load_field
from .human_config import HumanArrays


class ArenaEnv:
    def __init__(
        self,
        num_worlds: int,
        config: ArenaConfig | None = None,
        *,
        split: str = "train",
        autoreset: bool | None = None,
        threads: int = DEFAULT_THREADS,
        detector: Callable[[Outlines], Detections] | None = None,
        fuel: Callable[[ArenaEnv], np.ndarray] | None = None,
    ):
        """`detector` is where the bumper-recognition model goes: what it reports is what drivers
        see of each other. None: the true state with `ArenaRandomization`'s noise and dropouts.

        `fuel` is where the ground heatmap of balls goes: called after every reset and step, its
        (worlds, MAX_ROBOTS, ...) array becomes `env.fuel`. The arena has no balls, so there is no
        truth to replace, and no observation of it: without `fuel`, `env.fuel` is None."""
        if split not in SEED_RANGES:
            raise ValueError(f"split must be one of {tuple(SEED_RANGES)}")
        if split == "held_out":
            raise ValueError("version 1 was reported on 'held_out'; use 'held_out_v2'")
        self.autoreset = split == "train" if autoreset is None else bool(autoreset)
        if self.autoreset and split != "train":
            raise ValueError("autoreset draws training seeds; use it only with split='train'")
        self.config = config or ArenaConfig()
        self.split = split
        if self.config.lineup_weights[Lineup.UNSEEN] > 0 and split not in HELD_OUT_SPLITS:
            raise ValueError(f"{split!r} must not contain {[b.name for b in HELD_OUT_BEHAVIOURS]}")
        if detector is not None and self.config.physics != "mujoco":
            raise ValueError("a detector needs real outlines: ArenaConfig(physics='mujoco')")
        self.detector = detector
        self._see_fuel, self.fuel = fuel, None
        self.robots = load_robots(*([self.config.robots] if self.config.robots else []))
        self.num_worlds = n = int(num_worlds)
        self.threads = int(threads)
        self.field = load_field(self.config.field_path, **self.config.field_options)
        self.spec = EnvSpec(
            self.field, self.config.decision_dt, self.config.max_omega, ak.ARENA_OBS_SIZE
        )
        self._brains = {"primary": (1.0,), "driver": (1.0,), "defender": (1.0,)}
        self._humans: HumanArrays | None = None
        self._k = self._kernel_config()
        self.state = np.zeros(n, ak.WORLD)
        self._ended = np.zeros(n, ak.EPISODE)
        self._obs = np.zeros((n, MAX_ROBOTS, ak.ARENA_OBS_SIZE), np.float32)
        self._final_obs = np.zeros_like(self._obs) if self.autoreset else self._obs
        self._priv = np.zeros((n, MAX_ROBOTS, ak.PRIV_SIZE), np.float32)
        self._final_priv = np.zeros_like(self._priv)
        self._reward = np.zeros((n, MAX_ROBOTS), np.float32)
        self._terminated = np.zeros((n, MAX_ROBOTS), bool)
        self._truncated = np.zeros((n, MAX_ROBOTS), bool)
        self._ready = False

    def _kernel_config(self):
        return arena_kernel_config(
            self.config, self._brains, self._humans, detected=self.detector is not None
        )

    @property
    def brain(self) -> np.ndarray:
        return self.state["brain"]

    @property
    def role(self) -> np.ndarray:
        return self.state["role"]

    def set_brains(
        self,
        *,
        primary: Sequence[float] | None = None,
        driver: Sequence[float] | None = None,
        defender: Sequence[float] | None = None,
    ) -> None:
        """How often each brain drives the primary, other drivers and defenders, as sampling
        weights indexed by brain. Applies to worlds started from now on."""
        for name, w in (("primary", primary), ("driver", driver), ("defender", defender)):
            if w is not None:
                self._brains[name] = tuple(float(v) for v in w)
        self._k = self._kernel_config()

    def set_humans(self, humans: HumanArrays) -> None:
        """Other human-like robots than the game file describes, such as `human_population`'s. What
        is drawn per robot applies from its next world on, the rest at once."""
        self._humans = humans
        self._k = self._kernel_config()

    def outlines(self) -> Outlines:
        """The bumpers of every robot as they stand, for a detector or a drawing."""
        s = self.state
        pose, velocity = (np.stack([s[k] for k in names], -1) for names in (
            ("x", "y", "yaw"), ("vx", "vy", "w"),
        ))  # fmt: skip
        return outlines(self.robots, s["b_kind"][:, 0], pose, velocity, s["n"])

    def _look_for_fuel(self) -> None:
        if self._see_fuel is not None:
            self.fuel = np.asarray(self._see_fuel(self))
            if self.fuel.shape[:2] != (self.num_worlds, MAX_ROBOTS):
                raise ValueError("fuel must be (worlds, MAX_ROBOTS, ...)")

    def _detect(self, mask: np.ndarray, first: bool) -> None:
        d = self.detector(self.outlines())
        ak.detected_batch(
            self.state, self.field.arrays, self._k, mask, first,
            *(np.ascontiguousarray(a, float) for a in (d.pose, d.velocity)),
            np.ascontiguousarray(d.valid, bool), self._obs,
        )  # fmt: skip

    def reset(
        self,
        seed: int | None = None,
        *,
        seeds: np.ndarray | None = None,
        lineups: np.ndarray | Lineup | None = None,
    ) -> np.ndarray:
        """Start every world. `seed` picks a training stream, `seeds` (N,) exact episodes;
        `lineups` fixes the line-up of these first episodes."""
        n = self.num_worlds
        lo, hi = SEED_RANGES[self.split]
        if seeds is None:
            if self.split != "train":
                raise ValueError("evaluation splits need explicit seeds; see seeds_for")
            base = int(np.random.SeedSequence(0 if seed is None else seed).generate_state(1)[0])
            seeds = lo + (base + np.arange(n, dtype=np.uint64)) % (hi - lo)
        seeds = np.array(np.broadcast_to(seeds, (n,)), np.uint64)
        open_seeds(self.split, seeds)
        kinds = np.array(np.broadcast_to(-1 if lineups is None else lineups, (n,)), np.int64)
        if kinds.max() >= len(Lineup) + (self.config.human_game is not None):
            raise ValueError("unknown line-up")
        if (kinds == Lineup.UNSEEN).any() and self.split not in HELD_OUT_SPLITS:
            raise ValueError(f"held-out behaviours are not available on split {self.split!r}")
        with thread_limit(self.threads):
            ak.reset_batch(self.state, self.field.arrays, self._k, seeds, kinds, self._obs)
            if self.detector is not None:
                self._detect(np.ones(n, bool), True)
        self._ready = True
        self._look_for_fuel()
        return self._obs

    def step(
        self, actions: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]:
        """Advance one decision. `actions` is (worlds, MAX_ROBOTS, 3) in [-1, 1], as in
        `DriveEnv`; rows of scripted robots are ignored.

        `info` holds `done` (worlds,), `final_obs`, `final_privileged` (autoreset only) and
        `episodes`, the EPISODE records of the worlds that ended. The returned arrays are buffers
        the next step overwrites."""
        if not self._ready:
            raise RuntimeError("call reset() before step()")
        a = np.ascontiguousarray(actions, np.float32)
        if a.shape != (self.num_worlds, MAX_ROBOTS, 3):
            raise ValueError(f"actions must be ({self.num_worlds}, {MAX_ROBOTS}, 3)")
        if not np.isfinite(a).all():
            raise ValueError("actions must be finite")
        F = self.field.arrays
        live = self.state["outcome"] == 0
        with thread_limit(self.threads):
            ak.step_batch(
                self.state, F, self._k, a, self._obs, self._reward, self._terminated,
                self._truncated,
            )  # fmt: skip
            if self.detector is not None:
                self._detect(live, False)
            done = self.state["outcome"] != 0
            if self.autoreset:
                if done.any():
                    lo, hi = SEED_RANGES["train"]
                    ak.autoreset_batch(
                        self.state, F, self._k, self._obs, self._final_obs, self._final_priv,
                        self._ended, hi - lo,
                    )  # fmt: skip
                    if self.detector is not None:
                        self._detect(done, True)
            else:
                ak.record_batch(self.state, done, self._ended)
        self._look_for_fuel()
        info = {"done": done, "final_obs": self._final_obs, "episodes": self._ended[done]}
        if self.autoreset:
            info["final_privileged"] = self._final_priv
        return self._obs, self._reward, self._terminated, self._truncated, info

    def privileged(self) -> np.ndarray:
        """(worlds, MAX_ROBOTS, PRIV_SIZE) of hidden truth for a critic: never for a policy."""
        with thread_limit(self.threads):
            ak.privileged_batch(self.state, self.field.arrays, self._k, self._priv)
        return self._priv

    def records(self) -> np.ndarray:
        """EPISODE records of all worlds as they stand."""
        with thread_limit(self.threads):
            ak.record_batch(self.state, np.ones(self.num_worlds, bool), self._ended)
        return self._ended.copy()


class Controller(Protocol):
    def act(self, obs: np.ndarray, active: np.ndarray) -> np.ndarray: ...


class OpponentPool:
    """Frozen controllers that drive brains 1, 2, ... Each is a factory taking an `EnvSpec`, as
    for `evaluate`; version 1's `LearnedPolicy` and the baseline fit, because the observation
    starts with the one they know. Every (world, slot) keeps its own controller memory."""

    def __init__(self, spec: EnvSpec, factories: Sequence):
        self.members: list[Controller] = [make(spec) for make in factories]

    def act(self, obs: np.ndarray, brain: np.ndarray, actions: np.ndarray) -> np.ndarray:
        """Fill in `actions` wherever `brain` names a pool member."""
        n = len(obs)
        if brain.max(initial=0) > len(self.members):
            raise ValueError(f"brain {brain.max()} but only {len(self.members)} pool members")
        flat = obs.reshape(n * MAX_ROBOTS, -1)
        for k, member in enumerate(self.members, start=1):
            mine = (brain == k).reshape(-1)
            if mine.any():
                out = member.act(flat, mine)
                actions.reshape(-1, 3)[mine] = out[mine]
        return actions


class LegacyObserver:
    """Gives arena-trained policies their observation inside version 1's `DriveEnv`, so versions
    can be compared on version 1's own terms."""

    def __init__(self, env: DriveEnv, config: ArenaConfig | None = None):
        self.env = env
        n = env.num_envs
        self._k = arena_kernel_config(
            config or ArenaConfig(), {"primary": (1.0,), "driver": (1.0,), "defender": (1.0,)}
        )
        self._k = self._k._replace(timeout_ticks=env._k.timeout_ticks)
        self.mirror = np.zeros(n, ak.WORLD)
        self._obs = np.zeros((n, ak.ARENA_OBS_SIZE), np.float32)

    def __call__(self) -> np.ndarray:
        """Call once after the reset and once after every step."""
        with thread_limit(self.env.threads):
            _mirror(self.env.state, self.mirror, self.env.field.arrays, self._k, self._obs)
        return self._obs


@ak.nb.njit(parallel=True, cache=True, error_model="numpy")
def _mirror(S, M, F, K, obs):
    for q in ak.nb.prange(S.shape[0]):
        e, w = S[q], M[q]
        first = e.tick == 0
        if first:
            M[q] = ak._BLANK[0]
            w.touch[:] = ak.LONG_AGO
            w.stouch[:] = ak.LONG_AGO
            w.mark[:] = -1
            w.team[1:] = 1
        else:
            ak.remember(w, 0, w.vx[0], w.vy[0], w.w[0])
        w.n = e.n + 1
        w.tick = e.tick
        w.x[0], w.y[0], w.yaw[0] = e.x, e.y, e.yaw
        w.vx[0], w.vy[0], w.w[0] = e.vx, e.vy, e.w
        w.tx[0], w.ty[0], w.tyaw[0] = e.tx, e.ty, e.tyaw
        w.path[0], w.wx[0], w.wy[0] = e.path, e.wx, e.wy
        w.max_speed[0], w.plant[0, 2], w.half[0] = e.max_speed, e.a0, e.half
        w.prev[0] = e.prev
        w.table[0] = e.table
        for j in range(e.n):
            w.sx[0, j + 1], w.sy[0, j + 1] = e.sx[j], e.sy[j]
            w.svx[0, j + 1], w.svy[0, j + 1] = e.svx[j], e.svy[j]
            w.sage[0, j + 1] = e.sage[j]
            ak.update_track(w, 0, j + 1, kernel.TICK * K.decision_ticks, first)
        ak.write_agent(w, F, K, 0, obs[q])
