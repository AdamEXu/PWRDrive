"""Learned tap-to-drive: a batched kinematic environment, a hand-written baseline and an
evaluation harness. See `env.DriveEnv` for the interface.

Version 2 trains in `arena.ArenaEnv`, where robots push each other and any of them can be driven
by a policy. `arena_config` states the rules it follows and which seeds and opponent behaviours
training must never use. Version 1's environment, checkpoint and scenarios stay as they were."""

from .config import EnvConfig, Randomization, RewardConfig, Scenario, seeds_for
from .env import DriveEnv

__all__ = ["DriveEnv", "EnvConfig", "Randomization", "RewardConfig", "Scenario", "seeds_for"]
