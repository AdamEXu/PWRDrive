"""Configuration, scenario types and the seed split.

Plant constants come from `pwrdrive.config.models.RobotParams` and the randomization ranges
from `DomainRandomization`; nothing here restates them.
"""

from __future__ import annotations

import json
import math
import sys
import time
from dataclasses import dataclass, field, fields, replace
from enum import IntEnum
from pathlib import Path
from typing import NamedTuple

import numpy as np

from pwrdrive.config.models import DomainRandomization, RobotParams

from .field import DEFAULT_FIELD, REPO_ROOT

_RP = RobotParams()
_DR = DomainRandomization()

Pair = tuple[float, float]


class Scenario(IntEnum):
    EMPTY = 0
    PARKED = 1
    WANDER = 2
    CROSSING = 3
    BLOCKING = 4
    MIXED = 5


class Outcome(IntEnum):
    RUNNING = 0
    ARRIVED = 1
    HIT_STRUCTURE = 2
    HIT_ROBOT = 3
    HIT_BOTH = 4
    TIMED_OUT = 5
    SWEPT = 6  # followed moving goals to their end


# Seeds are partitioned so a training environment cannot draw an evaluation episode.
# Tune on "validation"; "held_out" is for the number that gets reported. Version 1 was reported
# on "held_out", version 2 on "held_out_v2", version 3 on "held_out_v3", version 4 on
# "held_out_v4" and version 5 on "held_out_v5"; both environments log every use of the last four
# in LEDGER. "sandbox" is for
# tests of behaviours that training must not meet; never train, tune or report on it.
SEED_RANGES: dict[str, tuple[int, int]] = {
    "train": (0, 2**31),
    "validation": (2**31, 2**31 + 2**24),
    "held_out": (2**32, 2**32 + 2**24),
    "held_out_v2": (2**33, 2**33 + 2**24),
    "sandbox": (2**34, 2**34 + 2**24),
    "held_out_v3": (2**35, 2**35 + 2**24),
    "held_out_v4": (2**36, 2**36 + 2**24),
    "held_out_v5": (2**37, 2**37 + 2**24),
    "held_out_v6": (2**38, 2**38 + 2**24),
}
_SCENARIO_STRIDE = 2**20
LEDGER = REPO_ROOT / "runs" / "learned_driving" / "held_out_v2_uses.jsonl"
TRAIN_RUNS = REPO_ROOT / "runs" / "learned_driving" / "train"


def seeds_for(split: str, scenario: Scenario, count: int) -> np.ndarray:
    """The first `count` fixed seeds of a scenario's block in an evaluation split."""
    if split == "train" or split not in SEED_RANGES:
        raise ValueError("fixed evaluation seeds exist only for the evaluation splits")
    if count > _SCENARIO_STRIDE:
        raise ValueError(f"at most {_SCENARIO_STRIDE} episodes per scenario")
    start = SEED_RANGES[split][0] + int(scenario) * _SCENARIO_STRIDE
    return np.arange(start, start + count, dtype=np.uint64)


def open_seeds(split: str, seeds: np.ndarray) -> None:
    """Refuse seeds from outside the split, and log the use of the sealed block."""
    lo, hi = SEED_RANGES[split]
    s = np.asarray(seeds, np.uint64)
    if s.size and (int(s.min()) < lo or int(s.max()) >= hi):
        raise ValueError(f"seeds outside the {split!r} range [{lo}, {hi})")
    if split in ("held_out_v2", "held_out_v3", "held_out_v4", "held_out_v5", "held_out_v6"):
        LEDGER.parent.mkdir(parents=True, exist_ok=True)
        at = time.strftime("%Y-%m-%dT%H:%M:%S")
        entry = {"at": at, "split": split, "seeds": int(s.size), "argv": sys.argv}
        with LEDGER.open("a") as fh:
            fh.write(json.dumps(entry) + "\n")


@dataclass(frozen=True, slots=True)
class Randomization:
    """Per-episode uniform ranges. A (v, v) pair pins the value."""

    max_speed: Pair = (2.8, 4.2)  # m/s, RobotParams.max_vel +-20%
    half_size: Pair = (_RP.bumper_length / 2.0, _RP.bumper_length / 2.0)
    drive_tau: Pair = _DR.drive_tau
    drive_gain: Pair = _DR.drive_gain
    accel_a0: Pair = _DR.accel_a0
    accel_droop: Pair = _DR.accel_droop
    steer_k: Pair = _DR.steer_k
    wheel_cof: Pair = _DR.wheel_cof
    mass: Pair = _DR.mass
    moi: Pair = _DR.moi
    # Command transport delay in 20 ms ticks: the chassis latency plus the extra steer delay.
    command_delay: tuple[int, int] = (
        _DR.latency_ticks[0] + _DR.steer_delay_ticks[0],
        _DR.latency_ticks[1] + _DR.steer_delay_ticks[1],
    )
    # Observation of the other robots. No measurement backs these four; they are guesses
    # around what a camera tracker might deliver.
    other_pos_sigma: Pair = (0.0, 0.10)  # m per axis
    other_vel_sigma: Pair = (0.0, 0.30)  # m/s per axis
    dropout_start: Pair = (0.0, 0.10)  # probability per robot per decision
    dropout_seconds: Pair = (0.1, 0.8)  # length of one dropout, drawn per dropout

    @classmethod
    def nominal(cls) -> Randomization:
        """The shipped point estimates with perfect observation."""
        size = _RP.bumper_length / 2.0
        delay = _RP.command_latency_ticks + _RP.steer_delay_ticks
        names = [
            "drive_tau",
            "drive_gain",
            "accel_a0",
            "accel_droop",
            "steer_k",
            "wheel_cof",
            "mass",
            "moi",
        ]
        return cls(
            max_speed=(_RP.max_vel,) * 2,
            half_size=(size, size),
            command_delay=(delay, delay),
            other_pos_sigma=(0.0, 0.0),
            other_vel_sigma=(0.0, 0.0),
            dropout_start=(0.0, 0.0),
            **{n: (getattr(_RP, n),) * 2 for n in names},
        )


@dataclass(frozen=True, slots=True)
class RewardConfig:
    """Per decision unless noted. Progress is measured along the shortest path around the
    fixed structures, so driving straight at a reef earns nothing.

    Two relations must survive retuning. Waiting out the clock has to cost less than contact,
    |time| * steps + |timeout| < |collide|, or crashing is the best way out of a standoff.
    heading_progress * pi < progress * heading_fade, or approaching with the wrong heading
    costs more than it earns."""

    progress: float = 1.0  # per metre of path removed
    heading_progress: float = 0.5  # per radian of heading error removed, faded in near target
    heading_fade: float = 2.0  # m, distance scale of that fade
    time: float = -0.05
    proximity: float = -0.10  # at zero gap to another robot, fading linearly to 0
    proximity_range: float = 0.35  # m
    arrive: float = 10.0  # once
    collide: float = -15.0  # once
    timeout: float = -2.0  # once


@dataclass(frozen=True, slots=True)
class EnvConfig:
    field_path: str | Path = DEFAULT_FIELD
    decision_ticks: int = 4  # 50 Hz physics ticks per policy step, so 12.5 Hz
    timeout_s: float = 15.0
    arrive_pos: float = 0.10  # m
    arrive_yaw: float = math.radians(6.0)
    arrive_speed: float = 0.30  # m/s
    arrive_omega: float = 0.60  # rad/s
    max_omega: float = _RP.max_omega
    module_offset: float = _RP.module_offset  # m, |x| = |y| of each swerve module
    target_clearance: float = 0.15  # m, bumper to structure at the target pose
    min_travel: float = 2.0  # m, start to target
    near_structure_targets: float = 0.5  # share of targets placed square against a face
    other_half_size: Pair = (0.40, 0.4826)  # m; frames 120 in round plus bumpers
    other_speed: Pair = (1.0, 3.5)  # m/s
    blocker_speed: Pair = (0.5, 0.9)  # as a share of the robot under test's top speed
    blocker_lead: float = 1.6  # m ahead of the robot that a blocker tries to stand
    # m between centres that a blocker will not go below. Two default-size squares cannot touch
    # at this distance at any heading; below about 1.3 a blocker can cause contact itself.
    blocker_standoff: float = 1.45
    randomization: Randomization = field(default_factory=Randomization)
    reward: RewardConfig = field(default_factory=RewardConfig)
    # Sampling weight of each Scenario when the caller does not name one.
    scenario_weights: tuple[float, ...] = (0.10, 0.15, 0.20, 0.20, 0.15, 0.20)

    @property
    def decision_dt(self) -> float:
        return TICK * self.decision_ticks

    def nominal(self) -> EnvConfig:
        return replace(self, randomization=Randomization.nominal())


TICK = 0.02  # s, the 50 Hz robot loop
MAX_OTHERS = 5


class KernelConfig(NamedTuple):
    """`EnvConfig` flattened to scalars and arrays for numba."""

    decision_ticks: int
    timeout_ticks: int
    arrive_pos: float
    arrive_yaw: float
    arrive_speed: float
    arrive_omega: float
    max_omega: float
    module_offset: float
    target_clearance: float
    min_travel: float
    near_structure_targets: float
    other_half_lo: float
    other_half_hi: float
    other_speed_lo: float
    other_speed_hi: float
    blocker_speed_lo: float
    blocker_speed_hi: float
    blocker_lead: float
    blocker_standoff: float
    scenario_cdf: np.ndarray
    r_progress: float
    r_heading: float
    r_heading_fade: float
    r_time: float
    r_proximity: float
    r_proximity_range: float
    r_arrive: float
    r_collide: float
    r_timeout: float
    rand: np.ndarray  # (len(RAND_NAMES), 2) lo, hi


RAND_NAMES = tuple(f.name for f in fields(Randomization))


def kernel_config(cfg: EnvConfig) -> KernelConfig:
    if cfg.decision_ticks < 1:
        raise ValueError("decision_ticks must be at least 1")
    w = np.asarray(cfg.scenario_weights, float)
    if w.shape != (len(Scenario),) or np.any(w < 0) or w.sum() <= 0:
        raise ValueError("scenario_weights needs one non-negative weight per Scenario")
    r = cfg.reward
    rand = np.array([getattr(cfg.randomization, n) for n in RAND_NAMES], float)
    if np.any(rand[:, 0] > rand[:, 1]):
        raise ValueError("randomization ranges must be (low, high)")
    if rand[RAND_NAMES.index("command_delay"), 1] >= CMD_RING:
        raise ValueError(f"command_delay must be below {CMD_RING} ticks")
    return KernelConfig(
        int(cfg.decision_ticks),
        int(round(cfg.timeout_s / TICK)),
        float(cfg.arrive_pos),
        float(cfg.arrive_yaw),
        float(cfg.arrive_speed),
        float(cfg.arrive_omega),
        float(cfg.max_omega),
        float(cfg.module_offset),
        float(cfg.target_clearance),
        float(cfg.min_travel),
        float(cfg.near_structure_targets),
        *map(float, cfg.other_half_size),
        *map(float, cfg.other_speed),
        *map(float, cfg.blocker_speed),
        float(cfg.blocker_lead),
        float(cfg.blocker_standoff),
        np.cumsum(w / w.sum()),
        *(
            float(v)
            for v in (
                r.progress,
                r.heading_progress,
                r.heading_fade,
                r.time,
                r.proximity,
                r.proximity_range,
                r.arrive,
                r.collide,
                r.timeout,
            )
        ),
        rand,
    )


CMD_RING = 8
