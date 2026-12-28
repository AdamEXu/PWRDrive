"""Configuration of the multi-robot arena: who is on the field, what they are paid for, and what
training may not see.

**Held out.** Final numbers for anything trained in the arena come from the "held_out_v2" seeds
and include the `HELD_OUT_BEHAVIOURS`. Training, tuning and checkpoint selection must use neither.
`ArenaEnv` enforces both: those behaviours are refused on the "train" and "validation" splits, and
every use of the seeds is written to a ledger (`config.LEDGER`).

**Rules.** Contact follows the 2025 FRC Game Manual V11, the game this field belongs to. The 2026
manual (TU22) repeats the pin rule as G418, p. 72.

- G425, p. 71: "A ROBOT may not PIN an opponent's ROBOT for more than 3 seconds. A ROBOT is
  PINNING if it is preventing the movement of an opponent ROBOT by contact, either direct or
  transitive (such as against a FIELD element)." The count ends once the robots are 6 ft apart, or
  either has moved 6 ft from where the pin began, for more than 3 seconds, or when the pinning
  robot gets pinned; it pauses while one of the first two holds. "A team's desired direction of
  travel is not a consideration." A MINOR FOUL, then a MAJOR FOUL for every further 3 seconds.
- G423, p. 70: a robot may not damage an opponent; high-speed ramming is an example only when it
  causes damage. Bumper contact as such is legal at any speed, so impact speed is priced, not
  forbidden.
- G417, p. 69: the banned field interactions are grabbing, grasping, attaching, entangling and
  suspending. Touching a structure with a bumper is not among them.
- G427 protects a robot inside its own reef or barge zone from any contact. Targets here are
  anywhere, so a simpler rule of ours stands in for it. Without one, a defender that sits on the
  target wins every episode and is never called for a pin. While a driver is within `camp_reach`
  of its target, opposing defenders may be within `camp_gap` of the target pose for 3 seconds in
  all; whoever is there then draws a foul, and again every further 3 seconds. The count ends
  once the place has been clear for 3 seconds.
- Not modelled: G426 (two robots closing off part of the field).
"""

from __future__ import annotations

from collections import namedtuple
from dataclasses import dataclass, field, fields
from enum import IntEnum
from pathlib import Path

import numpy as np

from pwrdrive.config.models import DomainRandomization
from pwrdrive.learned_driving.bumper_tick import bumper_record

from .config import MAX_OTHERS, TICK, EnvConfig, Pair, Randomization
from .field import _RP, DEFAULT_FIELD, OUR_HALF, REPO_ROOT
from .human_config import NO_HUMANS, HumanArrays, game, human_arrays
from .sweeps import Sweeps

MAX_ROBOTS = MAX_OTHERS + 1
MAX_BRAINS = 16
CMD_QUEUE = 16  # commands in flight; a live stick sends one every tick
BRAIN_ROLES = ("primary", "driver", "defender")
_DR = DomainRandomization()


class Lineup(IntEnum):
    """What surrounds the primary robot. The first six are version 1's scenarios, replayed with
    arena physics; they share its numbers and so its validation seeds."""

    EMPTY = 0
    PARKED = 1
    WANDER = 2
    CROSSING = 3
    BLOCKING = 4
    MIXED = 5
    DEFENDED = 6  # 1-2 scripted defenders that make contact, 0-2 robots of traffic
    DUEL = 7  # one defender driven by a brain
    MATCH = 8  # three against three: drivers and defenders, brains and scripts
    UNSEEN = 9  # DEFENDED with the held-out behaviours


class Role(IntEnum):
    DRIVER = 0
    DEFENDER = 1


class Behaviour(IntEnum):
    BRAIN = 0  # actions come from the caller
    PARKED = 1
    WANDERER = 2
    CROSSER = 3
    BLOCKER = 4  # stands in the way and gives ground before touching, as in version 1
    WALL = 5  # stands in the way and does not give ground
    RAMMER = 6  # drives at where its mark is about to be, flat out
    PUSHER = 7  # gets on the target side of its mark and pushes it back
    # Held out from training from here on.
    GOALKEEPER = 8  # waits beside its mark's target and steps out to meet it
    HIT_AND_RUN = 9  # charges, backs off, charges again
    SWEEPER = 10  # runs back and forth across its mark's path
    HUMAN = 11  # drives like a person in a match: `human_kernel`


TRAFFIC = (Behaviour.PARKED, Behaviour.WANDERER, Behaviour.CROSSER)
TRAINING_DEFENDERS = (Behaviour.BLOCKER, Behaviour.WALL, Behaviour.RAMMER, Behaviour.PUSHER)
HELD_OUT_BEHAVIOURS = (Behaviour.GOALKEEPER, Behaviour.HIT_AND_RUN, Behaviour.SWEEPER)
HELD_OUT_SPLITS = (
    "held_out_v2", "held_out_v3", "held_out_v4", "held_out_v5", "held_out_v6", "sandbox",
)  # fmt: skip
# Not a `Lineup`: evaluations and training loop over those, and this one needs a game file.
HUMAN_MATCH = len(Lineup)  # three against three, everyone but the primary a human-like robot


class Bump(IntEnum):
    """Whom a robot ran into, when it was the one that brought most of the approach speed."""

    STILL = 0  # it had been standing there
    TEAMMATE = 1
    OPPONENT = 2  # with business of its own
    DEFENDER = 3  # it was defending the robot that ran into it


@dataclass(frozen=True, slots=True)
class ArenaRandomization(Randomization):
    """Drawn for every robot separately. Delay is fixed for an episode; on top of it each
    command is late by its own whole number of ticks, up to the robot's jitter."""

    command_delay: tuple[int, int] = (1, 10)  # 20-200 ms
    command_jitter: tuple[int, int] = (0, 3)  # up to 60 ms more
    bumper_friction: Pair = (0.2, 0.6)  # no measurement behind it; a draw below 0 is 0
    # Of `ArenaConfig.physics` "mujoco" only, the MuJoCo simulator's own ranges.
    drive_efficiency: Pair = _DR.drive_efficiency
    module_spread: Pair = (0.0, _DR.drive_efficiency_module_spread)
    battery_v_oc: Pair = _DR.battery_v_oc
    battery_r_pack: Pair = _DR.battery_r_pack
    module_angle_deg: Pair = (0.0, _DR.module_angle_deg)
    # Of `ArenaConfig.pose_error` only; `pose_error` says what MEASURED and ASSUMED mean.
    pose_lag: Pair = (1.0, 4.0)  # ticks; MEASURED: 4 in the three August logs, 1 in October's
    pose_scale: Pair = _DR.obs_pose_scale  # of travelled distance; MEASURED
    pose_slip: Pair = (0.0, 0.03)  # m after 1 m, growing with its root; ASSUMED
    pose_bump_slip: Pair = (2.0, 6.0)  # times that on a bump; ASSUMED
    pose_hit: Pair = (0.0, 0.05)  # m per m/s that a hit changes the speed by; ASSUMED
    pose_gyro_bias: Pair = (0.0, _DR.obs_gyro_bias)  # rad/s, either way; MEASURED
    pose_vision_lag: Pair = (2.0, 8.0)  # ticks from picture to correction; ASSUMED
    pose_vision_period: Pair = (1.0, 4.0)  # ticks between corrections; ASSUMED
    pose_vision_sigma: Pair = (0.005, 0.2)  # m at no distance, standing; SIZED
    pose_vision_distance: Pair = (0.02, 0.15)  # more of it, per m^2 of tag distance; ASSUMED
    pose_vision_speed: Pair = (0.0, 0.6)  # more of it, per m/s; ASSUMED
    pose_vision_yaw: Pair = (0.01, 0.06)  # rad, grows alike; ASSUMED
    pose_vision_bias: Pair = (0.0, 0.1)  # m, constant while the same tag is nearest; SIZED
    pose_vision_wild: Pair = (0.0, 0.04)  # share of corrections ten times as wrong; SIZED
    pose_blind: Pair = (0.0, 0.15)  # per second, losing every tag with some in reach; ASSUMED
    pose_blind_s: Pair = (0.2, 2.0)  # s; ASSUMED
    pose_vel_noise: Pair = _DR.obs_vel_noise  # m/s; MEASURED
    pose_gyro_noise: Pair = _DR.obs_gyro_noise  # rad/s; MEASURED
    pose_start: Pair = (0.0, 0.05)  # m, and half as many rad; ASSUMED

    @classmethod
    def nominal(cls) -> ArenaRandomization:
        base = Randomization.nominal()
        return cls(
            **{f.name: getattr(base, f.name) for f in fields(Randomization)},
            command_jitter=(0, 0),
            bumper_friction=(0.4, 0.4),
            drive_efficiency=(_RP.drive_efficiency,) * 2,
            module_spread=(0.0, 0.0),
            battery_v_oc=(_RP.battery_v_oc,) * 2,
            battery_r_pack=(_RP.battery_r_pack,) * 2,
            module_angle_deg=(0.0, 0.0),
        )


@dataclass(frozen=True, slots=True)
class ArenaReward:
    """Per decision unless noted.

    An impact at closing speed v costs `hit * max(v - free_speed, 0)**2`, split by who was
    driving into whom; the robot that was hit still pays `victim_share` of it, so dodging is
    worth something. With the defaults 0.5 m/s costs 0.03, 1 m/s 0.28 and 4 m/s 7.

    Three relations must survive retuning. Waiting out the clock costs a driver less than a
    crash. A defender's foul costs more than three seconds of delay are worth. Pinning a driver
    for a whole episode costs more in fouls than stopping it earns."""

    progress: float = 1.0  # per metre of path removed
    heading_progress: float = 0.5
    heading_fade: float = 2.0  # m
    time: float = -0.05
    proximity: float = -0.02  # at zero gap to another robot, fading linearly to 0
    proximity_range: float = 0.25  # m
    arrive: float = 10.0  # once
    arrive_left: float = 0.0  # once, on top, times the share of the time limit left
    timeout: float = -2.0  # once
    crash: float = -15.0  # once
    hit: float = 0.5  # per (m/s)^2
    structure_hit: float = 1.0  # per (m/s)^2
    free_speed: float = 0.25  # m/s; below it is leaning, not hitting
    victim_share: float = 0.25
    scrape: float = -0.05  # while touching a structure without having been pushed there
    foul: float = -7.0  # each, for pinning or for camping on a target
    # Running into a robot, once per touch and times the share of the approach speed that was its
    # own; nothing for the one that was run into. See `Bump`.
    bump_still: float = 0.0
    bump_team: float = 0.0
    bump_opponent: float = 0.0
    bump_defender: float = 0.0
    rub: float = 0.0  # per second of staying in touch after such a bump, but not with a defender
    rub_opponent: float = 1.0  # 0: staying in touch with an opponent is free too
    protected: float = 0.0  # on top, where the game's zones forbid touching that opponent
    # Turning away from the last command while it could still be followed to a stop, per decision:
    # switch * (change of the commanded velocity, as a share of top speed, beyond switch_dead)^2.
    switch: float = 0.0
    switch_dead: float = 0.15
    # Route seconds at the robot's own top speed: per second of route removed, on top of
    # `progress` per metre. Neither pays while the target has no route.
    progress_s: float = 0.0
    touch: float = 0.0  # each time it touches a structure without having been pushed there
    # Running into a teammate, judged along the line between the centres when the robot brought
    # at least half of the closing speed: team_hit per (m/s)^2 above free_speed, as `hit` is,
    # and partner_hard once a touch closes faster than `ArenaConfig.partner_hard_mps`.
    team_hit: float = 0.0
    partner_hard: float = 0.0
    # What the safety filter would step in for (`arena_kernel._filter_cost`): per m that a
    # command's path to a stop falls short of the room ahead, and per radian off square beyond
    # 5 degrees on or heading into a passage.
    margin: float = 0.0
    square: float = 0.0
    # Falling back along the route from the best it has made, per m beyond reverse_dead, once
    # until it is back at its best; not while it is being pushed.
    reverse: float = 0.0
    reverse_dead: float = 0.5  # m

    defend_progress: float = 1.0  # per metre the mark's path grows
    defend_time: float = 0.05  # while the mark is still under way
    defend_arrive: float = -10.0  # once, when the mark arrives
    defend_hold: float = 4.0  # once, when the mark runs out of time
    defend_approach: float = 0.1  # per metre moved closer to the mark


@dataclass(frozen=True, slots=True)
class ArenaConfig:
    """Fields shared with `EnvConfig` mean the same and default to the same values.

    A touch of a structure does not end an episode; a crash does. Robots are now pushed into
    walls, which is what a pin usually is, and if that ended the episode a defender could win by
    nudging and no pin could ever be timed. The manual does not forbid the touch either. So the
    first contact is resolved like any other and priced by speed, scraping along costs extra, and
    the episode ends only when the robot drives in at `crash_speed` or more without another robot
    having touched it in the last `shove_window_s`.
    """

    field_path: str | Path = DEFAULT_FIELD
    # What moves the robots: "tracker", the measured acceleration limits on squares, or "mujoco",
    # `bumper_tick`: the MuJoCo simulator's drivetrain, contact and bumps on the outlines in the
    # table of real robots `robots` (None: `assets/robots/bumpers.toml`). Under "mujoco" the ranges
    # drive_tau, drive_gain, accel_a0, accel_droop and other_half_size mean nothing.
    physics: str = "tracker"
    robots: str | Path | None = None
    # Robots driven by a brain are told where their estimator puts them (`pose_error`), with the
    # pose_* ranges of `ArenaRandomization`, instead of where they are.
    pose_error: bool = False
    decision_ticks: int = 4
    timeout_s: float = 15.0
    arrive_pos: float = EnvConfig().arrive_pos
    arrive_yaw: float = EnvConfig().arrive_yaw
    arrive_speed: float = EnvConfig().arrive_speed
    arrive_omega: float = EnvConfig().arrive_omega
    max_omega: float = EnvConfig().max_omega
    module_offset: float = EnvConfig().module_offset
    target_clearance: float = 0.15
    min_travel: float = 2.0
    near_structure_targets: float = 0.5
    trench_targets: float = 0.0  # share of the primary's targets on a passage's lane
    other_half_size: Pair = EnvConfig().other_half_size
    other_speed: Pair = EnvConfig().other_speed  # m/s, traffic
    blocker_speed: Pair = EnvConfig().blocker_speed  # share of its mark's top speed
    blocker_lead: float = 1.6
    blocker_standoff: float = 1.45
    defender_speed: Pair = (0.7, 1.1)  # share of its mark's top speed, contact-making scripts
    lawful: float = 0.75  # share of scripted defenders that back off before a pin is called
    defender_knows_goal: float = 0.0  # share of brain defenders told their mark's target
    crash_speed: float = 1.0  # m/s into the surface
    shove_window_s: float = 0.5
    hard_hit_speed: float = 2.0  # m/s; only for the statistics
    partner_hard_mps: float = 1.0  # m/s of closing speed along the centres' line
    pin_limit_s: float = 3.0
    pin_distance: float = 6 * 0.3048  # m
    pin_clear_s: float = 3.0
    pin_recognise_s: float = 0.3  # trapped this long before a count starts, then backdated
    camp_gap: float = 0.5  # m, bumper to the driver's outline at its target
    camp_reach: float = 2.5  # m, driver to target; farther out nobody is being kept off it
    detour_hint: bool = True
    randomization: ArenaRandomization = field(default_factory=ArenaRandomization)
    reward: ArenaReward = field(default_factory=ArenaReward)
    # Sampling weight of each Lineup when the caller does not name one.
    lineup_weights: tuple[float, ...] = (0.04, 0.10, 0.08, 0.08, 0.05, 0.10, 0.20, 0.20, 0.15, 0.0)
    # Sampling weights of the scripted defenders, in TRAINING_DEFENDERS order.
    defender_weights: tuple[float, ...] = (0.1, 0.35, 0.25, 0.3)
    # Human-like robots: the game file they play by (`human_config.game`), which has to be about
    # the field in `field_path`, and the share of worlds that are a `HUMAN_MATCH`.
    human_game: str | Path | None = None
    human_share: float = 0.0
    human_level: int = -1  # skill of the robots in a `HUMAN_MATCH`: 0-2, or -1 to draw each
    human_parked: float = 0.0  # share of them that stand parked, as if broken down
    human_defended: float = 0.0  # share of those worlds that begin with one defending the primary
    # The primary's routing on the field (`field.load_field`): whether it can cross bumps and at
    # what speed, as `RobotParams` says of our robot; whether it uses the lanes through passages
    # its footprint fits; whether the field's zones exist at all.
    bump_crossable: bool = _RP.bump_crossable
    bump_max_mps: float = _RP.bump_max_mps
    passages: bool = True
    field_zones: bool = True
    moving_start: float = 0.0  # share of worlds whose primary is handed over while under way
    near_start: float = 0.0  # share of worlds whose primary is handed over under way 0.5-2 m
    # from its target
    lane_loiter: float = 0.0  # share of worlds whose primary's route runs through a passage in
    # which, or at whose mouth, another robot then stands for a while or for good
    lane_price: bool = False  # progress along the route with a held passage priced in
    # (`arena_kernel.write_route`) instead of the open one
    sweeps: Sweeps = field(default_factory=Sweeps)  # moving goals for the primary
    # The learner is not told what no real robot knows of itself: its launch acceleration reads as
    # the measured nominal one, and its touches of structures and robots as none.
    sensed_only: bool = False

    @property
    def decision_dt(self) -> float:
        return TICK * self.decision_ticks

    @property
    def field_options(self) -> dict:
        return {
            "half": OUR_HALF if self.passages else None,
            "bump_mps": self.bump_max_mps if self.bump_crossable else 0.0,
            "zones": self.field_zones,
        }


ARENA_RAND = tuple(f.name for f in fields(ArenaRandomization))


_SHARED = tuple(
    f.name
    for f in fields(ArenaConfig)
    if f.name
    not in (
        "field_path", "timeout_s", "randomization", "reward", "lineup_weights", "defender_weights",
        "human_game", "physics", "robots", "pose_error", "bump_crossable", "bump_max_mps", "passages", "field_zones",
        "sweeps", "sensed_only",
    )
)  # fmt: skip
_CDFS = ("lineup_cdf", "defender_cdf", "primary_cdf", "driver_cdf", "defender_brain_cdf")

# `ArenaConfig` flattened for numba, which does not take nested tuples into a parallel loop:
# the scalar fields, rewards as r_<name>, cumulative sampling weights and `rand`, (lo, hi) rows
# in ARENA_RAND order.
ArenaKernelConfig = namedtuple(
    "ArenaKernelConfig",
    (
        *_SHARED,
        "timeout_ticks",
        *(f"r_{f.name}" for f in fields(ArenaReward)),
        *_CDFS,
        "rand",
        "bumpers",
        *(f"human_{name}" for name in HumanArrays._fields),
    ),
)


def _cdf(weights, size: int, name: str) -> np.ndarray:
    w = np.zeros(size)
    given = np.asarray(weights, float)
    if given.ndim != 1 or len(given) > size or np.any(given < 0) or given.sum() <= 0:
        raise ValueError(f"{name} needs up to {size} non-negative weights, not all zero")
    w[: len(given)] = given
    cdf = np.cumsum(w / w.sum())
    cdf[np.flatnonzero(w)[-1] :] = 1.0
    return cdf


def arena_kernel_config(
    cfg: ArenaConfig, brains: dict[str, tuple[float, ...]], humans: HumanArrays | None = None,
    *, detected: bool = False,
):  # fmt: skip
    if cfg.decision_ticks < 1:
        raise ValueError("decision_ticks must be at least 1")
    if len(cfg.lineup_weights) != len(Lineup):
        raise ValueError("lineup_weights needs one weight per Lineup")
    rand = np.array([getattr(cfg.randomization, n) for n in ARENA_RAND], float)
    if np.any(rand[:, 0] > rand[:, 1]):
        raise ValueError("randomization ranges must be (low, high)")
    worst = cfg.randomization.command_delay[1] + cfg.randomization.command_jitter[1]
    if worst > CMD_QUEUE - 2:
        raise ValueError(f"delay plus jitter must be at most {CMD_QUEUE - 2} ticks")
    values = {"timeout_ticks": int(round(cfg.timeout_s / TICK)), "rand": rand}
    for name in _SHARED:
        v = getattr(cfg, name)
        if isinstance(v, tuple):
            v = np.asarray(v, float)
        values[name] = v if isinstance(v, (bool, int, np.ndarray)) else float(v)
    for f in fields(ArenaReward):
        values[f"r_{f.name}"] = float(getattr(cfg.reward, f.name))
    weights = (cfg.lineup_weights, cfg.defender_weights, *(brains[k] for k in BRAIN_ROLES))
    sizes = (len(Lineup), len(TRAINING_DEFENDERS), MAX_BRAINS, MAX_BRAINS, MAX_BRAINS)
    for name, w, size in zip(_CDFS, weights, sizes, strict=True):
        values[name] = _cdf(w, size, name)
    if humans is None and cfg.human_game is not None:
        g = game(cfg.human_game)
        if g.field_path != Path(cfg.field_path).resolve():
            raise ValueError(f"{cfg.human_game} is played on {g.field_path}, not {cfg.field_path}")
        humans = human_arrays(g)
    elif humans is None:
        if cfg.human_share > 0:
            raise ValueError("human_share needs a human_game")
        humans = NO_HUMANS
    if cfg.physics not in ("tracker", "mujoco"):
        raise ValueError(f"physics must be 'tracker' or 'mujoco', not {cfg.physics!r}")
    values["bumpers"] = bumper_record(
        cfg.physics == "mujoco", detected, None if cfg.robots is None else str(cfg.robots),
        str(cfg.field_path) if cfg.pose_error else None, cfg.sensed_only, cfg.sweeps,
        field=str(cfg.field_path),
    )
    values |= {f"human_{name}": value for name, value in humans._asdict().items()}
    return ArenaKernelConfig(**values)


ARENA_RUNS = REPO_ROOT / "runs" / "learned_driving" / "v2" / "train"
DRIVER_LINEUPS = [k for k in Lineup if k != Lineup.UNSEEN]
