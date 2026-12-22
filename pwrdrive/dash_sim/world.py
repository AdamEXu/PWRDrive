"""Our robot among five human-like robots, driven by a human-like driver or the learned driver.

One `step()` is one 50 Hz tick. `predict()` rolls a copy of the world forward with the learned
driver at the wheel, the other robots included, and returns where our robot would be.

With `shield` the learned driver's every command passes the safety filter
(`learned_driving.shield`), in FSD and in every prediction, so the plan shown is the one followed.
`intervention` says what the filter did at the last decision and `safety_gave_up` whether it
found nothing safe for long enough to hand the robot back. In AUTO the learned driver plays the
auto routine, without the filter.

FSD either plays on its own, to pickup and scoring spots in turn, or drives a trip to a target
(`trip_to`); near a trip's target a docking controller brings the robot to rest on it, and
`hold` stops it where it is. Every one of these goes through the filter too. While a robot
covers a trip's target ours waits beside it. `target_reason` says so, or, shown but not driven
as the strategist's stance is, what `learned_driving.targets` would make of own play's spot: give
it up for one of similar value when its quick route waits behind a robot in a trench, or for
another or the spot beside it when it has been covered for a second.
"""

from __future__ import annotations

import copy
import math
from collections import Counter
from dataclasses import dataclass, replace
from enum import StrEnum
from pathlib import Path

import numpy as np

from pwrdrive.learned_driving import arena_kernel as ak
from pwrdrive.learned_driving import targets as tg
from pwrdrive.learned_driving.arena_config import (
    HUMAN_MATCH,
    MAX_ROBOTS,
    ArenaConfig,
    arena_kernel_config,
)
from pwrdrive.learned_driving.arena_policy import ArenaPolicy
from pwrdrive.learned_driving.config import TICK
from pwrdrive.learned_driving.field import LANE_CLEARANCE, NAV_MAX, REPO_ROOT, load_field
from pwrdrive.learned_driving.geometry import (
    keepout_gap,
    njit,
    push_to_free,
    route,
    route_table,
    wrap,
)
from pwrdrive.learned_driving.human_config import KINDS, game
from pwrdrive.learned_driving.shield import (
    PARTNER_HARD_MPS,
    Intervention,
    Shield,
    config_for,
    fresh,
)

from . import kernel
from .contract import ENGAGE_CONTACT_S

DEFAULT_DRIVER = REPO_ROOT / "runs" / "learned_driving" / "v3" / "driver.npz"
GAMES = ("2026", "2025")
BRAINS = {"primary": (1.0,), "driver": (1.0,), "defender": (1.0,)}
SCORE, PICKUP = KINDS.index("score"), KINDS.index("pickup")
DWELL_S = 1.0
ENGAGE_S = ENGAGE_CONTACT_S
MIN_TRAVEL = 2.0
ACTIVE = np.ones(1, bool)
DOCK_M = 0.5  # m from a trip's target where docking takes over from the learned driver
DOCK_GAIN = 2.0  # 1/s
DOCK_MPS = 1.0
DOCK_TURN = 2.5  # 1/s
DOCK_REST_M = 0.02
CIRCLE_RADPS = 3.0
ADJUST_M = 0.5  # a target is moved at most this far to fit the robot
FIT_M = LANE_CLEARANCE  # m of bumper gap our robot needs where it stands
NO_ROUTE = 1e8  # route cost at and above which there is none
STAGE_M = (1.4, 1.8, 2.4)  # m from a covered target, nearest first, where our robot waits
STANDING_MPS = 1.0  # a robot slower than this on a target blocks it
LEFT_S = 0.1  # s off a structure that a robot resting on it has left it
# 2026 Game Manual G303 D-E: BUMPERS overlap the ROBOT STARTING LINE without touching a BUMP.
# The line is 2-in tape centred on the ALLIANCE ZONE edge (rebuilt_2026.toml, blue x 4.0033)
# whose far edge is flush with the HUB and TRENCH faces. Only the BUMP lanes are used, our
# front bumper on the tape's near edge: 8 cm from the BUMP, which our robot cannot cross, keeps
# it outside the safety filter's margin at rest. In front of the HUB it would sit inside it,
# and from a TRENCH opening version 3's first plans are mostly corrected.
# Blue poses; red is the point mirror through the centre.
STARTING_LINE_X = 4.0033
FRONT_X = STARTING_LINE_X - 0.0254
STARTING_YS = (2.31, 2.51, 2.71, 5.36, 5.56, 5.76)
STARTING_GAMES = ("2026",)
# 2026: `python -m pwrdrive.learned_driving.route_eval --episodes 2000`, bumps closed to our
# robot, sensing as in training. 2025: `python -m pwrdrive.dash_sim.measure --episodes 2000`,
# version 3 then the planner ("baseline"), sensing as in this simulator, and
# `python -m pwrdrive.learned_driving.shield_eval --episodes 2000`, sensing as in training.
MEASURED = {
    "2026": "version 3 crashed on 52.8% of 2000 trips among human-like robots with bumps closed "
    "to it; behind the safety filter 2.0%, arriving on 89.5%",
    "2025": "version 3 crashed on 0.9% of 2000 trips among human-like robots (planner 3.8%); "
    "behind the safety filter 0.0%, arriving on 99.1%",
}


N_SPOTS = 6


@njit
def _choose(S, F, D, T, cand, n, waits, cost):
    return tg.choose(F, D, T, S[0], cand, n, waits, cost)


@njit
def _instead(S, F, D, T, cand, n, waits, cost):
    return tg.instead(F, D, T, S[0], cand, n, waits, cost)


@njit
def _covered_long(S, T, st, t, x, y):
    return tg.cover_timer(T, st, t, S[0], x, y)


@njit
def _spots(S, F, T, places, kind, team, mirrored, rng, cand, n, travel):
    return tg.spots(F, T, places, kind, False, team, mirrored, S[0], rng, cand, n, travel)


class Mode(StrEnum):
    PARKED = "PARKED"
    HUMAN = "HUMAN"
    FSD = "FSD"
    AUTO = "AUTO"


DRIVEN = (Mode.FSD, Mode.AUTO)  # the learned driver has robot 0


class Verdict:
    ARRIVED, CRASHED, TIMED_OUT = 1, 2, 5
    NAMES = {1: "arrived", 2: "crashed", 5: "timed_out"}


@dataclass(frozen=True, slots=True)
class Event:
    kind: str
    mode: Mode
    t: float
    x: float
    y: float
    speed: float


@dataclass(frozen=True, slots=True)
class Contact:
    """The first contact a plan predicts: `kind` 1 structure, 2 likely foul, 3 hard partner hit,
    as `contract.Contact`; `robot` the world index of the robot hit, 0 for a structure."""

    kind: int
    t: float
    x: float
    y: float
    robot: int


@dataclass(frozen=True, slots=True)
class Plan:
    """How the learned driver drives: to `target` (x, y, yaw), docking on it if `dock`,
    standing still if `hold`, through the filter if `shield`."""

    target: tuple[float, float, float]
    dock: bool = False
    hold: bool = False
    shield: bool = True


@dataclass(frozen=True, slots=True)
class Prediction:
    points: np.ndarray
    contact: Contact | None
    first_kind: Intervention
    worst_soon: Intervention  # the worst within ENGAGE_S, which the engage check looks at


@dataclass(frozen=True, slots=True)
class Robot:
    x: float
    y: float
    yaw: float
    vx: float
    vy: float
    omega: float
    half: float
    blue: bool


class SimWorld:
    def __init__(
        self,
        game_name: str = "2026",
        driver: str | Path = DEFAULT_DRIVER,
        seed: int = 0,
        human_level: int = 2,
        horizon_s: float = 3.0,
        step_s: float = 0.2,
        shield: bool = True,
    ):
        if game_name not in GAMES:
            raise ValueError(f"game must be one of {GAMES}")
        self.game = game(game_name)
        self.config = ArenaConfig(field_path=self.game.field_path, human_game=game_name)
        self.F = load_field(self.game.field_path, **self.config.field_options).arrays
        self.K = arena_kernel_config(self.config, BRAINS)
        self.dt_ticks = self.config.decision_ticks
        self.horizon = round(horizon_s / TICK)
        self.every = round(step_s / TICK)
        self.points = self.horizon // self.every + 1
        self.policy = ArenaPolicy(driver)
        self.shield = (
            Shield(self.F, replace(config_for(driver), explain=False),
                   period=self.config.decision_dt,
                   max_omega=self.config.max_omega, rules=self.game.rules,
                   mirrored=self.game.mirrored)  # fmt: skip
            if shield
            else None
        )
        self.intervention = Intervention.NONE
        self.safety_gave_up = False
        self.interventions: Counter[Intervention] = Counter()
        self.steps_in: list[Event] = []
        self.predicted_contact = self.predicted_foul = False
        self.contact_in_s = self.foul_in_s = math.inf
        self.human_level = human_level
        self.rng = np.random.default_rng(seed)
        self.state = np.zeros(1, ak.WORLD)
        obs = np.zeros((1, MAX_ROBOTS, ak.ARENA_OBS_SIZE), np.float32)
        seeds, lineups = np.array([seed], np.uint64), np.array([HUMAN_MATCH], np.int64)
        ak.reset_batch(self.state, self.F, self.K, seeds, lineups, obs)
        kernel.quiet(self.state)
        self.obs = obs[0, :1].copy()
        self.scratch = kernel.scratch()
        self.own = np.array([seed ^ 0x5DEECE66D], np.uint64)
        self.start_order = np.random.default_rng(seed).permutation(len(STARTING_YS))
        self.to_start()
        self.action = np.zeros(3, np.float32)
        self.mode = Mode.FSD
        self.target: tuple[float, float, float] | None = None
        self.pending: tuple[float, float, float] | None = None
        self.trip: tuple[float, float, float] | None = None
        self.hold = False
        self.mask = kernel.OBEY_ALL.copy()
        self.live = False  # a person drives in HUMAN: mask[3:] is sent every tick
        self.circle_m = 0.0
        self.route_closed = False  # a fault for scenarios: no route to anywhere
        self.play: tuple[float, float, float] | None = None
        self.last: Prediction | None = None
        self.next_kind = PICKUP
        self.lanes = tg.lane_tables(self.F)
        self.T = tg.params(clearance=self.config.target_clearance)
        self.spot_rng = np.array([(seed * 0x9E3779B97F4A7C15) % 2**64 | 1], np.uint64)
        self.cover = np.empty(tg.STATE)
        tg.reset(self.cover)
        self.target_reason: tuple[int, float] = (tg.KEPT, 0.0)
        self.dwell_until = -1.0
        self.events: list[Event] = []
        self.counts: Counter[tuple[Mode, str]] = Counter()
        self.set_mode(Mode.HUMAN)

    @property
    def w(self) -> np.void:
        return self.state[0]

    @property
    def now(self) -> float:
        return int(self.w["tick"]) * TICK

    def start_poses(self) -> list[tuple[float, float, float]]:
        """Our robot's starting line poses in the seed's order, for our alliance."""
        x = FRONT_X - float(self.w["half"][0])
        poses = [(x, STARTING_YS[k], 0.0) for k in self.start_order]
        if int(self.w["team"][0]) == 0:
            return poses
        L, W = self.F.length, self.F.width
        return [(L - px, W - py, math.pi) for px, py, _ in poses]

    def to_start(self) -> None:
        """Our robot stands still on the first of its starting line poses that no other robot
        is near, or on the first if every one is taken. Only for games in STARTING_GAMES."""
        if self.game.name not in STARTING_GAMES:
            return
        w = self.w
        poses = self.start_poses()

        def clear(x: float, y: float) -> bool:
            return all(
                math.hypot(w["x"][j] - x, w["y"][j] - y)
                > math.sqrt(2.0) * (w["half"][0] + w["half"][j]) + 0.05
                for j in range(1, int(w["n"]))
            )

        x, y, yaw = next((p for p in poses if clear(p[0], p[1])), poses[0])
        kernel.place(self.state, self.K, x, y, yaw)
        kernel.observe(self.state, self.F, self.K, self.obs[0])

    def set_mode(self, mode: Mode) -> None:
        if mode == Mode.AUTO and self.mode != Mode.AUTO:
            self.to_start()
        self.intervention = Intervention.NONE
        self.safety_gave_up = False
        if self.shield is not None:
            self.shield.reset(1)
        self.trip, self.hold = None, False
        if mode in DRIVEN:
            kernel.to_driver(self.state, self.K)
            self._drive_to(self.pending or self._next_play())
            self.pending = None
        elif mode == Mode.HUMAN:
            kernel.to_human(self.state, self.F, self.K, self.human_level, self.own)
        else:
            kernel.to_parked(self.state)
        self.mode = mode
        self.action[:] = 0.0
        self.dwell_until = -1.0

    def set_target(self, x: float, y: float, yaw: float) -> None:
        """Where the learned driver goes next; at once in FSD, else when FSD begins."""
        if not (0.0 <= x <= self.F.length and 0.0 <= y <= self.F.width):
            raise ValueError(f"({x}, {y}) is off the field")
        if self.mode == Mode.FSD:
            self._drive_to((x, y, wrap(float(yaw))))
        else:
            self.pending = (x, y, wrap(float(yaw)))

    def trip_to(self, x: float, y: float, yaw: float | None) -> None:
        """In FSD, drive to (x, y), docking at rest there; heading `yaw`, or the present one."""
        if yaw is None:
            yaw = float(self.w["yaw"][0])
        self.trip = (float(x), float(y), wrap(float(yaw)))
        self.target_reason = (tg.KEPT, 0.0)
        self._drive_to(self.trip)

    def own_play(self) -> None:
        """In FSD, leave any trip and go back to pickup and scoring spots in turn."""
        if self.trip is not None:
            self.trip = None
            self.target_reason = (tg.KEPT, 0.0)
            self._drive_to(self._next_play())

    def plan(self) -> Plan:
        return Plan(self.target, self.trip is not None, self.hold, self.mode == Mode.FSD)

    def fits(self, x: float, y: float) -> bool:
        """Whether our robot fits at (x, y), square to the field: FIT_M of bumper gap to every
        structure, the field's edge and every bump it cannot cross."""
        return keepout_gap(self.F, x, y, 0.0, float(self.w["half"][0])) >= FIT_M - 1e-9

    def adjust(self, x: float, y: float) -> tuple[float, float]:
        """The nearest point where our robot `fits`, if one is within ADJUST_M; else (x, y). A
        target on a bump our robot cannot cross moves off it this way or not at all."""
        if self.fits(x, y):
            return x, y
        for r in np.arange(0.01, ADJUST_M + 1e-9, 0.01):
            best = None
            for a in np.linspace(0.0, 2.0 * math.pi, 72, endpoint=False):
                px, py = x + r * math.cos(a), y + r * math.sin(a)
                if self.fits(px, py):
                    gap = keepout_gap(self.F, px, py, 0.0, float(self.w["half"][0]))
                    if best is None or gap > best[0]:
                        best = (gap, px, py)
            if best is not None:
                return best[1], best[2]
        return x, y

    def route_ok(self, x: float, y: float) -> bool:
        """Whether our robot can get to (x, y): it `fits` there and a route leads there."""
        if self.route_closed or not self.fits(x, y):
            return False
        return self.route_cost(x, y) < NO_ROUTE

    def route_cost(self, x: float, y: float) -> float:
        """Our robot's route cost from where it is to (x, y), metres at its top speed."""
        table = np.empty(NAV_MAX)
        route_table(self.F, x, y, table)
        w = self.w
        return route(self.F, table, float(w["x"][0]), float(w["y"][0]), x, y)[0]

    def covered(self, x: float, y: float) -> bool:
        """Whether another robot stands on (x, y), slower than STANDING_MPS."""
        w = self.w
        for j in range(1, int(w["n"])):
            near = math.hypot(w["x"][j] - x, w["y"][j] - y) < w["half"][0] + w["half"][j]
            if near and math.hypot(w["vx"][j], w["vy"][j]) < STANDING_MPS:
                return True
        return False

    def staging(self, x: float, y: float, yaw: float) -> tuple[float, float, float]:
        """Where our robot waits for a covered target: the nearest point to it, STAGE_M out,
        where it fits and stands clear of every other robot, facing as the target asks."""
        w = self.w
        x0, y0 = float(w["x"][0]), float(w["y"][0])
        best, at = math.inf, (x, y)
        for r in STAGE_M:
            for a in np.linspace(0.0, 2.0 * math.pi, 24, endpoint=False):
                px, py = x + r * math.cos(a), y + r * math.sin(a)
                if not self.fits(px, py):
                    continue
                room = min((math.hypot(w["x"][j] - px, w["y"][j] - py)
                            - math.sqrt(2.0) * (w["half"][0] + w["half"][j])
                            for j in range(1, int(w["n"]))), default=math.inf)  # fmt: skip
                d = math.hypot(px - x0, py - y0)
                if room > 0.2 and d < best:
                    best, at = d, (px, py)
            if best < math.inf:
                break
        return (*at, yaw)

    def park(self, j: int, x: float, y: float) -> None:
        """Robot `j` stops dead at (x, y), for a scenario; `unpark` lets it go again."""
        w = self.w
        self._parked = getattr(self, "_parked", {})
        self._parked.setdefault(j, int(w["behaviour"][j]))
        w["behaviour"][j] = kernel.PARKED
        w["x"][j], w["y"][j] = x, y
        w["vx"][j] = w["vy"][j] = w["w"][j] = 0.0

    def unpark(self, j: int) -> None:
        parked = getattr(self, "_parked", {})
        if j in parked:
            self.w["behaviour"][j] = parked.pop(j)

    def engage_check(self, target: tuple[float, float, float | None] | None, dock: bool) -> str:
        """Section 11.4's engage check on FSD's first plan from here, to `target` or on its own
        play: "" if it passes, else why not."""
        if target is not None:
            if not self.route_ok(target[0], target[1]):
                return "no route"
            yaw = float(self.w["yaw"][0]) if target[2] is None else target[2]
            target = (target[0], target[1], wrap(yaw))
        else:
            target = self._next_play()
        self.predict(plan=Plan(target, dock, False, True))
        p = self.last
        if p.contact is not None and p.contact.t <= ENGAGE_S:
            return f"contact kind {p.contact.kind} in {p.contact.t:.2f} s"
        if p.worst_soon >= Intervention.FALLBACK_PLANNER:
            return f"safety {p.worst_soon.name} in {ENGAGE_S:.1f} s"
        return ""

    def warm_up(self) -> None:
        """Compile every numba function that any mode needs, on a copy of the world, so that no
        mode's first loop waits for the compiler. This world is left as it was."""
        twin = copy.copy(self)
        twin.state, twin.obs, twin.action = self.state.copy(), self.obs.copy(), self.action.copy()
        twin.own, twin.scratch = self.own.copy(), kernel.scratch()
        twin.mask = self.mask.copy()
        twin.spot_rng, twin.cover = self.spot_rng.copy(), self.cover.copy()
        twin.rng = np.random.default_rng(0)
        twin.events, twin.counts = [], Counter()
        twin.interventions, twin.steps_in = Counter(), []
        if self.shield is not None:
            twin.shield = copy.copy(self.shield)
        for mode in (Mode.PARKED, Mode.HUMAN, Mode.AUTO, Mode.FSD):
            twin.set_mode(mode)
            for _ in range(2 * self.dt_ticks):
                twin.step()
            twin.predict()
            twin.predict(filtered=False)
        twin.live = True
        twin.set_mode(Mode.HUMAN)
        twin.step()
        twin.live = False
        twin.set_mode(Mode.FSD)
        twin.engage_check((self.F.length / 2, self.F.width / 2, None), True)
        x, y, *_ = twin.pose()
        cand, n = twin._candidates(SCORE, (x, y, 0.0), 1.0)
        waits, cost = np.zeros(self.F.lane.shape[0]), np.zeros(N_SPOTS)
        _choose(twin.state, self.F, self.lanes, self.T, cand, n, waits, cost)
        _instead(twin.state, self.F, self.lanes, self.T, cand, n, waits, cost)
        _covered_long(twin.state, self.T, twin.cover, 0.0, x, y)
        twin.trip_to(x + 0.05, y, None)
        for _ in range(2 * self.dt_ticks):
            twin.step()
        twin.predict()
        twin.hold = True
        twin.step()
        twin.set_target(self.F.length / 2, self.F.width / 2, 0.0)

    def step(self) -> Event | None:
        S, F, K = self.state, self.F, self.K
        live = self.live and self.mode == Mode.HUMAN
        if int(self.w["tick"]) % self.dt_ticks == 0:
            if self.mode == Mode.FSD and self.trip is not None:
                self._wait_if_covered()
            elif self.mode == Mode.FSD and self.dwell_until < 0.0:
                self._judge_cover()
            if self.mode in DRIVEN:
                plan = self.plan()
                states = None if self.shield is None or not plan.shield else self.shield.states
                self.action = self._act(S, self.obs, states, plan)
                if self.mode == Mode.FSD:
                    self._note_intervention()
            kernel.begin_masked(S, F, K, self.action, self.own, self.mask, live)
        if live:
            kernel.send_live(S, K, *map(float, self.mask[3:]))
        verdict = int(kernel.tick(S, F, K, *self.scratch))
        event = self._judge(verdict) if verdict else None
        if int(self.w["tick"]) % self.dt_ticks == 0:
            kernel.finish(S, F, K, self.obs[0])
        if self.mode in DRIVEN and 0.0 <= self.dwell_until <= self.now:
            self._drive_to(self._next_play())
        return event

    def _wait_if_covered(self) -> None:
        """Wait at a staging pose while another robot stands on the trip's target; go on to the
        target once it clears."""
        covered = self.covered(self.trip[0], self.trip[1])
        if covered and self.target == self.trip:
            self._drive_to(self.staging(*self.trip))
            moved = math.hypot(self.target[0] - self.trip[0], self.target[1] - self.trip[1])
            self.target_reason = (tg.TAP, moved)
        elif not covered and self.target != self.trip:
            self._drive_to(self.trip)
            self.target_reason = (tg.KEPT, 0.0)

    def _candidates(self, kind: int, first: tuple[float, float, float], value: float):
        cand = np.zeros((N_SPOTS, 4))
        cand[0] = (*first, value)
        team = int(self.w["team"][0])
        n = 1 + _spots(self.state, self.F, self.T, self.game.places, kind, team,
                       self.game.mirrored, self.spot_rng, cand[1:], N_SPOTS - 1,
                       MIN_TRAVEL)  # fmt: skip
        return cand, n

    def _judge_spot(self, kind: int, first: tuple[float, float, float], value: float):
        cand, n = self._candidates(kind, first, value)
        waits, cost = np.zeros(self.F.lane.shape[0]), np.zeros(N_SPOTS)
        _, reason = _choose(self.state, self.F, self.lanes, self.T, cand, n, waits, cost)
        self.target_reason = (int(reason), 0.0)
        return first

    def _judge_cover(self) -> None:
        x, y, _ = self.target
        judged = self.target_reason[0] in (tg.OTHER, tg.BESIDE)
        if not _covered_long(self.state, self.T, self.cover, self.now, x, y):
            if judged:
                self.target_reason = (tg.KEPT, 0.0)
            return
        if judged:
            return
        kind = PICKUP if self.next_kind == SCORE else SCORE
        value = tg.place_value(self.F, self.game.places, kind, False, int(self.w["team"][0]),
                               self.game.mirrored, x, y)  # fmt: skip
        cand, n = self._candidates(kind, self.target, value)
        waits, cost = np.zeros(self.F.lane.shape[0]), np.zeros(N_SPOTS)
        at, reason = _instead(self.state, self.F, self.lanes, self.T, cand, n, waits, cost)
        if at >= 0:
            self.target_reason = (int(reason), 0.0)

    def pose(self) -> tuple[float, float, float, float, float, float]:
        w = self.w
        return (float(w["x"][0]), float(w["y"][0]), float(w["yaw"][0]), float(w["vx"][0]),
                float(w["vy"][0]), float(w["w"][0]))  # fmt: skip

    def others(self) -> list[Robot]:
        """The other robots as they truly are; for a detected-robots topic later."""
        w = self.w
        return [
            Robot(
                *(float(w[k][j]) for k in ("x", "y", "yaw", "vx", "vy", "w", "half")),
                blue=int(w["team"][j]) == 0,
            )  # fmt: skip
            for j in range(1, int(w["n"]))
        ]

    def predict(self, filtered: bool = True, plan: Plan | None = None) -> np.ndarray | None:
        """(points, 2) of where the learned driver would take our robot from now on, a point
        every step; None when no planner runs (PARKED). In FSD and AUTO it is the plan being
        followed; in HUMAN, or with `plan`, the first plan of FSD engaging now under `plan`
        (by default its own play). `filtered=False` leaves the safety filter out. `last` then
        holds the plan's first contact and what the filter did; `predicted_contact` says
        whether it touches a structure."""
        if plan is None:
            if self.mode == Mode.PARKED:
                return None
            plan = self.plan() if self.mode in DRIVEN else Plan(self._next_play())
        S, F, K = self.state.copy(), self.F, self.K
        obs = np.zeros((1, ak.ARENA_OBS_SIZE), np.float32)
        engaging = self.mode not in DRIVEN or plan.target != self.target
        states = None
        if filtered and self.shield is not None and plan.shield:
            states = fresh(1) if engaging else self.shield.states.copy()
        if engaging:
            kernel.ghost(S, F, K, *plan.target, obs[0])
        else:
            kernel.observe(S, F, K, obs[0])
        own = self.own.copy()
        xy = np.zeros((self.points, 2))
        xy[0] = S[0]["x"][0], S[0]["y"][0]
        w = S[0]
        touched, fouls = float(w["structure_s"][0]), int(w["protected"][0] + w["fouls"][0])
        resting = float(w["stouch"][0]) == 0.0
        self.contact_in_s = self.foul_in_s = math.inf
        contact = None
        first = worst = Intervention.NONE
        decisions = 0
        hit = np.zeros(1)
        k = 0
        while k < self.horizon:
            if int(S[0]["tick"]) % self.dt_ticks == 0:
                kernel.begin(S, F, K, self._act(S, obs, states, plan), own)
                if states is not None:
                    kind = Intervention(int(states[0]["kind"]))
                    first = kind if decisions == 0 else first
                    if k * TICK <= ENGAGE_S:
                        worst = max(worst, kind)
                decisions += 1
            k = kernel.run_until_decision(
                S, F, K, obs[0], xy, k, self.horizon, self.every, *self.scratch, hit
            )
            kinds = []
            # Resting against a structure is not a contact to come: only a touch after leaving it.
            if resting and float(w["stouch"][0]) > LEFT_S:
                resting = False
            if resting:
                touched = float(w["structure_s"][0])
            elif float(w["structure_s"][0]) > touched:
                kinds.append((1, 0))
            if int(w["protected"][0] + w["fouls"][0]) > fouls:
                kinds.append((2, self._nearest(w, opponents=True)))
            if hit[0] > PARTNER_HARD_MPS:
                kinds.append((3, self._nearest(w, opponents=False)))
            if math.isinf(self.contact_in_s) and kinds and kinds[0][0] == 1:
                self.contact_in_s = k * TICK
            if math.isinf(self.foul_in_s) and any(kind > 1 for kind, _ in kinds):
                self.foul_in_s = k * TICK
            if contact is None and kinds:
                kind, robot = kinds[0]
                contact = Contact(kind, k * TICK, float(w["x"][0]), float(w["y"][0]), robot)
        self.predicted_contact = not math.isinf(self.contact_in_s)
        self.predicted_foul = not math.isinf(self.foul_in_s)
        self.last = Prediction(xy, contact, first, worst)
        return xy

    @staticmethod
    def _nearest(w, opponents: bool) -> int:
        best, at = math.inf, 0
        for j in range(1, int(w["n"])):
            if (int(w["team"][j]) != int(w["team"][0])) != opponents:
                continue
            d = math.hypot(w["x"][j] - w["x"][0], w["y"][j] - w["y"][0])
            if d < best:
                best, at = d, j
        return at

    def engage_refused(self, within_s: float = ENGAGE_S) -> bool:
        """Whether FSD should refuse to start now: its first plan, filtered as FSD would be,
        hits a structure, commits a likely foul or hits a partner harder than PARTNER_HARD_MPS
        within `within_s`. Other contact with robots is no reason."""
        if self.mode == Mode.PARKED:
            return True
        if self.mode == Mode.HUMAN:
            self.predict()
        return min(self.contact_in_s, self.foul_in_s) <= within_s

    def _act(self, S, obs: np.ndarray, states: np.ndarray | None, plan: Plan) -> np.ndarray:
        if plan.hold:
            raw = np.zeros((1, 3), np.float32)
        else:
            raw = self._dock(S[0], plan) if plan.dock else None
            raw = self.policy.act(obs, ACTIVE) if raw is None else raw
        if states is None:
            return raw[0]
        safe, _ = self.shield.filter(obs, raw, states=states)
        return safe[0]

    def _dock(self, w, plan: Plan) -> np.ndarray | None:
        """A proportional approach that comes to rest on the target, once within DOCK_M."""
        tx, ty, tyaw = plan.target
        dx, dy = tx - float(w["x"][0]), ty - float(w["y"][0])
        d = math.hypot(dx, dy)
        if d > DOCK_M:
            return None
        top = float(w["max_speed"][0])
        out = np.zeros((1, 3), np.float32)
        turn = DOCK_TURN * wrap(tyaw - float(w["yaw"][0])) / self.K.max_omega
        out[0, 2] = max(-1.0, min(1.0, turn))
        rest = DOCK_REST_M
        if self.circle_m > 0.0:
            # A fault for scenarios: chase a point circling the target, so never settle.
            a = CIRCLE_RADPS * int(w["tick"]) * TICK
            dx += self.circle_m * math.cos(a)
            dy += self.circle_m * math.sin(a)
            d, rest = math.hypot(dx, dy), 0.0
        speed = 0.0 if d < rest else min(DOCK_MPS, DOCK_GAIN * d)
        if d > 0:
            out[0, 0], out[0, 1] = speed * dx / d / top, speed * dy / d / top
        return out

    def _note_intervention(self) -> None:
        if self.shield is None:
            return
        st = self.shield.states[0]
        kind = Intervention(int(st["kind"]))
        self.interventions[kind] += 1
        if kind != Intervention.NONE and kind != self.intervention:
            x, y, _, vx, vy, _ = self.pose()
            self.steps_in.append(Event(kind.name, self.mode, self.now, x, y, math.hypot(vx, vy)))
        self.intervention = kind
        self.safety_gave_up = bool(st["gave_up"])

    def _judge(self, verdict: int) -> Event | None:
        self.state["verdict"][0, 0] = 0
        dwelling = self.dwell_until >= 0.0
        own_play = self.mode in DRIVEN and self.trip is None
        if verdict != Verdict.CRASHED and (not own_play or dwelling):
            return None
        x, y, _, vx, vy, _ = self.pose()
        event = Event(Verdict.NAMES[verdict], self.mode, self.now, x, y, math.hypot(vx, vy))
        self.events.append(event)
        self.counts[self.mode, event.kind] += 1
        if verdict == Verdict.ARRIVED:
            self.dwell_until = self.now + DWELL_S
        elif verdict == Verdict.TIMED_OUT:
            self._drive_to(self._next_play())
        return event

    def _drive_to(self, target: tuple[float, float, float]) -> None:
        if target == self.play:
            self.play = None
        self.target = target
        self.dwell_until = -1.0
        kernel.set_task(self.state, self.F, self.K, *map(float, target))

    def _next_play(self) -> tuple[float, float, float]:
        """Where FSD's own play goes next: picked once, so that the ghost shown while a human
        drives is the plan FSD would start on."""
        x, y, *_ = self.pose()
        if self.play is None or math.hypot(self.play[0] - x, self.play[1] - y) < MIN_TRAVEL / 2:
            self.play = self._next_target()
        return self.play

    def _next_target(self) -> tuple[float, float, float]:
        """A spot in one of our alliance's places, pickup and score by turns, as a robot cycling
        game pieces would go."""
        F, P = self.F, self.game.places
        kind, self.next_kind = self.next_kind, SCORE if self.next_kind == PICKUP else PICKUP
        places = P[P[:, 0] == kind]
        weights = places[:, 5] / places[:, 5].sum()
        x0, y0, *_ = self.pose()
        half = float(self.w["half"][0])
        for _ in range(500):
            p = places[self.rng.choice(len(places), p=weights)]
            x, y = push_to_free(F, self.rng.uniform(p[1], p[3]), self.rng.uniform(p[2], p[4]),
                                F.route_radius)  # fmt: skip
            if kind == SCORE:
                cx, cy = self._nearest_structure(x, y)
                yaw = math.atan2(cy - y, cx - x)
            else:
                yaw = math.atan2(y - y0, x - x0)
            far = math.hypot(x - x0, y - y0) >= MIN_TRAVEL
            if far and keepout_gap(F, x, y, yaw, half) >= self.config.target_clearance:
                return self._judge_spot(kind, (x, y, yaw), float(p[5]))
        raise RuntimeError(f"no free {KINDS[kind]} spot found")

    def _nearest_structure(self, x: float, y: float) -> tuple[float, float]:
        F = self.F
        centres = [F.poly_v[o, : F.poly_n[o]].mean(0) for o in range(len(F.poly_n))]
        return min(centres, key=lambda c: math.hypot(c[0] - x, c[1] - y))
