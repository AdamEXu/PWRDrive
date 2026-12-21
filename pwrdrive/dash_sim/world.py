"""Our robot among five human-like robots, driven by a human-like driver or the learned driver.

One `step()` is one 50 Hz tick. `predict()` rolls a copy of the world forward with the learned
driver at the wheel, the other robots included, and returns where our robot would be.

With `shield` the learned driver's every command passes the safety filter
(`learned_driving.shield`), in FSD and in every prediction, so the plan shown is the one followed.
`intervention` says what the filter did at the last decision and `safety_gave_up` whether it
found nothing safe for long enough to hand the robot back.
"""

from __future__ import annotations

import copy
import math
from collections import Counter
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

import numpy as np

from pwrdrive.learned_driving import arena_kernel as ak
from pwrdrive.learned_driving.arena_config import (
    HUMAN_MATCH,
    MAX_ROBOTS,
    ArenaConfig,
    arena_kernel_config,
)
from pwrdrive.learned_driving.arena_policy import ArenaPolicy
from pwrdrive.learned_driving.config import TICK
from pwrdrive.learned_driving.field import REPO_ROOT, load_field
from pwrdrive.learned_driving.geometry import push_to_free, structure_gap, wrap
from pwrdrive.learned_driving.human_config import KINDS, game
from pwrdrive.learned_driving.human_kernel import M_MAIN_X, M_MAIN_Y, M_YAW
from pwrdrive.learned_driving.shield import PARTNER_HARD_MPS, Intervention, Shield, fresh

from . import kernel

DEFAULT_DRIVER = REPO_ROOT / "runs" / "learned_driving" / "v3" / "driver.npz"
GAMES = ("2026", "2025")
BRAINS = {"primary": (1.0,), "driver": (1.0,), "defender": (1.0,)}
SCORE, PICKUP = KINDS.index("score"), KINDS.index("pickup")
DWELL_S = 1.0
ENGAGE_S = 1.5
MIN_TRAVEL = 2.0
ACTIVE = np.ones(1, bool)
# `python -m pwrdrive.dash_sim.measure --episodes 2000`, version 3 then the planner ("baseline"),
# sensing as in this simulator.
# `python -m pwrdrive.learned_driving.shield_eval --episodes 2000`, sensing as in training.
MEASURED = {
    "2026": "version 3 crashed on 54.5% of 2000 trips among human-like robots (planner 5.6%); "
    "behind the safety filter 1.2%, arriving on 86.0%",
    "2025": "version 3 crashed on 0.9% of 2000 trips among human-like robots (planner 3.8%); "
    "behind the safety filter 0.0%, arriving on 99.1%",
}


class Mode(StrEnum):
    PARKED = "PARKED"
    HUMAN = "HUMAN"
    FSD = "FSD"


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
        self.F = load_field(self.game.field_path).arrays
        self.K = arena_kernel_config(self.config, BRAINS)
        self.dt_ticks = self.config.decision_ticks
        self.horizon = round(horizon_s / TICK)
        self.every = round(step_s / TICK)
        self.points = self.horizon // self.every + 1
        self.policy = ArenaPolicy(driver)
        self.shield = (
            Shield(self.F, period=self.config.decision_dt, max_omega=self.config.max_omega,
                   rules=self.game.rules, mirrored=self.game.mirrored)  # fmt: skip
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
        self.action = np.zeros(3, np.float32)
        self.mode = Mode.FSD
        self.target: tuple[float, float, float] | None = None
        self.pending: tuple[float, float, float] | None = None
        self.next_kind = PICKUP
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

    def set_mode(self, mode: Mode) -> None:
        self.intervention = Intervention.NONE
        self.safety_gave_up = False
        if self.shield is not None:
            self.shield.reset(1)
        if mode == Mode.FSD:
            kernel.to_driver(self.state, self.K)
            self._drive_to(self.pending or self._next_target())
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

    def warm_up(self) -> None:
        """Compile every numba function that any mode needs, on a copy of the world, so that no
        mode's first loop waits for the compiler. This world is left as it was."""
        twin = copy.copy(self)
        twin.state, twin.obs, twin.action = self.state.copy(), self.obs.copy(), self.action.copy()
        twin.own, twin.scratch = self.own.copy(), kernel.scratch()
        twin.rng = np.random.default_rng(0)
        twin.events, twin.counts = [], Counter()
        twin.interventions, twin.steps_in = Counter(), []
        if self.shield is not None:
            twin.shield = copy.copy(self.shield)
        for mode in (Mode.PARKED, Mode.HUMAN, Mode.FSD):
            twin.set_mode(mode)
            for _ in range(2 * self.dt_ticks):
                twin.step()
            twin.predict()
            twin.predict(filtered=False)
        twin.set_target(self.F.length / 2, self.F.width / 2, 0.0)

    def step(self) -> Event | None:
        S, F, K = self.state, self.F, self.K
        if int(self.w["tick"]) % self.dt_ticks == 0:
            if self.mode == Mode.FSD:
                states = None if self.shield is None else self.shield.states
                self.action = self._act(self.obs, states)
                self._note_intervention()
            kernel.begin(S, F, K, self.action, self.own)
        verdict = int(kernel.tick(S, F, K, *self.scratch))
        event = self._judge(verdict) if verdict else None
        if int(self.w["tick"]) % self.dt_ticks == 0:
            kernel.finish(S, F, K, self.obs[0])
        if self.mode == Mode.FSD and 0.0 <= self.dwell_until <= self.now:
            self._drive_to(self._next_target())
        return event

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

    def predict(self, filtered: bool = True) -> np.ndarray | None:
        """(points, 2) of where the learned driver would take our robot from now on, a point
        every step; None when no planner runs (PARKED). `filtered=False` leaves the safety
        filter out. `predicted_contact` then says whether the plan touches a structure."""
        if self.mode == Mode.PARKED:
            return None
        states = None
        if filtered and self.shield is not None:
            states = self.shield.states.copy() if self.mode == Mode.FSD else fresh(1)
        S, F, K = self.state.copy(), self.F, self.K
        obs = np.zeros((1, ak.ARENA_OBS_SIZE), np.float32)
        if self.mode == Mode.HUMAN:
            m = S[0]["hm"][0]
            kernel.ghost(S, F, K, float(m[M_MAIN_X]), float(m[M_MAIN_Y]), float(m[M_YAW]), obs[0])
        else:
            kernel.observe(S, F, K, obs[0])
        own = self.own.copy()
        xy = np.zeros((self.points, 2))
        xy[0] = S[0]["x"][0], S[0]["y"][0]
        w = S[0]
        touched, fouls = float(w["structure_s"][0]), int(w["protected"][0] + w["fouls"][0])
        self.contact_in_s = self.foul_in_s = math.inf
        hit = np.zeros(1)
        k = 0
        while k < self.horizon:
            if int(S[0]["tick"]) % self.dt_ticks == 0:
                kernel.begin(S, F, K, self._act(obs, states), own)
            k = kernel.run_until_decision(
                S, F, K, obs[0], xy, k, self.horizon, self.every, *self.scratch, hit
            )
            if math.isinf(self.contact_in_s) and float(w["structure_s"][0]) > touched:
                self.contact_in_s = k * TICK
            foul = int(w["protected"][0] + w["fouls"][0]) > fouls or hit[0] > PARTNER_HARD_MPS
            if math.isinf(self.foul_in_s) and foul:
                self.foul_in_s = k * TICK
        self.predicted_contact = not math.isinf(self.contact_in_s)
        self.predicted_foul = not math.isinf(self.foul_in_s)
        return xy

    def engage_refused(self, within_s: float = ENGAGE_S) -> bool:
        """Whether FSD should refuse to start now: its first plan, filtered as FSD would be,
        hits a structure, commits a likely foul or hits a partner harder than PARTNER_HARD_MPS
        within `within_s`. Other contact with robots is no reason."""
        if self.mode == Mode.PARKED:
            return True
        if self.mode == Mode.HUMAN:
            self.predict()
        return min(self.contact_in_s, self.foul_in_s) <= within_s

    def _act(self, obs: np.ndarray, states: np.ndarray | None) -> np.ndarray:
        raw = self.policy.act(obs, ACTIVE)
        if states is None:
            return raw[0]
        safe, _ = self.shield.filter(obs, raw, states=states)
        return safe[0]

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
        if verdict != Verdict.CRASHED and (self.mode != Mode.FSD or dwelling):
            return None
        x, y, _, vx, vy, _ = self.pose()
        event = Event(Verdict.NAMES[verdict], self.mode, self.now, x, y, math.hypot(vx, vy))
        self.events.append(event)
        self.counts[self.mode, event.kind] += 1
        if verdict == Verdict.ARRIVED:
            self.dwell_until = self.now + DWELL_S
        elif verdict == Verdict.TIMED_OUT:
            self._drive_to(self._next_target())
        return event

    def _drive_to(self, target: tuple[float, float, float]) -> None:
        self.target = target
        self.dwell_until = -1.0
        kernel.set_task(self.state, self.F, self.K, *map(float, target))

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
            if far and structure_gap(F, x, y, yaw, half) >= self.config.target_clearance:
                return x, y, yaw
        raise RuntimeError(f"no free {KINDS[kind]} spot found")

    def _nearest_structure(self, x: float, y: float) -> tuple[float, float]:
        F = self.F
        centres = [F.poly_v[o, : F.poly_n[o]].mean(0) for o in range(len(F.poly_n))]
        return min(centres, key=lambda c: math.hypot(c[0] - x, c[1] - y))
