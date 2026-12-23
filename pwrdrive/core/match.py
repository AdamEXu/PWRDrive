"""Match FSM, hub schedule, assessment windows, game-data synthesis (DESIGN §3.7 Part 1).

Two parity targets live in this repo's two scoring modules:

  * Part 1 (THIS module's FSM): mirror `MatchStatusCalculator` (robot_code.md §6) --
    period boundaries, hub active/inactive schedule, `"R"/"B"` game-data semantics, the
    HUD-only HUB_WARNING window.
  * Part 2 (`scoring.py`): sim-native points against manual Tables 6-4/6-5.

The seam between them ("synthesized game data") also lives here: there is no FMS, so the
FSM originates what FMS would provide -- it reads AUTO fuel out of `ScoreState`, latches
it at AUTO-end + 3 s (the start of TELEOP, manual 6.4.1), and synthesizes the SHIFT-1
game-data letter (leader's hub inactive; injected-RNG pick on a tie), exactly mirroring `doesGameDataDeactivateUsInShift1`.

Time base (DESIGN §3.1): tick-driven at 50 Hz. `update(tick)` advances the machine to
elapsed enabled time `t`. No wall clock, no float accumulation: time is always derived from
the integer tick (0.02 s). Total enabled time is exactly 160 s = AUTO 20 + TELEOP 140.
Between them the robots are disabled for `PAUSE_DURATION` (manual 6.4), in which AUTO's fuel is
still counted and `t` stands at 20 s, so the match ends 163 s after it began. `old_rules`
has no pause: TELEOP follows AUTO at once and AUTO's 3 s window overlaps it.

Purity: stdlib + numpy only. RNG is injected (a `numpy.random.Generator`); this module
never constructs one.

Manual references (`docs/ground_truth/manual.md`):
  §1 Table 6-2 (p44)     -- period timings, 3 s AUTO->TELEOP scoring delay
  §5 Table 6-3 (p45)     -- hub active/inactive schedule; leader inactive in SHIFT 1
  §5 (p46)               -- 3 s assessment after HUB deactivates / after AUTO / after end
robot_code.md §6/§7      -- MatchStatusCalculator constants & phase thresholds
"""

from __future__ import annotations

import enum
from dataclasses import dataclass
from typing import TYPE_CHECKING

from pwrdrive.core.scoring import Alliance, EventTier, Period, ScoreState

if TYPE_CHECKING:  # pragma: no cover - typing only
    import numpy as np

# --------------------------------------------------------------------------------------
# Time constants (DESIGN §3.1; robot_code.md §6/§7; manual Table 6-2)
# --------------------------------------------------------------------------------------

TICK_DT = 0.02  # 50 Hz control tick.
TICK_HZ = 50

AUTO_DURATION = 20.0
TRANSITION_DURATION = 10.0
SHIFT_DURATION = 25.0
ENDGAME_DURATION = 30.0
TELEOP_DURATION = TRANSITION_DURATION + 4 * SHIFT_DURATION + ENDGAME_DURATION  # 140
FULL_MATCH_DURATION = AUTO_DURATION + TELEOP_DURATION  # 160

# The hub's lights pulse for the 3 s before it goes off (manual Table 5-3). `old_rules`: for the
# first 3 s after, as the robot code has it (robot_code.md §6).
HUB_WARNING_WINDOW = 3.0
PAUSE_DURATION = 3.0  # manual 6.4: the delay between AUTO and TELEOP "for scoring purposes".
GRACE_WINDOW = 3.0  # Scoring: assessment continues 3 s after deactivate / AUTO / end.

# Teleop-relative phase boundaries, mirroring MatchStatusCalculator (robot_code.md §6):
# transition <10, shift1 <35, shift2 <60, shift3 <85, shift4 <110, endgame <140.
_TELEOP_BOUNDS = [
    (10.0, Period.TRANSITION),
    (35.0, Period.SHIFT1),
    (60.0, Period.SHIFT2),
    (85.0, Period.SHIFT3),
    (110.0, Period.SHIFT4),
    (140.0, Period.ENDGAME),
]

# Which alliance's hub is inactive in each SHIFT, given the SHIFT-1 inactive alliance.
# Table 6-3: leader inactive in SHIFT 1, then alternate. SHIFT1/3 == leader inactive;
# SHIFT2/4 == opponent inactive.
_SHIFT_INACTIVE_IS_LEADER = {
    Period.SHIFT1: True,
    Period.SHIFT2: False,
    Period.SHIFT3: True,
    Period.SHIFT4: False,
}

# Absolute [start, end) in enabled-time seconds for each period. Used to derive a hub's
# deactivation instant (start of its inactive shift) independent of tick history.
_PERIOD_START = {
    Period.AUTO: 0.0,
    Period.TRANSITION: 20.0,
    Period.SHIFT1: 30.0,
    Period.SHIFT2: 55.0,
    Period.SHIFT3: 80.0,
    Period.SHIFT4: 105.0,
    Period.ENDGAME: 130.0,
}
_ORDER = list(_PERIOD_START)


# --------------------------------------------------------------------------------------
# Match state / phase enums
# --------------------------------------------------------------------------------------


class MatchState(enum.Enum):
    """Coarse FSM state. PRE_MATCH before tick 0; POST_MATCH after 160 s."""

    PRE_MATCH = "PRE_MATCH"
    AUTO = "AUTO"
    TELEOP = "TELEOP"
    POST_MATCH = "POST_MATCH"


class HubStatus(enum.Enum):
    """Per-alliance hub status for the HUD (robot_code.md §6). NONE pre/post; BOTH in
    AUTO/TRANSITION/ENDGAME; ACTIVE / INACTIVE during the shifts; WARNING in the 3 s before the
    hub goes off, when it still scores. `old_rules`: WARNING in the 3 s after."""

    HUB_NONE = "HUB_NONE"
    HUB_BOTH = "HUB_BOTH"
    HUB_ACTIVE = "HUB_ACTIVE"
    HUB_WARNING = "HUB_WARNING"
    HUB_INACTIVE = "HUB_INACTIVE"


# --------------------------------------------------------------------------------------
# Events (typed, for the recording event stream -- DESIGN §6)
# --------------------------------------------------------------------------------------


class EventType(enum.Enum):
    MATCH_START = "MATCH_START"
    PERIOD_TRANSITION = "PERIOD_TRANSITION"
    HUB_STATE_CHANGE = "HUB_STATE_CHANGE"
    FUEL_SCORED = "FUEL_SCORED"
    FUEL_MISSED = "FUEL_MISSED"
    GAME_DATA_LATCH = "GAME_DATA_LATCH"
    G403_FOUL = "G403_FOUL"
    FOUL = "FOUL"
    MATCH_END = "MATCH_END"


@dataclass(frozen=True)
class MatchEvent:
    """One event on the match stream. `tick` and `t` locate it; `data` carries the
    type-specific payload (immutable primitives/enums for deterministic recording)."""

    tick: int
    t: float
    type: EventType
    data: tuple = ()


# --------------------------------------------------------------------------------------
# Phase resolution (pure functions of elapsed enabled time)
# --------------------------------------------------------------------------------------


def resolve_period(t: float) -> Period | None:
    """Fine-grained assessment period at elapsed enabled time `t`, or None if the match
    has ended (t >= 160). Mirrors MatchStatusCalculator's `< bound` comparisons."""
    if t < AUTO_DURATION:
        return Period.AUTO
    tt = t - AUTO_DURATION
    if tt >= TELEOP_DURATION:
        return None  # post-match
    for bound, period in _TELEOP_BOUNDS:
        if tt < bound:
            return period
    return None  # unreachable (tt < 140 guaranteed above)


def resolve_state(t: float) -> MatchState:
    """Coarse FSM state at elapsed enabled time `t`."""
    if t < 0:
        return MatchState.PRE_MATCH
    if t < AUTO_DURATION:
        return MatchState.AUTO
    if t < FULL_MATCH_DURATION:
        return MatchState.TELEOP
    return MatchState.POST_MATCH


# --------------------------------------------------------------------------------------
# MatchFSM
# --------------------------------------------------------------------------------------


class MatchFSM:
    """Tick-driven match FSM + hub schedule + scoring seam.

    Usage::

        fsm = MatchFSM(rng, event_tier=EventTier.REGIONAL_DISTRICT)
        for tick in range(0, 8001):
            events = fsm.update(tick)
            ...
        # fuel arrivals may be registered at any point once their arrival time is known:
        fsm.register_fuel_arrival(Alliance.RED, t_arrival=1.5)

    The FSM owns a `ScoreState`; scoring hooks (tower/foul/flags) are reached through
    `fsm.score` or convenience wrappers.
    """

    def __init__(
        self,
        rng: np.random.Generator,
        event_tier: EventTier = EventTier.REGIONAL_DISTRICT,
        old_rules: bool = False,
    ) -> None:
        self._rng = rng
        self.old_rules = old_rules
        self.pause = 0.0 if old_rules else PAUSE_DURATION
        self.end_tick = round((FULL_MATCH_DURATION + self.pause) / TICK_DT)
        self.paused = False
        self.score = ScoreState(event_tier=event_tier)

        # Clock / phase.
        self.tick: int = -1
        self.t: float = 0.0
        self.state: MatchState = MatchState.PRE_MATCH
        self.period: Period | None = None  # None pre-match and post-match.

        # Hub schedule seam.
        self.game_data_latched: bool = False
        self.game_data: str | None = None  # "R" or "B": which alliance inactive in SHIFT 1.
        self._leader_inactive_shift1: Alliance | None = None

        # Per-alliance hub state + last deactivation time (for grace windows / warning).
        self._hub_active: dict[Alliance, bool] = {Alliance.RED: True, Alliance.BLUE: True}
        self._deactivated_at: dict[Alliance, float | None] = {
            Alliance.RED: None,
            Alliance.BLUE: None,
        }

        # For edge-detecting transitions between successive ticks.
        self._prev_state: MatchState = MatchState.PRE_MATCH
        self._prev_period: Period | None = None
        self._prev_hub_status: dict[Alliance, HubStatus] = {
            Alliance.RED: HubStatus.HUB_NONE,
            Alliance.BLUE: HubStatus.HUB_NONE,
        }

        self.events: list[MatchEvent] = []

    # -- schedule helpers --------------------------------------------------------------

    def _hub_inactive_alliance(self, period: Period | None) -> Alliance | None:
        """Which alliance's hub is inactive during `period` (None => both active).

        Both active in AUTO/TRANSITION/ENDGAME and pre/post. During SHIFT 1-4, exactly
        one alliance is inactive, per Table 6-3 and the synthesized game data. Returns
        None until game data has been latched."""
        if period not in _SHIFT_INACTIVE_IS_LEADER:
            return None
        if self._leader_inactive_shift1 is None:
            return None
        leader = self._leader_inactive_shift1
        inactive_is_leader = _SHIFT_INACTIVE_IS_LEADER[period]
        return leader if inactive_is_leader else leader.opponent

    def _hub_status(self, alliance: Alliance, period: Period | None, t: float) -> HubStatus:
        """HUD hub status for `alliance` at time `t` (robot_code.md §6)."""
        if period is None:
            return HubStatus.HUB_NONE
        if not self.old_rules and self._goes_off_soon(alliance, period, t):
            return HubStatus.HUB_WARNING
        if period not in _SHIFT_INACTIVE_IS_LEADER:
            return HubStatus.HUB_BOTH  # AUTO / TRANSITION / ENDGAME.
        inactive = self._hub_inactive_alliance(period)
        if inactive is None:
            # Game data not yet available (should not happen once SHIFT 1 starts, since
            # latch is at t=23 << SHIFT 1 start t=30) -- treat as active.
            return HubStatus.HUB_ACTIVE
        if alliance is not inactive:
            return HubStatus.HUB_ACTIVE
        deact = self._deactivated_at[alliance]
        if self.old_rules and deact is not None and (t - deact) < HUB_WARNING_WINDOW:
            return HubStatus.HUB_WARNING
        return HubStatus.HUB_INACTIVE

    def _goes_off_soon(self, alliance: Alliance, period: Period, t: float) -> bool:
        if period is Period.ENDGAME:
            return t >= FULL_MATCH_DURATION - HUB_WARNING_WINDOW
        if period is Period.AUTO or self._hub_inactive_alliance(period) is alliance:
            return False
        after = _ORDER[_ORDER.index(period) + 1]
        soon = t >= _PERIOD_START[after] - HUB_WARNING_WINDOW
        return soon and self._hub_inactive_alliance(after) is alliance

    # -- the clock ---------------------------------------------------------------------

    def enabled_time(self, since_start: float) -> float:
        """Seconds the robots have been enabled, from the seconds since AUTO began."""
        if self.pause == 0.0 or since_start < AUTO_DURATION:
            return since_start
        return max(AUTO_DURATION, round(since_start - self.pause, 9))

    def _in_pause(self, since_start: float) -> bool:
        return AUTO_DURATION <= since_start < AUTO_DURATION + self.pause

    # -- the tick driver ---------------------------------------------------------------

    def update(self, tick: int) -> list[MatchEvent]:
        """Advance the FSM to `tick`, counted from the start of AUTO. Returns the
        list of events emitted at this tick. Deterministic: same tick sequence + same RNG
        => same event stream. Idempotent is NOT guaranteed -- call once per tick in order.
        """
        self.tick = tick
        since_start = tick * TICK_DT
        self.paused = self._in_pause(since_start)
        self.t = t = self.enabled_time(since_start)

        new_events: list[MatchEvent] = []

        # Resolve coarse state + fine period at this instant.
        self.state = MatchState.AUTO if self.paused else resolve_state(t)
        self.period = Period.AUTO if self.paused else resolve_period(t)

        # Update per-alliance hub active flags + record deactivation timestamps.
        inactive = self._hub_inactive_alliance(self.period)
        for alliance in (Alliance.RED, Alliance.BLUE):
            now_active = inactive is not alliance
            was_active = self._hub_active[alliance]
            if was_active and not now_active:
                self._deactivated_at[alliance] = t
            self._hub_active[alliance] = now_active

        # --- match start event (crossing out of PRE_MATCH into AUTO) ---
        # Emitted the first tick the FSM leaves PRE_MATCH. In practice_mode the match may
        # start at an arbitrary Sim tick (M key); this event marks the enabled-time t=0
        # instant on the recording stream so a re-simulation can replay start_match() at the
        # exact tick (M1). `tick` here is the enabled-time tick (0 at AUTO start).
        if self.state is not MatchState.PRE_MATCH and self._prev_state is MatchState.PRE_MATCH:
            new_events.append(MatchEvent(tick, t, EventType.MATCH_START, data=()))

        # --- game-data latch: AUTO-end + 3 s, when AUTO's fuel is counted ---
        if not self.game_data_latched and since_start >= (AUTO_DURATION + GRACE_WINDOW):
            self._latch_game_data(tick, t, new_events)

        # --- period transition events ---
        if self.period is not self._prev_period:
            new_events.append(
                MatchEvent(
                    tick,
                    t,
                    EventType.PERIOD_TRANSITION,
                    data=(
                        self._prev_period.value if self._prev_period else None,
                        self.period.value if self.period else None,
                    ),
                )
            )

        # --- match end event (crossing into POST_MATCH) ---
        if self.state is MatchState.POST_MATCH and self._prev_state is not MatchState.POST_MATCH:
            new_events.append(MatchEvent(tick, t, EventType.MATCH_END, data=()))

        # --- hub state change events (HUD status edges) ---
        for alliance in (Alliance.RED, Alliance.BLUE):
            status = self._hub_status(alliance, self.period, t)
            if status is not self._prev_hub_status[alliance]:
                new_events.append(
                    MatchEvent(
                        tick,
                        t,
                        EventType.HUB_STATE_CHANGE,
                        data=(alliance.value, self._prev_hub_status[alliance].value, status.value),
                    )
                )
            self._prev_hub_status[alliance] = status

        self._prev_state = self.state
        self._prev_period = self.period

        self.events.extend(new_events)
        return new_events

    def _latch_game_data(self, tick: int, t: float, out: list[MatchEvent]) -> None:
        """Synthesize the SHIFT-1 game-data letter from AUTO fuel (DESIGN §3.7 seam).

        Leader (more AUTO fuel) has its hub inactive in SHIFT 1; injected-RNG coin flip on
        a tie. Mirrors `doesGameDataDeactivateUsInShift1`: game_data "R" => red inactive in
        SHIFT 1, "B" => blue inactive."""
        red_auto = self.score.scores[Alliance.RED].auto_fuel
        blue_auto = self.score.scores[Alliance.BLUE].auto_fuel
        if red_auto > blue_auto:
            leader = Alliance.RED
        elif blue_auto > red_auto:
            leader = Alliance.BLUE
        else:
            # Tie: injected RNG picks (single documented draw -- DESIGN §3.1 call order).
            leader = Alliance.RED if self._rng.integers(0, 2) == 0 else Alliance.BLUE

        self._leader_inactive_shift1 = leader
        self.game_data = leader.value  # "R" or "B" -- the inactive-in-SHIFT-1 alliance.
        self.game_data_latched = True
        out.append(
            MatchEvent(
                tick,
                t,
                EventType.GAME_DATA_LATCH,
                data=(self.game_data, red_auto, blue_auto),
            )
        )

    # -- scoring event API -------------------------------------------------------------

    def _deactivation_instant(self, alliance: Alliance, period: Period | None) -> float | None:
        """The instant `alliance`'s hub deactivated, if it is inactive during `period`.

        A hub deactivates at the *start* of the inactive shift (its transition from an
        active phase to an inactive one). Derived from the schedule so the grace-window
        check does not depend on `update()` having been ticked over the boundary. Returns
        None if the hub is not inactive during `period`."""
        if self._hub_inactive_alliance(period) is not alliance:
            return None
        return _PERIOD_START[period]  # period is one of SHIFT1..4 here.

    def _hub_effectively_active(self, alliance: Alliance, t_arrival: float) -> bool:
        """Was `alliance`'s hub effectively active for a ball arriving at `t_arrival`?

        True iff the hub was active at arrival, OR deactivated <= GRACE_WINDOW before
        arrival (manual p46: assessment continues 3 s after the hub deactivates).

        Requires game data to be latched for arrivals during the shifts; the latch happens
        at t=23, and no shift starts before t=30, so this always holds for real arrivals."""
        period = resolve_period(t_arrival)
        # Past match end: assessed as the final live period for grace purposes.
        if period is None:
            period = Period.ENDGAME
        inactive = self._hub_inactive_alliance(period)
        if inactive is not alliance:
            return True  # active at arrival (both-active phase or opponent inactive).
        # Hub is inactive at arrival: score iff within the 3 s deactivation grace window.
        deact = self._deactivation_instant(alliance, period)
        if deact is None:  # defensive: game data not latched -> treat as active.
            return True
        return (t_arrival - deact) <= GRACE_WINDOW

    def register_fuel_arrival(self, alliance: Alliance, t_arrival: float) -> bool:
        """Register a fuel ball arriving at `alliance`'s hub `t_arrival` seconds after AUTO
        began, the pause included.

        Scores (1 pt) iff the hub is effectively active (active at arrival, or deactivated
        <= 3 s before). Also honours the two end-of-phase grace windows:
          * AUTO 0:00: arrivals <= 3 s after AUTO end count as AUTO fuel (the seam).
          * match end 0:00: arrivals <= 3 s after the end still score (balls in flight).
        Arrivals later than match-end + 3 s never score.

        Returns True if scored. Emits a FUEL_SCORED / FUEL_MISSED event.
        Records against the period the ball is *assessed* under."""
        # Determine assessment period, honouring the end-of-match grace window.
        if t_arrival < 0:
            raise ValueError("t_arrival must be non-negative")

        in_auto = t_arrival <= AUTO_DURATION + GRACE_WINDOW
        t_arrival = self.enabled_time(t_arrival)
        if t_arrival >= FULL_MATCH_DURATION + GRACE_WINDOW:
            # Past the post-match assessment window: never scores.
            self._emit_fuel(alliance, t_arrival, scored=False, period=None, reason="out_of_window")
            return False

        # Period the ball is assessed under. Within the post-match grace window it is
        # assessed as ENDGAME (the last live period); within the post-AUTO grace window an
        # arrival at exactly/just-after t=20 is still AUTO.
        assess_period = Period.AUTO if in_auto else self._assessment_period(t_arrival)

        scored = self._hub_effectively_active(alliance, t_arrival)
        if scored:
            self.score.add_fuel(alliance, assess_period, 1)
        # Miss reason for the event payload (deliverable 6): a shot that reached the hub but
        # did not score did so because the hub was INACTIVE for this alliance in the assessed
        # period (past the 3 s deactivation grace) — the app surfaces "hub inactive — wait for
        # your shift". (The out-of-window case is handled above.)
        reason = None if scored else "hub_inactive"
        self._emit_fuel(alliance, t_arrival, scored=scored, period=assess_period, reason=reason)
        return scored

    def _assessment_period(self, t_arrival: float) -> Period:
        """The period a fuel arrival is *assessed* under, accounting for grace windows.

        A ball arriving within GRACE_WINDOW after match end counts as ENDGAME. Otherwise it
        is the live period at arrival."""
        period = resolve_period(t_arrival)
        if period is not None:
            return period
        # t_arrival in [160, 163]: post-match grace -> assess as ENDGAME.
        return Period.ENDGAME

    def _emit_fuel(
        self,
        alliance: Alliance,
        t_arrival: float,
        scored: bool,
        period: Period | None,
        reason: str | None = None,
    ) -> None:
        etype = EventType.FUEL_SCORED if scored else EventType.FUEL_MISSED
        # Payload: (alliance, assessed_period_or_None, reason_or_None). ``reason`` is None on
        # a score and one of "hub_inactive" / "out_of_window" on a miss (deliverable 6) so the
        # app can tell the driver WHY a shot that reached the hub did not count.
        ev = MatchEvent(
            self.tick,
            t_arrival,
            etype,
            data=(alliance.value, period.value if period else None, reason),
        )
        self.events.append(ev)

    # -- convenience wrappers to the ScoreState hooks ----------------------------------

    def hub_status(self, alliance: Alliance) -> HubStatus:
        """Current HUD hub status for `alliance` at the FSM's current time."""
        return self._hub_status(alliance, self.period, self.t)

    def hub_active(self, alliance: Alliance) -> bool:
        """Whether `alliance`'s hub is active right now (ignoring grace windows)."""
        return self._hub_active[alliance]
