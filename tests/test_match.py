"""Tests for pwrdrive.core.match (DESIGN §3.7 Part 1 + the scoring seam).

Part-1 parity target is `MatchStatusCalculator` (robot_code.md §6/§7); the timing/points/
grace facts are cited from the manual (`docs/ground_truth/manual.md`). Tests exercise every
period boundary tick, both game-data values plus the tie path (injected RNG), the 3 s grace
windows, the AUTO latch of in-flight balls, and determinism of the event stream.

These hold the clock of recordings from before the pause between AUTO and TELEOP, `old_rules`.
The clock of the 2026 manual is in `test_match_clock.py`.
"""

from functools import partial

import numpy as np
import pytest

from pwrdrive.core.match import (
    AUTO_DURATION,
    FULL_MATCH_DURATION,
    GRACE_WINDOW,
    TELEOP_DURATION,
    TICK_DT,
    EventType,
    HubStatus,
    MatchState,
    resolve_period,
    resolve_state,
)
from pwrdrive.core.match import MatchFSM as AnyMatchFSM
from pwrdrive.core.scoring import Alliance, EventTier, Period

MatchFSM = partial(AnyMatchFSM, old_rules=True)

R = Alliance.RED
B = Alliance.BLUE


def rng(seed=0):
    return np.random.default_rng(seed)


def tick_of(t):
    """Enabled time -> tick (exact for the boundary times used here)."""
    return round(t / TICK_DT)


def run_to(fsm, tick):
    """Tick the FSM from its next tick up to and including `tick`."""
    start = fsm.tick + 1
    for k in range(start, tick + 1):
        fsm.update(k)


# --------------------------------------------------------------------------------------
# Constants sanity (robot_code.md §6/§7; manual Table 6-2 p44)
# --------------------------------------------------------------------------------------


def test_durations_match_ground_truth():
    """robot_code.md §7 / manual Table 6-2: AUTO 20, TELEOP 140, full match 160."""
    assert AUTO_DURATION == 20.0
    assert TELEOP_DURATION == 140.0
    assert FULL_MATCH_DURATION == 160.0
    assert TICK_DT == 0.02
    # 160 s enabled / 0.02 = 8000 ticks; tick 8000 is match-end 0:00.
    assert tick_of(FULL_MATCH_DURATION) == 8000


# --------------------------------------------------------------------------------------
# Pure phase resolution at every boundary (mirrors MatchStatusCalculator < bounds)
# --------------------------------------------------------------------------------------


def test_resolve_period_at_every_boundary():
    """robot_code.md §6: transition <10, shift1 <35, shift2 <60, shift3 <85, shift4 <110,
    endgame <140 (teleop-relative). Check the last tick of each phase and the first of the
    next -- the boundary must belong to the *later* phase (half-open [start, end))."""
    boundaries = [
        # (absolute start time, period the phase-start tick belongs to)
        (0.0, Period.AUTO),
        (20.0, Period.TRANSITION),
        (30.0, Period.SHIFT1),
        (55.0, Period.SHIFT2),
        (80.0, Period.SHIFT3),
        (105.0, Period.SHIFT4),
        (130.0, Period.ENDGAME),
    ]
    for start_t, period in boundaries:
        tk = tick_of(start_t)
        assert resolve_period(tk * TICK_DT) is period, f"start of {period} at t={start_t}"
        if start_t > 0:
            # The tick just before this boundary belongs to the previous phase, not `period`.
            assert resolve_period((tk - 1) * TICK_DT) is not period
    # Just before AUTO end is still AUTO; AUTO end tick is TRANSITION.
    assert resolve_period(19.98) is Period.AUTO
    assert resolve_period(20.0) is Period.TRANSITION
    # Last enabled tick is ENDGAME; match-end tick is post-match (None).
    assert resolve_period(159.98) is Period.ENDGAME
    assert resolve_period(160.0) is None


def test_resolve_state_coarse():
    assert resolve_state(-1.0) is MatchState.PRE_MATCH
    assert resolve_state(0.0) is MatchState.AUTO
    assert resolve_state(19.98) is MatchState.AUTO
    assert resolve_state(20.0) is MatchState.TELEOP
    assert resolve_state(159.98) is MatchState.TELEOP
    assert resolve_state(160.0) is MatchState.POST_MATCH


# --------------------------------------------------------------------------------------
# Full-match timeline walkthrough: every period transition emitted once, in order
# --------------------------------------------------------------------------------------


def test_full_match_timeline_transitions():
    """Tick the whole match; assert exactly one PERIOD_TRANSITION at each boundary tick,
    plus the MATCH_END event at tick 8000. Also assert the FSM's live period at the tick."""
    fsm = MatchFSM(rng())
    fsm.score.add_fuel(R, Period.AUTO, 5)  # make RED the AUTO leader so the schedule exists.

    expected_starts = {
        0: Period.AUTO,
        1000: Period.TRANSITION,
        1500: Period.SHIFT1,
        2750: Period.SHIFT2,
        4000: Period.SHIFT3,
        5250: Period.SHIFT4,
        6500: Period.ENDGAME,
    }
    transitions = {}
    match_end_ticks = []
    for k in range(0, 8001):
        evs = fsm.update(k)
        for e in evs:
            if e.type is EventType.PERIOD_TRANSITION:
                transitions.setdefault(k, []).append(e)
            if e.type is EventType.MATCH_END:
                match_end_ticks.append(k)

    # Each boundary tick has exactly one transition into the expected period.
    for k, period in expected_starts.items():
        assert k in transitions, f"missing transition at tick {k}"
        assert len(transitions[k]) == 1
        assert transitions[k][0].data[1] == period.value
        assert resolve_period(k * TICK_DT) is period  # live period matches the transition.

    # Post-match transition at tick 8000 (into None) + MATCH_END.
    assert 8000 in transitions
    assert transitions[8000][0].data == (Period.ENDGAME.value, None)
    assert match_end_ticks == [8000]
    # No spurious extra transition ticks.
    assert set(transitions) == set(expected_starts) | {8000}


# --------------------------------------------------------------------------------------
# Hub schedule: both game-data values (manual Table 6-3 p45)
# --------------------------------------------------------------------------------------


def _run_full(fsm):
    for k in range(0, 8001):
        fsm.update(k)


@pytest.mark.parametrize("leader,expected_game_data", [(R, "R"), (B, "B")])
def test_hub_schedule_both_game_data_values(leader, expected_game_data):
    """Table 6-3 (p45): the AUTO leader's hub is INACTIVE in SHIFT 1, then alternates.
    game_data "R" => red inactive in shift 1, "B" => blue inactive (robot_code.md §6
    doesGameDataDeactivateUsInShift1)."""
    fsm = MatchFSM(rng())
    # Make `leader` the AUTO fuel leader.
    fsm.score.add_fuel(leader, Period.AUTO, 10)
    fsm.score.add_fuel(leader.opponent, Period.AUTO, 3)
    _run_full(fsm)

    assert fsm.game_data == expected_game_data
    assert fsm.game_data_latched is True

    # Sample the middle of each shift and assert active/inactive alliances.
    # Leader inactive in SHIFT1/3; opponent inactive in SHIFT2/4; both active elsewhere.
    schedule = {
        22.0: (True, True),    # TRANSITION: both active.
        42.0: None,            # SHIFT1: leader inactive.
        67.0: "opp",           # SHIFT2: opponent inactive.
        92.0: None,            # SHIFT3: leader inactive.
        117.0: "opp",          # SHIFT4: opponent inactive.
        145.0: (True, True),   # ENDGAME: both active.
    }
    for t, spec in schedule.items():
        period = resolve_period(t)
        inactive = fsm._hub_inactive_alliance(period)
        if spec == (True, True):
            assert inactive is None, f"t={t} both active"
        elif spec is None:
            assert inactive is leader, f"t={t} leader inactive"
        elif spec == "opp":
            assert inactive is leader.opponent, f"t={t} opponent inactive"


def test_hub_schedule_tie_uses_injected_rng():
    """Tie in AUTO fuel -> FMS randomly picks (manual p45). We draw from the injected RNG.
    Two different seeds that produce different first draws must yield different leaders;
    same seed must be deterministic."""
    # Find two seeds giving opposite coin flips.
    seed_red = None
    seed_blue = None
    for seed in range(200):
        pick = np.random.default_rng(seed).integers(0, 2)
        if pick == 0 and seed_red is None:
            seed_red = seed
        if pick == 1 and seed_blue is None:
            seed_blue = seed
        if seed_red is not None and seed_blue is not None:
            break

    fsm_r = MatchFSM(rng(seed_red))  # tie -> both auto_fuel 0.
    _run_full(fsm_r)
    assert fsm_r.game_data == "R"  # integers(0,2)==0 -> RED leader/inactive.

    fsm_b = MatchFSM(rng(seed_blue))
    _run_full(fsm_b)
    assert fsm_b.game_data == "B"

    # Determinism: same seed -> same result across two independent runs.
    a = MatchFSM(rng(seed_red))
    _run_full(a)
    b = MatchFSM(rng(seed_red))
    _run_full(b)
    assert a.game_data == b.game_data


def test_hub_warning_first_3s_of_inactivity():
    """robot_code.md §6 / DESIGN §3.7: HUB_WARNING is the HUD state for the first 3 s of a
    hub's inactivity, then HUB_INACTIVE. Applies only to the inactive alliance."""
    fsm = MatchFSM(rng())
    fsm.score.add_fuel(R, Period.AUTO, 10)  # RED leads -> RED inactive in SHIFT1.
    # SHIFT1 starts at t=30 (tick 1500). Tick to just inside the shift.
    run_to(fsm, tick_of(30.5))
    assert fsm.hub_status(R) is HubStatus.HUB_WARNING   # 0.5 s in.
    assert fsm.hub_status(B) is HubStatus.HUB_ACTIVE
    run_to(fsm, tick_of(32.9))
    assert fsm.hub_status(R) is HubStatus.HUB_WARNING   # 2.9 s in, still warning.
    run_to(fsm, tick_of(33.1))
    assert fsm.hub_status(R) is HubStatus.HUB_INACTIVE  # 3.1 s in -> inactive.


def test_hub_status_none_pre_and_post_match():
    fsm = MatchFSM(rng())
    fsm.score.add_fuel(R, Period.AUTO, 1)
    assert fsm.hub_status(R) is HubStatus.HUB_NONE  # pre-match (tick still -1).
    _run_full(fsm)
    assert fsm.hub_status(R) is HubStatus.HUB_NONE  # post-match.


def test_hub_both_active_in_auto_transition_endgame():
    """Table 6-3: both hubs active in AUTO, TRANSITION, END GAME."""
    fsm = MatchFSM(rng())
    fsm.score.add_fuel(R, Period.AUTO, 5)
    run_to(fsm, tick_of(10.0))  # AUTO.
    assert fsm.hub_status(R) is HubStatus.HUB_BOTH
    run_to(fsm, tick_of(25.0))  # TRANSITION.
    assert fsm.hub_status(R) is HubStatus.HUB_BOTH
    run_to(fsm, tick_of(145.0))  # ENDGAME.
    assert fsm.hub_status(R) is HubStatus.HUB_BOTH


# --------------------------------------------------------------------------------------
# Scoring seam: AUTO latch, in-flight balls (DESIGN §3.7; manual p45 item A)
# --------------------------------------------------------------------------------------


def test_game_data_latches_at_auto_end_plus_3s():
    """The latch happens at AUTO-end + 3 s = t=23 (tick 1150), while TELEOP is already
    running (window overlaps TELEOP -- it is an assessment window, not a period)."""
    fsm = MatchFSM(rng())
    fsm.score.add_fuel(R, Period.AUTO, 5)
    run_to(fsm, tick_of(22.98))
    assert fsm.game_data_latched is False  # not yet.
    run_to(fsm, tick_of(23.0))
    assert fsm.game_data_latched is True
    # Latched well before SHIFT 1 (t=30).
    assert 23.0 < 30.0


def test_auto_latch_counts_in_flight_balls():
    """manual p45 item A: fuel arriving <= 3 s after AUTO 0:00 counts as AUTO fuel. A ball
    arriving at 22.9 s (2.9 s after AUTO end) is AUTO fuel and shifts the leader."""
    fsm = MatchFSM(rng())
    # Before AUTO end, BLUE has more AUTO fuel; but an in-flight RED ball lands at 22.9 s.
    fsm.score.add_fuel(B, Period.AUTO, 3)
    fsm.score.add_fuel(R, Period.AUTO, 3)
    # Tick through AUTO into the assessment window, registering the late RED arrival.
    for k in range(0, tick_of(23.0)):
        fsm.update(k)
        t = k * TICK_DT
        if k == tick_of(22.9):
            scored = fsm.register_fuel_arrival(R, t_arrival=t)
            assert scored is True
    run_to(fsm, tick_of(23.0))
    # RED's late AUTO ball made it 4 vs 3 -> RED leader -> RED inactive in SHIFT1.
    assert fsm.score.scores[R].auto_fuel == 4
    assert fsm.game_data == "R"


def test_ball_after_auto_grace_is_teleop_fuel():
    """A ball arriving 3.1 s after AUTO end is past the AUTO grace window -> TELEOP fuel."""
    fsm = MatchFSM(rng())
    fsm.score.add_fuel(R, Period.AUTO, 2)
    run_to(fsm, tick_of(23.1))
    scored = fsm.register_fuel_arrival(R, t_arrival=23.1)  # both hubs active in TRANSITION.
    assert scored is True
    assert fsm.score.scores[R].auto_fuel == 2  # unchanged.
    assert fsm.score.scores[R].teleop_fuel == 1  # counted as TELEOP.


# --------------------------------------------------------------------------------------
# Scoring grace windows (DESIGN §3.7; manual p46)
# --------------------------------------------------------------------------------------


def test_grace_window_after_hub_deactivation():
    """manual p46: assessment continues 3 s after the HUB deactivates. RED inactive from
    SHIFT1 start (t=30). A RED ball at 32.9 s (2.9 s after) scores; at 33.1 s it does not."""
    fsm = MatchFSM(rng())
    fsm.score.add_fuel(R, Period.AUTO, 10)  # RED leads -> RED inactive in SHIFT1.
    run_to(fsm, tick_of(35.0))  # tick past both test arrivals.

    assert fsm.register_fuel_arrival(R, t_arrival=32.9) is True   # 2.9 s -> within grace.
    assert fsm.register_fuel_arrival(R, t_arrival=33.1) is False  # 3.1 s -> too late.
    # BLUE (active in SHIFT1) always scores.
    assert fsm.register_fuel_arrival(B, t_arrival=32.9) is True
    assert fsm.register_fuel_arrival(B, t_arrival=40.0) is True


def test_inactive_hub_ball_outside_grace_does_not_score():
    """A RED ball arriving well into SHIFT1 (RED inactive, past grace) scores 0."""
    fsm = MatchFSM(rng())
    fsm.score.add_fuel(R, Period.AUTO, 10)
    run_to(fsm, tick_of(50.0))
    assert fsm.register_fuel_arrival(R, t_arrival=45.0) is False
    assert fsm.score.scores[R].teleop_fuel == 0


def test_fuel_missed_carries_reason():
    """A FUEL_MISSED event carries a reason payload (deliverable 6) so the app can tell the
    driver WHY a shot that reached the hub did not count. An inactive-hub miss reports
    "hub_inactive"; an arrival past the post-match grace reports "out_of_window". A scored
    ball's FUEL_SCORED carries a trailing None in the same slot."""
    fsm = MatchFSM(rng())
    fsm.score.add_fuel(R, Period.AUTO, 10)  # RED leads -> RED hub inactive in SHIFT1.
    run_to(fsm, tick_of(50.0))
    n0 = len(fsm.events)
    assert fsm.register_fuel_arrival(R, t_arrival=45.0) is False  # inactive-hub miss.
    miss = fsm.events[n0]
    assert miss.type is EventType.FUEL_MISSED
    assert miss.data == ("R", Period.SHIFT1.value, "hub_inactive")

    # A scored arrival (BLUE active in SHIFT1) carries the trailing None reason slot.
    n1 = len(fsm.events)
    assert fsm.register_fuel_arrival(B, t_arrival=45.0) is True
    scored = fsm.events[n1]
    assert scored.type is EventType.FUEL_SCORED
    assert scored.data == ("B", Period.SHIFT1.value, None)

    # Past the post-match grace window -> "out_of_window".
    n2 = len(fsm.events)
    assert fsm.register_fuel_arrival(R, t_arrival=200.0) is False
    oow = fsm.events[n2]
    assert oow.type is EventType.FUEL_MISSED
    assert oow.data == ("R", None, "out_of_window")


def test_grace_window_after_match_end():
    """manual p45 item B: fuel scored is assessed <= 3 s after match-end 0:00. A ball at
    162.9 s scores (in flight at the buzzer); at 163.1 s it does not."""
    fsm = MatchFSM(rng())
    fsm.score.add_fuel(R, Period.AUTO, 5)
    _run_full(fsm)  # both hubs active in ENDGAME, so RED scores if within window.
    assert fsm.register_fuel_arrival(R, t_arrival=162.9) is True
    assert fsm.score.scores[R].teleop_fuel == 1  # assessed as ENDGAME (TELEOP bucket).
    assert fsm.register_fuel_arrival(R, t_arrival=163.1) is False


def test_auto_ball_within_auto_window_scores_as_auto():
    """A plain in-AUTO arrival (t < 20) scores and lands in auto_fuel."""
    fsm = MatchFSM(rng())
    run_to(fsm, tick_of(10.0))
    assert fsm.register_fuel_arrival(R, t_arrival=10.0) is True
    assert fsm.score.scores[R].auto_fuel == 1


def test_exact_boundary_grace_3s_inclusive():
    """Grace is inclusive (<= 3 s). A RED ball at exactly 33.0 s (3.0 s after SHIFT1 start)
    still scores; 33.02 s (one tick later) does not."""
    fsm = MatchFSM(rng())
    fsm.score.add_fuel(R, Period.AUTO, 10)
    run_to(fsm, tick_of(35.0))
    assert fsm.register_fuel_arrival(R, t_arrival=33.0) is True
    assert fsm.register_fuel_arrival(R, t_arrival=33.0 + TICK_DT) is False


# --------------------------------------------------------------------------------------
# Event stream + determinism (DESIGN §3.1)
# --------------------------------------------------------------------------------------


def test_latch_event_carries_synthesized_game_data():
    fsm = MatchFSM(rng())
    fsm.score.add_fuel(R, Period.AUTO, 7)
    fsm.score.add_fuel(B, Period.AUTO, 2)
    _run_full(fsm)
    latch = [e for e in fsm.events if e.type is EventType.GAME_DATA_LATCH]
    assert len(latch) == 1
    game_data, red_auto, blue_auto = latch[0].data
    assert game_data == "R"
    assert (red_auto, blue_auto) == (7, 2)
    assert latch[0].tick == tick_of(23.0)


def test_hub_state_change_events_emitted():
    """HUB_STATE_CHANGE events fire on HUD status edges (both->warning->inactive->... )."""
    fsm = MatchFSM(rng())
    fsm.score.add_fuel(R, Period.AUTO, 5)
    _run_full(fsm)
    changes = [e for e in fsm.events if e.type is EventType.HUB_STATE_CHANGE]
    # RED (inactive alliance) should transition BOTH->WARNING->INACTIVE->... across shifts.
    red_changes = [e for e in changes if e.data[0] == "R"]
    statuses = [e.data[2] for e in red_changes]
    assert HubStatus.HUB_WARNING.value in statuses
    assert HubStatus.HUB_INACTIVE.value in statuses
    assert HubStatus.HUB_ACTIVE.value in statuses  # re-activates in SHIFT2.


def test_determinism_identical_event_stream():
    """DESIGN §3.1: same inputs (seed + tick sequence + arrivals) -> identical event stream.
    Includes a tie so the RNG draw is exercised."""
    def build(seed):
        fsm = MatchFSM(rng(seed))  # tie in AUTO fuel -> RNG tiebreak.
        stream = []
        # Arrivals are all TELEOP/post so they do not break the AUTO tie -- the tie is
        # resolved purely by the injected RNG draw at the latch.
        arrivals = {1600: (R, 32.0), 4000: (B, 80.0), 8005: (B, 162.5)}
        for k in range(0, 8010):
            evs = fsm.update(k)
            stream.extend((e.tick, e.type, e.data) for e in evs)
            if k in arrivals:
                alliance, t = arrivals[k]
                fsm.register_fuel_arrival(alliance, t)
        # Fold in the sparse fuel events appended to fsm.events too.
        fuel_evs = [
            (e.tick, e.type, e.data)
            for e in fsm.events
            if e.type in (EventType.FUEL_SCORED, EventType.FUEL_MISSED)
        ]
        return stream, fuel_evs, fsm.game_data

    a = build(1234)
    b = build(1234)
    assert a == b

    # A different seed with a different tiebreak flip changes game_data (and thus the
    # hub-schedule-dependent events), proving the RNG actually feeds the stream.
    def flip(seed):
        return np.random.default_rng(seed).integers(0, 2)
    other = next(s for s in range(1000) if flip(s) != flip(1234))
    c = build(other)
    assert c[2] != a[2]  # different synthesized game data.


def test_update_returns_only_this_tick_events():
    """update(tick) returns just this tick's events; fsm.events accumulates all."""
    fsm = MatchFSM(rng())
    fsm.score.add_fuel(R, Period.AUTO, 3)
    total = 0
    for k in range(0, 1600):
        evs = fsm.update(k)
        total += len(evs)
    assert total == len(fsm.events)


# --------------------------------------------------------------------------------------
# Enabled-time total (DESIGN §3.7: exactly 160 s)
# --------------------------------------------------------------------------------------


def test_total_enabled_time_is_160s():
    """8000 ticks * 0.02 = 160.0 s enabled; the windows overlap TELEOP and add no time."""
    assert 8000 * TICK_DT == FULL_MATCH_DURATION
    assert AUTO_DURATION + TELEOP_DURATION == 160.0
    assert GRACE_WINDOW == 3.0


def test_event_tier_threaded_to_score_state():
    fsm = MatchFSM(rng(), event_tier=EventTier.CHAMPIONSHIP)
    assert fsm.score.event_tier is EventTier.CHAMPIONSHIP


# --------------------------------------------------------------------------------------
# Ledger GAME-27
# --------------------------------------------------------------------------------------


def _arrival_at(tick):
    """One RED ball reaching its hub on `tick` of a match in which nothing else scored."""
    fsm = MatchFSM(rng())
    run_to(fsm, tick)
    scored = fsm.register_fuel_arrival(R, t_arrival=tick * 0.02)
    red = fsm.score.scores[R]
    return scored, red.auto_fuel, red.teleop_fuel, fsm.events[-1].data


def test_grace_boundaries_after_auto_and_after_match_end_are_each_exact():
    """AUTO ends on tick 1000 and the match on tick 8000. The third second after AUTO belongs
    to AUTO. The third second after the match does not count: its last scoring tick is 8149."""
    assert _arrival_at(1149) == (True, 1, 0, ("R", "AUTO", None))
    assert _arrival_at(1150) == (True, 1, 0, ("R", "AUTO", None))
    assert _arrival_at(1151) == (True, 0, 1, ("R", "TRANSITION", None))

    assert _arrival_at(8149) == (True, 0, 1, ("R", "ENDGAME", None))
    assert _arrival_at(8150) == (False, 0, 0, ("R", None, "out_of_window"))
    assert _arrival_at(8151) == (False, 0, 0, ("R", None, "out_of_window"))
