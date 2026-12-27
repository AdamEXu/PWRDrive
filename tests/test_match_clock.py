"""The match clock, the hubs' schedule and their warning as the 2026 manual (TU22) has them."""

import numpy as np
import pytest

from pwrdrive.core.match import EventType, HubStatus, MatchFSM, MatchState
from pwrdrive.core.scoring import Alliance, Period

R, B = Alliance.RED, Alliance.BLUE
HZ = 50


def match(leader=R):
    fsm = MatchFSM(np.random.default_rng(0))
    fsm.score.add_fuel(leader, Period.AUTO, 10)
    return fsm


def to(fsm, seconds):
    """Tick up to `seconds` after AUTO began, on the wall clock."""
    for k in range(fsm.tick + 1, round(seconds * HZ) + 1):
        fsm.update(k)
    return fsm


def test_three_seconds_lie_between_auto_and_teleop():
    """6.4: a 3-second delay between AUTO and TELEOP for scoring purposes."""
    fsm = match()
    for at, state, clock, paused in (
        (19.98, MatchState.AUTO, 19.98, False),
        (20.0, MatchState.AUTO, 20.0, True),
        (22.98, MatchState.AUTO, 20.0, True),
        (23.0, MatchState.TELEOP, 20.0, False),
        (23.02, MatchState.TELEOP, 20.02, False),
        (162.98, MatchState.TELEOP, 159.98, False),
        (163.0, MatchState.POST_MATCH, 160.0, False),
    ):
        to(fsm, at)
        assert (fsm.state, fsm.paused) == (state, paused), at
        assert fsm.t == pytest.approx(clock), at


def test_game_data_comes_at_the_start_of_teleop():
    """6.4.1: the data is relayed at the start of TELEOP."""
    fsm = to(match(), 22.98)
    assert fsm.game_data is None
    assert [e.type for e in fsm.update(1150)] == [
        EventType.GAME_DATA_LATCH, EventType.PERIOD_TRANSITION,
    ]  # fmt: skip
    assert fsm.game_data == "R" and fsm.period is Period.TRANSITION


def test_auto_fuel_is_counted_for_three_seconds_after_auto():
    """6.5: assessment continues for up to 3 seconds after 0:00 following AUTO."""
    fsm = to(match(), 40.0)
    for at in (19.0, 21.5, 23.0):
        assert fsm.register_fuel_arrival(B, at)
    assert fsm.register_fuel_arrival(B, 23.02)
    assert (fsm.score.scores[B].auto_fuel, fsm.score.scores[B].teleop_fuel) == (3, 1)


def test_a_hub_counts_for_three_seconds_after_it_goes_off_and_after_the_match():
    fsm = to(match(), 163.0)
    assert fsm.register_fuel_arrival(R, 36.0)  # SHIFT 1 begins 33 s after AUTO began
    assert not fsm.register_fuel_arrival(R, 36.02)
    assert fsm.register_fuel_arrival(R, 165.98)
    assert not fsm.register_fuel_arrival(R, 166.0)


@pytest.mark.parametrize("leader", [R, B])
def test_the_warning_is_the_three_seconds_before_a_hub_goes_off(leader):
    """Table 5-3: starts 3 seconds before and continues until deactivation or end of MATCH."""
    other = leader.opponent
    fsm = match(leader)
    seen = {R: [], B: []}
    for k in range(163 * HZ):
        fsm.update(k)
        for a in (R, B):
            if fsm.hub_status(a) is HubStatus.HUB_WARNING:
                assert fsm.hub_active(a)
                seen[a].append(k / HZ - 3.0)
    spans = {
        a: [(t[0], t[-1]) for t in np.split(np.array(s), np.flatnonzero(np.diff(s) > 0.03) + 1)]
        for a, s in seen.items()
    }
    assert np.allclose(spans[leader], [(27, 29.98), (77, 79.98), (157, 159.98)])
    assert np.allclose(spans[other], [(52, 54.98), (102, 104.98), (157, 159.98)])


def test_the_hub_is_off_right_after_its_warning():
    fsm = to(match(), 33.0)
    assert fsm.hub_status(R) is HubStatus.HUB_INACTIVE and not fsm.hub_active(R)
    assert fsm.hub_status(B) is HubStatus.HUB_ACTIVE
