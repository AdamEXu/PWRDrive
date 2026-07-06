"""Tests for pwrdrive.core.scoring (DESIGN §3.7 Part 2).

Parity target is the manual, not the robot repo (this logic does not exist in Java). Each
test cites the manual section it enforces (`docs/ground_truth/manual.md`).
"""

import pytest

from pwrdrive.core.scoring import (
    AUTO_TOWER_MAX_ROBOTS,
    Alliance,
    Card,
    EventTier,
    FoulLevel,
    Period,
    ScoreState,
    ScoringError,
)

R = Alliance.RED
B = Alliance.BLUE


# --------------------------------------------------------------------------------------
# Fuel points (manual §5 Table 6-4: 1 pt each, AUTO and TELEOP)
# --------------------------------------------------------------------------------------


def test_fuel_worth_one_point_both_phases():
    """Table 6-4 (p47): FUEL in an active HUB = 1 pt in AUTO and 1 pt in TELEOP."""
    s = ScoreState()
    s.add_fuel(R, Period.AUTO, 10)
    s.add_fuel(R, Period.SHIFT2, 5)
    assert s.scores[R].auto_fuel == 10
    assert s.scores[R].teleop_fuel == 5
    assert s.scores[R].fuel_points == 15  # 15 balls * 1 pt.


def test_fuel_period_bucketing():
    """AUTO vs TELEOP bucketing: any non-AUTO period lands in teleop_fuel."""
    s = ScoreState()
    for p in (Period.TRANSITION, Period.SHIFT1, Period.SHIFT4, Period.ENDGAME):
        s.add_fuel(B, p, 1)
    s.add_fuel(B, Period.AUTO, 3)
    assert s.scores[B].auto_fuel == 3
    assert s.scores[B].teleop_fuel == 4


def test_negative_fuel_rejected():
    s = ScoreState()
    with pytest.raises(ScoringError):
        s.add_fuel(R, Period.AUTO, -1)


# --------------------------------------------------------------------------------------
# Tower (manual §5 Table 6-4 + p46)
# --------------------------------------------------------------------------------------


def test_auto_tower_l1_worth_15():
    """Table 6-4: AUTO tower LEVEL 1 = 15 pts."""
    s = ScoreState()
    e = s.register_tower(R, robot=0, level=1, period=Period.AUTO)
    assert e.points == 15
    assert s.scores[R].tower_points == 15


def test_auto_tower_level_must_be_1():
    """Table 6-4: only LEVEL 1 is available in AUTO."""
    s = ScoreState()
    with pytest.raises(ScoringError):
        s.register_tower(R, robot=0, level=2, period=Period.AUTO)


def test_auto_tower_max_two_robots():
    """Table 6-4: max 2 robots may earn AUTO tower points."""
    s = ScoreState()
    s.register_tower(R, robot=0, level=1, period=Period.AUTO)
    s.register_tower(R, robot=1, level=1, period=Period.AUTO)
    assert AUTO_TOWER_MAX_ROBOTS == 2
    with pytest.raises(ScoringError):
        s.register_tower(R, robot=2, level=1, period=Period.AUTO)  # 3rd robot rejected.
    assert s.scores[R].tower_points == 30  # only the 2 that scored.


def test_auto_tower_cap_is_per_alliance():
    """The 2-robot AUTO cap is independent per alliance."""
    s = ScoreState()
    s.register_tower(R, robot=0, level=1, period=Period.AUTO)
    s.register_tower(R, robot=1, level=1, period=Period.AUTO)
    # Blue can still fill its own 2 slots.
    s.register_tower(B, robot=0, level=1, period=Period.AUTO)
    s.register_tower(B, robot=1, level=1, period=Period.AUTO)
    assert s.scores[B].tower_points == 30


def test_same_robot_cannot_double_auto_tower():
    s = ScoreState()
    s.register_tower(R, robot=0, level=1, period=Period.AUTO)
    with pytest.raises(ScoringError):
        s.register_tower(R, robot=0, level=1, period=Period.AUTO)


def test_teleop_tower_levels_10_20_30():
    """Table 6-4: TELEOP tower L1/L2/L3 = 10/20/30."""
    s = ScoreState()
    assert s.register_tower(R, 0, 1, Period.SHIFT1).points == 10
    assert s.register_tower(R, 1, 2, Period.SHIFT1).points == 20
    assert s.register_tower(R, 2, 3, Period.SHIFT1).points == 30
    assert s.scores[R].tower_points == 60


def test_teleop_one_level_per_robot():
    """p46: a robot may earn TELEOP tower points for only one LEVEL."""
    s = ScoreState()
    s.register_tower(R, robot=0, level=2, period=Period.SHIFT2)
    with pytest.raises(ScoringError):
        s.register_tower(R, robot=0, level=3, period=Period.SHIFT3)


def test_auto_scorer_still_teleop_eligible():
    """p46: a robot that scored AUTO tower (L1) is still eligible for TELEOP tower."""
    s = ScoreState()
    s.register_tower(R, robot=0, level=1, period=Period.AUTO)
    e = s.register_tower(R, robot=0, level=3, period=Period.ENDGAME)  # same robot, TELEOP.
    assert e.points == 30
    assert s.scores[R].tower_points == 15 + 30


def test_teleop_tower_bad_level_rejected():
    s = ScoreState()
    with pytest.raises(ScoringError):
        s.register_tower(R, robot=0, level=4, period=Period.SHIFT1)


# --------------------------------------------------------------------------------------
# Fouls (manual §5 Table 6-6: MINOR 5 / MAJOR 15 to opponent)
# --------------------------------------------------------------------------------------


def test_foul_credits_5_and_15_to_opponent():
    """Table 6-6: a foul against an alliance credits that alliance 5 (MINOR) / 15 (MAJOR)."""
    s = ScoreState()
    s.register_foul(against_alliance=R, level=FoulLevel.MINOR)
    s.register_foul(against_alliance=R, level=FoulLevel.MAJOR)
    assert s.scores[R].foul_points == 20
    assert s.scores[B].foul_points == 0


def test_foul_credits_affect_match_points_and_winner():
    """Foul credits count toward the beneficiary's match total (Table 6-6)."""
    s = ScoreState()
    s.add_fuel(R, Period.AUTO, 10)  # RED 10 pts.
    s.add_fuel(B, Period.AUTO, 12)  # BLUE 12 pts.
    assert s.match_points(B) > s.match_points(R)
    # 3 MAJOR fouls against RED = +45 -> RED now leads.
    for _ in range(3):
        s.register_foul(against_alliance=R, level=FoulLevel.MAJOR)
    assert s.match_points(R) == 10 + 45
    assert s.match_points(R) > s.match_points(B)


# --------------------------------------------------------------------------------------
# Flags: card / DISABLED / DQ / RP-ineligible (recorded fields, manual injection)
# --------------------------------------------------------------------------------------


def test_flag_injection_recorded():
    s = ScoreState()
    s.set_card(R, Card.YELLOW)
    s.set_disabled(R)
    s.set_rp_ineligible(B)
    assert s.scores[R].card is Card.YELLOW
    assert s.scores[R].disabled is True
    assert s.scores[B].rp_ineligible is True


def test_dq_zeroes_match_points():
    """Table 6-6: DISQUALIFIED -> 0 MATCH points (Qual)."""
    s = ScoreState()
    s.add_fuel(R, Period.AUTO, 50)
    assert s.match_points(R) == 50
    s.set_disqualified(R)
    assert s.match_points(R) == 0


# --------------------------------------------------------------------------------------
# Ranking points (manual §5 Table 6-5 thresholds; win 3 / tie 1)
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "tier,energized_thr,supercharged_thr",
    [
        (EventTier.REGIONAL_DISTRICT, 100, 360),
        (EventTier.DISTRICT_CHAMP, 240, 360),
        (EventTier.CHAMPIONSHIP, 360, 500),
    ],
)
def test_rp_thresholds_per_tier_exact_equality(tier, energized_thr, supercharged_thr):
    """Table 6-5 (p48): thresholds differ per tier and are inclusive (>=). Test at exactly
    the threshold (equality must earn the RP) and one below (must not)."""
    # Exactly ENERGIZED threshold: earns ENERGIZED, not SUPERCHARGED.
    s = ScoreState(event_tier=tier)
    s.add_fuel(R, Period.TRANSITION, energized_thr)
    rp = s.ranking_points(R)
    assert rp.energized is True
    assert rp.supercharged is (energized_thr >= supercharged_thr)

    # One below ENERGIZED: neither.
    s2 = ScoreState(event_tier=tier)
    s2.add_fuel(R, Period.TRANSITION, energized_thr - 1)
    rp2 = s2.ranking_points(R)
    assert rp2.energized is False
    assert rp2.supercharged is False

    # Exactly SUPERCHARGED threshold: both.
    s3 = ScoreState(event_tier=tier)
    s3.add_fuel(R, Period.TRANSITION, supercharged_thr)
    rp3 = s3.ranking_points(R)
    assert rp3.energized is True
    assert rp3.supercharged is True


def test_traversal_rp_threshold_50_exact():
    """Table 6-5: TRAVERSAL = 50 tower points, all tiers; inclusive (>=)."""
    # 50 tower points from tower entries: L2 (20) + L3 (30) = 50.
    s = ScoreState()
    s.register_tower(R, 0, 2, Period.SHIFT1)
    s.register_tower(R, 1, 3, Period.SHIFT1)
    assert s.scores[R].tower_points == 50
    assert s.ranking_points(R).traversal is True

    # 49 tower points: below threshold.
    s2 = ScoreState()
    s2.register_tower(R, 0, 3, Period.SHIFT1)  # 30
    s2.register_tower(R, 1, 1, Period.SHIFT1)  # 10 -> 40
    assert s2.ranking_points(R).traversal is False


def test_win_tie_rp():
    """Table 6-4: win = 3 RP, tie = 1 RP (>= opponent match points)."""
    # RED wins.
    s = ScoreState()
    s.add_fuel(R, Period.AUTO, 30)
    s.add_fuel(B, Period.AUTO, 10)
    assert s.ranking_points(R).win is True
    assert s.ranking_points(R).total >= 3  # win + any bonuses.
    assert s.ranking_points(B).win is False
    assert s.ranking_points(B).tie is False

    # Tie -> both get 1 (plus any bonuses).
    s2 = ScoreState()
    s2.add_fuel(R, Period.AUTO, 10)
    s2.add_fuel(B, Period.AUTO, 10)
    assert s2.ranking_points(R).tie is True
    assert s2.ranking_points(B).tie is True


def test_rp_ineligible_overrides_all():
    """Table 6-6: ALLIANCE ineligible for RP overrides any RP otherwise earned."""
    s = ScoreState(event_tier=EventTier.REGIONAL_DISTRICT)
    s.add_fuel(R, Period.AUTO, 500)  # would earn win + energized + supercharged.
    s.register_tower(R, 0, 2, Period.SHIFT1)
    s.register_tower(R, 1, 3, Period.SHIFT1)  # would earn traversal too.
    assert s.ranking_points(R).total > 0
    s.set_rp_ineligible(R)
    rp = s.ranking_points(R)
    assert rp.total == 0
    assert not (rp.energized or rp.supercharged or rp.traversal or rp.win or rp.tie)


def test_dq_zeroes_rp():
    """Table 6-6: DISQUALIFIED -> 0 RP in Qual."""
    s = ScoreState()
    s.add_fuel(R, Period.AUTO, 500)
    s.set_disqualified(R)
    assert s.ranking_points(R).total == 0


def test_full_rp_stack_regional():
    """A dominant RED at a regional: win (3) + energized + supercharged + traversal = 6."""
    s = ScoreState(event_tier=EventTier.REGIONAL_DISTRICT)
    s.add_fuel(R, Period.AUTO, 100)
    s.add_fuel(R, Period.SHIFT1, 260)  # total 360 fuel -> energized(100) + supercharged(360).
    s.register_tower(R, 0, 2, Period.SHIFT1)
    s.register_tower(R, 1, 3, Period.SHIFT1)  # 50 tower -> traversal.
    s.add_fuel(B, Period.AUTO, 5)  # RED wins.
    rp = s.ranking_points(R)
    assert (rp.win, rp.energized, rp.supercharged, rp.traversal) == (True, True, True, True)
    assert rp.total == 6
