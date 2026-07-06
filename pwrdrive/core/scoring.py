"""Part 2 -- sim-native point scoring (DESIGN §3.7).

Target: manual Tables 6-4 / 6-5 (`docs/ground_truth/manual.md` §5). This logic does NOT
exist in the robot repo, so there is no Java parity target -- the manual is authoritative.

This module owns the complete ScoreState data model even where the mechanics that would
feed it are stubbed (tower entries, fouls, cards/DQ are injection hooks in v1). It knows
nothing about the FSM clock: it records fuel/tower/foul events tagged with the period they
were assessed under, and computes match points and ranking points on demand. `match.py`
drives it (deciding *when* a fuel arrival is assessed and under which period/hub state);
`scoring.py` only tallies.

Purity: stdlib + numpy only. No imports from the rest of pwrdrive. Any RNG is injected.

Manual references (all `docs/ground_truth/manual.md`):
  §5 Table 6-4 (p47)  -- fuel 1 pt (AUTO+TELEOP), tower AUTO L1 15 / TELEOP L1/2/3 10/20/30
  §5 "What counts"    -- AUTO tower max 2 robots; one TELEOP level per robot;
                         AUTO scorer still TELEOP-eligible (p46)
  §5 Table 6-5 (p48)  -- RP thresholds by event tier
  §5 Table 6-6 (p49)  -- MINOR 5 / MAJOR 15 foul credit to opponent; DQ / RP-ineligible
  §5 RP (p47)         -- ENERGIZED / SUPERCHARGED / TRAVERSAL; win 3 / tie 1
"""

from __future__ import annotations

import enum
from dataclasses import dataclass, field

# --------------------------------------------------------------------------------------
# Enums
# --------------------------------------------------------------------------------------


class Alliance(enum.Enum):
    """The two alliances. Values chosen to match the game-data letters (`match.py`)."""

    RED = "R"
    BLUE = "B"

    @property
    def opponent(self) -> Alliance:
        return Alliance.BLUE if self is Alliance.RED else Alliance.RED


class Period(enum.Enum):
    """Assessment periods. AUTO vs TELEOP is the only distinction scoring cares about,
    but the finer TELEOP shifts are carried so events attribute to the exact phase for
    the recording event stream (DESIGN §6)."""

    AUTO = "AUTO"
    TRANSITION = "TRANSITION"
    SHIFT1 = "SHIFT1"
    SHIFT2 = "SHIFT2"
    SHIFT3 = "SHIFT3"
    SHIFT4 = "SHIFT4"
    ENDGAME = "ENDGAME"

    @property
    def is_auto(self) -> bool:
        return self is Period.AUTO


class FoulLevel(enum.Enum):
    """Manual Table 6-6 (p49): foul credit to the *opponent's* match total."""

    MINOR = "MINOR"
    MAJOR = "MAJOR"


class Card(enum.Enum):
    """Manual p49-50. YELLOW is a warning (no direct score effect); RED disqualifies."""

    NONE = "NONE"
    YELLOW = "YELLOW"
    RED = "RED"


class EventTier(enum.Enum):
    """Selects the Table 6-5 (p48) RP threshold row."""

    REGIONAL_DISTRICT = "REGIONAL_DISTRICT"
    DISTRICT_CHAMP = "DISTRICT_CHAMP"
    CHAMPIONSHIP = "CHAMPIONSHIP"


# --------------------------------------------------------------------------------------
# Constants (manual §5)
# --------------------------------------------------------------------------------------

FUEL_POINTS = 1  # Table 6-4: 1 pt in an active HUB, both AUTO and TELEOP.

# Tower points by (period_is_auto, level).
TOWER_AUTO_L1 = 15
TOWER_TELEOP = {1: 10, 2: 20, 3: 30}
AUTO_TOWER_MAX_ROBOTS = 2  # Table 6-4: max 2 robots may earn AUTO tower points.

FOUL_CREDIT = {FoulLevel.MINOR: 5, FoulLevel.MAJOR: 15}  # Table 6-6.

# Table 6-5 (p48): (ENERGIZED fuel threshold, SUPERCHARGED fuel threshold).
RP_FUEL_THRESHOLDS = {
    EventTier.REGIONAL_DISTRICT: (100, 360),
    EventTier.DISTRICT_CHAMP: (240, 360),
    EventTier.CHAMPIONSHIP: (360, 500),
}
TRAVERSAL_TOWER_THRESHOLD = 50  # Table 6-5: 50 tower points, all tiers.

WIN_RP = 3
TIE_RP = 1


# --------------------------------------------------------------------------------------
# Records
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class TowerEntry:
    """One robot's tower score in one period. A robot may hold at most one AUTO entry
    (L1 only) and one TELEOP entry (L1/2/3). AUTO and TELEOP are independent (p46)."""

    robot: int
    level: int
    period: Period  # AUTO or one of the TELEOP shifts (only is_auto matters for points).

    @property
    def points(self) -> int:
        if self.period.is_auto:
            return TOWER_AUTO_L1
        return TOWER_TELEOP[self.level]


@dataclass(frozen=True)
class FoulCredit:
    """A foul committed *against* an alliance -> credit to that alliance's match total.
    (Manual phrasing is "credit to the opponent"; we store it against the beneficiary.)"""

    beneficiary: Alliance
    level: FoulLevel

    @property
    def points(self) -> int:
        return FOUL_CREDIT[self.level]


@dataclass
class AllianceScore:
    """Per-alliance mutable tally. Fuel is bucketed by phase; tower/foul are lists so the
    caps and per-robot rules can be re-derived and audited."""

    auto_fuel: int = 0
    teleop_fuel: int = 0
    tower_entries: list[TowerEntry] = field(default_factory=list)
    foul_credits: list[FoulCredit] = field(default_factory=list)

    # Recorded flags (manual injection in v1; DESIGN §3.7). Card/DISABLED/DQ are
    # per-alliance here; the FSM/app can also track per-robot and roll up.
    card: Card = Card.NONE
    disabled: bool = False
    disqualified: bool = False
    rp_ineligible: bool = False

    @property
    def fuel_points(self) -> int:
        return (self.auto_fuel + self.teleop_fuel) * FUEL_POINTS

    @property
    def tower_points(self) -> int:
        return sum(e.points for e in self.tower_entries)

    @property
    def foul_points(self) -> int:
        return sum(c.points for c in self.foul_credits)

    @property
    def match_points(self) -> int:
        """Total match points. DQ zeroes the alliance (manual Table 6-6, Qual: 0 pts)."""
        if self.disqualified:
            return 0
        return self.fuel_points + self.tower_points + self.foul_points


class ScoringError(ValueError):
    """Raised on an illegal scoring registration (cap violation, bad level, etc.)."""


# --------------------------------------------------------------------------------------
# ScoreState
# --------------------------------------------------------------------------------------


@dataclass
class RankingPoints:
    """Result of RP computation for one alliance (manual §5)."""

    energized: bool
    supercharged: bool
    traversal: bool
    win: bool
    tie: bool
    total: int


class ScoreState:
    """Complete two-part scoring data model (DESIGN §3.7 Part 2).

    Fuel is registered by `match.py` *after* it has decided the ball is scored and under
    which period. Tower / foul / flag entries are injection hooks. All point and RP
    computation is pure and derived on demand.
    """

    def __init__(self, event_tier: EventTier = EventTier.REGIONAL_DISTRICT) -> None:
        self.event_tier = event_tier
        self.scores: dict[Alliance, AllianceScore] = {
            Alliance.RED: AllianceScore(),
            Alliance.BLUE: AllianceScore(),
        }

    # -- fuel --------------------------------------------------------------------------

    def add_fuel(self, alliance: Alliance, period: Period, count: int = 1) -> None:
        """Credit `count` scored fuel to `alliance`, bucketed by AUTO vs TELEOP.

        `match.py` calls this only for fuel that actually scored (own hub active or in a
        grace window). The period is whichever the ball was *assessed* under, so an
        in-flight ball latched into the post-AUTO window lands in `auto_fuel`."""
        if count < 0:
            raise ScoringError("fuel count must be non-negative")
        s = self.scores[alliance]
        if period.is_auto:
            s.auto_fuel += count
        else:
            s.teleop_fuel += count

    # -- tower -------------------------------------------------------------------------

    def register_tower(
        self, alliance: Alliance, robot: int, level: int, period: Period
    ) -> TowerEntry:
        """Record a tower level for a robot (DESIGN §3.7 hook; no climb mechanics in v1).

        Enforces manual §5 rules:
          * AUTO: level must be 1, and at most 2 robots per alliance may earn AUTO tower.
          * TELEOP: level in {1,2,3}; one level per robot per TELEOP.
          * A robot that scored AUTO tower is still eligible for a TELEOP entry (p46).
        """
        s = self.scores[alliance]
        if period.is_auto:
            if level != 1:
                raise ScoringError("AUTO tower is LEVEL 1 only (manual Table 6-4)")
            auto_entries = [e for e in s.tower_entries if e.period.is_auto]
            if any(e.robot == robot for e in auto_entries):
                raise ScoringError(f"robot {robot} already has an AUTO tower entry")
            if len(auto_entries) >= AUTO_TOWER_MAX_ROBOTS:
                raise ScoringError(
                    f"AUTO tower cap: at most {AUTO_TOWER_MAX_ROBOTS} robots (manual Table 6-4)"
                )
        else:
            if level not in TOWER_TELEOP:
                raise ScoringError("TELEOP tower level must be 1, 2, or 3")
            if any(not e.period.is_auto and e.robot == robot for e in s.tower_entries):
                raise ScoringError(
                    f"robot {robot} already has a TELEOP tower entry (one level per robot)"
                )
        entry = TowerEntry(robot=robot, level=level, period=period)
        s.tower_entries.append(entry)
        return entry

    # -- fouls -------------------------------------------------------------------------

    def register_foul(self, against_alliance: Alliance, level: FoulLevel) -> FoulCredit:
        """A foul committed *against* `against_alliance` -> credit to that alliance's
        match total (manual Table 6-6: MINOR 5 / MAJOR 15 to the opponent)."""
        credit = FoulCredit(beneficiary=against_alliance, level=level)
        self.scores[against_alliance].foul_credits.append(credit)
        return credit

    # -- injectable flags (recorded fields; manual injection in v1) --------------------

    def set_card(self, alliance: Alliance, card: Card) -> None:
        self.scores[alliance].card = card

    def set_disabled(self, alliance: Alliance, disabled: bool = True) -> None:
        self.scores[alliance].disabled = disabled

    def set_disqualified(self, alliance: Alliance, disqualified: bool = True) -> None:
        self.scores[alliance].disqualified = disqualified

    def set_rp_ineligible(self, alliance: Alliance, ineligible: bool = True) -> None:
        self.scores[alliance].rp_ineligible = ineligible

    # -- derived totals ----------------------------------------------------------------

    def match_points(self, alliance: Alliance) -> int:
        return self.scores[alliance].match_points

    def total_fuel(self, alliance: Alliance) -> int:
        s = self.scores[alliance]
        return s.auto_fuel + s.teleop_fuel

    # -- ranking points ----------------------------------------------------------------

    def ranking_points(self, alliance: Alliance) -> RankingPoints:
        """Compute RP for `alliance` (manual §5, Table 6-5 thresholds by event tier).

        ENERGIZED / SUPERCHARGED: active-hub fuel >= threshold (>= is inclusive: exactly
        the threshold earns the RP). TRAVERSAL: tower points >= 50. Win = 3 RP, tie = 1
        (>= opponent match points). RP-ineligible or DQ overrides all to 0."""
        s = self.scores[alliance]
        opp = self.scores[alliance.opponent]

        energized_thr, supercharged_thr = RP_FUEL_THRESHOLDS[self.event_tier]
        fuel = s.auto_fuel + s.teleop_fuel

        energized = fuel >= energized_thr
        supercharged = fuel >= supercharged_thr
        traversal = s.tower_points >= TRAVERSAL_TOWER_THRESHOLD

        my_mp = s.match_points
        opp_mp = opp.match_points
        win = my_mp > opp_mp
        tie = my_mp == opp_mp

        total = 0
        total += WIN_RP if win else (TIE_RP if tie else 0)
        total += int(energized) + int(supercharged) + int(traversal)

        # RP-ineligible (manual Table 6-6) or DQ (0 RP in Qual) overrides everything.
        if s.rp_ineligible or s.disqualified:
            return RankingPoints(
                energized=False,
                supercharged=False,
                traversal=False,
                win=False,
                tie=False,
                total=0,
            )

        return RankingPoints(
            energized=energized,
            supercharged=supercharged,
            traversal=traversal,
            win=win,
            tie=tie,
            total=total,
        )
