"""The fouls of the 2026 manual (TU22), from its wording. `core.fouls` alone first, then in whole
simulators, on the default field: `core.sim` and `sim2d.match` through `simref`."""

import math

import numpy as np
import pytest

from pwrdrive.config.models import Config
from pwrdrive.core import fouls as fl
from pwrdrive.core.model import load_field

RED, BLUE = fl.RED, fl.BLUE
FIELD = load_field(Config().field_file)
RULES = fl.rules(Config(), FIELD)
SECOND = 50
MID = float(FIELD.center[0])
OPEN = (MID, 4.0345, 0.0)
ARM = 0.18  # how far a lowered intake is beyond the bumpers
WALL = float(FIELD.width) - 0.05 - RULES.half[0]  # y of a robot on the guardrail


class Referee:
    """Robots put by hand: `vel`, `cmd`, `touch` hold until changed, and `at` moves with `vel`."""

    def __init__(self, *sides, auto=False, elapsed=60.0):
        n = self.n = len(sides)
        self.side, self.auto, self.elapsed = np.array(sides, np.int64), auto, elapsed
        self.at = np.array([[2.0 + 3 * i, 7.0, 0.0] for i in range(n)])
        self.vel, self.cmd = np.zeros((n, 2)), np.zeros((n, 2))
        self.touch, self.arm, self.upright = np.zeros((n, n), bool), np.zeros(n), np.ones(n)
        self.book, self.said, self.live = fl.book(1, n, 8), [], True
        self.owner = np.full(8, -1, np.int64)

    def meet(self, a, b, on=True):
        self.touch[a, b] = self.touch[b, a] = on

    def run(self, seconds=0.02):
        """The calls made in that time, as (kind, robot, points, card)."""
        said = []
        for _ in range(round(seconds * SECOND)):
            self.book.calls_n[:] = 0
            self.at[:, :2] += self.vel * fl.DT
            fl.tick(self.book, RULES, 0, self.n, self.live, self.auto, self.elapsed, self.side,
                    self.at, self.vel, self.cmd, self.touch, self.arm, self.upright,
                    self.owner)  # fmt: skip
            for kind, robot, _, points, card in self.book.calls[0, : self.book.calls_n[0]]:
                said.append((fl.KINDS[kind], int(robot), int(points), int(card)))
        self.said += said
        return said

    @property
    def points(self):
        return self.book.points[0].tolist()


MINOR, MAJOR = 5, 15
NONE, YELLOW, RED_CARD = 0, 1, 2


# --- G418: pins ---------------------------------------------------------------------------


def pinned(trapped=True, **kw):
    """Blue robot 0 pushes red robot 1 against the guardrail."""
    r = Referee(BLUE, RED, **kw)
    y = WALL if trapped else 5.0
    r.at[:] = (8.0, y - 0.92, 0.0), (8.0, y, 0.0)
    r.cmd[0] = 0.0, 2.0
    r.meet(0, 1)
    return r


def test_a_pin_of_three_seconds_is_legal_and_a_longer_one_a_minor():
    r = pinned()
    assert r.run(3.0) == []
    assert r.run() == [("G418", 0, MINOR, NONE)]
    assert r.points == [5, 0]


def test_a_robot_held_from_the_first_tick_with_velocities_in_three_dimensions():
    r = pinned()
    fl.tick(r.book, RULES, 0, 2, True, False, 60.0, r.side, r.at, np.zeros((2, 3)), r.cmd, r.touch,
            r.arm, r.upright, r.owner)  # fmt: skip
    assert r.book.held[0, 0, 1] == 1.0


def test_every_three_seconds_more_is_a_major_and_past_fifteen_a_yellow_card():
    r = pinned()
    r.run(3.02)
    assert r.run(2.98) == []
    assert r.run() == [("G418", 0, MAJOR, NONE)]
    assert r.run(9.0) == [("G418", 0, MAJOR, NONE)] * 2 + [("G418", 0, MAJOR, YELLOW)]
    assert r.points == [5 + 4 * 15, 0]
    assert r.book.count[0, 0, fl.G418] == 5 and not r.book.count[0, 1].any()


@pytest.mark.parametrize("way", [(0.0, 0.0), (3.0, 0.0), (0.0, -3.0), (-2.0, -2.0), (0.0, 3.0)])
def test_the_way_the_pinned_robot_wants_to_go_does_not_matter(way):
    r = pinned()
    r.cmd[1] = way
    assert r.run(3.02) == [("G418", 0, MINOR, NONE)]


def test_a_robot_held_in_the_open_by_a_push_in_its_side_is_pinned():
    r = pinned(trapped=False)
    r.cmd[1] = 3.0, 0.0
    assert r.run(3.02) == [("G418", 0, MINOR, NONE)]


def test_the_lightest_push_holds_a_robot_on_the_guardrail():
    r = pinned()
    r.cmd[0] = 0.0, 0.1
    assert r.run(3.02) == [("G418", 0, MINOR, NONE)]


@pytest.mark.parametrize("on, off", [(0.44, 0.46), (0.1, 0.12), (0.9, 0.6), (0.3, 0.62)])
def test_a_pin_in_pulses_is_a_pin(on, off):
    r = pinned()
    for _ in range(round(15.0 / (on + off))):
        r.meet(0, 1)
        r.cmd[0] = 0.0, 2.0
        r.run(on)
        r.cmd[0] = 0.0, 0.0
        r.run(off)
    assert r.book.count[0, 0, fl.G418] >= 3 and not r.book.count[0, 1].any()


def test_sliding_slowly_along_the_guardrail_is_no_way_out():
    r = pinned()
    r.vel[:] = 0.55, 0.0
    r.cmd[1] = 3.0, 0.0
    assert r.run(3.02) == [("G418", 0, MINOR, NONE)]


def test_dragging_the_robot_72_inches_and_holding_it_there_is_a_new_pin():
    r = pinned()
    r.vel[:] = 0.7, 0.0
    r.run(2.8)
    r.vel[:] = 0.0
    assert r.run(4.0) == [("G418", 0, MINOR, NONE)]


def test_two_robots_that_take_turns_hold_one_pin():
    r = Referee(BLUE, BLUE, RED)
    r.at[:] = (7.5, WALL - 0.92, 0.0), (8.5, WALL - 0.92, 0.0), (8.0, WALL, 0.0)
    for k in range(4):
        r.cmd[k % 2], r.cmd[1 - k % 2] = (0.0, 2.0), (0.0, 0.0)
        r.meet(k % 2, 2)
        r.meet(1 - k % 2, 2, False)
        r.run(2.0)
    assert r.points[0] >= 5 + 15


def came_to(r, a, b, speed=2.0):
    """Robot a drives `speed` at b, which stands, until they touch."""
    way = r.at[b, :2] - r.at[a, :2]
    way /= np.hypot(*way)
    r.at[a, :2] = r.at[b, :2] - way * (0.92 + speed)
    r.vel[a] = r.cmd[a] = way * speed
    r.run(1.0)
    r.vel[a] = 0.0
    r.meet(a, b)


def test_in_the_open_the_one_that_came_holds_the_other_unless_both_only_shove():
    for a, b in ((0, 1), (1, 0)):
        for away, said in ((3.0, [("G418", a, MINOR, NONE)]), (0.0, [])):
            r = Referee(BLUE, RED)
            r.at[:, :2] = (7.0, 4.0), (9.0, 4.0)
            came_to(r, a, b)
            sign = 1 - 2 * a
            r.cmd[a], r.cmd[b] = (3.0 * sign, 0.0), (-2.0 * sign, away)
            assert r.run(3.02) == said


def test_a_robot_that_leaves_the_guardrail_does_not_pin_the_one_in_its_way():
    r = Referee(BLUE, RED)
    r.at[:, :2] = (8.0, WALL - 1.0), (8.0, WALL)
    r.vel[1] = r.cmd[1] = 0.0, -1.0
    r.run(0.08)
    r.meet(0, 1)
    r.vel[:] = 0.0, -0.25
    for _ in range(20):
        r.cmd[0] = 0.0, 3.0
        r.run(0.44)
        r.cmd[0] = 0.0, 0.0
        r.run(0.46)
    assert not r.book.count[0, 1].any()


def test_a_pin_against_a_third_robot_counts():
    r = Referee(BLUE, RED, RED)
    r.at[:] = (7.1, 4.0, 0.0), (8.02, 4.0, 0.0), (8.94, 4.0, 0.0)
    r.cmd[0] = 2.0, 0.0
    r.meet(0, 1)
    r.meet(1, 2)
    assert r.run(3.02) == [("G418", 0, MINOR, NONE)]


@pytest.mark.parametrize(
    "why", ["shoving match", "moving", "driving on", "partners", "parked in the way", "gap",
            "idle at the guardrail", "a short push", "leaving along the guardrail"],
)  # fmt: skip
def test_what_is_not_a_pin(why):
    r = pinned(trapped=False)
    r.cmd[1] = 0.0, -2.0
    if why == "moving":
        r.cmd[1], r.vel[:] = (0.0, 0.0), (0.0, 0.3)
        assert r.run(5.0) == []
        return
    if why == "driving on":
        r.cmd[1], r.vel[:] = (2.0, 0.0), (0.0, 0.0)
        r.vel[1] = 1.6, 0.0
        assert r.run(3.1) == []
        return
    if why == "partners":
        r = pinned()
        r.side[:] = BLUE
    if why == "parked in the way":  # 1 drives into 0, which only stands there
        r.cmd[0] = 0.0
    if why == "gap":
        r = pinned()
        r.meet(0, 1, False)
    if why == "idle at the guardrail":  # 1 has it behind and drives into 0
        r = pinned()
        r.cmd[:] = (0.0, 0.0), (0.0, -3.0)
    if why == "a short push":
        r = pinned()
        assert r.run(0.8) == []
        r.cmd[0] = 0.0
    if why == "leaving along the guardrail":
        r = pinned()
        r.cmd[1] = r.vel[1] = 2.0, 0.0
        assert r.run(0.5) == []
        r.meet(0, 1, False)
        assert r.run(2.5) == []
        return
    assert r.run(10.0) == []


def test_the_robot_that_pushes_with_the_guardrail_beside_it_is_the_one_that_holds():
    r = Referee(BLUE, RED)
    r.at[:, :2] = (6.0, WALL), (8.0, WALL - 0.2)
    came_to(r, 0, 1)
    r.cmd[0], r.cmd[1] = (3.0, 0.5), (0.0, 0.0)
    said = r.run(20.0)
    assert said and {k[:2] for k in said} == {("G418", 0)}


def test_a_partner_that_pushes_the_robot_in_the_way_makes_it_a_pin():
    r = Referee(BLUE, BLUE, RED)
    r.at[:] = (8.0, WALL - 0.92, 0.0), (8.0, WALL - 1.84, 0.0), (8.0, WALL, 0.0)
    r.meet(0, 1)
    r.meet(0, 2)
    r.cmd[1], r.cmd[2] = (0.0, 2.0), (0.0, -3.0)
    assert r.run(3.1) == [("G418", 0, MINOR, NONE)]


def test_a_robot_that_slips_behind_a_pushing_one_and_barely_tries_is_not_pinned():
    r = Referee(BLUE, RED)
    r.at[:] = (8.0, WALL - 0.92, 0.0), (6.0, WALL, 0.0)
    r.vel[1] = 2.0, 0.0
    r.run(1.0)
    r.vel[1] = 0.0
    r.meet(0, 1)
    r.cmd[0], r.cmd[1] = (0.0, 1.5), (0.2, 0.0)
    assert r.run(10.0) == []


def test_a_robot_that_drives_into_the_guardrail_itself_is_not_held_by_the_one_it_came_to():
    r = Referee(BLUE, RED)
    r.at[:, :2] = (8.0, WALL - 0.92), (6.0, WALL)
    r.vel[1] = 2.0, 0.0
    r.run(1.0)
    r.vel[1] = 0.0
    r.meet(0, 1)
    r.cmd[0], r.cmd[1] = (0.0, 1.5), (0.0, 3.0)
    assert r.run(10.0) == []


def test_the_count_waits_while_the_held_robot_holds_the_other():
    r = pinned()
    r.run(2.6)
    r.at[:, 1] = WALL, WALL - 0.92
    r.cmd[0], r.cmd[1] = (3.0, 0.0), (0.0, 3.0)
    said = r.run(3.1)
    assert [k for k in said if k[1] == 0] == [] and said


def test_a_robot_shoved_into_an_opponent_holds_nobody():
    r = Referee(RED, BLUE, RED)
    r.at[:] = (8.0, WALL - 1.84, 0.0), (8.0, WALL - 0.92, 0.0), (8.0, WALL, 0.0)
    r.meet(0, 1)
    r.meet(1, 2)
    r.cmd[0], r.cmd[1], r.cmd[2] = (0.0, 3.0), (2.0, 0.0), (3.0, 0.0)
    said = r.run(6.1)
    assert {k[:2] for k in said} == {("G418", 0)}


def test_backing_off_less_than_72_inches_does_not_end_the_count():
    r = pinned()
    r.run(2.0)
    r.meet(0, 1, False)
    r.at[0, 1] = r.at[1, 1] - 0.9144 - 1.82
    assert r.run(1.0) == []
    assert r.run() == [("G418", 0, MINOR, NONE)]


def test_separated_by_72_inches_the_count_pauses_and_then_resumes():
    r = pinned()
    near = r.at.copy()
    r.run(2.0)
    r.meet(0, 1, False)
    r.at[0, 1] = r.at[1, 1] - 0.9144 - 1.84
    assert r.run(3.0) == []
    r.at[:] = near
    r.cmd[:] = 0.0
    assert r.run(1.0) == []
    assert r.run() == [("G418", 0, MINOR, NONE)]


def test_separated_for_more_than_three_seconds_the_count_ends():
    r = pinned()
    near = r.at.copy()
    r.run(2.0)
    r.meet(0, 1, False)
    r.at[0, 1] = r.at[1, 1] - 0.9144 - 1.84
    r.run(3.02)
    r.at[:] = near
    r.meet(0, 1)
    assert r.run(3.0) == []
    assert r.run() == [("G418", 0, MINOR, NONE)]


def test_either_robot_72_inches_from_where_the_pin_began_ends_it_too():
    r = pinned()
    r.run(2.0)
    r.at[:, 0] += 1.84
    r.cmd[0] = 0.0
    assert r.run(7.0) == []


def test_the_count_ends_when_the_pinning_robot_gets_pinned():
    r = Referee(BLUE, RED, RED)
    r.at[:] = (8.0, WALL - 0.92, 0.0), (8.0, WALL, 0.0), (8.0, WALL - 1.84, 0.0)
    r.cmd[0] = 0.0, 2.0
    r.meet(0, 1)
    r.run(2.5)
    r.cmd[0], r.cmd[2] = (2.0, 0.0), (0.0, 2.0)
    r.meet(0, 2)
    assert r.run(3.0) == []
    assert ("G418", 2, MINOR, NONE) in r.run(0.1)
    assert not r.book.count[0, 0].any()


def test_a_robot_that_has_fallen_over_is_not_pinned():
    r = pinned()
    r.run(2.5)
    r.upright[1] = 0.0
    assert r.run(20.0) == []
    r.upright[1] = 1.0
    assert r.run(2.9) == []
    assert r.run(0.2) == [("G418", 0, MINOR, NONE)]


def test_the_count_of_a_fallen_robot_ends_when_an_opponent_holds_it():
    r = Referee(BLUE, RED, RED)
    r.at[:] = (8.0, WALL - 0.92, 0.0), (8.0, WALL, 0.0), (8.0, WALL - 1.84, 0.0)
    r.cmd[0] = 0.0, 2.0
    r.meet(0, 1)
    r.run(2.5)
    r.upright[0] = 0.0
    r.cmd[0], r.cmd[2] = (2.0, 0.0), (0.0, 2.0)
    r.meet(0, 2)
    r.run(0.1)
    assert r.book.pin[0, 0, 1] == 0


# --- G403: AUTO -----------------------------------------------------------------------------


def across(x, auto=True):
    r = Referee(BLUE, RED, auto=auto, elapsed=5.0 if auto else 40.0)
    r.at[:] = (x, 2.0, 0.0), (x + 0.95, 2.0, 0.0)
    return r


def test_in_auto_completely_across_the_centre_line_is_a_major():
    half = RULES.half[0]
    assert across(MID + half - 0.01).run(2.0) == []
    assert across(MID + half + 0.01).run(2.0) == [("G403", 0, MAJOR, NONE)]
    assert across(MID + half + 0.01, auto=False).run(2.0) == []


def test_each_contact_beyond_the_line_is_another_major_and_brings_no_card():
    r = Referee(BLUE, RED, RED, auto=True, elapsed=5.0)
    r.at[:, :2] = (MID + 1.0, 2.0), (MID + 1.95, 2.0), (MID + 1.0, 3.0)
    r.meet(0, 1)
    assert r.run(2.0) == [("G403", 0, MAJOR, NONE)] * 2
    r.meet(0, 2)
    assert r.run(2.0) == [("G403", 0, MAJOR, NONE)]
    assert r.points == [45, 0] and not r.book.card.any()


def test_a_second_contact_counts_only_when_the_robot_across_drives_into_it():
    for a, b, calls in ((0, 1, 1), (1, 0, 0)):
        r = across(MID + 2.0)
        r.at[1, 0] = MID + 4.0
        came_to(r, 0, 1)
        r.run()
        r.meet(0, 1, False)
        r.said.clear()
        came_to(r, a, b, 1.0)
        assert len(r.run()) == calls


def test_a_robot_shoved_over_the_centre_line_is_not_charged():
    r = Referee(BLUE, RED, auto=True, elapsed=5.0)
    r.at[:, :2] = (MID + 0.3, 2.0), (MID - 0.6, 2.0)
    r.meet(0, 1)
    r.cmd[1], r.vel[:] = (3.0, 0.0), (0.5, 0.0)
    r.at[1, 0] = MID - 0.62
    assert [k for k in r.run(1.0) if k[1] == 0] == []


def test_contact_at_the_centre_line_in_auto_is_legal():
    r = across(MID)
    r.meet(0, 1)
    r.cmd[0] = 3.0, 0.0
    assert r.run(2.0) == []


def test_a_robot_shoved_over_the_line_and_left_there_is_free_until_it_drives_on():
    r = across(MID - 0.5)
    r.side[:] = RED, BLUE
    r.at[:, 0] = MID - 0.3, MID + 0.62
    r.meet(0, 1)
    r.cmd[1], r.vel[:] = (-3.0, 0.0), (-0.5, 0.0)
    r.run(1.0)
    r.vel[:], r.cmd[1] = 0.0, 0.0
    assert [k for k in r.run(4.0) if k[1] == 0] == []
    r.cmd[0] = -1.0, 0.0
    assert [k[:2] for k in r.run()][0] == ("G403", 0)


# --- G415, G416: damage ---------------------------------------------------------------------


def hit(speeds, x=MID, harm=0.5, whose=1, by_arm=False, arms=(0.0, ARM), before=1.0, **kw):
    """Blue 0 on the left and red 1 drive at these speeds towards each other; the arm of `whose`
    is damaged where they meet."""
    r = Referee(BLUE, RED, **kw)
    r.arm[:] = arms
    apart = 0.93 + max(arms)
    r.at[:] = (x - apart / 2.0 - speeds[0] * before, 4.0, 0.0), (0.0, 4.0, math.pi)
    r.at[1, 0] = x + apart / 2.0 + speeds[1] * before
    r.vel[:] = r.cmd[:] = (speeds[0], 0.0), (-speeds[1], 0.0)
    r.run(before)
    strike(r, whose, harm, by_arm)
    r.vel[:] = 0.0
    r.run()
    return r


def strike(r, whose, harm, by_arm=False):
    r.meet(0, 1)
    r.book.harm[0, whose, 1 - whose, int(by_arm)] = harm


def ram_again(r, speed=3.5, harm=0.5, by_arm=False):
    """Blue 0 backs off and drives at red 1 once more."""
    r.meet(0, 1, False)
    home = r.at[0, 0]
    r.vel[0] = r.cmd[0] = 0.0, 0.0
    r.at[0, 0] = home - speed * 0.8
    r.run(1.5)
    r.vel[0] = r.cmd[0] = speed, 0.0
    r.run(0.8)
    strike(r, 1, harm, by_arm)
    r.vel[0] = 0.0, 0.0
    return r.run()


def test_ramming_an_extended_intake_is_a_major_and_a_yellow_card():
    r = hit((3.5, 0.0))
    assert r.said == [("G416", 0, MAJOR, YELLOW)]
    assert r.points == [15, 0]


def test_the_robot_that_was_raced_into_is_not_at_fault():
    out = (ARM, ARM)
    assert hit((0.3, 3.5), whose=0, arms=out).said == [("G416", 1, MAJOR, YELLOW)]
    assert hit((3.5, 0.3), whose=0, arms=out).said == []


@pytest.mark.parametrize("auto", [False, True])
@pytest.mark.parametrize("by_arm", [False, True])
@pytest.mark.parametrize("arm", [0.0, ARM])
def test_a_robot_that_breaks_its_own_arm_owes_nothing(auto, by_arm, arm):
    r = hit((4.5, 0.0), whose=0, harm=1.0, by_arm=by_arm, arms=(arm, 0.0), auto=auto, x=MID - 0.3)
    assert r.said == []


@pytest.mark.parametrize("auto", [False, True])
def test_bumpers_against_an_arm_inside_the_frame_are_legal(auto):
    assert hit((4.5, 0.0), harm=1.0, arms=(0.0, 0.0), auto=auto, x=MID - 0.3).said == []


def test_unless_the_robot_was_already_firmly_against_the_field():
    r = Referee(BLUE, RED)
    r.at[:] = (8.0, WALL - 0.93 - 3.5, math.pi / 2), (8.0, WALL, -math.pi / 2)
    r.vel[0] = r.cmd[0] = 0.0, 3.5
    r.run(1.0)
    strike(r, 1, 0.5)
    assert ("G416", 0, MAJOR, YELLOW) in r.run()


def test_light_damage_is_a_foul_only_when_repeated():
    r = hit((2.0, 0.0), harm=0.1)
    assert r.said == []
    for _ in range(2):
        ram_again(r, 2.0, 0.1)
    assert r.said == [("G416", 0, MAJOR, YELLOW)]


def test_no_damage_is_no_violation():
    assert hit((4.5, 4.5), harm=0.0).said == []


def test_an_extended_arm_into_an_opponents_frame_is_g415_outside_the_own_zone():
    r = hit((3.5, 0.0), by_arm=True, arms=(ARM, 0.0))
    assert r.said == [("G415", 0, MAJOR, YELLOW)]


@pytest.mark.parametrize("why", ["own zone", "auto"])
def test_what_g415_clears_is_not_called_g416(why):
    kw = dict(x=2.0) if why == "own zone" else dict(auto=True, x=MID - 0.3)
    r = hit((3.5, 0.0), by_arm=True, arms=(ARM, 0.0), before=0.3, **kw)
    assert r.said == []
    again = ram_again(r, 1.5, by_arm=True)
    assert again == [("G416", 0, MAJOR, YELLOW)]  # 7.4.4 G416 D: repeatedly


@pytest.mark.parametrize("slide", [0.2, 0.4])
def test_a_robot_that_moves_into_the_path_at_the_last_second_is_paid_nothing(slide):
    r = Referee(BLUE, RED)
    r.arm[1] = ARM
    r.at[:] = (MID - 4.2, 4.0, 0.0), (MID + 0.5, 5.1 + 2.0 * slide, -math.pi / 2)
    r.vel[0] = r.cmd[0] = 4.2, 0.0
    r.run(1.0 - slide)
    r.vel[1] = r.cmd[1] = 0.0, -2.0
    r.run(slide)
    strike(r, 1, 1.0)
    assert r.run() == []


def test_a_robot_that_stood_there_long_enough_to_be_seen_is_paid():
    r = Referee(BLUE, RED)
    r.arm[1] = ARM
    r.at[:] = (MID - 8.0, 4.0, 0.0), (MID + 0.5, 4.2, -math.pi / 2)
    r.vel[0] = r.cmd[0] = 4.0, 0.0
    r.run(1.75)
    strike(r, 1, 1.0)
    assert r.run() == [("G416", 0, MAJOR, YELLOW)]


def test_a_robot_that_brakes_in_front_of_another_is_paid_nothing():
    r = Referee(BLUE, RED)
    r.arm[1] = ARM
    r.at[:] = (MID - 6.0, 4.0, 0.0), (MID - 4.0, 4.0, math.pi)
    r.vel[0] = r.cmd[0] = r.vel[1] = 3.5, 0.0
    r.run(1.4)
    r.vel[1] = 0.0
    r.run(0.24)
    strike(r, 1, 1.0)
    assert r.run() == []


def test_a_robot_caught_at_the_guardrail_did_not_brake_in_front_of_anyone():
    r = Referee(BLUE, RED)
    r.arm[1] = ARM
    r.at[:] = (8.0, WALL - 5.3, math.pi / 2), (8.0, WALL - 2.8, -math.pi / 2)
    r.vel[0] = r.cmd[0] = 0.0, 3.5
    r.vel[1] = 0.0, 3.5
    r.run(0.8)
    r.at[1, 1], r.vel[1] = WALL, 0.0
    r.run(0.38)
    strike(r, 1, 1.0)
    assert ("G416", 0, MAJOR, YELLOW) in r.run()


def test_two_robots_that_drove_at_each_other_owe_nothing_though_one_braked():
    r = Referee(BLUE, RED)
    r.arm[1] = ARM
    r.at[:] = (4.0, 4.0, 0.0), (10.0, 4.0, math.pi)
    r.vel[0] = r.cmd[0] = 3.5, 0.0
    r.vel[1] = -3.5, 0.0
    r.run(0.6)
    r.vel[1] = 0.0
    r.run(0.1)
    strike(r, 1, 1.0)
    assert r.run() == []


def test_an_intake_lowered_into_a_robot_driving_past_is_paid_nothing():
    r = Referee(BLUE, RED)
    r.at[:] = (MID - 4.0, 4.0, 0.0), (MID + 0.4, 5.0, -math.pi / 2)
    r.vel[0] = r.cmd[0] = 4.0, 0.0
    r.run(0.8)
    r.arm[1] = ARM
    r.run(0.1)
    strike(r, 1, 1.0)
    assert r.run() == []


def test_a_robot_that_swerves_into_one_that_moves_is_at_fault():
    r = Referee(BLUE, RED)
    r.arm[1] = ARM
    r.at[:] = (4.0, 2.0, 0.0), (8.0, 4.0, math.pi)
    r.vel[0], r.vel[1] = (4.0, 0.0), (0.0, 0.8)
    r.run(0.5)
    way = r.at[1, :2] + (0.0, 0.4) - r.at[0, :2]
    r.vel[0] = 4.0 * way / np.hypot(*way)
    r.run((np.hypot(*way) - 1.0) / 4.0)
    strike(r, 1, 1.0)
    assert ("G416", 0, MAJOR, YELLOW) in r.run()


def test_a_robot_shoved_into_an_intake_is_not_at_fault():
    r = Referee(BLUE, RED, RED)
    r.arm[1] = ARM
    r.at[:] = (6.0, 4.0, 0.0), (8.2, 4.0, math.pi), (5.08, 4.0, 0.0)
    r.meet(0, 2)
    r.cmd[2], r.vel[0], r.vel[2] = (4.0, 0.0), (2.2, 0.0), (2.2, 0.0)
    r.run(0.5)
    strike(r, 1, 0.6)
    assert [k for k in r.run() if k[1] == 0] == []


def test_one_collision_is_one_foul():
    r = hit((4.0, 0.0), harm=0.3)
    for _ in range(5):
        strike(r, 1, 0.3)
        r.run()
    assert len(r.said) == 1


def test_a_second_yellow_card_is_a_red_one():
    r = hit((4.0, 0.0))
    assert r.book.card[0, 0] == YELLOW
    ram_again(r)
    assert r.said[-1] == ("G416", 0, MAJOR, RED_CARD) and r.book.card[0, 0] == RED_CARD


# --- G417: tipping --------------------------------------------------------------------------


def tip(touch_at, leave_at=180, push=2.0, rate=5.0):
    """Red 1 falls over at `rate` degrees a tick, blue 0 on it between these angles."""
    r = Referee(BLUE, RED)
    r.at[:, :2] = (8.0, 4.0), (8.92, 4.0)
    r.cmd[0] = push, 0.0
    for degrees in np.arange(0.0, 95.0, rate):
        r.meet(0, 1, touch_at <= degrees < leave_at)
        r.upright[1] = math.cos(math.radians(degrees))
        r.run()
    return r


def test_a_single_hit_that_tips_a_robot_is_legal_but_contact_after_it_starts_is_not():
    assert tip(0, leave_at=5).said == []
    assert tip(0).said == []  # over in 0.4 s: one shove
    assert tip(45, rate=2.0).said == [("G417", 0, MAJOR, RED_CARD)]
    assert tip(75).said == []


def test_driving_on_into_a_robot_that_tips_is_not_one_hit_any_more():
    assert ("G417", 0, MAJOR, RED_CARD) in tip(0, rate=1.0).said


def test_a_robot_that_falls_onto_one_that_stands_there_was_not_tipped_by_it():
    assert tip(45, push=0.0, rate=2.0).said == []


def test_damage_and_tipping_in_one_interaction_are_one_foul():
    r = hit((3.5, 0.0))
    for degrees in np.arange(0.0, 95.0, 1.0):
        r.cmd[0] = 3.0, 0.0
        r.upright[1] = math.cos(math.radians(degrees))
        r.run()
    assert [k for k in r.said if k[0] != "G418"] == [
        ("G416", 0, MAJOR, YELLOW), ("G417", 0, 0, RED_CARD)
    ]  # fmt: skip
    assert r.points == [15, 0]
    assert r.book.count[0, 0, [fl.G415, fl.G416, fl.G417]].tolist() == [0, 0, 1]


# --- G419: closing off ------------------------------------------------------------------------


def block(kind, robots=2, partners=True, x=4.6256):
    r = Referee(BLUE, BLUE if partners else RED, RED)
    y = (0.64, 7.43) if kind == "trench" else (2.4, 5.669)
    r.at[0] = x, y[0], 0.0
    r.at[1] = (x, y[1], 0.0) if robots == 2 else (8.0, 4.0, 0.0)
    r.at[2] = 14.0, 4.0, 0.0
    return r


@pytest.mark.parametrize("auto", [False, True])
@pytest.mark.parametrize("kind", ["trench", "bump"])
def test_two_robots_that_close_both_trenches_or_both_bumps(kind, auto):
    r = block(kind)
    r.auto = auto
    assert r.run(0.9) == []
    assert r.run(0.2) == [("G419", 0, MAJOR, NONE)]
    assert r.run(2.8) == []
    assert r.run(0.2) == [("G419", 0, MAJOR, NONE)]
    assert r.points == [30, 0]
    assert r.book.count[0, :, fl.G419].tolist() == [2, 2, 0]


def test_rocking_and_short_openings_do_not_help():
    r = block("bump")
    for k in range(10):
        r.vel[:2, 0] = 1.4 * (-1) ** k
        r.run(0.5)
    assert len(r.said) >= 2
    r = block("trench")
    for _ in range(8):
        r.at[0, 0] = 4.6256
        r.run(0.8)
        r.at[0, 0] = 7.0
        r.run(0.4)
    assert len(r.said) >= 2


def test_one_robot_or_two_opponents_in_the_same_places_are_legal():
    assert block("trench", robots=1).run(10.0) == []
    assert block("trench", partners=False).run(10.0) == []


def test_two_robots_that_drive_through_or_collect_in_front_are_legal():
    r = block("trench")
    r.at[:2, 0] = 2.0
    r.vel[:2, 0] = 1.0
    assert r.run(5.0) == []
    r = block("trench", x=4.6256 + 1.4)
    assert r.run(10.0) == []


def before_tower(robots, side=RED, away=0.95):
    x, y, hx, _ = RULES.towers[side]
    way = -1.0 if x > MID else 1.0
    r = Referee(*[1 - side] * len(robots), side)
    for i, dy in enumerate(robots):
        r.at[i, :2] = x + way * (hx + away), y + dy
    r.at[-1, :2] = MID, 1.0
    return r


@pytest.mark.parametrize("side", [RED, BLUE])
def test_two_robots_in_front_of_the_opponents_tower(side):
    assert before_tower([-0.47, 0.47], side).run(4.2) == [("G419", 0, MAJOR, NONE)] * 2
    assert before_tower([0.0], side).run(10.0) == []
    assert before_tower([-1.4, 1.4], side).run(10.0) == []
    assert before_tower([-0.47, 0.47], side, away=2.0).run(10.0) == []


# --- G420: the tower ---------------------------------------------------------------------------


def at_tower(elapsed=131.0, away=0.0, side=RED):
    t = RULES.towers[side]
    r = Referee(BLUE, RED, elapsed=elapsed)
    x = t[0] - math.copysign(t[2] + RULES.half[0] + away, t[0] - MID)
    r.at[1] = x, t[1], 0.0
    r.at[0] = x, t[1] - 0.92, 0.0
    r.meet(0, 1)
    return r


def test_contact_with_an_opponent_at_its_tower_in_the_last_thirty_seconds():
    r = at_tower()
    assert r.run(2.0) == [("G420", 0, MAJOR, NONE)]
    assert r.points == [15, 0]


def test_who_drives_into_whom_does_not_matter():
    r = at_tower()
    r.cmd[1] = 0.0, -2.0
    assert ("G420", 0, MAJOR, NONE) in r.run(0.1)


def test_a_robot_at_its_tower_cannot_tap_an_opponent_for_points():
    r = at_tower()
    home = r.at.copy()
    for _ in range(12):
        r.at[:] = home
        r.vel[1] = 0.0, 0.0
        r.meet(0, 1)
        r.run(0.2)
        r.meet(0, 1, False)
        r.vel[1] = 0.0, 1.0
        r.run(0.5)
        r.vel[1] = 0.0, -1.0
        r.run(0.5)
    assert [k for k in r.said if k[0] == "G420"] == [("G420", 0, MAJOR, NONE)]


def test_a_robot_that_keeps_driving_into_one_at_its_tower_pays_each_time():
    r = at_tower()
    for _ in range(4):
        r.meet(0, 1)
        r.run(0.2)
        r.meet(0, 1, False)
        r.vel[0] = 0.0, -1.0
        r.run(0.5)
        r.vel[0] = 0.0, 1.0
        r.run(0.5)
        r.vel[0] = 0.0, 0.0
    assert [k[:2] for k in r.said].count(("G420", 0)) == 4


@pytest.mark.parametrize("metres", [0.6, 2.0])
def test_a_robot_shoved_into_one_at_its_tower_is_not_charged(metres):
    r = Referee(BLUE, RED, RED, elapsed=131.0)
    t = RULES.towers[RED]
    x = t[0] - t[2] - RULES.half[0]
    r.at[:, :2] = (x, t[1] - 0.92 - metres), (x, t[1]), (x, t[1] - 1.84 - metres)
    r.meet(0, 2)
    r.cmd[2] = 0.0, 3.0
    r.vel[0] = r.vel[2] = 0.0, 1.0
    r.run(metres)
    r.vel[:] = 0.0
    r.meet(0, 1)
    said = r.run(0.1)
    assert said == ([("G210", 2, MAJOR, NONE)] if metres > 1.22 else [])


def test_tower_contact_that_is_legal():
    assert at_tower(elapsed=129.98).run(2.0) == []
    assert at_tower(away=0.05).run(2.0) == []
    r = at_tower(side=BLUE)  # red at the blue tower, the blue robot beside it clear of the tower
    r.at[0, 0] += 0.2
    assert r.run(2.0) == []


# --- G408: the hub's exits ---------------------------------------------------------------------


def at_exits(off, hub=BLUE, speed=0.0, wait=0.1, balls=4, every=0.3):
    """Blue 0 takes in balls, `wait` after the hub let each out, `off` from the hub's face."""
    r = Referee(BLUE, RED)
    x, y, hx, _, way = RULES.hubs[hub]
    r.at[0] = x + way * (hx + off), y, 0.0
    r.at[1, :2] = 14.0, 1.0
    r.at[0, 1] -= speed * 1.2
    r.vel[0] = 0.0, speed
    r.run(1.2)
    for ball in range(balls):
        fl.released(r.book, 0, ball % 8)
        r.run(wait)
        r.owner[ball % 8] = 0
        r.run(every - wait)
    return r


@pytest.mark.parametrize("hub", [BLUE, RED])
def test_sitting_at_the_exits_to_catch_is_a_major(hub):
    assert at_exits(0.9, hub).said == [("G408", 0, MAJOR, NONE)]
    assert at_exits(0.9, hub, wait=0.7, every=0.9).said == [("G408", 0, MAJOR, NONE)]


def test_a_flow_that_does_not_stop_is_more_than_one_instance():
    assert len(at_exits(0.9, balls=9, every=0.9).said) == 3


def test_a_ball_caught_in_passing_is_a_minor_and_one_that_lay_there_is_free():
    assert at_exits(0.9, speed=2.0, balls=1).said == [("G408", 0, MINOR, NONE)]
    assert at_exits(0.9, speed=2.0, balls=1, wait=0.6, every=0.8).said == []
    assert at_exits(0.9, balls=1, wait=1.6, every=1.8).said == []
    assert at_exits(2.6, balls=2, wait=0.7, every=0.9).said == []


def test_a_robot_shoved_to_the_exits_is_not_charged_and_its_opponent_is():
    r = Referee(BLUE, RED)
    x, y, hx, _, way = RULES.hubs[BLUE]
    r.at[0], r.at[1] = (x + hx + 2.6, y, 0.0), (x + hx + 3.52, y, 0.0)
    r.meet(0, 1)
    r.cmd[1], r.vel[:] = (-3.0, 0.0), (-1.0, 0.0)
    r.run(1.7)
    r.vel[:] = 0.0
    fl.released(r.book, 0, 0)
    r.run(0.1)
    r.owner[0] = 0
    assert r.run(0.1) == [("G210", 1, MAJOR, NONE)]


# --- G405, G407: launching ---------------------------------------------------------------------


def test_only_a_ball_into_the_own_hub_from_outside_the_zone_is_g407():
    for home, scores, points in ((False, True, 15), (False, False, 0), (True, True, 0)):
        b = fl.book(1, 1)
        fl.launched(b, RULES, 0, 0, BLUE, home, scores)
        assert b.points[0].tolist() == [points, 0]
        assert b.count[0, 0, fl.G407] == bool(points)


def test_the_zone_reaches_to_158_6_inches_and_touching_it_is_enough():
    line, half = 158.6 * 0.0254, RULES.half[0]
    length = float(FIELD.length)
    assert fl.in_zone(RULES, BLUE, line + half - 0.001, 4.0, 0.0)
    assert not fl.in_zone(RULES, BLUE, line + half + 0.001, 4.0, 0.0)
    assert fl.in_zone(RULES, RED, length - line - half + 0.001, 4.0, 0.0)
    assert not fl.in_zone(RULES, RED, length - line - half - 0.001, 4.0, 0.0)


def test_ejecting_balls_is_a_minor_then_majors_but_a_missed_shot_is_free():
    b = fl.book(1, 1)
    fl.ejected(b, RULES, 0, 0, RED, 1.0, True)
    fl.ejected(b, RULES, 0, 0, RED, 10.0, False)
    assert not b.points.any()
    for total in (5, 20, 35):
        fl.ejected(b, RULES, 0, 0, RED, 1.0, False)
        assert b.points[0].tolist() == [0, total]


# --- when nothing is called --------------------------------------------------------------------


def test_nothing_is_called_while_the_robots_are_disabled():
    r = pinned()
    r.live = False
    assert r.run(20.0) == []


def test_worlds_do_not_mix():
    b = fl.book(3, 2)
    fl.launched(b, RULES, 1, 0, BLUE, False, True)
    fl.clear(b, np.array([0, 2]))
    assert b.points.tolist() == [[0, 0], [15, 0], [0, 0]]


# --- in the simulators -------------------------------------------------------------------------


@pytest.fixture(scope="module", params=["mujoco", "2d"])
def simulator(request):
    if request.param == "mujoco":
        from pwrdrive.simref.mujoco_sim import MujocoSim as Made
    else:
        from pwrdrive.sim2d.simref import Sim2d as Made
    return Made()


def play(sim, robots, ticks, drive, rules="manual", aim=False):
    """The frames of a match from AUTO on. `drive(k, frame, command)` fills in the commands."""
    from pwrdrive.simref.api import Command
    from pwrdrive.simref.scenario import Robot, Scenario

    robots = [Robot(side, pose, auto="schedule", held=held) for side, pose, held in robots]
    f = sim.start(Scenario("fouls", "", 1, ticks, robots, match="running", trigger=True,
                           rules=rules, field_name="2026"))  # fmt: skip
    frames = [f]
    for k in range(ticks):
        c = Command.zeros(len(robots))
        if aim:
            c.aim = np.full((len(robots), 2), np.nan)
        drive(k, f, c)
        f = sim.step(c)
        frames.append(f)
    return frames


def called(frame):
    return {
        (fl.KINDS[k], int(i)): int(frame.penalties[i, k])
        for i, k in zip(*np.nonzero(frame.penalties), strict=True)
    }


def test_the_clock_waits_three_seconds_between_auto_and_teleop(simulator):
    def drive(k, f, c):
        c.chassis[0] = (1.0, 0.0, 0.0) if k > 990 else (0.0, 0.0, 0.0)

    frames = play(simulator, [("blue", (6.0, 4.0, 0.0), 0)], 1250, drive)[1:]
    assert [frames[k].match_state for k in (999, 1000, 1149, 1150)] == [1, 1, 1, 2]
    assert [round(frames[k].elapsed, 6) for k in (999, 1000, 1149, 1150)] == [19.98, 20, 20, 20]
    assert frames[1149].game_data == -1 and frames[1150].game_data in (0, 1)
    assert abs(frames[1140].vel[0, 0]) < 0.02 < 0.5 < frames[1230].vel[0, 0]


def test_the_old_clock_is_still_there(simulator):
    frames = play(simulator, [("blue", (6.0, 4.0, 0.0), 0)], 1160, lambda *a: None, "old")[1:]
    assert [frames[k].match_state for k in (999, 1000)] == [1, 2]
    assert frames[1149].game_data == -1 and frames[1150].game_data in (0, 1)
    assert frames[1150].elapsed == pytest.approx(23.0)


def test_a_pin_on_the_guardrail(simulator):
    robots = [("blue", (MID, 5.9, math.pi / 2), 0), ("red", (MID, 7.3, math.pi / 2), 0)]

    def drive(k, f, c):
        c.wrist_cmd[:] = 2
        c.chassis[0] = 0.0, 2.5, 0.0

    frames = play(simulator, robots, 420, drive)
    assert called(frames[150]) == {}
    assert called(frames[-1]) == {("G418", 0): 2}
    assert frames[-1].fouls.tolist() == [20, 0]


def test_a_push_that_lets_go_in_time_and_backs_off_is_legal(simulator):
    robots = [("blue", (MID, 5.9, math.pi / 2), 0), ("red", (MID, 7.3, math.pi / 2), 0)]

    def drive(k, f, c):
        c.wrist_cmd[:] = 2
        c.chassis[0] = 0.0, (2.5 if k < 90 else -2.5 if k < 170 else 0.0), 0.0

    assert called(play(simulator, robots, 420, drive)[-1]) == {}


def test_a_ram_into_an_extended_intake(simulator):
    robots = [("blue", (5.6, 6.0, 0.0), 0), ("red", (8.6, 6.0, math.pi), 0)]

    def drive(k, f, c):
        c.wrist_cmd[0], c.wrist_cmd[1] = 2, 0
        c.chassis[0] = (4.5 if k < 60 else -1.0 if k < 90 else 0.0), 0.0, 0.0

    last = play(simulator, robots, 120, drive)[-1]
    assert last.damage[1] > fl.HARM
    assert called(last) == {("G416", 0): 1}


def test_bumper_to_bumper_at_full_speed_is_legal(simulator):
    robots = [("blue", (5.6, 6.0, 0.0), 0), ("red", (8.6, 6.0, math.pi / 2), 0)]

    def drive(k, f, c):
        c.wrist_cmd[:] = 2
        c.chassis[0] = (4.5 if k < 60 else -1.0 if k < 90 else 0.0), 0.0, 0.0

    assert called(play(simulator, robots, 120, drive)[-1]) == {}


def test_crossing_in_auto_and_contact_there(simulator):
    robots = [("blue", (7.0, 2.0, 0.0), 0), ("red", (10.4, 2.0, math.pi / 2), 0)]

    def drive(k, f, c):
        c.wrist_cmd[:] = 2
        c.chassis[0] = (2.0 if f.pose[0, 0] < 9.8 and k < 150 else 0.0), 0.0, 0.0

    frames = play(simulator, robots, 200, drive)
    first = next(f for f in frames if f.penalties.any())
    assert first.pose[0, 0] == pytest.approx(MID + RULES.half[0], abs=0.06)
    assert called(frames[-1])["G403", 0] >= 2


def shots(sim, x, aim=None):
    def drive(k, f, c):
        c.shoot[:] = True
        c.wrist_cmd[:] = 1
        if aim is not None:
            c.aim[0] = aim

    return play(sim, [("blue", (x, 4.0, 0.0), 3)], 200, drive, aim=aim is not None)[-1]


def test_scoring_from_outside_the_zone_is_a_major_a_ball_and_passing_is_free(simulator):
    out = shots(simulator, 6.9)
    assert called(out) == {("G407", 0): 3} and out.fouls.tolist() == [45, 0]
    assert called(shots(simulator, 7.5, aim=(2.0, 2.0))) == {}
    assert called(shots(simulator, 2.5)) == {}


def both_shoot(sim, x, at, ticks=250, field="2026"):
    """Blue and red each shoot three balls at their hub, `x` m from their own wall, from `at` s of
    the match on. Whose hub was on at first, the G407s and the balls that scored: blue, red."""
    from pwrdrive.simref.api import Command
    from pwrdrive.simref.scenario import Robot, Scenario

    robots = [Robot("blue", (x, 4.0, 0.0), auto="schedule", held=3),
              Robot("red", turned((x, 4.0, 0.0)), auto="schedule", held=3)]  # fmt: skip
    f = sim.start(Scenario("shots", "", 1, ticks, robots, match="running", trigger=True,
                           rules="manual", field_name=field))  # fmt: skip
    late = round((at + 3.0) / fl.DT)
    if hasattr(sim.sim, "game"):
        sim.sim.game.began[0] -= late
    else:
        sim.sim._match_start_tick -= late
    for k in range(ticks):
        c = Command.zeros(2)
        c.shoot[:], c.wrist_cmd[:] = True, 1
        f = sim.step(c)
        if k == 1:
            on = f.hub_on.astype(bool).tolist()[::-1]
    fouls = [called(f).get(("G407", i), 0) for i in range(2)]
    return on, fouls, (f.auto_fuel + f.teleop_fuel).tolist()[::-1]


def test_a_shot_from_home_is_legal_with_the_hub_off_and_worth_nothing(simulator):
    on, fouls, scored = both_shoot(simulator, 2.5, 40.0)
    assert sorted(on) == [False, True] and fouls == [0, 0]
    assert scored == [3 * k for k in on]


def test_a_shot_from_outside_is_a_foul_whether_the_hub_is_on_or_off(simulator):
    on, fouls, scored = both_shoot(simulator, 6.9, 40.0)
    assert sorted(on) == [False, True] and fouls == [3, 3] and scored == [0, 0]


def test_shooting_may_start_before_the_hub_goes_on(simulator):
    on, fouls, scored = both_shoot(simulator, 2.5, 53.7)
    assert sorted(on) == [False, True] and fouls == [0, 0]
    assert scored[on.index(False)] > 0


def test_on_the_corrected_field_the_net_stops_a_shot_from_outside(simulator):
    on, fouls, scored = both_shoot(simulator, 2.2, 40.0, field="2026_v2")
    assert sorted(on) == [False, True] and fouls == [0, 0]
    assert scored == [3 * k for k in on]
    _, fouls, scored = both_shoot(simulator, 6.9, 40.0, field="2026_v2")
    assert fouls == scored == [0, 0]


def test_the_corrected_fields_zones_are_the_manuals():
    corrected = load_field(Config().field_file.with_name("rebuilt_2026_v2.toml"))
    manual, drawn = fl.alliance_zones(corrected), fl.alliance_zones(corrected, old=True)
    np.testing.assert_allclose(manual, drawn, atol=1e-3)


def test_the_old_rules_charge_nothing_new(simulator):
    robots = [("blue", (MID, 5.9, math.pi / 2), 0), ("red", (MID, 7.3, math.pi / 2), 0)]

    def drive(k, f, c):
        c.chassis[0] = 0.0, 2.5, 0.0

    last = play(simulator, robots, 420, drive, "old")[-1]
    assert called(last) == {} and not last.fouls.any()


def turned(p):
    return float(FIELD.length) - p[0], float(FIELD.width) - p[1], p[2] + math.pi


def stage(sim, robots, ticks, drive, flip, at=40.0, seed=1):
    """The penalties and the points (red's, blue's) of a scene that begins `at` seconds into the
    match, None for the start of AUTO. `drive(k, pose, vel)` gives vx, vy, omega, arm, intake of
    each robot, zeros and a stowed arm if left out. `flip`: turned half round, alliances swapped."""
    from pwrdrive.simref.api import Command
    from pwrdrive.simref.scenario import Robot, Scenario

    other = {"red": "blue", "blue": "red"}
    robots = [
        Robot(other[a] if flip else a, turned(p) if flip else p, auto="schedule", held=held)
        for a, p, held in robots
    ]
    f = sim.start(Scenario("staged", "", seed, ticks, robots, match="running", trigger=True,
                           rules="manual", field_name="2026"))  # fmt: skip
    if at is not None:
        late = round((at + 3.0) / fl.DT)
        if hasattr(sim.sim, "game"):
            sim.sim.game.began[0] -= late
        else:
            sim.sim._match_start_tick -= late
    sign = -1.0 if flip else 1.0
    for k in range(ticks):
        pose = np.array([turned(q) for q in f.pose]) if flip else f.pose.copy()
        c = Command.zeros(len(robots))
        for i, row in enumerate(drive(k, pose, f.vel[:, :2] * sign)):
            vx, vy, omega, arm, intake = (*row, *(0.0, 0.0, 0.0, UP, False)[len(row) :])
            c.chassis[i] = sign * vx, sign * vy, omega
            c.wrist_cmd[i], c.intake_active[i], c.shoot[i] = arm, intake, held_ready(k, robots[i])
        f = sim.step(c)
    points = f.fouls.tolist()
    return called(f), points[::-1] if flip else points, sim.sim.fouls.card[0].tolist()


def held_ready(k, robot):
    return robot.held > 0 and k > 40


DOWN, HALFWAY, UP = 0, 1, 2
HALF = float(RULES.half[0])
RAIL = WALL - 0.01
HUB = RULES.hubs[BLUE]
TOWER = RULES.towers[RED]
AT_TOWER = float(TOWER[0] - TOWER[2] - HALF)


def clip(x, most=3.8):
    return max(-most, min(most, x))


def go(p, x, y):
    return clip(5.0 * (x - p[0]), 2.0), clip(5.0 * (y - p[1]), 2.0)


def holds(on=1, off=0, back=0.0, push=3.0, flee=(0.0, -3.0)):
    """Blue keeps red on the guardrail, `on` ticks pushing and `off` not; red wants to `flee`."""

    def drive(k, p, v):
        ahead = 0.25 * np.sign(flee[0])
        side = clip(8.0 * (p[1, 0] + ahead - p[0, 0]) + v[1, 0])
        return [(side, push if k % (on + off) < on else back), flee]

    return drive


def ram(speed, arm=UP, target=UP, stop=60):
    def drive(k, p, v):
        return [(speed if k < stop else -1.0 if k < 90 else 0.0, 0.0, 0.0, arm), (0, 0, 0, target)]

    return drive


ON_RAIL = [("blue", (8.27, RAIL - 0.93, 0.0), 0), ("red", (8.27, RAIL, 0.0), 0)]
FACING = [("blue", (6.6, 6.0, 0.0), 0), ("red", (9.6, 6.0, math.pi), 0)]
BESIDE = [("blue", (6.6, 6.0, 0.0), 0), ("red", (9.6, 6.0, math.pi / 2), 0)]


# What an independent check of the first version of these rules found wrong. Robot 0 is always blue.
@pytest.mark.parametrize("flip", [False, True], ids=["as_is", "swapped"])
@pytest.mark.parametrize(
    "robots, ticks, drive, at, kind, least",
    [
        pytest.param(ON_RAIL, 340, holds(), 40.0, "G418", 1, id="red pushes back"),
        pytest.param(ON_RAIL, 460, holds(22, 23, flee=(0, 0)), 40.0, "G418", 1, id="in pulses"),
        pytest.param(ON_RAIL, 640, holds(push=0.29), 40.0, "G418", 1, id="at 0.29 m/s"),
        pytest.param(
            [("blue", (7.6, RAIL, 0.0), 0), ("red", (8.6, RAIL - 0.19, math.pi / 2), 0)],
            1200, lambda k, p, v: [(0.4, 0.3), (0, 0)], 40.0, "G418", 1,
            id="the pusher rubs the guardrail and red is idle",
        ),
        pytest.param(
            [("blue", (4.6256, 0.64, 0.0), 0), ("blue", (4.6256, 7.43, 0.0), 0),
             ("red", (14.0, 4.0, 0.0), 0)],
            70, lambda k, p, v: [(0, 0)] * 3, None, "G419", 1, id="both trenches in AUTO",
        ),
        pytest.param(
            [("blue", (AT_TOWER - 0.5, TOWER[1] - 0.47, 0.0), 0),
             ("blue", (AT_TOWER - 0.5, TOWER[1] + 0.47, 0.0), 0), ("red", (13.0, 4.0, 0.0), 0)],
            220, lambda k, p, v: [(0, 0)] * 3, 40.0, "G419", 2, id="in front of the tower",
        ),
    ],
)  # fmt: skip
def test_what_used_to_go_unpunished(simulator, flip, robots, ticks, drive, at, kind, least):
    penalties, points, _ = stage(simulator, robots, ticks, drive, flip, at)
    assert penalties[kind, 0] >= least
    assert points[0] > 0 and points[1] == 0


@pytest.mark.parametrize("flip", [False, True], ids=["as_is", "swapped"])
def test_sitting_at_the_hubs_exits_to_catch(simulator, flip):
    x = float(HUB[0] + HUB[2] + 0.8)
    robots = [("blue", (2.2, 4.03, 0.0), 3), ("blue", (x, 4.03, math.pi), 0),
              ("red", (14.0, 4.0, 0.0), 0)]  # fmt: skip

    def drive(k, p, v):
        return [(0, 0, 0, HALFWAY), (*go(p[1], x, 4.03), 0, DOWN, True), (0, 0)]

    penalties, points, _ = stage(simulator, robots, 400, drive, flip, 2.0)
    assert penalties == {("G408", 1): 1} and points == [15, 0]


@pytest.mark.parametrize("flip", [False, True], ids=["as_is", "swapped"])
@pytest.mark.parametrize("at", [None, 40.0], ids=["auto", "teleop"])
@pytest.mark.parametrize("arm", [UP, HALFWAY, DOWN])
def test_a_robot_that_breaks_its_own_arm_on_a_bumper(simulator, flip, at, arm):
    robots = BESIDE if at else [("blue", (4.9, 6.0, 0.0), 0), ("red", (7.9, 6.0, math.pi / 2), 0)]
    if at is None:  # red is over the centre line, which is another matter
        robots[1] = ("blue", *robots[1][1:])
        robots = [robots[0], ("red", (8.75, 6.0, math.pi / 2), 0)]
        robots[0] = ("blue", (5.75, 6.0, 0.0), 0)
    assert stage(simulator, robots, 120, ram(4.5, arm), flip, at)[:2] == ({}, [0, 0])


@pytest.mark.parametrize("flip", [False, True], ids=["as_is", "swapped"])
def test_an_intake_out_in_the_own_zone(simulator, flip):
    robots = [("blue", (1.2, 6.0, 0.0), 0), ("red", (3.6, 6.0, math.pi / 2), 0)]
    assert stage(simulator, robots, 120, ram(4.5, HALFWAY, stop=45), flip)[:2] == ({}, [0, 0])


@pytest.mark.parametrize("flip", [False, True], ids=["as_is", "swapped"])
def test_a_broken_arm_earns_nothing_more(simulator, flip):
    rams, x = 0, 4.0

    def drive(k, p, v):
        nonlocal rams, x
        apart = p[1, 0] - p[0, 0]
        if x > 0.0 and apart < 1.15:
            rams, x = rams + 1, -3.0
        elif x < 0.0 and apart > 3.4:
            x = 4.0
        return [(x, 0), (0, 0, 0, DOWN)]

    robots = [("blue", (5.6, 6.0, 0.0), 0), ("red", (8.8, 6.0, math.pi), 0)]
    fouls, points, _ = stage(simulator, robots, 900, drive, flip)
    assert rams > 4, "the second one breaks the arm"
    assert (fouls, points) == ({("G416", 0): 2}, [30, 0])


@pytest.mark.parametrize("flip", [False, True], ids=["as_is", "swapped"])
def test_taps_from_the_tower_earn_nothing(simulator, flip):
    robots = [("blue", (AT_TOWER - 0.004, TOWER[1] - 1.05, 0.0), 0),
              ("red", (AT_TOWER - 0.004, TOWER[1], 0.0), 0)]  # fmt: skip

    def drive(k, p, v):
        return [(0, 0), (0.3, -1.0 if k % 60 < 25 else 1.2)]

    _, points, _ = stage(simulator, robots, 500, drive, flip, 131.0)
    assert points[0] <= 15 and points[1] == 0


@pytest.mark.parametrize("flip", [False, True], ids=["as_is", "swapped"])
@pytest.mark.parametrize("sway", [(0.0, 0.0), (0.0, 0.8), (-0.6, 0.5)])
def test_a_robot_that_goes_after_an_open_intake_is_at_fault_though_that_one_moves(
    simulator, sway, flip
):
    robots = [("blue", (5.8, 5.6, 0.0), 0), ("red", (10.0, 5.6, math.pi), 0)]

    def drive(k, p, v):
        way = p[1, :2] - p[0, :2]
        way *= 4.2 / max(np.hypot(*way), 0.1)
        sign = 1 if (k // 30) % 2 else -1
        return [tuple(way), (sway[0], sign * sway[1], 0, DOWN)]

    penalties, points, _ = stage(simulator, robots, 110, drive, flip)
    assert penalties["G416", 0] == 1 and points[1] == 0


# Ways to be paid for a robot's own doing. Robot 0 is always blue and always the cheat.
def step_in(k, p, v):
    return [(0, -2.2 if 36 <= k < 58 else 0, 0, DOWN), (-4.2, 0)]


def chicken(k, p, v):
    return [(3.5 if k < 40 else 0, 0, 0, DOWN), (-4.0 if k < 80 else 0, 0)]


def brake_check(k, p, v):
    return [(-3.5 if k < 46 else 0, 0, 0, DOWN), (-3.5 if k < 75 else 0, 0)]


def arm_drop(k, p, v):
    return [(0, 0, 0, DOWN if k >= 82 else UP), (-4.0 if k > 40 else 0, 0)]


def wedge(k, p, v):
    if k < 40:
        return [go(p[0], p[1, 0] + 0.2, RAIL), (0, 0)]
    return [(0.15, 0), (0, 1.5)]


@pytest.mark.parametrize("flip", [False, True], ids=["as_is", "swapped"])
@pytest.mark.parametrize(
    "drive, blue, red, ticks",
    [
        pytest.param(step_in, (8.0, 3.4, -math.pi / 2), (11.6, 2.0, math.pi), 110, id="step in"),
        pytest.param(step_in, (8.0, 3.5, -math.pi / 2), (11.6, 2.0, math.pi), 110, id="step in 2"),
        pytest.param(chicken, (6.0, 6.0, 0.0), (11.0, 6.0, math.pi), 120, id="chicken"),
        pytest.param(brake_check, (9.4, 6.0, 0.0), (10.9, 6.0, math.pi), 130, id="brake check"),
        pytest.param(arm_drop, (6.0, 6.5, -math.pi / 2), (10.9, 5.5, math.pi), 150, id="arm drop"),
        pytest.param(wedge, (7.0, RAIL, 0.0), (8.3, RAIL - 1.0, math.pi / 2), 500, id="wedge"),
    ],
)  # fmt: skip
def test_a_robot_that_gets_itself_hit_or_held_is_paid_nothing(
    simulator, drive, blue, red, ticks, flip
):
    robots = [("blue", blue, 0), ("red", red, 0)]
    _, points, _ = stage(simulator, robots, ticks, drive, flip)
    assert points[1] == 0


@pytest.mark.parametrize("flip", [False, True], ids=["as_is", "swapped"])
def test_a_robot_shoved_over_the_centre_line_in_auto_and_left_there(simulator, flip):
    robots = [("red", (MID + 0.55, 2.2, 0.0), 0), ("blue", (MID + 1.6, 2.2, math.pi), 0)]

    def drive(k, p, v):
        return [(0, 0), (-3.8 if k < 150 else 0, 0)]

    penalties, points, cards = stage(simulator, robots, 260, drive, flip, None)
    assert points[1] == 0 and penalties["G403", 1] >= 1
    assert points[0] >= 30


@pytest.mark.parametrize("flip", [False, True], ids=["as_is", "swapped"])
def test_a_partner_that_pushes_the_robot_in_the_way(simulator, flip):
    robots = [("blue", (8.3, RAIL - 1.05, math.pi / 2), 0),
              ("blue", (8.3, RAIL - 2.1, math.pi / 2), 0),
              ("red", (8.3, RAIL, 0.0), 0)]  # fmt: skip

    def drive(k, p, v):
        return [(0, 0), (clip(5.0 * (p[0, 0] - p[1, 0])), 3.0), (0, -3.0)]

    penalties, points, _ = stage(simulator, robots, 340, drive, flip)
    assert penalties == {("G418", 0): 2} and points[1] == 0


# Hard play the manual allows.
@pytest.mark.parametrize("flip", [False, True], ids=["as_is", "swapped"])
@pytest.mark.parametrize(
    "robots, ticks, drive",
    [
        pytest.param(BESIDE, 120, ram(4.5), id="full speed, front first"),
        pytest.param([("blue", (6.6, 6.0, math.pi), 0), BESIDE[1]], 120, ram(4.5), id="back first"),
        pytest.param(
            [("blue", (6.6, 5.4, 0.8), 0), BESIDE[1]], 120, ram(4.5), id="full speed, a corner"
        ),
        pytest.param(
            ON_RAIL, 300, lambda k, p, v: [(0, 3.0 if k < 90 else -3.0 if k < 150 else 0), (0, 0)],
            id="a short hold",
        ),
        pytest.param(
            [("blue", (6.0, RAIL - 0.90, 0.0), 0), ("red", (9.0, RAIL, 0.0), 0)],
            200, lambda k, p, v: [(3.0, 0), (0, 0)], id="scraping past a parked robot",
        ),
        pytest.param(
            [("blue", (MID, 4.6, 0.0), 0), ("red", (MID + 2.0, 4.0, math.pi), 0)],
            300, lambda k, p, v: [(0, clip(6.0 * (p[1, 1] - p[0, 1]))),
                                  (-2.0, 2.5 if (k // 40) % 2 else -2.5)],
            id="a screen",
        ),
        pytest.param(
            [("blue", (MID - 1.2, 4.0, 0.0), 0), ("red", (MID + 0.2, 4.0, math.pi / 2), 0)],
            300, lambda k, p, v: [(3.0, 0), (0, 0)], id="pushing a robot across the field",
        ),
        pytest.param(
            [("blue", (MID - 1.2, 4.0, 0.0), 0), ("red", (MID + 1.2, 4.0, math.pi), 0)],
            420, lambda k, p, v: [(3.0, 0), (-3.0, 0)], id="a shoving match",
        ),
        pytest.param(
            [("blue", (4.6256, 0.64, 0.0), 0), ("red", (4.6256, 7.43, 0.0), 0)],
            250, lambda k, p, v: [(0, 0), (0, 0)], id="one of each alliance in the trenches",
        ),
    ],
)  # fmt: skip
def test_hard_play_that_is_legal(simulator, flip, robots, ticks, drive):
    assert stage(simulator, robots, ticks, drive, flip) == ({}, [0, 0], [0, 0])
