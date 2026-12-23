"""The fouls of the 2026 manual (TU22), from its wording. `core.fouls` alone first, then in whole
simulators: `core.sim` and `sim2d.match` through `simref`."""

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


class Referee:
    """Robots put by hand: `at`, `vel`, `cmd`, `touch` hold until changed."""

    def __init__(self, *sides, auto=False, elapsed=60.0):
        n = self.n = len(sides)
        self.side, self.auto, self.elapsed = np.array(sides, np.int64), auto, elapsed
        self.at = np.array([[2.0 + 3 * i, 7.0, 0.0] for i in range(n)])
        self.vel, self.cmd = np.zeros((n, 2)), np.zeros((n, 2))
        self.touch, self.stands = np.zeros((n, n), bool), np.zeros(n, bool)
        self.raised, self.upright = np.zeros(n, bool), np.ones(n)
        self.book, self.said, self.live = fl.book(1, n), [], True

    def meet(self, a, b, on=True):
        self.touch[a, b] = self.touch[b, a] = on

    def run(self, seconds=0.02):
        """The calls made in that time, as (kind, robot, points, card)."""
        said = []
        for _ in range(round(seconds * SECOND)):
            self.book.calls_n[:] = 0
            fl.tick(self.book, RULES, 0, self.n, self.live, self.auto, self.elapsed, self.side,
                    self.at, self.vel, self.cmd, self.touch, self.stands, self.raised,
                    self.upright)  # fmt: skip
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
    r.at[:] = (8.0, 6.6, 0.0), (8.0, 7.6, 0.0)
    r.cmd[0] = 0.0, 2.0
    r.stands[1] = trapped
    r.meet(0, 1)
    return r


def test_a_pin_of_three_seconds_is_legal_and_a_longer_one_a_minor():
    r = pinned()
    assert r.run(3.0) == []
    assert r.run() == [("G418", 0, MINOR, NONE)]
    assert r.points == [5, 0]


def test_every_three_seconds_more_is_a_major_and_past_fifteen_a_yellow_card():
    r = pinned()
    r.run(3.02)
    assert r.run(2.98) == []
    assert r.run() == [("G418", 0, MAJOR, NONE)]
    assert r.run(9.0) == [("G418", 0, MAJOR, NONE)] * 2 + [("G418", 0, MAJOR, YELLOW)]
    assert r.points == [5 + 4 * 15, 0]
    assert r.book.count[0, 0, fl.G418] == 5 and not r.book.count[0, 1].any()


def test_the_way_the_pinned_robot_wants_to_go_does_not_matter():
    for way in ((0.0, 0.0), (3.0, 0.0), (0.0, -3.0)):
        r = pinned()
        r.cmd[1] = way
        r.cmd[0] = 0.0, 3.0
        assert r.run(3.02) == [("G418", 0, MINOR, NONE)], way


def test_a_robot_held_in_the_open_by_a_push_in_its_side_is_pinned():
    r = pinned(trapped=False)
    r.cmd[1] = 3.0, 0.0
    assert r.run(3.02) == [("G418", 0, MINOR, NONE)]


def test_a_pin_against_a_third_robot_counts():
    r = Referee(BLUE, RED, RED)
    r.at[:] = (8.0, 4.0, 0.0), (9.0, 4.0, 0.0), (10.0, 4.0, 0.0)
    r.cmd[0] = 2.0, 0.0
    r.meet(0, 1)
    r.meet(1, 2)
    assert r.run(3.02) == [("G418", 0, MINOR, NONE)]


@pytest.mark.parametrize("why", ["shoving match", "moving", "partners", "parked in the way", "gap"])
def test_what_is_not_a_pin(why):
    r = pinned(trapped=False)
    r.cmd[1] = 0.0, -2.0
    if why == "moving":
        r.cmd[1], r.vel[:] = (0.0, 3.0), (0.0, 0.8)
    if why == "partners":
        r.side[:], r.stands[1] = BLUE, True
    if why == "parked in the way":  # 1 drives into 0, which only stands there
        r.cmd[0] = 0.0
    if why == "gap":
        r.stands[1] = True
        r.meet(0, 1, False)
    assert r.run(10.0) == []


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
    assert r.run(3.0) == []
    r.cmd[0] = 0.0
    assert r.run(4.0) == []


def test_the_count_ends_when_the_pinning_robot_gets_pinned():
    r = Referee(BLUE, RED, RED)
    r.at[:] = (8.0, 6.6, 0.0), (8.0, 7.6, 0.0), (8.0, 5.6, 0.0)
    r.cmd[0], r.stands[1] = (0.0, 2.0), True
    r.meet(0, 1)
    r.run(2.5)
    r.cmd[0], r.cmd[2] = (2.0, 0.0), (0.0, 2.0)
    r.meet(0, 2)
    assert r.run(3.0) == []
    assert ("G418", 2, MINOR, NONE) in r.run(0.1)
    assert not r.book.count[0, 0].any()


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


def test_each_contact_beyond_the_line_is_another_major():
    r = across(MID + 1.0)
    r.meet(0, 1)
    assert r.run(2.0) == [("G403", 0, MAJOR, NONE), ("G403", 0, MAJOR, YELLOW)]
    r.meet(0, 1, False)
    r.run(1.0)
    r.meet(0, 1)
    assert r.run(1.0) == [("G403", 0, MAJOR, NONE)]
    assert r.points == [45, 0]


def test_contact_at_the_centre_line_in_auto_is_legal():
    r = across(MID)
    r.meet(0, 1)
    r.vel[0] = 3.0, 0.0
    assert r.run(2.0) == []


# --- G415, G416: damage ---------------------------------------------------------------------


def hit(speeds, x=MID, harm=0.5, whose=1, raised=False, **kw):
    """Blue 0 on the left and red 1 meet at these speeds towards each other; an arm is damaged."""
    r = Referee(BLUE, RED, **kw)
    r.at[:] = (x - 0.6, 4.0, 0.0), (x + 0.6, 4.0, math.pi)
    r.vel[:] = (speeds[0], 0.0), (-speeds[1], 0.0)
    r.run()
    r.meet(0, 1)
    r.raised[whose] = raised
    r.book.harm[0, whose, 1 - whose] = harm
    r.run()
    return r


def test_ramming_an_extended_intake_is_a_major_and_a_yellow_card():
    r = hit((3.5, 0.0))
    assert r.said == [("G416", 0, MAJOR, YELLOW)]
    assert r.points == [15, 0]


def test_the_robot_that_was_raced_into_is_not_at_fault():
    assert hit((0.3, 3.5), whose=0).said == [("G416", 1, MAJOR, YELLOW)]
    assert hit((3.5, 0.3), whose=0).said == []


def test_light_damage_is_a_foul_only_when_repeated():
    r = hit((2.0, 0.0), harm=0.1)
    assert r.said == []
    for _ in range(2):
        r.meet(0, 1, False)
        r.run(1.0)
        r.meet(0, 1)
        r.book.harm[0, 1, 0] = 0.1
        r.run()
    assert r.said == [("G416", 0, MAJOR, YELLOW)]


def test_no_damage_is_no_violation():
    assert hit((4.5, 4.5), harm=0.0).said == []


def test_a_raised_arm_into_an_opponents_frame_is_g415_outside_the_own_zone():
    assert hit((3.5, 0.0), whose=0, raised=True).said == [("G415", 0, MAJOR, YELLOW)]


def test_only_one_of_g415_and_g416_is_called_for_a_hit():
    r = hit((3.5, 0.0), x=2.0, whose=0, raised=True)
    assert r.said == [("G416", 0, MAJOR, YELLOW)]


def test_g415_does_not_apply_to_auto_contact_without_crossing():
    assert hit((3.5, 0.0), whose=0, raised=True, auto=True, x=MID - 1.0).said == []


def test_one_collision_is_one_foul():
    r = hit((4.0, 0.0), harm=0.3)
    for _ in range(5):
        r.book.harm[0, 1, 0] = 0.3
        r.run()
    assert len(r.said) == 1


def test_a_second_yellow_card_is_a_red_one():
    r = hit((4.0, 0.0))
    assert r.book.card[0, 0] == YELLOW
    r.meet(0, 1, False)
    r.run(1.0)
    r.meet(0, 1)
    r.book.harm[0, 1, 0] = 0.5
    r.run()
    assert r.said[-1] == ("G416", 0, MAJOR, RED_CARD) and r.book.card[0, 0] == RED_CARD


# --- G417: tipping --------------------------------------------------------------------------


def tip(touch_at, single=False):
    r = Referee(BLUE, RED)
    for degrees in range(0, 91, 5):
        r.meet(0, 1, degrees == touch_at if single else degrees >= touch_at)
        r.upright[1] = math.cos(math.radians(degrees))
        r.run()
    return r.said


def test_a_single_hit_that_tips_a_robot_is_legal_but_contact_after_it_starts_is_not():
    assert tip(0, single=True) == []
    assert tip(40) == [("G417", 0, MAJOR, RED_CARD)]
    assert tip(75) == []


# --- G419: closing off ------------------------------------------------------------------------


def block(kind, robots=2, partners=True, x=4.6256):
    r = Referee(BLUE, BLUE if partners else RED, RED)
    y = (0.64, 7.43) if kind == "trench" else (2.4, 5.669)
    r.at[0] = x, y[0], 0.0
    r.at[1] = (x, y[1], 0.0) if robots == 2 else (8.0, 4.0, 0.0)
    r.at[2] = 14.0, 4.0, 0.0
    return r


@pytest.mark.parametrize("kind", ["trench", "bump"])
def test_two_robots_that_close_both_trenches_or_both_bumps(kind):
    r = block(kind)
    assert r.run(3.0) == []
    assert r.run() == [("G419", 0, MAJOR, NONE)]
    assert r.run(3.0) == [("G419", 0, MAJOR, NONE)]
    assert r.points == [30, 0]
    assert r.book.count[0, :, fl.G419].tolist() == [2, 2, 0]


def test_one_robot_or_two_opponents_in_the_same_places_are_legal():
    assert block("trench", robots=1).run(10.0) == []
    assert block("trench", partners=False).run(10.0) == []


def test_two_robots_collecting_in_front_of_them_are_legal():
    r = block("trench")
    r.vel[:, 1] = 0.8
    assert r.run(10.0) == []
    r = block("trench", x=4.6256 + 1.4)
    assert r.run(10.0) == []


# --- G420: the tower ----------------------------------------------------------------------------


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
    r.cmd[1] = r.vel[1] = 0.0, -2.0
    assert ("G420", 0, MAJOR, NONE) in r.run(0.1)


def test_tower_contact_that_is_legal():
    assert at_tower(elapsed=129.98).run(2.0) == []
    assert at_tower(away=0.05).run(2.0) == []
    r = at_tower(side=BLUE)  # red at the blue tower, the blue robot beside it clear of the tower
    r.at[0, 0] += 0.2
    assert r.run(2.0) == []


# --- G405, G407: launching ------------------------------------------------------------------------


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


# --- when nothing is called ------------------------------------------------------------------------


def test_nothing_is_called_while_the_robots_are_disabled():
    r = pinned()
    r.live = False
    assert r.run(20.0) == []


def test_worlds_do_not_mix():
    b = fl.book(3, 2)
    fl.launched(b, RULES, 1, 0, BLUE, False, True)
    fl.clear(b, np.array([0, 2]))
    assert b.points.tolist() == [[0, 0], [15, 0], [0, 0]]


# --- in the simulators --------------------------------------------------------------------------------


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
                           rules=rules))  # fmt: skip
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


def test_the_old_rules_charge_nothing_new(simulator):
    robots = [("blue", (MID, 5.9, math.pi / 2), 0), ("red", (MID, 7.3, math.pi / 2), 0)]

    def drive(k, f, c):
        c.chassis[0] = 0.0, 2.5, 0.0

    last = play(simulator, robots, 420, drive, "old")[-1]
    assert called(last) == {} and not last.fouls.any()
