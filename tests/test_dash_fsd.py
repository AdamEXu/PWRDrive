import math

import pytest

from pwrdrive.dash_sim import contract as c
from pwrdrive.dash_sim.commands import Command, CommandHandler, Field
from pwrdrive.dash_sim.contract import Ack, Drive, Ended, FsdValue, Status, Trip
from pwrdrive.dash_sim.fsd import CENTRED, FsdController, Inputs, Latch, Stick, TakeoverRule

H = c.NO_HEADING_MRAD
BOOT = 731204
FIELD = Field(1654, 807)


class FakePlanner:
    def __init__(self):
        self.route = True
        self.cover = False
        self.refuse = ""
        self.checks = []

    def adjust(self, x, y, yaw):
        return x, y

    def route_ok(self, target):
        return self.route

    def covered(self, target):
        return self.cover

    def engage_check(self, target, trip):
        self.checks.append((target, trip))
        return self.refuse


class Bench:
    """The controller in a 50 Hz loop, with the robot standing at `pose`."""

    refuses = True

    def __init__(self, base=Drive.HUMAN, latency=0.0, refuses=None):
        refuses = self.refuses if refuses is None else refuses
        self.planner = FakePlanner()
        self.ctl = FsdController(self.planner, latency, check_driver=refuses, refuses=refuses)
        self.handler = CommandHandler(BOOT, True, FIELD)
        self.base = base
        self.pose = (5.0, 4.0, 0.0, 0.0, 0.0, 0.0)
        self.loops = 0
        self.nonce = 80
        self.values = []  # (t, value) on change
        self.drives = []
        self.acks = []
        self.inputs_ok = True
        self.gave_up = False

    @property
    def t(self):
        return round(self.loops * c.LOOP_S, 6)

    @property
    def prev(self):
        return round((self.loops - 1) * c.LOOP_S, 6)

    @property
    def nt_now(self):
        return 1_000_000_000 + self.loops * 20_000

    def cmd(self, *args, sent=None):
        self.nonce += 1
        sent = self.nt_now - 5_000 if sent is None else sent
        out = self.handler.check([str(BOOT), str(self.nonce), *map(str, args)], [], sent)
        return out

    def loop(self, stick=CENTRED, cmds=(), engage=False, checked=False, cancel=False,
             sent=None):  # fmt: skip
        parsed, acks = [], []
        for cmd in cmds:
            out = self.cmd(*cmd, sent=sent)
            (parsed if isinstance(out, Command) else acks).append(out)
        inp = Inputs(self.t, self.base, stick, self.pose, self.inputs_ok, self.gave_up,
                     engage_pressed=engage, engage_checked=checked, cancel_pressed=cancel,
                     nt_now=self.nt_now,
                     planner_cycle=self.loops % 5 == 0)  # fmt: skip
        step = self.ctl.step(inp, parsed)
        acks += step.acks
        self.acks += [(self.t, a) for a in acks]
        v = self.ctl.value()
        if not self.values or self.values[-1][1] != v:
            self.values.append((self.t, v))
        if not self.drives or self.drives[-1][1] != self.ctl.drive:
            self.drives.append((self.t, self.ctl.drive))
        self.loops += 1
        return step

    def run(self, seconds, **kw):
        for _ in range(round(seconds / c.LOOP_S)):
            self.loop(**kw)

    def goto_engaged(self, x=1400, y=500, *h):
        self.loop(cmds=[("fsd.goto", x, y, *h)])
        while not self.ctl.engaged:
            self.loop()
            assert self.t < 1
        return self.t - c.LOOP_S


@pytest.fixture(params=[True, False], ids=["refuses", "as shipped"], autouse=True)
def refuses(request, monkeypatch):
    """By the contract's stricter rules, and as both simulators run it."""
    monkeypatch.setattr(Bench, "refuses", request.param)
    return request.param


refusing = pytest.mark.parametrize("refuses", [True], indirect=True)


def combo_ok(v: FsdValue, drive: Drive) -> bool:
    """Section 9.5's valid combinations of status, trip and drive."""
    if v.status == Status.NONE:
        return v.trip == Trip.NONE and drive != Drive.FSD
    if v.status == Status.DRIVING and v.trip == Trip.NONE:
        return drive == Drive.FSD
    if v.status in (Status.DRIVING, Status.UNREACHABLE):
        return v.trip in (Trip.ERRAND, Trip.GOTO_THEN_STOP) and drive == Drive.FSD
    if v.status == Status.ARRIVED and v.trip == Trip.ERRAND:
        return drive == Drive.FSD and v.ended == Ended.NONE
    if v.status == Status.ARRIVED and v.trip == Trip.GOTO_THEN_STOP:
        return drive == Drive.HUMAN and v.ended == Ended.REACHED
    return False


def check_combos(b: Bench):
    for t, v in b.values:
        drive = [d for td, d in b.drives if td <= t][-1]
        assert combo_ok(v, drive), (t, v, drive)


def test_go_to_and_stop_exchange_of_section_11_4():
    b = Bench()
    b.loop()
    b.loop(cmds=[("fsd.goto", 1400, 500)])
    assert b.acks == [] and b.ctl.drive == Drive.HUMAN
    b.run(0.1)
    assert b.acks[0][1] == [81, Ack.APPLIED]
    engaged = b.acks[0][0]
    assert b.values[-1] == (engaged, FsdValue(Status.DRIVING, Trip.GOTO_THEN_STOP, 0, 1400, 500))
    assert b.drives[-1] == (engaged, Drive.FSD)
    b.run(1.0)
    b.loop(cmds=[("fsd.goto", 1240, 305, 1571)])
    assert b.values[-1][1] == FsdValue(Status.DRIVING, Trip.GOTO_THEN_STOP, 0, 1240, 305, 1571)
    b.loop(cmds=[("fsd.stance", 60)])
    assert b.values[-1][1].offense == 60
    b.run(1.0)
    b.pose = (12.40, 3.05, math.pi / 2, 0.0, 0.0, 0.0)
    b.loop()
    arrived = b.prev
    assert b.values[-1] == (
        arrived, FsdValue(Status.ARRIVED, Trip.GOTO_THEN_STOP, 60, 1240, 305, 1571, Ended.REACHED)
    )  # fmt: skip
    assert b.drives[-1] == (arrived, Drive.HUMAN)
    b.run(1.2)
    assert b.values[-1] == (round(arrived + c.ARRIVED_S, 6), FsdValue(
        offense=60, ended=Ended.REACHED))  # fmt: skip
    check_combos(b)


def test_errand_exchange_of_section_11_4(refuses):
    b = Bench()
    b.loop(engage=True)
    assert b.ctl.drive == Drive.FSD and b.values[-1][1] == FsdValue(Status.DRIVING)
    b.loop(cmds=[("fsd.goto", 1500, 600)])
    assert b.values[-1][1] == FsdValue(Status.DRIVING, Trip.ERRAND, 0, 1500, 600)
    assert b.planner.checks == ([(None, Trip.NONE)] if refuses else [])
    b.loop(cmds=[("fsd.stance", -100)])
    assert b.values[-1][1] == FsdValue(Status.DRIVING, Trip.ERRAND, -100, 1500, 600)
    b.pose = (15.0, 6.05, 1.0, 2.0, 0.0, 0.5)
    b.loop()
    at = b.prev
    assert b.values[-1] == (at, FsdValue(Status.ARRIVED, Trip.ERRAND, -100, 1500, 600))
    assert b.ctl.drive == Drive.FSD and b.ctl.target is None
    b.run(1.1)
    assert b.values[-1] == (round(at + 1.0, 6), FsdValue(Status.DRIVING, Trip.NONE, -100))
    b.loop(cmds=[("fsd.goto", 300, 750)])
    assert b.values[-1][1] == FsdValue(Status.DRIVING, Trip.ERRAND, -100, 300, 750)
    b.loop(cmds=[("fsd.clear",)])
    assert b.values[-1][1] == FsdValue(Status.DRIVING, Trip.NONE, -100)
    assert b.ctl.engaged
    b.run(0.1, stick=Stick(0.0, 0.2))
    assert b.values[-1][1] == FsdValue(offense=-100, ended=Ended.DRIVER_TAKEOVER)
    assert b.ctl.drive == Drive.HUMAN
    assert [a for _, a in b.acks] == [[81, 0], [82, 0], [83, 0], [84, 0]]
    check_combos(b)


def test_clear_during_a_go_to_then_stop_trip():
    b = Bench()
    b.goto_engaged(800, 400)
    b.loop(cmds=[("fsd.clear",)], stick=Stick(0.12, 0.12, 0.12))
    assert b.values[-1] == (b.prev, FsdValue(ended=Ended.CLEARED))
    assert b.drives[-1] == (b.prev, Drive.HUMAN)
    assert b.ctl.mask == (False, False, False)


def test_clear_ends_arrived_early_and_otherwise_changes_nothing():
    b = Bench()
    b.loop(cmds=[("fsd.clear",)])
    assert b.values == [(0.0, FsdValue())] and b.acks[-1][1][1] == 0
    b.goto_engaged()
    b.pose = (14.0, 5.0, 0.0, 0.0, 0.0, 0.0)
    b.loop()
    assert b.values[-1][1].status == Status.ARRIVED
    b.loop(cmds=[("fsd.clear",)])
    assert b.values[-1][1] == FsdValue(ended=Ended.REACHED)


def test_clear_during_an_arrived_errand_resumes_own_play():
    b = Bench()
    b.loop(engage=True)
    b.loop(cmds=[("fsd.goto", 500, 400)])
    b.loop()
    assert b.values[-1][1].status == Status.ARRIVED
    b.loop(cmds=[("fsd.clear",)])
    assert b.values[-1][1] == FsdValue(Status.DRIVING)


def test_a_tap_at_the_robots_own_position_publishes_driving_before_arrived():
    b = Bench()
    b.loop()
    b.loop(engage=True)
    b.loop(cmds=[("fsd.goto", 500, 400)])
    assert b.values[-1][1].status == Status.DRIVING
    b.loop()
    assert b.values[-1][1].status == Status.ARRIVED
    b.loop(cmds=[("fsd.goto", 500, 400)])
    b.loop()
    statuses = [v.status for _, v in b.values]
    assert statuses == [Status.NONE, Status.DRIVING, Status.DRIVING, Status.ARRIVED,
                        Status.DRIVING, Status.ARRIVED]  # fmt: skip
    b2 = Bench()
    b2.goto_engaged(500, 400)
    assert b2.values[-1][1].status == Status.DRIVING
    b2.loop()
    assert b2.values[-1][1].status == Status.ARRIVED


def test_arrived_lasts_arrived_s():
    b = Bench()
    b.loop(engage=True)
    b.loop(cmds=[("fsd.goto", 500, 400)])
    b.loop()
    at = b.values[-1][0]
    b.run(2.0)
    assert b.values[-1] == (round(at + c.ARRIVED_S, 6), FsdValue(Status.DRIVING))


def test_arrived_go_to_then_stop_ends_early_when_fsd_engages():
    b = Bench()
    b.goto_engaged(500, 400)
    b.loop()
    assert b.values[-1][1].status == Status.ARRIVED
    b.loop(engage=True)
    assert b.values[-1][1] == FsdValue(Status.DRIVING)


def test_go_to_then_stop_needs_the_robot_at_rest():
    b = Bench()
    b.goto_engaged(500, 400)
    b.pose = (5.0, 4.0, 0.0, 0.06, 0.0, 0.0)
    b.run(0.5)
    assert b.ctl.engaged
    b.pose = (5.0, 4.0, 0.0, 0.05, 0.0, 0.06)
    b.loop()
    assert b.ctl.engaged
    b.pose = (5.0, 4.0, 0.0, 0.05, 0.0, 0.05)
    b.loop()
    assert b.values[-1][1].ended == Ended.REACHED


def test_heading_is_part_of_arrival_when_given():
    b = Bench()
    b.goto_engaged(500, 400, 1000)
    b.pose = (5.0, 4.0, 0.9, 0.0, 0.0, 0.0)
    b.run(0.2)
    assert b.ctl.engaged
    b.pose = (5.0, 4.0, 0.951, 0.0, 0.0, 0.0)
    b.loop()
    assert not b.ctl.engaged


def test_driver_control_during_a_go_to_then_stop_trip_makes_it_an_errand():
    b = Bench()
    b.goto_engaged()
    b.loop(engage=True)
    assert b.values[-1][1] == FsdValue(Status.DRIVING, Trip.ERRAND, 0, 1400, 500)


def test_robot_ended_hand_backs_latch_the_sticks():
    for reason, setup in (
        (Ended.REACHED, lambda b: setattr(b, "pose", (14.0, 5.0, 0, 0, 0, 0))),
        (Ended.SAFETY_GAVE_UP, lambda b: setattr(b, "gave_up", True)),
        (Ended.INPUT_LOST, lambda b: setattr(b, "inputs_ok", False)),
    ):
        b = Bench()
        b.goto_engaged()
        setup(b)
        b.loop(stick=Stick(0.12, 0.0, 0.1))
        assert b.values[-1][1].ended == reason
        assert b.ctl.mask == (False, True, False)


@pytest.mark.parametrize(
    ("stick", "loops", "taken"),
    [
        (Stick(0.15, 0.0), 20, False),
        (Stick(0.151, 0.0), 4, False),
        (Stick(0.151, 0.0), 5, True),
        (Stick(0.11, 0.11), 5, True),
        (Stick(0.0, 0.0, -0.16), 5, True),
        (Stick(0.0, 0.5), 1, True),
        (Stick(0.0, 0.0, 0.5), 1, True),
        (Stick(0.0, 0.49), 4, False),
        (Stick(button=True), 1, True),
    ],
)
def test_takeover_rule(stick, loops, taken):
    rule = TakeoverRule()
    fired = [rule.step(stick) for _ in range(loops)]
    assert fired[-1] == taken and not any(fired[:-1])


def test_a_dip_restarts_the_hold_and_a_held_button_is_one_press():
    rule = TakeoverRule()
    s = Stick(0.3, 0.0)
    assert not any(rule.step(x) for x in (s, s, s, s, CENTRED, s, s, s, s))
    assert rule.step(s)
    rule = TakeoverRule()
    held = Stick(button=True)
    assert [rule.step(held) for _ in range(3)] == [True, False, False]


def test_takeover_is_published_in_its_loop_with_driver_takeover():
    b = Bench()
    b.loop(engage=True)
    for k in range(4):
        b.loop(stick=Stick(0.2, 0.0))
        assert b.ctl.engaged, k
    b.loop(stick=Stick(0.2, 0.0))
    t = b.prev
    assert b.values[-1] == (t, FsdValue(ended=Ended.DRIVER_TAKEOVER))
    assert b.drives[-1] == (t, Drive.HUMAN)
    assert b.ctl.latch.held == [False, False, False]


def test_two_takeovers_in_a_row_are_two_values():
    b = Bench()
    for _ in range(2):
        b.loop(engage=True)
        b.loop(stick=Stick(0.0, 0.6))
    ended = [v.ended for _, v in b.values]
    assert ended == [Ended.NONE, Ended.DRIVER_TAKEOVER, Ended.NONE, Ended.DRIVER_TAKEOVER]


def test_no_drift_latch():
    latch = Latch()
    latch.set()
    assert latch.step(Stick(0.12, 0.05, 0.0), False) == (False, True, True)
    assert latch.step(Stick(0.12, 0.5, 0.0), False) == (False, True, True)
    assert latch.step(Stick(0.07, 0.0, 0.0), False) == (True, True, True)
    latch.set()
    assert latch.step(Stick(0.3, 0.0, 0.0), True) == (True, True, True)


def test_the_latch_releases_on_a_deliberate_input_in_the_controller():
    b = Bench()
    b.goto_engaged()
    b.loop(cmds=[("fsd.clear",)], stick=Stick(0.12, 0.0))
    b.run(1.0, stick=Stick(0.12, 0.0))
    assert b.ctl.mask == (False, True, True)
    b.run(0.08, stick=Stick(0.2, 0.0))
    assert b.ctl.mask == (False, True, True)
    b.loop(stick=Stick(0.2, 0.0))
    assert b.ctl.mask == (True, True, True)


def test_disable_ends_fsd_with_disabled_and_parking_resets_the_stance():
    b = Bench()
    b.loop(cmds=[("fsd.stance", 40)])
    b.goto_engaged()
    b.base = Drive.PARKED
    b.loop()
    assert b.values[-1][1] == FsdValue(ended=Ended.DISABLED)
    assert b.ctl.drive == Drive.PARKED and b.ctl.latch.held == [False, False, False]
    b2 = Bench()
    b2.loop(cmds=[("fsd.stance", 40)])
    b2.loop(engage=True)
    b2.base = Drive.HOLD
    b2.loop()
    assert b2.values[-1][1] == FsdValue(offense=40, ended=Ended.DISABLED)


def test_stance_is_kept_through_human_and_fault():
    b = Bench(base=Drive.PARKED)
    b.loop(cmds=[("fsd.stance", 40)])
    b.base = Drive.HUMAN
    b.loop()
    b.base = Drive.FAULT
    b.loop(cmds=[("fsd.stance", 10)])
    assert b.ctl.offense == 40 and b.acks[-1][1] == [82, Ack.NOT_ALLOWED]
    for base in (Drive.TEST, Drive.ESTOP):
        b.base = base
        b.loop(cmds=[("fsd.stance", 10)])
        assert b.acks[-1][1][1] == Ack.NOT_ALLOWED
    b.base = Drive.HOLD
    b.loop(cmds=[("fsd.stance", 10)])
    assert b.ctl.offense == 10


@refusing
def test_engage_check_refusal_is_ack_6_and_changes_nothing():
    b = Bench()
    b.planner.refuse = "contact kind 2 in 0.60 s"
    b.loop()
    b.loop(cmds=[("fsd.goto", 600, 400)])
    b.run(0.2)
    assert b.acks == [(0.1, [81, Ack.ENGAGE_REFUSED])]
    assert b.values == [(0.0, FsdValue())] and b.drives == [(0.0, Drive.HUMAN)]


@refusing
@pytest.mark.parametrize(("closing", "refused"), [(0.99, False), (1.01, True)])
def test_a_partner_contact_refuses_only_above_partner_hard_mps(closing, refused):
    b = Bench()
    b.planner.refuse = "contact kind 3" if closing > c.PARTNER_HARD_MPS else ""
    b.loop(cmds=[("fsd.goto", 600, 400)])
    b.run(0.2)
    assert b.acks[0][1][1] == (Ack.ENGAGE_REFUSED if refused else Ack.APPLIED)


def test_no_first_plan_within_engage_check_s_is_ack_6():
    b = Bench(latency=0.3)
    b.loop(cmds=[("fsd.goto", 600, 400)])
    b.run(0.4)
    assert b.acks == [(0.24, [81, Ack.ENGAGE_REFUSED])] or b.acks == [(0.26, [81, 6])]
    assert b.acks[0][0] == pytest.approx(c.ENGAGE_CHECK_S, abs=0.011)
    assert not b.ctl.engaged and b.planner.checks == []


def test_the_engage_is_answered_with_the_first_plan_after_the_read():
    b = Bench()
    b.loop(cmds=[("fsd.goto", 600, 400)])
    assert b.acks == []
    b.run(0.1)
    assert b.acks == [(0.1, [81, 0])] and b.drives[-1] == (0.1, Drive.FSD)


@pytest.mark.parametrize("cancel", ["leaves human", "takeover input", "newer goto", "clear"])
def test_each_cancellation_of_a_pending_engage_is_answered_1(cancel):
    b = Bench(latency=0.2)
    b.loop(cmds=[("fsd.goto", 600, 400)])
    b.loop()
    if cancel == "leaves human":
        b.base = Drive.HOLD
        b.loop()
        assert b.acks == [(0.04, [81, Ack.NOT_ALLOWED])]
    elif cancel == "takeover input":
        b.loop(stick=Stick(button=True))
        assert b.acks == [(0.04, [81, Ack.NOT_ALLOWED])]
    elif cancel == "newer goto":
        b.loop(cmds=[("fsd.goto", 700, 400)])
        b.run(0.3)
        assert [a for _, a in b.acks] == [[81, 1], [82, 0]]
        assert b.ctl.target.x == 7.0
    else:
        b.loop(cmds=[("fsd.clear",)])
        assert [a for _, a in b.acks] == [[81, 1], [82, 0]]
    assert cancel == "newer goto" or not b.ctl.engaged


@refusing
def test_goto_refusals_in_human():
    b = Bench()
    b.loop(cmds=[("fsd.goto", 600, 400)], stick=Stick(0.4, 0.0))
    assert b.acks[-1][1] == [81, Ack.NOT_ALLOWED]
    b.loop(cmds=[("fsd.goto", 600, 400)], stick=Stick(button=True))
    assert b.acks[-1][1] == [82, Ack.NOT_ALLOWED]
    b.inputs_ok = False
    b.loop(cmds=[("fsd.goto", 600, 400)])
    assert b.acks[-1][1] == [83, Ack.NOT_ALLOWED]
    for base in (Drive.PARKED, Drive.HOLD, Drive.AUTO, Drive.TEST, Drive.FAULT, Drive.ESTOP):
        b.base = base
        b.loop(cmds=[("fsd.goto", 600, 400)])
        assert b.acks[-1][1][1] == Ack.NOT_ALLOWED, base


def test_fsd_goto_while_fsd_replaces_the_trip_by_the_table(refuses):
    b = Bench()
    b.goto_engaged()
    b.loop(cmds=[("fsd.goto", 900, 300)])
    assert b.values[-1][1].trip == Trip.GOTO_THEN_STOP
    b2 = Bench()
    b2.loop(engage=True)
    b2.loop(cmds=[("fsd.goto", 900, 300)])
    b2.loop(cmds=[("fsd.goto", 1000, 300)])
    assert b2.values[-1][1] == FsdValue(Status.DRIVING, Trip.ERRAND, 0, 1000, 300)
    assert len(b2.planner.checks) == refuses


def test_a_new_target_with_no_route_while_fsd_drives_is_unreachable():
    b = Bench()
    b.loop(engage=True)
    b.planner.route = False
    b.loop(cmds=[("fsd.goto", 300, 750, -1571)])
    assert b.values[-1][1] == FsdValue(Status.UNREACHABLE, Trip.ERRAND, 0, 300, 750, -1571)
    assert b.ctl.hold


def flicker(gap_s: float) -> Bench:
    """A go-to trip goes UNREACHABLE at 1.0 s, has a route for `gap_s` from 1.5 s, then none."""
    b = Bench()
    b.goto_engaged()
    while b.t < 1.0:
        b.loop()
    b.planner.route = False
    while b.t < 1.5:
        b.loop()
    b.planner.route = True
    while b.t < 1.5 + gap_s:
        b.loop()
    b.planner.route = False
    while b.ctl.engaged and b.t < 10:
        b.loop()
    return b


def test_no_route_timer_keeps_running_through_a_short_route():
    b = flicker(0.3)
    statuses = [(t, v.status) for t, v in b.values]
    assert (1.0, Status.UNREACHABLE) in statuses and (1.5, Status.DRIVING) in statuses
    assert b.values[-1] == (3.0, FsdValue(ended=Ended.NO_ROUTE))
    assert b.drives[-1] == (3.0, Drive.HUMAN)


def test_a_route_held_for_no_route_reset_s_resets_the_timer():
    b = flicker(0.52)
    assert b.values[-1] == (4.02, FsdValue(ended=Ended.NO_ROUTE))
    b = flicker(0.48)
    assert b.values[-1] == (3.0, FsdValue(ended=Ended.NO_ROUTE))


def test_no_route_is_unreachable_for_no_route_s():
    b = Bench()
    b.goto_engaged()
    b.planner.route = False
    start = b.t
    b.run(3.0)
    assert b.values[-2][1].status == Status.UNREACHABLE
    assert b.values[-1] == (round(start + c.NO_ROUTE_S, 6), FsdValue(ended=Ended.NO_ROUTE))


def test_a_new_goto_resets_the_no_route_timer():
    b = Bench()
    b.goto_engaged()
    b.planner.route = False
    b.run(1.5)
    b.loop(cmds=[("fsd.goto", 900, 300)])
    renewed = b.prev
    b.run(3.0)
    assert b.values[-1] == (round(renewed + c.NO_ROUTE_S, 6), FsdValue(ended=Ended.NO_ROUTE))


def test_an_errand_that_stays_unreachable_ends_no_route():
    b = Bench()
    b.loop(engage=True)
    b.planner.route = False
    b.loop(cmds=[("fsd.goto", 300, 750)])
    b.run(2.5)
    assert b.values[-1] == (2.02, FsdValue(ended=Ended.NO_ROUTE))


def circling(b: Bench, until: float) -> float | None:
    """The robot circles the target 1400, 500 at 0.4 m/s, 0.11 m out half the time; returns
    when it first came within ARRIVE_POS_M."""
    first = None
    while b.ctl.engaged and b.t < until:
        if first is None and b.ctl.settle_since is not None:
            first = b.ctl.settle_since
        a = b.t * 4.0
        r = 0.09 if int(b.t * 2) % 2 == 0 else 0.11
        b.pose = (14.0 + r * math.cos(a), 5.0 + r * math.sin(a), 0.0, 0.4, 0.0, 0.0)
        b.loop()
    return first


@refusing
def test_settle_timeout_hands_back_no_route_after_goto_settle_s():
    b = Bench()
    b.goto_engaged()
    b.run(0.5)
    first = circling(b, 10.0)
    assert first == 1.0
    assert b.values[-1] == (round(first + c.GOTO_SETTLE_S, 6), FsdValue(ended=Ended.NO_ROUTE))
    assert b.drives[-1] == (b.values[-1][0], Drive.HUMAN)


def test_arrival_just_before_the_settle_timeout():
    b = Bench()
    b.goto_engaged()
    first = b.t
    circling(b, first + c.GOTO_SETTLE_S - c.LOOP_S)
    b.pose = (14.0, 5.0, 0.0, 0.0, 0.0, 0.0)
    b.loop()
    assert b.values[-1][1].ended == Ended.REACHED


@refusing
def test_a_new_goto_restarts_the_settle_timer():
    b = Bench()
    b.goto_engaged()
    circling(b, 2.0)
    b.loop(cmds=[("fsd.goto", 1400, 500)])
    restart = b.t
    circling(b, 10.0)
    assert b.values[-1][0] == pytest.approx(restart + c.GOTO_SETTLE_S, abs=0.03)


def test_an_errand_has_no_settle_timeout():
    b = Bench()
    b.loop(engage=True)
    b.loop(cmds=[("fsd.goto", 1400, 500)])
    b.pose = (14.11, 5.0, 0.0, 0.4, 0.0, 0.0)
    b.run(6.0)
    assert b.ctl.engaged and b.values[-1][1].trip == Trip.ERRAND


def test_safety_gave_up_hand_back():
    b = Bench()
    b.loop(cmds=[("fsd.stance", 60)])
    b.loop(engage=True)
    b.gave_up = True
    b.loop()
    assert b.values[-1] == (0.04, FsdValue(offense=60, ended=Ended.SAFETY_GAVE_UP))


def test_gave_up_when_the_model_has_no_plan():
    b = Bench()
    b.loop(engage=True)
    inp = Inputs(b.t, Drive.HUMAN, model_ok=False)
    b.ctl.step(inp)
    assert b.ctl.value() == FsdValue(ended=Ended.GAVE_UP)


def test_the_first_end_in_priority_order_wins():
    b = Bench()
    b.goto_engaged()
    b.gave_up = True
    b.base = Drive.HOLD
    b.loop(stick=Stick(0.0, 0.9), cmds=[("fsd.clear",)])
    assert b.values[-1][1].ended == Ended.DISABLED
    b = Bench()
    b.goto_engaged()
    b.gave_up = True
    b.loop(stick=Stick(0.0, 0.9))
    assert b.values[-1][1].ended == Ended.DRIVER_TAKEOVER


def test_a_clear_in_the_loop_the_no_route_timer_expires_reports_cleared():
    def expiring() -> Bench:
        b = Bench()
        b.goto_engaged()
        b.planner.route = False
        b.run(2.0)
        return b

    b = expiring()
    b.loop()
    at, value = b.values[-1]
    assert value.ended == Ended.NO_ROUTE
    b = expiring()
    b.loop(cmds=[("fsd.clear",)])
    assert b.values[-1] == (at, FsdValue(ended=Ended.CLEARED))


def test_ended_resets_only_on_engage():
    b = Bench()
    b.loop(engage=True)
    b.loop(stick=Stick(0.0, 0.6))
    b.run(0.5)
    b.loop(cmds=[("fsd.stance", 30)])
    assert b.values[-1][1] == FsdValue(offense=30, ended=Ended.DRIVER_TAKEOVER)
    b.loop(engage=True)
    assert b.values[-1][1] == FsdValue(Status.DRIVING, offense=30)


@refusing
def test_a_refused_driver_engage_stays_human():
    b = Bench()
    b.planner.refuse = "safety STOPPED"
    b.loop(engage=True)
    assert b.ctl.drive == Drive.HUMAN and b.values == [(0.0, FsdValue())]


class TestHandler:
    def send(self, *args, drive_free=True):
        h = CommandHandler(BOOT, True, FIELD)
        return h.check([str(BOOT), "5", *map(str, args)], [])

    @pytest.mark.parametrize(
        "args",
        [
            ("fsd.goto", "12.40", "3.05"),
            ("fsd.goto", "+1240", "305"),
            ("fsd.goto", " 1240", "305"),
            ("fsd.goto", "1240", "\u0663\u0660\u0665"),
            ("fsd.goto", "1240"),
            ("fsd.goto", "1240", "305", "0", "1"),
            ("fsd.goto", "4000", "305"),
            ("fsd.goto", "-1", "305"),
            ("fsd.goto", "1240", "808"),
            ("fsd.goto", "40000", "305"),
            ("fsd.goto", "1240", "305", "3143"),
            ("fsd.goto", "1240", "305", "-32768"),
            ("fsd.stance", "101"),
            ("fsd.stance", "-101"),
            ("fsd.stance",),
            ("fsd.stance", "1.5"),
            ("fsd.clear", "x"),
            ("fsd.clear", "1"),
        ],
    )
    def test_bad_arguments(self, args):
        assert self.send(*args) == [5, Ack.BAD_ARGUMENTS]

    def test_good_arguments(self):
        assert self.send("fsd.goto", "1240", "305").args == (1240, 305)
        assert self.send("fsd.goto", "0", "807", "-3142").args == (0, 807, -3142)
        assert self.send("fsd.stance", "-100").args == (-100,)
        assert self.send("fsd.clear").args == ()

    def test_check_order(self):
        h = CommandHandler(BOOT, True, FIELD)
        assert h.check(["731204", "x", "fsd.goto", "4000", "1"], []) == [-1, Ack.MALFORMED]
        assert h.check(["1", "9", "fsd.goto", "4000", "1"], []) == [9, Ack.WRONG_BOOT_ID]
        assert h.check(["731204", "9", "fsd.warp", "4000", "1"], []) == [9, Ack.UNKNOWN_COMMAND]
        assert h.check(["731204", "9", "fsd.goto", "1", "1"], []) == [9, Ack.NOT_ALLOWED]
        assert h.check(["731204", "10", "fsd.goto", "4000", "1"], []) == [10, Ack.BAD_ARGUMENTS]
        assert h.check(["+731204", "11", "fsd.clear"], []) == [11, Ack.MALFORMED]

    def test_arguments_before_state(self):
        b = Bench(base=Drive.HOLD)
        b.loop(cmds=[("fsd.goto", 1240, 305, 1571)])
        b.loop(cmds=[("fsd.goto", 4000, 305)])
        assert [a for _, a in b.acks] == [[81, 1], [82, 2]]

    def test_a_robot_without_fsd_cmd_answers_3(self):
        h = CommandHandler(BOOT, False, FIELD)
        assert h.check(["731204", "103", "fsd.goto", "800", "400"], []) == [103, 3]
