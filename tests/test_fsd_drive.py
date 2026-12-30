"""Engaging, leaving and publishing self-driving: the app's loop without its window, a made-up
flightstick, and `/dash` read back from the same NT instance."""

from __future__ import annotations

import hashlib
import math
from dataclasses import replace

import ntcore
import numpy as np
import pytest
from cli_rig import free_port, run_app, ticks, write_config

from pwrdrive.app.cli import main
from pwrdrive.config.models import Config, ControlSource, FuelConfig, MatchConfig, RobotEntry
from pwrdrive.core.match import AUTO_DURATION, FULL_MATCH_DURATION, PAUSE_DURATION
from pwrdrive.dash_sim import contract as c
from pwrdrive.dash_sim.contract import Ack, Drive, Ended, Source, Status, Trip
from pwrdrive.dash_sim.fsd import DEADBAND
from pwrdrive.fsd.pilot import Pilot
from pwrdrive.fsd.switch import Switch, hand_written
from scripts.record_fsd_feed import Match

BOOT = 123456789
FEED = (c.STATE, c.CLOCK, c.MOTION, c.PATH, c.PATH_META, c.ROBOTS, c.FSD, c.FSD_REFUSAL)
STAND = (4.0, 4.0)


def config(**match) -> Config:
    """Our robot on the stick and a partner that stands still, as disabled before the match and as
    locked out of AUTO as configs/battleroom-boxes.toml."""
    rules = {"practice_drive": False, "strict_auto_lockout": True} | match
    robots = (
        RobotEntry(name="us", alliance="blue", control=ControlSource.HUMAN, auton="idle",
                   start_pose=(2.4, 4.0, 0.0)),
        RobotEntry(name="other", alliance="red", control=ControlSource.IDLE, auton="idle",
                   start_pose=(9.0, 1.3, 0.0)),
    )  # fmt: skip
    fuel = FuelConfig(pool_size=24, depot_count=0, chute_count=0, preload=0)
    return Config(robots=robots, fuel=fuel, match=MatchConfig(**rules))


class Bench:
    def __init__(self, fsd: bool = True, robots_truth: bool = False, make_pilot=hand_written,
                 **match):  # fmt: skip
        self.inst = ntcore.NetworkTableInstance.create()
        options = ntcore.PubSubOptions(sendAll=True, keepDuplicates=True, pollStorage=100_000)
        self.subs = {n: self.inst.getRawTopic(n).subscribe(c.TOPICS[n].type_string, b"", options)
                     for n in FEED}  # fmt: skip
        self.acks = self.inst.getIntegerArrayTopic(c.ACK).subscribe([], options)
        self.cmd = self.inst.getStringArrayTopic(c.CMD).publish(options)
        self.log = {n: [] for n in FEED}
        self.m = Match(config(**match), self.inst, fsd=fsd, boot=BOOT, robots_truth=robots_truth,
                       make_pilot=make_pilot)  # fmt: skip
        self.nonce, self.count = 0, 500
        self.dial()

    def dial(self):
        self.m.stick.axes[7] = ((self.count << 6) | 0x3F) / 32767.5 - 1.0

    def close(self):
        self.m.feed.close()
        for handle in (*self.subs.values(), self.acks, self.cmd):
            handle.close()
        ntcore.NetworkTableInstance.destroy(self.inst)

    def run(self, ticks: int = 1):
        for _ in range(ticks):
            self.m.tick()
        for n, sub in self.subs.items():
            self.log[n] += [(v.time, bytes(v.value)) for v in sub.readQueue()]
        return self.m.state

    def skip_to(self, seconds: float):
        """Three ticks before this time of TELEOP, without driving through what is between."""
        ticks = round((seconds + PAUSE_DURATION) * 50)
        self.m.sim._match_start_tick = self.m.sim._tick - ticks + 3

    def teleop(self):
        self.m.sim.start_match()
        self.run()
        self.skip_to(AUTO_DURATION)
        self.run(10)
        assert int(self.m.state.match.match_state) == 2
        return self

    def press(self, gap: int | None = None):
        """One press of the wheel, or two `gap` ticks apart, and until they are read."""
        self.m.stick.press()
        self.run(3)
        if gap is not None:
            self.run(gap - 3)
            self.m.stick.press()
            self.run(3)

    def engage(self):
        self.press(gap=8)
        assert self.engaged
        return self

    def send(self, name: str, *args) -> list[int]:
        self.nonce += 1
        self.cmd.set([str(BOOT), str(self.nonce), name, *map(str, args)])
        self.run()
        (ack,) = [list(v.value) for v in self.acks.readQueue()]
        assert ack[0] == self.nonce
        return ack[1:]

    @property
    def engaged(self) -> bool:
        assert self.m.switch.engaged == self.m.switch.pilot.engaged
        return self.m.switch.engaged

    @property
    def fsd(self) -> c.FsdValue:
        return c.unpack_fsd(self.log[c.FSD][-1][1])

    @property
    def drive(self) -> Drive:
        return Drive(c.unpack_state(self.log[c.STATE][-1][1])[0])

    def drives(self) -> list[Drive]:
        return [Drive(c.unpack_state(v)[0]) for _, v in self.log[c.STATE]]

    def refusals(self) -> list[tuple]:
        return [c.unpack_refusal(v) for _, v in self.log[c.FSD_REFUSAL]]

    def place(self, x, y, yaw=0.0, tilt=0.0):
        sim = self.m.sim
        q, v, d = sim._qpos_adr[0], sim._qvel_adr[0], sim._data
        d.qpos[q : q + 3] = x, y, sim._home_qpos[q + 2] + (0.6 if tilt else 0.2)
        a, b = math.cos(tilt / 2), math.sin(tilt / 2)
        cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
        d.qpos[q + 3 : q + 7] = cy * a, cy * b, sy * b, sy * a
        d.qvel[v : v + 6] = 0.0
        self.m.state = sim.state()


@pytest.fixture
def make():
    made = []

    def make(**kwargs) -> Bench:
        made.append(Bench(**kwargs))
        return made[-1]

    yield make
    for b in made:
        b.close()


@pytest.fixture
def b(make):
    return make().teleop()


# the stick


@pytest.mark.build("box")
def test_a_double_press_engages_and_a_single_press_cancels(b):
    b.press()
    b.run(40)
    assert not b.engaged and b.drive == Drive.HUMAN and b.refusals() == []
    b.engage()
    assert b.fsd.status == Status.DRIVING and b.drive == Drive.FSD
    b.run(40)
    b.press()
    assert not b.engaged and b.drive == Drive.HUMAN
    assert b.fsd == c.FsdValue(ended=Ended.DRIVER_TAKEOVER)
    b.run(40)
    b.press()
    assert not b.engaged


@pytest.mark.build("box")
def test_presses_too_far_apart_do_not_engage(b):
    b.press(gap=24)
    assert not b.engaged


@pytest.mark.build("box")
def test_a_bouncing_press_does_not_engage(b):
    stick = b.m.stick
    for down in (True, False, True, False, True, True, False, True, False, False):
        stick.report(down, after_ms=4)
    b.run(40)
    assert not b.engaged and b.fsd == c.START_FSD


@pytest.mark.build("box")
@pytest.mark.parametrize(("deflection", "ticks"), [(0.6, 1), (0.3, 5)])
def test_the_stick_takes_over_by_the_takeover_rule(b, deflection, ticks):
    b.engage()
    b.run(20)
    b.m.stick.axes[1] = -deflection
    b.run(ticks - 1)
    assert b.engaged
    b.run(1)
    assert not b.engaged and b.fsd.ended == Ended.DRIVER_TAKEOVER
    b.run(20)
    assert b.m.state.robot_last_controls[0, 0] > 0.0, "the stick does not have the robot"


@pytest.mark.build("box")
def test_a_stick_resting_inside_the_takeover_threshold_leaves_it_engaged(b):
    b.m.stick.axes[1] = -0.14
    b.engage()
    b.run(50)
    assert b.engaged


@pytest.mark.build("box")
def test_a_double_press_in_auto_is_refused_there_and_does_not_wait_for_teleop(make):
    b = make()
    b.m.sim.start_match()
    b.run(50)
    b.press(gap=8)
    assert b.refusals() == [(1, 1, Source.OWN_CONTROL)] and b.drive == Drive.AUTO
    b.skip_to(AUTO_DURATION)
    b.run(20)
    assert b.drive == Drive.HUMAN and not b.engaged and len(b.refusals()) == 1


def roll(b, counts):
    """The wheel's counter moves by each of `counts`, a report apart, then rests."""
    for d in counts:
        b.count = (b.count + d) % 1024
        b.dial()
        b.m.stick.report(False, after_ms=6)
    b.run(12)


@pytest.mark.build("box")
def test_the_wheel_roll_sets_the_stance_up_for_defense_and_nothing_else(b):
    b.run(12)
    assert b.fsd.offense == 0
    roll(b, [1] * 8)
    assert b.fsd.offense == 20
    roll(b, [-1] * 12)
    assert b.fsd.offense == -10
    for _ in range(12):
        roll(b, [-1] * 20)
    assert b.fsd.offense == -100
    line = b.m.switch.overlay(b.m.state)["fsd_stance"]
    assert "-100 defense" in line and "changes nothing" in line
    assert not b.engaged


# engaging is always accepted


@pytest.mark.build("box")
def test_engaging_from_standstill_is_accepted_and_the_robot_moves_off(b):
    x, y = b.m.state.robot_pose[0, :2]
    b.engage()
    b.run(100)
    assert b.engaged and math.hypot(*(b.m.state.robot_pose[0, :2] - (x, y))) > 0.3
    assert b.refusals() == []


@pytest.mark.build("box")
def test_engaging_without_a_plan_yet_is_accepted_and_holds_still(make, monkeypatch):
    monkeypatch.setattr(Pilot, "_pick", lambda *a: None)
    b = make().teleop().engage()
    b.run(25)
    assert b.engaged and b.drive == Drive.FSD and {v for _, v in b.log[c.PATH]} == {b""}
    assert np.abs(b.m.state.robot_last_controls[0]).max() == 0.0
    monkeypatch.undo()
    b.run(c.PATH_LOOPS)
    assert b.engaged and b.log[c.PATH][-1][1]
    assert np.abs(b.m.state.robot_last_controls[0]).max() > 0.0


@pytest.mark.build("box")
def test_engaging_on_a_bump_is_accepted_and_it_drives_off(b):
    b.place(4.62, 2.4, 0.7)
    b.run(10)
    assert b.m.state.robot_z[0] > b.m.sim._home_qpos[b.m.sim._qpos_adr[0] + 2] + 0.03
    b.engage()
    b.run(100)
    x = b.m.state.robot_pose[0, 0]
    assert b.engaged and abs(x - 4.62) > 0.6 and b.refusals() == []


@pytest.mark.build("box")
def test_engaging_while_the_stick_is_pushed_is_accepted_and_then_taken_over(b):
    b.m.stick.axes[1] = -1.0
    b.press(gap=8)
    b.run(3)
    assert not b.engaged and b.refusals() == [] and b.fsd.ended == Ended.DRIVER_TAKEOVER
    assert Drive.FSD in b.drives()


# the three refusals


@pytest.mark.build("box")
def test_the_three_refusals_have_reason_1_and_nothing_else_is_refused(make):
    b = make()
    b.run(5)
    assert b.drive == Drive.PARKED
    b.press(gap=8)
    assert b.refusals() == [(1, 1, Source.OWN_CONTROL)]
    assert b.send("fsd.goto", 700, 400) == [Ack.NOT_ALLOWED]
    assert b.refusals()[1:] == [(2, 1, Source.CMD)]
    b.m.sim.start_match()
    b.run(20)
    b.m.switch.toggle()
    b.run()
    assert b.refusals()[2:] == [(3, 1, Source.OWN_CONTROL)] and b.drive == Drive.AUTO
    b.teleop()
    b.place(*STAND, tilt=math.pi)
    b.run(30)
    assert b.m.switch.pilot.tipped(b.m.state) and b.drive == Drive.HUMAN
    b.press(gap=8)
    assert b.send("fsd.goto", 700, 400) == [Ack.NOT_ALLOWED]
    assert b.refusals()[3:] == [(4, 1, Source.OWN_CONTROL), (5, 1, Source.CMD)]
    assert not b.engaged
    b.m.reset()
    b.run(30)
    assert b.drive == Drive.PARKED
    b.m.switch.toggle()
    b.run()
    assert b.refusals()[5:] == [(6, 1, Source.OWN_CONTROL)]


@pytest.mark.build("box")
def test_tipping_over_ends_it(b):
    b.engage()
    b.place(*STAND, tilt=math.pi)
    b.run(2)
    assert not b.engaged and b.fsd.ended == Ended.GAVE_UP and b.drive == Drive.HUMAN


# the feed


def pairs(b) -> list[tuple[Drive, c.FsdValue]]:
    """At every change into or out of FSD: the `/dash/fsd` value of the same timestamp, after
    checking that it is there and unlike the one before."""
    fsd, out = b.log[c.FSD], []
    states = [(t, Drive(c.unpack_state(v)[0])) for t, v in b.log[c.STATE]]
    for (_, was), (t, drive) in zip(states, states[1:], strict=False):
        if Drive.FSD not in (was, drive):
            continue
        (k,) = [k for k, (at, _) in enumerate(fsd) if at == t]
        assert fsd[k][1] != fsd[k - 1][1]
        out.append((drive, c.unpack_fsd(fsd[k][1])))
    return out


@pytest.mark.build("box")
def test_every_enter_and_leave_has_its_own_fsd_value_at_the_same_timestamp(b):
    for _ in range(2):
        b.engage()
        b.run(30)
        b.press()
        b.run(40)
    b.engage()
    b.m.stick.axes[0] = 1.0
    b.run(2)
    b.m.stick.axes[0] = 0.0
    b.run(5)
    entered = (Drive.FSD, c.FsdValue(Status.DRIVING))
    left = (Drive.HUMAN, c.FsdValue(ended=Ended.DRIVER_TAKEOVER))
    assert pairs(b) == [entered, left] * 3
    values = [v for _, v in b.log[c.FSD]]
    assert all(p != q for p, q in zip(values, values[1:], strict=False)), "sent without a change"


@pytest.mark.build("box")
def test_a_reset_and_the_end_of_the_match_end_it_in_the_tick_the_robot_is_parked(b):
    b.engage()
    b.run(10)
    b.m.reset()
    b.run(1)
    assert pairs(b)[-1] == (Drive.PARKED, c.FsdValue(ended=Ended.DISABLED))
    b.teleop().engage()
    assert b.send("fsd.stance", 40) == [Ack.APPLIED]
    b.skip_to(FULL_MATCH_DURATION)
    b.run(6)
    assert int(b.m.state.match.match_state) == 3
    assert pairs(b)[-1] == (Drive.PARKED, c.FsdValue(ended=Ended.DISABLED))
    assert b.log[c.PATH][-1] == (b.log[c.STATE][-1][0], b"")


@pytest.mark.build("box")
def test_the_path_starts_at_the_robot_and_goes_on_whoever_drives(b):
    b.run(60)
    b.engage()
    b.run(60)
    b.press()
    b.run(60)
    human = next(t for t, v in b.log[c.STATE] if c.unpack_state(v)[0] == Drive.HUMAN)
    path, motion = [(t, v) for t, v in b.log[c.PATH] if t >= human], dict(b.log[c.MOTION])
    for t, v in path:
        points = np.array(c.unpack_path(v))
        assert len(points) == c.PATH_POINTS and len(v) == 8 * c.PATH_POINTS
        assert np.hypot(*np.diff(points, axis=0).T).max() < 3.6 * c.PATH_STEP_S
        assert c.unpack_path(v)[0] == c.unpack_motion(motion[t])[:2]
    states = [t for t, _ in b.log[c.STATE]][-3:]
    drives = b.drives()[-3:]
    assert drives == [Drive.HUMAN, Drive.FSD, Drive.HUMAN]
    sent = np.array([t for t, _ in path])
    assert set(states) <= set(sent)
    assert np.diff(sent[sent >= states[0]]).max() == c.PATH_LOOPS * 20_000


@pytest.mark.build("box")
def test_self_driving_starts_on_the_path_shown_while_a_person_drove(b):
    b.run(40)
    pilot = b.m.switch.pilot
    b.m.stick.press()
    b.run(8)
    b.m.stick.press()
    while not b.engaged:
        goal, beyond = pilot.goal, pilot.beyond
        shown = np.array(c.unpack_path(b.log[c.PATH][-1][1]))
        b.run()
    assert pilot.goal.same(goal) and pilot.beyond.same(beyond)
    first = np.array(c.unpack_path(b.log[c.PATH][-1][1]))
    assert np.hypot(*(first - shown).T).max() < 0.5


@pytest.mark.build("box")
def test_a_person_driving_is_not_moved_or_marked_as_self_driving_by_the_path(make):
    logs = []
    for hidden in (False, True):
        bench = make()
        if hidden:
            bench.m.switch.path = lambda _state: None
        bench.teleop()
        bench.m.stick.axes[1] = -0.6
        bench.run(100)
        logs.append(bench.log)
        assert Drive.FSD not in bench.drives()
        assert {v for _, v in bench.log[c.FSD]} == {c.pack_fsd(c.START_FSD)}
    shown, hidden = logs
    assert len([v for _, v in shown[c.PATH] if v]) >= 20
    assert {v for _, v in hidden[c.PATH]} == {b""}
    assert {n for n in FEED if shown[n] != hidden[n]} == {c.PATH}


@pytest.mark.build("box")
def test_there_is_no_path_where_self_driving_cannot_be_engaged(make):
    b = make()
    b.run(30)
    assert [v for _, v in b.log[c.PATH]] == [b""] and b.drive == Drive.PARKED
    b.m.sim.start_match()
    b.run(30)
    assert [v for _, v in b.log[c.PATH]] == [b""] * 7 and b.drive == Drive.AUTO
    b.skip_to(AUTO_DURATION)
    b.run(30)
    first = next(t for t, v in b.log[c.PATH] if v)
    assert first == b.log[c.STATE][-1][0] and b.drive == Drive.HUMAN
    b.place(*STAND, tilt=2.0)
    b.run(6)
    assert b.log[c.PATH][-1][1] == b""
    b.place(*STAND)
    b.run(30)
    assert b.log[c.PATH][-1][1] != b""
    b.skip_to(FULL_MATCH_DURATION)
    b.run(6)
    assert b.log[c.PATH][-1] == (b.log[c.STATE][-1][0], b"") and b.drive == Drive.PARKED


@pytest.mark.build("box")
def test_a_robot_on_a_bump_gets_off_it_before_the_path_begins(b):
    b.place(4.62, 2.4, 0.7)
    b.run(20)
    points = np.array(c.unpack_path(b.log[c.PATH][-1][1]))
    assert np.hypot(*np.diff(points, axis=0).T).max() < 3.6 * c.PATH_STEP_S


@pytest.mark.build("box")
@pytest.mark.parametrize("engaged", [False, True])
def test_a_plan_that_is_lost_is_cleared(b, monkeypatch, engaged):
    if engaged:
        b.engage()
    b.run(20)
    lost = b.log[c.PATH][-1][0]
    monkeypatch.setattr(type(b.m.switch), "path", lambda *a: None)
    b.run(20)
    assert b.engaged == engaged
    assert [v for t, v in b.log[c.PATH] if t > lost] == [b""] * 4


@pytest.mark.build("box")
def test_the_encoders_are_the_contracts(b):
    b.engage()
    b.run(11)
    switch, state = b.m.switch, b.m.state
    assert b.log[c.FSD][-1][1] == c.pack_fsd(switch.rules.value())
    assert b.log[c.STATE][-1][1] == c.pack_state(Drive.FSD, c.Alliance.BLUE)
    at, sent = b.log[c.PATH][-1]
    while at != b.log[c.MOTION][-1][0]:
        b.run()
        at, sent = b.log[c.PATH][-1]
    assert sent == c.pack_path(switch.path(b.m.state)) and state is not None


@pytest.mark.build("box")
def test_the_capability_bits_are_what_is_published(make):
    plain = {c.HELLO, c.STATE, c.CLOCK, c.MOTION, c.ROBOTS, c.FSD, c.ACK}
    for fsd, caps, topics in ((False, 2, plain), (True, 119, plain | {c.PATH, c.FSD_REFUSAL})):
        b = make(fsd=fsd)
        b.run(2)
        if fsd:
            b.press(gap=8)
        hello = b.inst.getIntegerArrayTopic(c.HELLO).getEntry([]).get()
        assert hello == c.hello(BOOT, caps)
        exists = {n for n in c.TOPICS if n not in (c.CMD, c.ACK, c.HELLO)
                  and b.inst.getTopic(n).exists()}  # fmt: skip
        assert exists == topics - {c.ACK, c.HELLO}
        assert bool(caps & c.CAP_FSD) == (c.PATH in topics)
        assert bool(caps & c.CAP_REFUSALS) == (c.FSD_REFUSAL in topics)
        assert not caps & c.CAP_PATH_META and c.PATH_META not in exists
        assert b.send("fsd.stance", 5) == ([Ack.APPLIED] if fsd else [Ack.UNKNOWN_COMMAND])


# the dashboard's commands


@pytest.mark.build("box")
def test_stance_and_clear_are_applied_and_bad_ones_are_not(b):
    assert b.send("fsd.stance", -35) == [Ack.APPLIED] and b.fsd.offense == -35
    assert b.send("fsd.stance", 101) == [Ack.BAD_ARGUMENTS]
    assert b.send("fsd.clear") == [Ack.APPLIED] and not b.engaged
    assert b.send("fsd.goto", 9000, 400) == [Ack.BAD_ARGUMENTS]
    assert b.send("fsd.nonsense") == [Ack.UNKNOWN_COMMAND]
    assert b.send("auto.select", "") == [Ack.NOT_ALLOWED]
    assert b.refusals() == []


@pytest.mark.build("box")
def test_goto_from_human_engages_at_once_stops_on_the_point_and_hands_back(b):
    assert b.send("fsd.goto", 280, 620, 1571) == [Ack.APPLIED]
    target = c.FsdValue(Status.DRIVING, Trip.GOTO_THEN_STOP, 0, 280, 620, 1571)
    assert b.engaged and b.fsd == target and b.drive == Drive.FSD
    for _ in range(80):
        b.run(5)
        if not b.engaged:
            break
    x, y, yaw = b.m.state.robot_pose[0]
    assert b.fsd == replace(target, status=Status.ARRIVED, ended=Ended.REACHED), (x, y, yaw)
    assert math.hypot(x - 2.8, y - 6.2) < 0.12 and abs(yaw - 1.571) < 0.06
    b.run(60)
    assert b.fsd == c.FsdValue(ended=Ended.REACHED) and b.drive == Drive.HUMAN
    assert [d for d, _ in pairs(b)] == [Drive.FSD, Drive.HUMAN]


@pytest.mark.build("box")
def test_goto_while_engaged_is_an_errand_and_clear_goes_back_to_its_own_play(b):
    b.engage()
    b.run(20)
    assert b.send("fsd.goto", 280, 600) == [Ack.APPLIED]
    assert (b.fsd.trip, b.fsd.x_cm, b.fsd.y_cm) == (Trip.ERRAND, 280, 600)
    assert b.m.switch.pilot.point.xy == (2.8, 6.0)
    assert b.send("fsd.clear") == [Ack.APPLIED]
    assert b.engaged and b.fsd == c.FsdValue(Status.DRIVING) and b.m.switch.pilot.point is None
    assert b.send("fsd.goto", 280, 600) == [Ack.APPLIED]
    for _ in range(100):
        b.run(5)
        if b.fsd.trip == Trip.NONE or b.fsd.status == Status.ARRIVED:
            break
    assert b.engaged and b.fsd.status == Status.ARRIVED
    b.run(60)
    assert b.engaged and b.fsd == c.FsdValue(Status.DRIVING)


@pytest.mark.build("box")
def test_clear_ends_a_trip_the_dashboard_started(b):
    b.send("fsd.goto", 280, 600)
    b.run(10)
    assert b.send("fsd.clear") == [Ack.APPLIED]
    assert not b.engaged and b.fsd == c.FsdValue(ended=Ended.CLEARED)


@pytest.mark.build("box")
def test_a_stick_off_centre_is_held_at_zero_after_a_hand_back_nobody_asked_for(b):
    b.m.stick.axes[1] = -(DEADBAND + 0.04)
    b.send("fsd.goto", 280, 600)
    b.run(10)
    b.send("fsd.clear")
    b.run(30)
    assert np.abs(b.m.state.robot_last_controls[0]).max() == 0.0
    b.m.stick.axes[1] = 0.0
    b.run(2)
    b.m.stick.axes[1] = -0.14
    b.run(3)
    assert b.m.state.robot_last_controls[0, 0] > 0.0


# without --fsd


# sha256 of what feat/mujoco-dash (759213d) sends for `plain_session`.
PLAIN = "d5ace5e008ebeb2afb281e5b9c347d84fcd1c0df4c6407db99c6c1541ccf7e6a"


def plain_session(feed_of) -> str:
    """Every topic's timestamps and bytes over all match phases, for robots that jump about, with
    commands. `feed_of(inst, now)` gives a feed and the State its robots start from."""
    inst = ntcore.NetworkTableInstance.create()
    options = ntcore.PubSubOptions(sendAll=True, keepDuplicates=True, pollStorage=100_000)
    subs = [inst.getRawTopic(n).subscribe(c.TOPICS[n].type_string, b"", options) for n in FEED]
    acks = inst.getIntegerArrayTopic(c.ACK).subscribe([], options)
    hello = inst.getIntegerArrayTopic(c.HELLO).subscribe([], options)
    cmd = inst.getStringArrayTopic(c.CMD).publish(options)
    now = [1_000_000_000]
    feed, state = feed_of(inst, lambda: now[0])
    rng, digest = np.random.default_rng(11), hashlib.sha256()
    for k in range(400):
        phase = k // 100
        elapsed = (0.0, 5.0, AUTO_DURATION, FULL_MATCH_DURATION)[phase] + (k % 100) * c.LOOP_S
        pose = np.round(rng.uniform([0, 0, -3], [16, 8, 3], (2, 3)), 3)
        match = replace(state.match, match_state=phase, elapsed=elapsed, running=phase in (1, 2),
                        clock=max(FULL_MATCH_DURATION - elapsed, 0.0))  # fmt: skip
        if k % 40 == 7:
            name, *args = (("fsd.goto", "800", "400"), ("fsd.stance", "30"), ("fsd.clear",),
                           ("auto.select", ""), ("nonsense",))[k // 40 % 5]  # fmt: skip
            cmd.set([str(BOOT), str(k), name, *args])
        feed.publish(replace(state, robot_pose=pose, sim_time=k * c.LOOP_S, match=match), (False,))
        now[0] += 20_000
    for sub in (hello, *subs, acks):
        rows = [(v.time, bytes(v.value) if isinstance(v.value, bytes) else list(v.value))
                for v in sub.readQueue()]  # fmt: skip
        if sub is hello:
            rows = [r[1] for r in rows]
        digest.update(repr(rows).encode())
        sub.close()
    cmd.close()
    feed.close()
    ntcore.NetworkTableInstance.destroy(inst)
    return digest.hexdigest()


@pytest.mark.build("box")
def test_self_driving_and_every_other_topic_are_the_same_with_and_without_robot_sight(make):
    logs = []
    for truth in (True, False):
        bench = make(robots_truth=truth).teleop().engage()
        assert bench.send("fsd.goto", 700, 250)[0] == Ack.APPLIED
        bench.run(150)
        logs.append(bench.log)
    exact, seen = logs
    assert len(exact[c.PATH]) > 10
    assert {n for n in FEED if exact[n] != seen[n]} == {c.ROBOTS}
    assert [t for t, _ in exact[c.ROBOTS]] == [t for t, _ in seen[c.ROBOTS]]


@pytest.mark.build("box")
@pytest.mark.parametrize("flags", [(), ("--robots-truth",)])
def test_the_app_lists_the_robots_our_cameras_see_unless_told_otherwise(tmp_path, flags):
    robots = "".join(
        f'[[robots]]\nname = "{name}"\nalliance = "{name}"\ncontrol = "{control}"\n'
        for name, control in (("blue", "human"), ("red", "idle"))
    )
    path = write_config(tmp_path / "c.toml", render="meshes = false", robots=robots)
    feeds = []

    def look(app):
        yield from ticks(5)
        feeds.append(app.servers[-1].dash)

    app = run_app(
        ["run", "--config", path, "--fsd", "--dash", "--nt-port", free_port(), *flags], look
    )
    assert app.code == 0
    (feed,) = feeds
    assert isinstance(feed.driver, Switch)
    assert (feed.sight is None) == bool(flags)


@pytest.mark.build("box")
def test_without_the_flag_the_feed_is_byte_identical_to_the_branch_it_came_from(monkeypatch):
    from pwrdrive.core.sim import Sim
    from pwrdrive.fakerobot.dash_feed import DashFeed

    def feed_of(inst, now):
        sim = Sim(config())
        return DashFeed(inst, sim, now=now, boot=BOOT, robots_truth=True), sim.reset(0)

    monkeypatch.setattr(c, "CORE_MINOR", 2)
    assert plain_session(feed_of) == PLAIN


def test_the_flag_needs_the_window(capsys):
    with pytest.raises(SystemExit):
        main(["run", "--fsd", "--headless", "--frames", "1"])
    assert "--fsd needs the window" in capsys.readouterr().err

