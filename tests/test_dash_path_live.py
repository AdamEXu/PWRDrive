"""`/dash/path` as section 9.2 of dash/1.2 has it, from the live server in real time, read over the
wire by an NT4 client."""

from __future__ import annotations

import math
import socket
import time

import ntcore
import numpy as np
import pytest
from nt_rig import Client, free_port, until
from test_fsd_drive import config

from pwrdrive.core.match import AUTO_DURATION, FULL_MATCH_DURATION, PAUSE_DURATION
from pwrdrive.dash_sim import contract as c
from pwrdrive.dash_sim.contract import Drive, Ended
from pwrdrive.fakerobot.nt_server import FakeRobotNTServer
from pwrdrive.fsd.crest import LEAVE_BUMP
from pwrdrive.fsd.goals import PASS_FAR, WORST, Goals, Kind
from pwrdrive.fsd.path import ACCEL, START
from pwrdrive.fsd.pilot import Pilot
from scripts.record_fsd_feed import Match

pytestmark = pytest.mark.build("box")
EMPTY_WITHIN = 0.5  # s
STAND = (2.4, 4.0)
AT_LEAST_EVERY = 0.25 + 0.05  # s, and what a busy computer may be late by
WATCHED = (c.PATH, c.MOTION, c.STATE, c.FSD)


def feed_port() -> int:
    with socket.socket() as s:
        try:
            s.bind(("127.0.0.1", 5899))
        except OSError:
            return free_port()
    return 5899


class Live:
    def __init__(self, **match):
        self.m = Match(config(**match))
        self.m.switch.warm_up(self.m.state)
        port = feed_port()
        self.server = FakeRobotNTServer(self.m.sim, port=port, dash=True, dash_driver=self.m.switch)
        self.server.start()
        self.truth: dict[int, np.ndarray] = {}
        self.stamp = 0
        self.server.dash.now = self._now
        self.client = Client(port)
        self.subs = {n: self.client.every_value(n, c.TOPICS[n].type_string) for n in WATCHED}
        self.cmd = self.server.dash.inst.getStringArrayTopic(c.CMD).publish()
        self.log = {n: [] for n in WATCHED}
        boot = self.client.every_value(c.HELLO, "int[]")
        assert until(lambda: self.server.dash.boot in (boot.get().value() or ()))
        self.due = time.perf_counter()

    def _now(self) -> int:
        self.stamp = ntcore._now()
        return self.stamp

    def run(self, seconds: float) -> None:
        for _ in range(round(seconds * 50)):
            self.m.tick()
            self.server.publish(self.m.state, human_in_auto=self.m.human_in_auto)
            self.truth[self.stamp] = self.m.state.robot_pose[0, :2].copy()
            self.due = max(self.due + c.LOOP_S, time.perf_counter() - 0.1)
            time.sleep(max(self.due - time.perf_counter(), 0.0))
        self.read()

    def read(self) -> None:
        time.sleep(0.1)
        for n, sub in self.subs.items():
            self.log[n] += [(v.server_time(), bytes(v.value())) for v in sub.readQueue()]

    def teleop(self) -> Live:
        self.m.sim.start_match()
        self.run(0.1)
        self.skip_to(AUTO_DURATION)
        self.run(0.6)
        assert self.drive == Drive.HUMAN
        return self

    def skip_to(self, seconds: float) -> None:
        """Three ticks before this time of TELEOP, without driving through what is between."""
        ticks = round((seconds + PAUSE_DURATION) * 50)
        self.m.sim._match_start_tick = self.m.sim._tick - ticks + 3

    @property
    def engaged(self) -> bool:
        return self.m.switch.engaged

    @property
    def drive(self) -> Drive:
        return self.changes()[-1][1]

    def changes(self) -> list[tuple[int, Drive]]:
        return [(t, Drive(c.unpack_state(v)[0])) for t, v in self.log[c.STATE]]

    def changed(self, drive: Drive) -> int:
        """When `/dash/state` last became `drive`."""
        (at, now) = self.changes()[-1]
        assert now == drive
        return at

    def paths(self, since: int = 0) -> list[tuple[int, np.ndarray]]:
        return [(t, np.array(c.unpack_path(v)).reshape(-1, 2))
                for t, v in self.log[c.PATH] if t >= since]  # fmt: skip

    def place(self, x, y, yaw=0.0, tilt=0.0, robot=0) -> None:
        sim = self.m.sim
        q, v, d = sim._qpos_adr[robot], sim._qvel_adr[robot], sim._data
        d.qpos[q : q + 3] = x, y, sim._home_qpos[q + 2] + (0.6 if tilt else 0.0)
        a, b = math.cos(tilt / 2), math.sin(tilt / 2)
        cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
        d.qpos[q + 3 : q + 7] = cy * a, cy * b, sy * b, sy * a
        d.qvel[v : v + 6] = 0.0
        self.m.state = sim.state()

    def check(self, since: int = 0) -> None:
        """Every path sent since then: never an old value, 16 points, the first where the robot was
        at the timestamp, the next as far as it gets in 0.2 s."""
        motion = dict(self.log[c.MOTION])
        sent = self.paths(since)
        assert len(sent) > 5
        assert np.diff([t for t, _ in sent]).max() / 1e6 <= AT_LEAST_EVERY
        for t, p in sent:
            assert len(p) == c.PATH_POINTS
            assert math.dist(p[0], self.truth[t]) < 1e-6
            _, _, _, vx, vy, *_ = c.unpack_motion(motion[t])
            on_bump = any(x0 - 0.1 < p[0, 0] < x1 + 0.1 and y0 < p[0, 1] < y1
                          for x0, y0, x1, y1 in self.m.switch.field.bump_spans)  # fmt: skip
            least = LEAVE_BUMP if on_bump else START
            fastest = max(math.hypot(vx, vy), least) + ACCEL * c.PATH_STEP_S
            assert math.dist(p[0], p[1]) < fastest * c.PATH_STEP_S + 0.05

    def close(self) -> None:
        self.cmd.close()
        self.client.close()
        self.server.close()


@pytest.fixture
def make():
    made = []

    def make(**match) -> Live:
        made.append(Live(**match))
        return made[-1]

    yield make
    for live in made:
        live.close()


@pytest.fixture
def live(make):
    return make().teleop()


def steer_away(live, share=1.0) -> None:
    p = live.paths()[-1][1]
    way = p[5] - p[0]
    way = way / max(np.hypot(*way), 1e-6)
    live.m.stick.axes[1], live.m.stick.axes[0] = share * way


def test_the_path_stays_on_a_robot_steered_hard_away_from_it(live):
    live.place(7.0, 2.4)
    live.run(0.5)
    since = live.stamp
    for _ in range(6):
        steer_away(live)
        live.run(0.5)
    live.check(since)
    x = np.array([p for t, p in live.truth.items() if t > since])
    assert np.hypot(*np.diff(x[::10], axis=0).T).max() / 0.2 > 2.0, "it was not driven hard"
    assert {d for t, d in live.changes()[1:] if t > since} == set()


def test_every_repeat_of_a_robot_standing_still_arrives(live):
    live.place(*STAND)
    live.run(0.6)
    since = live.stamp
    live.run(2.0)
    live.check(since)
    sent = live.paths(since)
    assert len(sent) >= 19
    assert (live.stamp - sent[-1][0]) / 1e6 < 0.12


def test_a_robot_that_waits_while_it_drives_itself_sends_points_that_do_not_move(live):
    live.place(*STAND)
    live.place(STAND[0] + 0.05, STAND[1] + 1.2, robot=1)
    live.cmd.set([str(live.server.dash.boot), "1", c.FSD_GOTO, "245", "520"])
    live.run(3.0)
    since = live.stamp
    live.run(2.0)
    assert live.engaged and live.drive == Drive.FSD
    sent = live.paths(since)
    assert len(sent) >= 19 and np.diff([t for t, _ in sent]).max() / 1e6 <= AT_LEAST_EVERY
    for t, p in sent:
        assert len(p) == c.PATH_POINTS and np.ptp(p, axis=0).max() == 0.0
        assert math.dist(p[0], live.truth[t]) < 1e-6
    raw = [v for t, v in live.log[c.PATH] if t >= since]
    assert sum(a == b for a, b in zip(raw, raw[1:], strict=False)) > 5, "nothing was repeated"


def test_engaging_starts_on_the_path_drawn_and_a_takeover_leaves_no_gap(live):
    since = live.stamp
    live.run(0.5)
    pilot, goals = live.m.switch.pilot, []
    live.m.switch.toggle()
    goals.append(pilot.goal)
    live.run(0.02)
    goals.append(pilot.goal)
    assert live.engaged and goals[1].same(goals[0])
    engaged = live.changed(Drive.FSD)
    live.run(1.0)
    live.m.stick.axes[1] = 1.0
    live.run(0.5)
    assert not live.engaged
    taken = live.changed(Drive.HUMAN)
    live.run(0.5)
    live.check(since)
    at = dict(live.paths(since))
    before = [p for t, p in at.items() if t < engaged][-1]
    assert np.hypot(*(at[engaged] - before).T).max() < 0.5
    assert engaged in at and taken in at


@pytest.mark.parametrize("engaged", [False, True])
def test_a_robot_that_tips_over_is_human_with_an_empty_path_until_it_stands(live, engaged):
    if engaged:
        live.m.switch.toggle()
        live.run(0.4)
        assert live.drive == Drive.FSD
    tipped = live.stamp
    live.place(*STAND, tilt=math.pi)
    live.run(1.5)
    assert live.drive == Drive.HUMAN
    if engaged:
        assert c.unpack_fsd(live.log[c.FSD][-1][1]).ended == Ended.GAVE_UP
    sent = live.paths(tipped + 1)
    first = next(t for t, p in sent if not len(p))
    assert (first - tipped) / 1e6 <= 0.2 < EMPTY_WITHIN
    empty = [(t, p) for t, p in sent if t >= first]
    assert not any(len(p) for _, p in empty) and len(empty) >= 12
    assert np.diff([t for t, _ in empty]).max() / 1e6 <= AT_LEAST_EVERY
    live.place(*STAND)
    live.run(0.5)
    assert len(live.paths()[-1][1]) == c.PATH_POINTS


@pytest.mark.parametrize("engaged", [False, True])
def test_a_disabled_robot_has_an_empty_path_at_once(live, engaged):
    if engaged:
        live.m.switch.toggle()
        live.run(0.3)
    live.skip_to(FULL_MATCH_DURATION)
    live.run(0.5)
    parked = live.changed(Drive.PARKED)
    assert [(t, len(p)) for t, p in live.paths(parked)] == [(parked, 0)]


def test_the_path_is_empty_all_through_auto(make):
    live = make()
    live.run(0.3)
    assert live.drive == Drive.PARKED and [len(p) for _, p in live.paths()] == [0]
    live.m.sim.start_match()
    live.run(1.0)
    sent = live.paths(live.changed(Drive.AUTO))
    assert len(sent) >= 10 and not any(len(p) for _, p in sent)
    assert np.diff([t for t, _ in sent]).max() / 1e6 <= AT_LEAST_EVERY


@pytest.mark.parametrize("breaks", ["preview", "refresh"])
def test_a_planner_that_crashes_leaves_an_empty_path_and_the_rest_of_the_feed(
    live, monkeypatch, breaks
):
    def crash(*_):
        raise RuntimeError("lost its inputs")

    crashed = live.stamp
    monkeypatch.setattr(Pilot, breaks, crash)
    live.run(1.0)
    first = next(t for t, p in live.paths(crashed + 1) if not len(p))
    assert (first - crashed) / 1e6 <= EMPTY_WITHIN
    assert len([t for t, _ in live.log[c.MOTION] if t > crashed]) >= 45 and not live.engaged
    monkeypatch.undo()
    live.run(0.5)
    assert len(live.paths()[-1][1]) == c.PATH_POINTS


def test_a_feed_that_stops_while_the_server_goes_on_leaves_an_empty_path(live, monkeypatch):
    assert len(live.paths()[-1][1])
    monkeypatch.setattr(type(live.server.dash), "_robots", lambda *_: 1 / 0)
    live.run(0.2)
    assert live.server.dash is None
    assert until(lambda: live.read() or not len(live.paths()[-1][1]), 1.0)


def test_while_a_person_drives_the_goal_does_not_flip_between_two_as_good(live):
    m, pilot = live.m, live.m.switch.pilot
    away = m.state.fuel_pos.copy()
    y0 = pilot.goals.width / 2.0

    def seen(y):
        fuel, robots = away.copy(), m.state.robot_pose.copy()
        fuel[:] = 9.0, 1.5, 5.0
        fuel[0], fuel[1] = (2.0, y0 + 1.6, 0.08), (2.0, y0 - 1.6, 0.08)
        robots[0] = 3.0, y, 0.0
        m.state = m.sim.state()
        m.state.fuel_pos[:], m.state.robot_pose[:] = fuel, robots
        m.state.fuel_vel[:] = 0.0
        return m.state

    def goal(y, later=0) -> float:
        state = seen(y)
        state.tick += later
        pilot.preview(state)
        assert pilot.goal.kind is Kind.PICKUP
        return pilot.goal.y

    fresh = []
    for y in (y0 + 0.05, y0 - 0.05):
        pilot.disengage()
        fresh.append(goal(y) > y0)
    assert fresh == [True, False]
    pilot.disengage()
    first = goal(y0 + 0.05)
    assert [goal(y0 + d) for d in (-0.05, 0.05) * 5] == [first] * 10
    state = seen(y0 - 0.05)
    assert pilot.engage(state) == ""
    pilot.drive(state)
    assert pilot.goal.y == first
    assert [goal(y0 - 1.0, later) for later in (0, 45)] == [first] * 2
    assert goal(y0 - 1.0, 60) < y0, "it does not change to one that stays clearly better"


def test_passes_are_checked_all_at_once_as_one_by_one(live):
    goals: Goals = live.m.switch.pilot.goals
    rng = np.random.default_rng(3)
    xy = rng.uniform((0, 0), (goals.length, goals.width), (4000, 2))

    def one(x, y):
        outside = goals.line + WORST < goals.depth(x) < PASS_FAR
        clear = not goals.field.trench_at(x, y, 0.3)
        return outside and clear and goals.landing(x, y) is not None

    each = np.array([one(*q) for q in xy])
    assert (goals.can_pass_from(xy) == each).all() and 0.2 < each.mean() < 0.8
    assert goals.can_pass_from(xy[:0]).shape == (0,)
