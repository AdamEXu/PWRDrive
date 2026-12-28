"""The simulated robot through its scripted scenarios, read back as the dashboard would."""

import struct
from collections import Counter

import ntcore
import numpy as np
import pytest

from pwrdrive.dash_sim import contract as c
from pwrdrive.dash_sim import record
from pwrdrive.dash_sim.contract import Ack, Drive, Ended, FsdValue, Safety, Status, Trip
from pwrdrive.dash_sim.fsd import UNCOVERED_S
from pwrdrive.dash_sim.scenarios import scenario
from pwrdrive.dash_sim.server import Options, SimRobot, parse_cycle
from pwrdrive.dash_sim.world import DEFAULT_DRIVER, SimWorld

pytestmark = pytest.mark.skipif(not DEFAULT_DRIVER.exists(), reason="driver.npz is missing")

START = 1_000_000_000
RAW = (c.STATE, c.PATH, c.PATH_META, c.ROBOTS, c.FSD, c.MOTION, c.FSD_REFUSAL)


class FakeClock:
    def __init__(self):
        self.us = START

    def __call__(self) -> int:
        return self.us


class Run:
    def __init__(self, name, seconds, seed, cycle=None, record_to=None, **options):
        inst = ntcore.NetworkTableInstance.create()
        recorder = None
        if record_to is not None:
            recorder = record.Recorder(inst, record_to, record.info(1, seed, {}, []))
        opts = ntcore.PubSubOptions(sendAll=True, pollStorage=10000, keepDuplicates=True)
        subs = {n: inst.getRawTopic(n).subscribe(c.TOPICS[n].type_string, b"", opts) for n in RAW}
        ack = inst.getIntegerArrayTopic(c.ACK).subscribe([], opts)
        self.script = scenario(name) if name else None
        clock = FakeClock()
        cycle = cycle or self.script.cycle
        world = SimWorld("2026", seed=seed)
        hooks = recorder.hooks() if recorder else {}
        robot = SimRobot(world, Options(cycle=parse_cycle(cycle), seed=seed, **options), inst,
                         now=clock, scenario=self.script, **hooks)  # fmt: skip
        self.got = {n: [] for n in RAW} | {c.ACK: []}
        for _ in range(round(seconds / c.LOOP_S)):
            robot.loop()
            for n, sub in subs.items():
                self.got[n] += [(v.time, bytes(v.value)) for v in sub.readQueue()]
            self.got[c.ACK] += [(v.time, list(v.value)) for v in ack.readQueue()]
            clock.us += 20_000
        self.robot = robot
        robot.close()
        if recorder is not None:
            recorder.close()
        ntcore.NetworkTableInstance.destroy(inst)

    def at(self, t: int) -> float:
        return round((t - START) / 1e6, 6)

    def fsd(self) -> list[tuple[float, FsdValue]]:
        return [(self.at(t), c.unpack_fsd(v)) for t, v in self.got[c.FSD]]

    def drives(self) -> list[tuple[float, int]]:
        return [(self.at(t), c.unpack_state(v)[0]) for t, v in self.got[c.STATE]]

    def acks(self) -> list[tuple[float, list[int]]]:
        return [(self.at(t), a) for t, a in self.got[c.ACK]]

    def refusals(self) -> list[tuple[float, tuple[int, int, int]]]:
        return [(self.at(t), c.unpack_refusal(v)) for t, v in self.got[c.FSD_REFUSAL]]

    def ends(self) -> list[tuple[float, Ended]]:
        """Each end of FSD once, with its time."""
        out, last = [], Ended.NONE
        for t, v in self.fsd():
            if v.ended != last and v.ended != Ended.NONE:
                out.append((t, Ended(v.ended)))
            last = v.ended
        return out

    def ended(self) -> list[Ended]:
        return [e for _, e in self.ends()]

    def check_one_timestamp(self):
        """Path and meta pair on the raw timestamp; every drive change into or out of FSD has
        a /dash/fsd value with its timestamp, and every engage by a tap its ack too."""
        paths = [t for t, _ in self.got[c.PATH]]
        assert paths == [t for t, _ in self.got[c.PATH_META]]
        fsd = {t: c.unpack_fsd(v) for t, v in self.got[c.FSD]}
        ack_times = {t for t, _ in self.got[c.ACK]}
        drives = [(t, c.unpack_state(v)[0]) for t, v in self.got[c.STATE]]
        for (_, a), (t, b) in zip(drives, drives[1:], strict=False):
            if Drive.FSD in (a, b):
                assert t in fsd, self.at(t)
            if b == Drive.FSD and fsd[t].trip == Trip.GOTO_THEN_STOP:
                assert t in ack_times, self.at(t)

    def check_combinations(self):
        drives = self.drives()
        for t, v in dict(self.fsd()).items():
            drive = [d for td, d in drives if td <= t][-1]
            ok = {
                (Status.NONE, Trip.NONE): drive != Drive.FSD,
                (Status.DRIVING, Trip.NONE): drive == Drive.FSD,
                (Status.DRIVING, Trip.ERRAND): drive == Drive.FSD,
                (Status.DRIVING, Trip.GOTO_THEN_STOP): drive == Drive.FSD,
                (Status.UNREACHABLE, Trip.ERRAND): drive == Drive.FSD,
                (Status.UNREACHABLE, Trip.GOTO_THEN_STOP): drive == Drive.FSD,
                (Status.ARRIVED, Trip.ERRAND): drive == Drive.FSD and v.ended == Ended.NONE,
                (Status.ARRIVED, Trip.GOTO_THEN_STOP): drive == Drive.HUMAN
                and v.ended == Ended.REACHED,
            }.get((v.status, v.trip), False)
            assert ok, (t, v, drive)


@pytest.fixture(scope="module")
def tap_goto():
    return Run("tap-goto", 34.0, seed=10)


def test_tap_goto(tap_goto):
    r = tap_goto
    assert r.robot.caps == 127
    fsd = r.fsd()
    assert fsd[0] == (0.0, c.START_FSD)
    first_ack = r.acks()[0]
    assert first_ack == (2.1, [2_000_000_001, Ack.APPLIED])
    assert (2.1, Drive.FSD) in r.drives()
    engaged = dict(fsd)[2.1]
    assert (engaged.status, engaged.trip, engaged.ended) == (Status.DRIVING, Trip.GOTO_THEN_STOP,
                                                            Ended.NONE)  # fmt: skip
    reached = [(t, v) for t, v in fsd if v.ended == Ended.REACHED and v.status == Status.ARRIVED]
    assert len(reached) == 2
    for t, v in reached:
        assert (t, Drive.HUMAN) in r.drives()
        assert (round(t + c.ARRIVED_S, 6), FsdValue(offense=v.offense, ended=Ended.REACHED)) in fsd
    assert reached[1][1].heading_mrad == 1571 and reached[1][1].offense == 60
    assert r.ended() == [Ended.REACHED, Ended.REACHED, Ended.CLEARED, Ended.DRIVER_TAKEOVER]
    r.check_one_timestamp()
    r.check_combinations()


def test_reached_means_at_rest_on_the_target(tap_goto):
    motion = {t: c.unpack_motion(v) for t, v in tap_goto.got[c.MOTION]}
    for t, v in tap_goto.got[c.FSD]:
        f = c.unpack_fsd(v)
        if f.status == Status.ARRIVED:
            x, y, yaw, vx, vy, omega, _ = motion[t]
            assert np.hypot(x - f.x_cm / 100, y - f.y_cm / 100) <= c.ARRIVE_POS_M + 0.006
            assert np.hypot(vx, vy) <= c.STOP_SPEED_MPS and abs(omega) <= c.STOP_OMEGA_RADPS


def test_the_robot_stays_put_after_a_hand_back_it_did_not_start(tap_goto):
    motion = [(tap_goto.at(t), c.unpack_motion(v)) for t, v in tap_goto.got[c.MOTION]]
    cleared = next(t for t, v in tap_goto.fsd() if v.ended == Ended.CLEARED)
    later = [m for t, m in motion if cleared + 0.7 <= t < cleared + 1.4]
    assert max(np.hypot(m[3], m[4]) for m in later) < 0.05


def test_path_meta_is_paired_and_reports_what_it_should(tap_goto):
    metas = [c.unpack_meta(v) for _, v in tap_goto.got[c.PATH_META]]
    assert {m[7] for m in metas} == {255}
    assert metas[0][6] == 255
    for (_, p), m in zip(tap_goto.got[c.PATH], metas, strict=True):
        if not p:
            assert m[2] == 0 and m[6] == 255
        if m[2] == 0:
            assert m[:2] == (0, 0) and m[4] == 0 and m[5] == 0
        assert 0 <= m[5] <= 150 and m[3] <= Safety.STOPPED


def test_robots_at_10_hz_in_every_state(tap_goto):
    times = np.array([t for t, _ in tap_goto.got[c.ROBOTS]])
    assert set(np.diff(times)) == {100_000}
    for _, v in tap_goto.got[c.ROBOTS]:
        robots = c.unpack_robots(v)
        assert len(robots) <= c.MAX_ROBOTS
        ids = [r[0] for r in robots]
        assert 0 not in ids and len(set(ids)) == len(ids)


def test_errand():
    r = Run("errand", 24.0, seed=0)
    fsd = r.fsd()
    assert fsd[0][1] == c.START_FSD and fsd[1] == (0.0, FsdValue(Status.DRIVING))
    errands = [v for _, v in fsd if v.trip == Trip.ERRAND]
    assert errands and all(v.ended == Ended.NONE for v in errands)
    assert any(v.offense == -100 and v.status == Status.DRIVING for v in errands)
    assert FsdValue(Status.DRIVING, Trip.NONE, -100) in [v for _, v in fsd]
    assert r.ended() == [Ended.DRIVER_TAKEOVER]
    assert [a for _, a in r.acks()][:4] == [[2_000_000_001 + k, 0] for k in range(4)]
    r.check_one_timestamp()
    r.check_combinations()


def test_takeovers():
    r = Run("takeovers", 31.0, seed=6)
    ends = r.ends()
    assert [e for _, e in ends] == [Ended.DRIVER_TAKEOVER] * 3 + [Ended.SAFETY_GAVE_UP]
    assert [t for t, _ in ends][:3] == [9.08, 15.0, 21.0]
    r.check_one_timestamp()
    r.check_combinations()
    motion = [(r.at(t), c.unpack_motion(v)) for t, v in r.got[c.MOTION]]
    latched = [m for t, m in motion if 29.0 <= t < 31.0]
    assert max(np.hypot(m[3], m[4]) for m in latched) < 0.05


def test_refusals():
    r = Run("refusals", 21.0, seed=1)
    n = 2_000_000_000
    acks = [a for _, a in r.acks()]
    assert acks == [
        [n + 1, 1], [n + 2, 2], [n + 3, 2], [n + 4, 0], [n + 5, 2], [n + 6, 1], [n + 7, 6],
        [n + 8, 6], [n + 9, 1], [n + 10, 1], [n + 11, 0], [n + 12, 0], [n + 13, 1], [n + 14, 0],
        [n + 15, 2], [n + 15, 4], [n + 15, 1], [n + 16, 3],
    ]  # fmt: skip
    times = dict((a[0], t) for t, a in r.acks())
    assert times[n + 8] == pytest.approx(9.0 + c.ENGAGE_CHECK_S, abs=0.011)
    assert r.refusals() == [
        (times[n + 6], (1, 1, 1)), (times[n + 7], (2, 6, 1)), (times[n + 8], (3, 6, 1)),
    ]  # fmt: skip
    assert r.ended() == [Ended.CLEARED]
    assert all(v.offense == 40 for _, v in r.fsd()[1:])
    r.check_one_timestamp()
    r.check_combinations()


def no_route_due(statuses: list[tuple[float, int]]) -> float:
    """When the NO_ROUTE timer of section 9.5 robot rule 8 runs out for these statuses."""
    since = driving = None
    for t, s in statuses:
        if s == Status.UNREACHABLE:
            since = t if since is None else since
            if driving is not None and t - driving >= c.NO_ROUTE_RESET_S:
                since = t
            driving = None
        elif s == Status.DRIVING and since is not None and driving is None:
            driving = t
    return round(since + c.NO_ROUTE_S, 6)


def test_no_route():
    r = Run("no-route", 16.0, seed=2)
    fsd = r.fsd()
    ends = [t for t, e in r.ends() if e == Ended.NO_ROUTE]
    assert len(ends) == 2
    engaged = [t for t, e in r.robot.history if e == "engaged"]
    for end in ends:
        trip_start = max(t for t in engaged if t < end)
        trip = [(t, v.status) for t, v in fsd if trip_start <= t < end]
        assert end == no_route_due(trip)
        assert trip[-1][1] == Status.UNREACHABLE
    unreachable = [t for t, v in fsd if v.status == Status.UNREACHABLE]
    assert unreachable[0] == pytest.approx(3.0, abs=0.03)
    assert any(v.status == Status.DRIVING and 4.0 <= t < 4.3 for t, v in fsd)
    r.check_one_timestamp()
    r.check_combinations()


def test_a_covered_target_is_waited_for_not_given_up():
    r = Run("covered", 28.0, seed=3)
    fsd = r.fsd()
    assert not any(v.status == Status.UNREACHABLE for _, v in fsd)
    assert r.ended() == [Ended.REACHED, Ended.REACHED]
    assert r.ends()[1][0] > 18.0
    asked = r.script.targets[1]
    shown = [(t, v.x_cm / 100, v.y_cm / 100) for t, v in fsd if t > 11.1 and v.trip != Trip.NONE]
    away = [t for t, x, y in shown if np.hypot(x - asked[0], y - asked[1]) > 1.0]
    assert away and min(away) >= 11.5 and max(away) < 18.0 + UNCOVERED_S + 0.1
    r.check_one_timestamp()
    r.check_combinations()


def test_settle_timeout():
    r = Run("settle-timeout", 26.0, seed=2)
    assert r.ended() == [Ended.NO_ROUTE, Ended.REACHED]
    first = r.robot.history
    assert [e for _, e in first[:2]] == ["engaged", "NO_ROUTE"]
    r.check_one_timestamp()
    r.check_combinations()


def test_safety_gave_up_with_path_meta_state_and_fsd_one_timestamp():
    r = Run("safety-gave-up", 7.0, seed=6)
    (t, v), = [(t, v) for t, v in r.got[c.FSD] if c.unpack_fsd(v).ended == Ended.SAFETY_GAVE_UP]
    assert c.unpack_fsd(v) == FsdValue(offense=60, ended=Ended.SAFETY_GAVE_UP)
    assert t in {tt for tt, _ in r.got[c.PATH]} and t in {tt for tt, _ in r.got[c.STATE]}
    r.check_one_timestamp()


def test_contact_is_predicted_in_auto_without_safety():
    r = Run("auto", 20.0, seed=3)
    drives = {d for _, d in r.drives()}
    assert drives == {Drive.AUTO}
    metas = [c.unpack_meta(v) for _, v in r.got[c.PATH_META]]
    assert len(metas) == 200
    assert {m[3] for m in metas} == {Safety.NONE}
    assert Counter(m[2] for m in metas)[c.Contact.NONE] < len(metas)
    assert r.fsd() == [(0.0, c.START_FSD)]


def test_perfect_perception_lists_every_other_robot():
    r = Run(None, 2.0, seed=6, cycle="REST:10", perfect_perception=True)
    for _, v in r.got[c.ROBOTS]:
        robots = c.unpack_robots(v)
        assert len(robots) == 5
        assert all(x[7] == 0 and x[8] == 100 and x[9] == 0 for x in robots)
        assert [x[0] for x in robots] == [1, 2, 3, 4, 5]


def test_disable_ends_fsd_and_the_raw_plan_is_empty_with_the_empty_path(tmp_path):
    log_path = tmp_path / "disable.wpilog"
    r = Run(None, 4.0, seed=5, cycle="FSD:2,PARKED:2", record_to=log_path)
    assert r.fsd()[-1] == (2.0, FsdValue(ended=Ended.DISABLED))
    assert r.drives()[-1] == (2.0, Drive.PARKED)
    log = record.read(log_path)
    raw = log[record.RAW_PATH].records
    paths = log["NT:" + c.PATH].records
    assert [t for t, _ in raw] == [t for t, _ in paths]
    assert paths[-1][1] == b"" and raw[-1][1] == b""
    assert log[record.BOOT_ID].type == "int64"


def test_meta_robots_and_fsd_publishers():
    inst = ntcore.NetworkTableInstance.create()
    opts = ntcore.PubSubOptions(sendAll=True, pollStorage=100, keepDuplicates=True)
    subs = {n: inst.getRawTopic(n).subscribe(c.TOPICS[n].type_string, b"", opts)
            for n in (c.PATH_META, c.ROBOTS, c.FSD)}  # fmt: skip
    robot = SimRobot(SimWorld("2026", seed=1), Options(cycle=parse_cycle("PARKED:9")), inst)
    for k in range(10):
        robot.pub.meta.set(c.pack_meta(c.EMPTY_META), START + k)
        robot.pub.robots.set(b"", START + k)
        robot.pub.fsd.set(c.pack_fsd(c.START_FSD), START + k)
    counts = {n: len(s.readQueue()) for n, s in subs.items()}
    robot.close()
    ntcore.NetworkTableInstance.destroy(inst)
    assert counts == {c.PATH_META: 10, c.ROBOTS: 10, c.FSD: 1}


def test_a_scenario_command_reaches_the_log(tmp_path):
    log_path = tmp_path / "cmds.wpilog"
    Run("refusals", 2.0, seed=7, record_to=log_path)
    log = record.read(log_path)
    cmds = log["NT:" + c.CMD].records
    acks = [struct.unpack("<2q", v) for _, v in log["NT:" + c.ACK].records]
    assert len(cmds) == 4 and acks == [(2_000_000_001, 1), (2_000_000_002, 2),
                                       (2_000_000_003, 2), (2_000_000_004, 0)]  # fmt: skip
