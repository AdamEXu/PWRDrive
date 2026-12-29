"""The MuJoCo sim's `/dash` feed: read by an NT4 client over loopback, and byte for byte against
what the 2D publisher (`dash_sim.server.SimRobot`) sends for the same robots."""

from __future__ import annotations

import math
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import mujoco
import ntcore
import numpy as np
import pygame
import pytest
from cli_rig import run_app, ticks, until, write_config
from flightstick_rig import Rig, Y
from nt_rig import Client, free_port, stamped, started
from nt_rig import until as wait_until
from wpiutil.log import DataLogReader

import pwrdrive.app.cli as cli
from pwrdrive.config.models import Config, ControlSource, FuelConfig, RobotEntry
from pwrdrive.core.match import AUTO_DURATION, FULL_MATCH_DURATION
from pwrdrive.core.sim import Sim
from pwrdrive.dash_sim import contract as c
from pwrdrive.dash_sim import record
from pwrdrive.dash_sim.contract import Ack, Drive
from pwrdrive.dash_sim.server import Options, SimRobot, parse_cycle
from pwrdrive.dash_sim.world import Mode, Robot
from pwrdrive.fakerobot.dash_feed import AUTO, CAPS, POST_MATCH, PRE_MATCH, TELEOP, DashFeed
from scripts.record_dash_feed import Session, realtime, six_robots
from scripts.record_fsd_feed import START_US

ROOT = Path(__file__).resolve().parents[1]
SECONDS = 8
PUBLISHED = {c.HELLO, c.STATE, c.CLOCK, c.MOTION, c.ROBOTS, c.FSD, c.ACK}
STRUCT_TOPICS = (c.STATE, c.CLOCK, c.MOTION, c.ROBOTS, c.FSD)
COMMANDS = [
    (["{boot}", "1", "fsd.goto", "800", "400"], [1, Ack.UNKNOWN_COMMAND]),
    (["{boot}", "2", "fsd.stance", "30"], [2, Ack.UNKNOWN_COMMAND]),
    (["{boot}", "3", "auto.select", ""], [3, Ack.NOT_ALLOWED]),
    (["{boot}", "4", "auto.select", "Left"], [4, Ack.BAD_ARGUMENTS]),
    (["1", "5", "fsd.goto", "800", "400"], [5, Ack.WRONG_BOOT_ID]),
    (["{boot}", "x", "fsd.goto"], [-1, Ack.MALFORMED]),
    (["{boot}", "6", "fsd.clear"], [6, Ack.UNKNOWN_COMMAND]),
]


def every(inst, name: str):
    options = ntcore.PubSubOptions(
        sendAll=True, keepDuplicates=True, pollStorage=10_000, periodic=0.01
    )
    return inst.getRawTopic(name).subscribe(c.TOPICS[name].type_string, b"", options)


def heading(quat) -> float:
    ahead = np.zeros(3)
    mujoco.mju_rotVecQuat(ahead, np.array([1.0, 0.0, 0.0]), quat)
    return math.atan2(ahead[1], ahead[0])


def heading_rate(quat, spin, dt: float = 1e-5) -> float:
    """How fast the heading turns while MuJoCo integrates a free joint's angular velocity."""
    after = np.array(quat, dtype=float)
    mujoco.mju_quatIntegrate(after, np.array(spin, dtype=float), dt)
    return math.remainder(heading(after) - heading(quat), 2 * math.pi) / dt


# over the wire


@pytest.fixture(scope="module")
def drive(tmp_path_factory):
    """SECONDS of TELEOP in real time. ``states`` holds the State behind each NT timestamp."""
    path = tmp_path_factory.mktemp("dash") / "feed.wpilog"
    session = Session(six_robots())
    session.to_teleop()
    states, got, acks = {}, {n: [] for n in STRUCT_TOPICS}, []
    with started(session.sim, dash=True, dash_record=path, robots_truth=True) as (server, client):
        inst = client.inst
        subs = {n: every(inst, n) for n in STRUCT_TOPICS}
        hello = inst.getIntegerArrayTopic(c.HELLO).subscribe([])
        ack = inst.getIntegerArrayTopic(c.ACK).subscribe(
            [], ntcore.PubSubOptions(sendAll=True, keepDuplicates=True, pollStorage=100)
        )
        cmd = inst.getStringArrayTopic(c.CMD).publish(
            ntcore.PubSubOptions(sendAll=True, keepDuplicates=True)
        )
        schemas = {
            s.name: inst.getRawTopic(f"/.schema/{s.type_string}").subscribe("structschema", b"")
            for s in c.STRUCTS
        }
        assert wait_until(lambda: len(hello.get()) == 6)
        boot = str(hello.get()[4])

        def tick(_deadline: int) -> None:
            state = session.step()
            stamps = []
            server.dash.now = lambda: stamps.append(ntcore._now()) or stamps[-1]
            server.publish(state)
            states[stamps[0]] = state
            k = len(states)
            if k % 50 == 0 and k // 50 <= len(COMMANDS):
                cmd.set([part.format(boot=boot) for part in COMMANDS[k // 50 - 1][0]])

        late = realtime(SECONDS * 50, tick)
        time.sleep(0.5)
        for n, sub in subs.items():
            got[n] = [(v.serverTime, bytes(v.value)) for v in sub.readQueue()]
        acks = [list(v.value) for v in ack.readQueue()]
        out = SimpleNamespace(
            session=session, states=states, got=got, acks=acks, hello=list(hello.get()), late=late,
            types=client.topics(), schemas={k: bytes(s.get()).decode() for k, s in schemas.items()},
        )  # fmt: skip
        for handle in (*subs.values(), hello, ack, cmd, *schemas.values()):
            handle.close()
    out.path, out.log = path, record.read(path)
    return out


@pytest.mark.build("box")
def test_hello_topics_types_and_schemas(drive):
    assert drive.hello[:4] == [1, 2, 2027, 0] and drive.hello[5] == c.CAP_ROBOTS == 2
    assert 0 <= drive.hello[4] < 2**31
    dash = {n: t for n, t in drive.types.items() if n.startswith("/dash/")}
    assert dash.keys() - {c.CMD} == PUBLISHED
    for name in PUBLISHED:
        assert dash[name] == c.TOPICS[name].type_string, name
    assert drive.schemas == {s.name: s.schema for s in c.STRUCTS}
    assert any(n.endswith("/Global/TruePose") for n in drive.types)


@pytest.mark.build("box")
def test_motion_is_the_sims_pose_on_every_tick(drive):
    us = drive.session.us
    motion = dict(drive.got[c.MOTION])
    assert len(motion) == len(drive.got[c.MOTION]) == len(drive.states)
    for stamp, state in drive.states.items():
        *values, localized = c.unpack_motion(motion[stamp])
        assert values[:3] == pytest.approx(state.robot_pose[us], abs=1e-5)
        assert localized is True
    path = np.array([c.unpack_motion(v)[:2] for _, v in drive.got[c.MOTION]])
    assert np.linalg.norm(np.diff(path, axis=0), axis=1).sum() > 8.0, "the robot hardly moved"


@pytest.mark.build("box")
def test_motion_velocity_carries_the_pose_forward(drive):
    """The dashboard draws the robot ahead of the newest pose by up to 0.1 s of its velocity."""
    values = [c.unpack_motion(v) for _, v in drive.got[c.MOTION]]
    assert np.abs(pose_errors(values, [s.sim_time for s in drive.states.values()])).max() < 1e-5


def pose_errors(values, times) -> np.ndarray:
    """Each pose advanced by the velocity over the interval to the next, less that next pose."""
    m = np.array([v[:6] for v in values])
    error = m[:-1, :3] + m[1:, 3:] * np.diff(times)[:, None] - m[1:, :3]
    error[:, 2] = (error[:, 2] + math.pi) % (2 * math.pi) - math.pi
    return error


@pytest.mark.build("box")
def test_velocity_is_the_change_of_pose_over_a_bump_and_a_turn_in_place():
    session = Session(six_robots())
    session.to_teleop()
    us, states = session.us, []
    with Publishers(session.sim) as p:

        def run(ticks):
            for _ in range(ticks):
                states.append(session.step())
                p.feed.publish(states[-1])
                p.now += 20_000

        run(300)
        session._lap = lambda: (0.0, 0.0, 4.0)
        run(150)
        values = [c.unpack_motion(v) for _, v in p.sent(c.MOTION)[0]]
        robots = [c.unpack_robots(v) for _, v in p.sent(c.ROBOTS)[0]]
    z = np.array([s.robot_z[us] for s in states])
    assert np.ptp(z[:300]) > 0.05, "no bump was crossed"
    turn = np.array([s.robot_pose[us] for s in states[-100:]])
    assert np.linalg.norm(np.ptp(turn[:, :2], axis=0)) < 0.2
    assert np.abs(np.diff(turn[:, 2])).max() > math.pi, "the heading never wrapped"

    assert len(values) == 450
    assert np.abs(pose_errors(values, [s.sim_time for s in states])).max() < 1e-5
    others = [i for i in range(6) if i != us]
    for k, rows in enumerate(robots[1:], 1):
        now, before = states[5 * k], states[5 * k - 1]
        mean = (now.robot_pose - before.robot_pose)[others, :2] / c.LOOP_S
        assert np.array(rows)[:, 4:6] / 10 == pytest.approx(mean, abs=0.0501)


@pytest.mark.build("box")
def test_a_reset_makes_no_velocity_spike():
    session = Session(six_robots())
    session.to_teleop()
    with Publishers(session.sim) as p:
        for _ in range(100):
            p.feed.publish(session.step())
        gone = session.state.robot_pose.copy()
        session.state = session.sim.reset(session.config.seed)
        assert np.linalg.norm((session.state.robot_pose - gone)[session.us, :2]) > 1.0
        p.sent(c.MOTION), p.sent(c.ROBOTS)
        for _ in range(10):
            p.feed.publish(session.step())
        motion = [c.unpack_motion(v)[3:6] for _, v in p.sent(c.MOTION)[0]]
        robots = [c.unpack_robots(v) for _, v in p.sent(c.ROBOTS)[0]]
    assert len(motion) == 10 and len(robots) == 2
    assert np.abs(motion).max() < 0.1
    assert np.abs(np.array(robots)[:, :, 4:6]).max() <= 1


def placed(p, poses, times, match_state=TELEOP):
    """What `/dash/motion` says of a robot at these poses, whose joint velocity is zero."""
    match = replace(p.state.match, match_state=match_state)
    for pose, t in zip(poses, times, strict=True):
        p.feed.publish(replace(p.state, robot_pose=np.array([pose], dtype=float), sim_time=t,
                               robot_vel=np.zeros((1, 6)), match=match))  # fmt: skip
        p.now += 20_000
    return [c.unpack_motion(v)[3:6] for _, v in p.sent(c.MOTION)[0]]


@pytest.mark.build("box")
@pytest.mark.parametrize("sign", [1, -1])
def test_the_heading_rate_across_180_degrees(sign):
    with Publishers(bare_sim(["blue"])) as p:
        got = placed(p, [(3, 2, sign * 3.13), (3, 2, sign * (3.17 - 2 * math.pi))], [1.0, 1.02])
    assert got[1] == pytest.approx((0, 0, sign * 2.0), abs=1e-4)


@pytest.mark.build("box")
def test_the_first_tick_a_teleport_and_a_skipped_tick():
    poses = [(3, 2, 0), (9, 5, 0), (9.02, 5, 0), (9.08, 5, 0)]
    with Publishers(bare_sim(["blue"])) as p:
        got = placed(p, poses, [1.0, 1.02, 1.04, 1.10])
    assert got == [(0, 0, 0), (0, 0, 0), pytest.approx((1, 0, 0)), pytest.approx((1, 0, 0))]


@pytest.mark.build("box")
def test_the_parked_heartbeat_divides_by_the_time_since_the_last_one():
    times = [1 + k * c.LOOP_S for k in range(40)]
    with Publishers(bare_sim(["blue"])) as p:
        got = placed(p, [(3 + 0.03 * t, 2, 0) for t in times], times, POST_MATCH)
    assert len(got) == 4
    assert got[1:] == [pytest.approx((0.03, 0, 0), abs=1e-6)] * 3


@pytest.mark.build("box")
def test_rates(drive):
    def rate(stamps):
        return (len(stamps) - 1) / ((stamps[-1] - stamps[0]) / 1e6)

    assert rate([t for t, _ in drive.got[c.MOTION]]) == pytest.approx(50, rel=0.05)
    assert rate([t for t, _ in drive.got[c.ROBOTS]]) == pytest.approx(10, rel=0.05)
    seconds_left = [c.unpack_clock(v) for _, v in drive.got[c.CLOCK]]
    assert seconds_left == [(c.Period.TELEOP, True, 140 - k) for k in range(len(seconds_left))]
    assert len(seconds_left) in (SECONDS, SECONDS + 1)


@pytest.mark.build("box")
def test_state_and_fsd_are_sent_once(drive):
    assert [c.unpack_state(v) for _, v in drive.got[c.STATE]] == [(Drive.HUMAN, c.Alliance.RED)]
    assert [c.unpack_fsd(v) for _, v in drive.got[c.FSD]] == [c.START_FSD]


@pytest.mark.build("box")
def test_robots_are_the_five_others(drive):
    others = [i for i in range(6) if i != drive.session.us]
    names = drive.session.sim.robot_alliance_names
    states = {s.tick: s for s in drive.states.values()}
    assert len(drive.got[c.ROBOTS]) == SECONDS * 10
    for stamp, value in drive.got[c.ROBOTS]:
        state, robots = drive.states[stamp], c.unpack_robots(value)
        before = states.get(state.tick - 1)
        mean = (state.robot_pose - before.robot_pose) / c.LOOP_S if before else state.robot_vel
        assert [r[0] for r in robots] == [1, 2, 3, 4, 5]
        for i, (_, alliance, x, y, vx, vy, heading, sigma, conf, age) in zip(
            others, robots, strict=True
        ):
            assert alliance == {"red": 1, "blue": 2}[names[i]]
            assert (x / 100, y / 100) == pytest.approx(state.robot_pose[i, :2], abs=0.00501)
            assert (vx / 10, vy / 10) == pytest.approx(mean[i, :2], abs=0.0501)
            off = heading * 2 - math.degrees(state.robot_pose[i, 2])
            assert abs((off + 180) % 360 - 180) <= 1.001
            assert (sigma, conf, age) == (0, 100, 0)
    first, last = (np.array(c.unpack_robots(drive.got[c.ROBOTS][k][1])) for k in (0, -1))
    assert (np.hypot(*(last - first)[:, 2:4].T) > 50).sum() >= 2, "the others stand still"


@pytest.mark.build("box")
def test_commands_are_answered_and_never_applied(drive):
    assert drive.acks == [want for _, want in COMMANDS]


@pytest.mark.build("box")
@pytest.mark.parametrize("args", [(), ("800", "400"), ("800", "400", "1571"), ("30",), ("x",)])
@pytest.mark.parametrize("name", [*c.FSD_COMMANDS, "fsd.engage"])
def test_every_fsd_command_is_unknown_without_the_capability(name, args):
    with Publishers(bare_sim(["blue"])) as p:
        assert not CAPS & (c.CAP_FSD | c.CAP_FSD_CMD)
        assert p.feed._answer(["123456789", "1", name, *args]) == [1, 3]
        assert p.feed._answer(["123456789", "1", name, *args]) == [1, Ack.NOT_ALLOWED]


@pytest.mark.build("box")
def test_the_recording_holds_every_value_at_its_timestamp(drive):
    for name in STRUCT_TOPICS:
        entry = drive.log["NT:" + name]
        assert entry.type == c.TOPICS[name].type_string
        assert entry.records == drive.got[name], name
    assert len(drive.log["NT:" + c.HELLO].records) == 1
    assert len(drive.log[record.BOOT_ID].records) == 1
    assert len(drive.log["NT:" + c.CMD].records) == len(COMMANDS)
    for s in c.STRUCTS:
        assert drive.log[f"NT:/.schema/{s.type_string}"].records[0][1].decode() == s.schema


def stamps(path) -> np.ndarray:
    """Of every record of a wpilog, those that open and close an entry included."""
    return np.array([r.getTimestamp() for r in DataLogReader(str(path))])


@pytest.mark.build("box")
def test_a_live_recording_has_one_clock(drive):
    t, first = stamps(drive.path), min(drive.states)
    assert first - 5e6 < t.min() and t.max() < max(drive.states) + 5e6
    once = (c.HELLO, *(f"/.schema/{s.type_string}" for s in c.STRUCTS))
    assert all(drive.log["NT:" + n].records[0][0] <= first for n in once)


def test_a_recording_at_a_made_up_time_has_no_other_clock_in_it(tmp_path):
    out = tmp_path / "feed.wpilog"
    code = (f"import sys, scripts.record_fsd_feed as r; r.END_S = 0.4; "
            f"sys.argv[1:] = [{str(out)!r}, '--strategist', 'handwritten']; r.main()")  # fmt: skip
    subprocess.run([sys.executable, "-c", code], check=True, cwd=ROOT, capture_output=True)
    t = stamps(out)
    assert len(t) > 50 and t.min() == START_US and t.max() <= START_US + 400_000


# byte for byte the 2D publisher


class World2D:
    """`SimWorld` as `SimRobot` sees it, with the robots of a State: [x, y, yaw, vx, vy, omega]."""

    F = SimpleNamespace(length=16.541, width=8.069)
    K = SimpleNamespace(max_omega=10.0)
    game = SimpleNamespace(name="2026")
    w = {"max_speed": [3.5], "prev": np.zeros((1, 3))}

    def __init__(self, blue: list[bool]):
        self.mode, self.blue, self.robots = Mode.PARKED, blue, None

    def set_mode(self, mode):
        self.mode = mode

    def step(self):
        return None

    def pose(self):
        return tuple(self.robots[0])

    def others(self):
        return [Robot(*r, half=0.45, blue=b) for r, b in zip(self.robots[1:], self.blue[1:],
                                                            strict=True)]  # fmt: skip


def bare_sim(alliances) -> Sim:
    robots = tuple(
        RobotEntry(name=f"r{i}", alliance=a,
                   control=ControlSource.IDLE if i else ControlSource.HUMAN,
                   start_pose=(6.2 + 2.0 * (i % 3), 2.0 + 4.0 * (i // 3), 0.0))
        for i, a in enumerate(alliances)
    )  # fmt: skip
    fuel = FuelConfig(pool_size=8, depot_count=0, chute_count=0, preload=0)
    sim = Sim(Config(robots=robots, fuel=fuel))
    sim.reset(0)
    return sim


class Publishers:
    """Our feed and the 2D publisher, each on an NT instance of its own, on one virtual clock."""

    def __init__(self, sim: Sim, cycle: str = "HUMAN:60"):
        names = sim.robot_alliance_names
        self.now, self.state = 1_000_000_000, sim.state()
        self.insts = [ntcore.NetworkTableInstance.create() for _ in range(2)]
        self.subs = [{n: every(inst, n) for n in STRUCT_TOPICS} for inst in self.insts]
        self.feed = DashFeed(self.insts[0], sim, now=lambda: self.now, boot=123456789,
                             robots_truth=True)  # fmt: skip
        self.world = World2D([a == "blue" for a in names])
        options = Options(
            cycle=parse_cycle(cycle), fsd_caps=False, perfect_perception=True, teleop_clock_s=140,
            alliance=c.Alliance.RED if names[0] == "red" else c.Alliance.BLUE,
        )  # fmt: skip
        with patch("pwrdrive.dash_sim.server.Strategy") as strategist:
            strategist.return_value.step.return_value = None
            self.flat = SimRobot(self.world, options, self.insts[1], now=lambda: self.now,
                                 boot=123456789)  # fmt: skip

    def __enter__(self):
        return self

    def __exit__(self, *_):
        for subs in self.subs:
            for sub in subs.values():
                sub.close()
        self.feed.close()
        self.flat.close()
        for inst in self.insts:
            ntcore.NetworkTableInstance.destroy(inst)

    def loop(self, robots: np.ndarray, match_state: int, elapsed: float) -> None:
        velocity = np.zeros((len(robots), 6))
        velocity[:, [0, 1, 5]] = robots[:, 3:]
        match = replace(self.state.match, match_state=match_state, elapsed=elapsed,
                        clock=FULL_MATCH_DURATION - elapsed,
                        running=match_state in (AUTO, TELEOP))  # fmt: skip
        self.world.robots = robots.tolist()
        self.feed.publish(
            replace(self.state, robot_pose=robots[:, :3], robot_vel=velocity, match=match,
                    sim_time=self.now / 1e6)
        )
        self.flat.loop()
        self.now += 20_000

    def sent(self, name: str) -> list[list[tuple[int, bytes]]]:
        return [[(v.time, bytes(v.value)) for v in s[name].readQueue()] for s in self.subs]


def advance(robots: np.ndarray) -> None:
    robots[:, :3] += robots[:, 3:] * c.LOOP_S
    robots[:, 2] = (robots[:, 2] + math.pi) % (2 * math.pi) - math.pi


@pytest.mark.build("box")
@pytest.mark.parametrize("ours", ["red", "blue"])
def test_every_shared_topic_is_byte_equal_to_the_2d_publishers(ours):
    rng = np.random.default_rng(7)
    robots = rng.uniform([-0.5, -0.5, -math.pi, 0, 0, 0], [17, 8.6, math.pi, 0, 0, 0], (6, 6))
    with Publishers(bare_sim([ours, "red", "red", "blue", "blue", "blue"])) as p:
        for k in range(200):
            robots[:, 3:] = rng.uniform(-9, 9, (6, 3))
            advance(robots)
            p.loop(robots.copy(), TELEOP, AUTO_DURATION + k * c.LOOP_S)
        counts = {c.STATE: 1, c.CLOCK: 4, c.MOTION: 200, c.ROBOTS: 40, c.FSD: 1}
        for name in STRUCT_TOPICS:
            mine, theirs = p.sent(name)
            assert len(mine) == counts[name], name
            assert mine == theirs, name
        hellos = [i.getIntegerArrayTopic(c.HELLO).getEntry([]).get() for i in p.insts]
        assert hellos[0] == c.hello(123456789, c.CAP_ROBOTS)
        assert hellos[0][:5] == hellos[1][:5]


@pytest.mark.build("box")
@pytest.mark.parametrize("axis", [(1, 0, 0), (0, 1, 0), (1, -1, 0)])
@pytest.mark.parametrize("spin", [(0, 0, 2), (1.5, -1, 0), (-1, 2, -3)])
def test_omega_is_the_rate_of_the_heading_on_a_tilted_robot(axis, spin):
    tilt, turn, quat = np.zeros(4), np.zeros(4), np.zeros(4)
    mujoco.mju_axisAngle2Quat(tilt, np.array(axis) / np.linalg.norm(axis), math.radians(15))
    mujoco.mju_axisAngle2Quat(turn, np.array([0.0, 0.0, 1.0]), 2.0)
    mujoco.mju_mulQuat(quat, turn, tilt)
    with Publishers(bare_sim(["blue"])) as p:
        pose, velocity = np.array([[3.0, 2.0, heading(quat)]]), np.array([[1.0, 0.5, 0.2, *spin]])
        p.feed.publish(
            replace(p.state, robot_pose=pose, robot_quat=quat[None], robot_vel=velocity)
        )
        *_, vx, vy, omega, _ = c.unpack_motion(p.sent(c.MOTION)[0][0][1])
    assert (vx, vy) == (1.0, 0.5)
    assert omega == pytest.approx(heading_rate(quat, spin), abs=1e-3)


@pytest.mark.build("box")
def test_a_parked_robot_that_stands_still_sends_the_2d_publishers_heartbeat():
    robots = np.array([[3.0, 2.0, 0.5, 0, 0, 0], [9.0, 4.0, 1.0, 0, 0, 0]])
    with Publishers(bare_sim(["blue", "red"]), "PARKED:60") as p:
        for _ in range(100):
            p.loop(robots, POST_MATCH, FULL_MATCH_DURATION)
        mine, theirs = p.sent(c.MOTION)
        assert len(mine) == 10 and mine == theirs
        mine, theirs = p.sent(c.ROBOTS)
        assert len(mine) == 20 and mine == theirs
        mine, theirs = p.sent(c.STATE)
        assert mine == theirs and c.unpack_state(mine[0][1]) == (Drive.PARKED, c.Alliance.BLUE)
        robots[0, 5] = 0.06
        for _ in range(10):
            advance(robots)
            p.loop(robots, POST_MATCH, FULL_MATCH_DURATION)
        mine, theirs = p.sent(c.MOTION)
        assert len(mine) == 10 and mine == theirs


@pytest.mark.build("box")
@pytest.mark.parametrize(
    ("match_state", "elapsed", "human_in_auto", "drive", "clock"),
    [
        (PRE_MATCH, 0.0, (False,), Drive.HUMAN, (c.Period.NONE, False, c.NO_CLOCK)),
        (AUTO, 0.0, (False,), Drive.AUTO, (c.Period.AUTO, True, 20)),
        (AUTO, 19.98, (True,), Drive.HUMAN, (c.Period.AUTO, True, 1)),
        (TELEOP, 20.0, (False,), Drive.HUMAN, (c.Period.TELEOP, True, 140)),
        (TELEOP, 159.0, (False,), Drive.HUMAN, (c.Period.TELEOP, True, 1)),
        (POST_MATCH, 160.0, (True,), Drive.PARKED, (c.Period.TELEOP, False, 0)),
    ],
)
def test_drive_state_and_clock_by_match_phase(match_state, elapsed, human_in_auto, drive, clock):
    with Publishers(bare_sim(["red"])) as p:
        match = replace(p.state.match, match_state=match_state, elapsed=elapsed,
                        clock=FULL_MATCH_DURATION - elapsed,
                        running=match_state in (AUTO, TELEOP))  # fmt: skip
        p.feed.publish(replace(p.state, match=match), human_in_auto)
        assert c.unpack_state(p.sent(c.STATE)[0][0][1])[0] == drive
        assert c.unpack_clock(p.sent(c.CLOCK)[0][0][1]) == clock
        assert p.sent(c.ROBOTS)[0][0][1] == b""


# in the app


@pytest.mark.build("box")
def test_a_feed_that_fails_stops_and_the_server_goes_on(capsys):
    sim = bare_sim(["blue", "red"])
    broken = sim.state()
    broken.robot_pose[1, 2] = np.nan
    with started(sim, dash=True, robots_truth=True) as (server, client):
        server.publish(broken)
        assert "the /dash feed stopped (ValueError" in capsys.readouterr().out
        assert server.dash is None
        server.publish(sim.state())
        pose = "/AdvantageKit/RealOutputs/Robot0/Global/TruePose_arr"
        assert wait_until(lambda: client.read(pose, "double[]"))


@pytest.mark.build("box")
@pytest.mark.parametrize("robot_topics_fail", [False, True])
def test_every_tick_is_flushed_after_its_last_topic(robot_topics_fail):
    sim = bare_sim(["blue", "red"])
    with started(sim, dash=True, robots_truth=True) as (server, _):
        calls, publish, inst = [], server._publish_state, server._inst

        def publish_state(state):
            if robot_topics_fail:
                calls.append(state.tick)
                raise ValueError
            publish(state)
            calls.append(state.tick)

        def flush():
            inst.flush()
            calls.append("flush")

        server._publish_state = publish_state
        with patch.object(server, "_inst", Mock(wraps=inst, flush=flush)):
            for tick in range(5):
                server.publish(stamped(sim.state(), 1.0, tick=tick))
                assert wait_until(lambda n=tick: calls[-2:] == [n, "flush"]), calls


@pytest.mark.build("box")
def test_the_flightstick_drives_the_robot_the_dashboard_sees(tmp_path, monkeypatch):
    config = write_config(tmp_path / "c.toml", render="meshes = false")
    port = free_port()
    rig = Rig()
    monkeypatch.setattr(cli, "StickReader", lambda _api: SimpleNamespace(start=lambda: rig.reader))
    seen = []

    def script(app):
        client = Client(port)
        read = {n: every(client.inst, n) for n in (c.STATE, c.MOTION)}
        try:
            for _ in range(500):
                rig.put({Y: -1.0}, after_ms=20)
                seen.extend(c.unpack_motion(v.value) for v in read[c.MOTION].readQueue())
                if seen and seen[-1][0] - seen[0][0] > 0.5:
                    break
                yield
            assert c.unpack_state(read[c.STATE].get()) == (Drive.HUMAN, c.Alliance.BLUE)
        finally:
            for sub in read.values():
                sub.close()
            client.close()

    app = run_app(
        ["run", "--config", config, "--flightstick", "--nt", "--dash", "--nt-port", port], script
    )
    assert app.code == 0
    assert seen[-1][0] - seen[0][0] > 0.5, "the dashboard's robot did not follow the stick"
    assert len(app.notes("/dash topics (dash/1.2)")) == 1


@pytest.mark.build("box")
def test_the_flag_starts_the_server_and_without_it_there_is_no_dash_topic(tmp_path):
    config = write_config(tmp_path / "c.toml", render="meshes = false")
    found = {}

    def look(flag, port):
        def script(app):
            app.keys.hold(pygame.K_w)
            client = Client(port)
            try:
                hud = "/matchhud/state/match_phase"
                yield from until(lambda: hud in client.topics(), "the old topics", seconds=30)
                yield from ticks(10)
                found[flag] = {t for t in client.topics() if t.startswith("/dash")}
            finally:
                client.close()

        return script

    for flag in ("--nt", "--dash"):
        port = free_port()
        run_app(["run", "--config", config, flag, "--nt-port", port], look(flag, port))
    assert found == {"--nt": set(), "--dash": PUBLISHED}


def test_dash_and_perception_are_refused_together(capsys):
    with pytest.raises(SystemExit):
        cli.main(["run", "--dash", "--perception"])
    assert "--dash cannot be combined with --perception" in capsys.readouterr().err
