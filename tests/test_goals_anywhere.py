"""A goal anywhere on the carpet is driven to, or to the nearest spot the robot can get to."""

import math
from types import SimpleNamespace

import mujoco
import ntcore
import numpy as np
import pytest
from stick_rig import Rig as StickRig
from test_dash_fsd import Bench
from test_fsd_drive import b, make  # noqa: F401

from pwrdrive.dash_sim import contract as c
from pwrdrive.dash_sim import kernel
from pwrdrive.dash_sim.contract import Ack, Drive, Ended, Status, Trip
from pwrdrive.dash_sim.fsd import UNCOVERED_S, WAIT_WITHIN_M, Stick, Target
from pwrdrive.dash_sim.reach import Reach
from pwrdrive.dash_sim.server import Options, SimRobot, parse_cycle
from pwrdrive.dash_sim.world import DEFAULT_DRIVER, GAMES, SimWorld
from pwrdrive.fsd.field_map import FITS, STAND, FieldMap
from pwrdrive.fsd.rig import Rig
from pwrdrive.fsd.switch import Routes
from pwrdrive.learned_driving.field import load_field
from pwrdrive.parts import parts

needs_driver = pytest.mark.skipif(not DEFAULT_DRIVER.exists(), reason="driver.npz is missing")
STARTS = {
    "in the open": (6.5, 4.0, 0.0),
    "in a corner": (0.5, 0.5, 0.0),
    "against a wall": (8.0, 0.46, 0.0),
    "against a wall, turned": (8.0, 0.62, 0.785),
    "in a trench": (4.6, 0.64, 0.0),
    "crosswise at a trench": (3.6, 0.62, 1.571),
    "on a bump": (4.63, 2.5, 0.0),
    "against the hub": (5.75, 4.0, 0.0),
}
CORNERS = [(0.0, 0.0), (16.54, 0.0), (0.0, 8.06), (16.54, 8.06)]
HUBS = [(4.62, 4.03), (11.92, 4.03)]
NOWHERE = [*CORNERS, *HUBS, (4.63, 2.5), (0.0, 4.0), (8.0, 0.0)]


def carpet(length, width, step=0.3):
    return [(float(x), float(y)) for x in np.arange(0.0, length, step)
            for y in np.arange(0.0, width, step)]  # fmt: skip


@pytest.fixture(scope="module", params=GAMES)
def world(request):
    if not DEFAULT_DRIVER.exists():
        pytest.skip("driver.npz is missing")
    return SimWorld(request.param, seed=0)


@pytest.fixture(scope="module")
def routes():
    r = Rig(0)
    return Routes(r.pilot.field, 0), r.state


def stand(state, x, y, yaw):
    pose = state.robot_pose.copy()
    pose[0] = x, y, yaw
    return SimpleNamespace(robot_pose=pose, robot_vel=state.robot_vel)


@pytest.mark.parametrize("heading", [None, 0.785])
@pytest.mark.parametrize("start", STARTS)
def test_the_dash_sim_has_a_way_to_every_goal_on_the_carpet(world, start, heading):
    kernel.place(world.state, world.K, *STARTS[start])
    F = world.F
    for x, y in [*carpet(F.length, F.width), *NOWHERE]:
        at = world.adjust(x, y, heading)
        assert world.route_ok(*at, heading), (x, y, at)
        assert world.reach.fits(*at, heading or 0.0)


@pytest.mark.parametrize("heading", [None, 0.785])
@pytest.mark.parametrize("start", STARTS)
def test_the_app_has_a_way_to_every_goal_on_the_carpet(routes, start, heading):
    r, state = routes
    r.state = stand(state, *STARTS[start])
    for x, y in [*carpet(16.54, 8.06), *NOWHERE]:
        at = r.adjust(x, y, heading)
        assert r.route_ok(Target(*at, heading)), (x, y, at)


def test_a_goal_is_moved_to_the_nearest_spot_and_no_farther(world, routes):
    kernel.place(world.state, world.K, 6.5, 4.0, 0.0)
    F, half = world.F, float(world.w["half"][0])
    for x, y in carpet(F.length, F.width, 1.3):
        at = world.adjust(x, y)
        near = min(math.hypot(px - x, py - y) for px, py in carpet(F.length, F.width, 0.1)
                   if math.hypot(px - x, py - y) < 2.4 and world.route_ok(px, py))  # fmt: skip
        assert math.dist(at, (x, y)) <= near + 0.11, (x, y, at)
    assert world.adjust(8.0, 0.0)[1] == pytest.approx(half + 0.03, abs=0.02)
    r, state = routes
    r.state = stand(state, 6.5, 4.0, 0.0)
    assert r.adjust(8.0, 0.0, None) == pytest.approx((8.0, STAND + 0.05), abs=0.11)
    assert r.adjust(6.51, 4.02, None) == (6.51, 4.02)
    for y in (0.55, 0.64, 7.32, 7.4, 7.52):
        assert r.adjust(4.6, y, None) == (4.6, y)


def test_a_heading_there_is_no_room_for_moves_the_goal_out_of_the_trench(routes):
    r, state = routes
    r.state = stand(state, 6.5, 4.0, 0.0)
    assert r.adjust(4.6, 0.64, 0.0) == (4.6, 0.64)
    for heading in (1.571, -1.571):
        x, y = r.adjust(4.6, 0.64, heading)
        assert r.field.clearance(x, y) >= STAND > r.field.clearance(4.6, 0.64) >= FITS


POCKET = """
name = "pocket"
units = "m"
boundary = [[0.0, 0.0], [10.0, 0.0], [10.0, 8.0], [0.0, 8.0]]
[[obstacles]]
name = "low"
vertices = [[0.0, 2.9], [2.0, 2.9], [2.0, 3.0], [0.0, 3.0]]
[[obstacles]]
name = "high"
vertices = [[0.0, 5.0], [2.0, 5.0], [2.0, 5.1], [0.0, 5.1]]
[[obstacles]]
name = "post"
vertices = [[1.9, 3.8], [2.0, 3.8], [2.0, 4.2], [1.9, 4.2]]
"""


def test_a_spot_with_room_but_no_way_in_is_not_the_nearest(tmp_path):
    path = tmp_path / "pocket.toml"
    path.write_text(POCKET)
    r = Reach(load_field(path).arrays, 0.4572)
    assert r.fits(0.6, 4.0)
    outside = (6.0, 4.0)
    x, y = r.nearest(outside, 0.6, 4.0, None)
    assert r.ok(outside, x, y, None) and not (x < 2.0 and 3.0 < y < 5.0)
    x, y = r.nearest((0.6, 4.0), 6.0, 4.0, None)
    assert x < 2.0 and 3.0 < y < 5.0


def test_parts_number_what_is_connected_and_what_is_next_to_it():
    free = np.array([[1, 1, 0, 0, 0, 1]], bool)
    passable = np.array([[1, 1, 1, 0, 1, 1]], bool)
    assert parts(free, passable).tolist() == [[1, 1, 1, 0, 2, 2]]


class Busy(Bench):
    """The controller, with another robot on the goal while `busy`."""

    refuses = False

    def __init__(self):
        super().__init__()
        self.busy = True
        self.planner.covered = lambda t: self.busy and t.x == 14.0
        self.planner.beside = lambda t: (12.5, 5.0)


@pytest.mark.parametrize("engaged", [False, True])
def test_it_waits_beside_a_goal_that_is_taken_and_goes_on_when_it_clears(engaged):
    bench = Busy()
    if engaged:
        bench.loop(engage=True)
    bench.goto_engaged()
    bench.pose = (12.5, 5.0, 0.0, 0.0, 0.0, 0.0)
    bench.run(10.0)
    v = bench.ctl.value()
    assert bench.ctl.engaged and (v.status, v.x_cm, v.y_cm) == (Status.DRIVING, 1250, 500)
    bench.busy = False
    bench.run(UNCOVERED_S + 0.1)
    assert bench.ctl.value().x_cm == 1400
    bench.pose = (14.0, 5.0, 0.0, 0.0, 0.0, 0.0)
    bench.run(0.1)
    assert bench.ctl.value().status == Status.ARRIVED


def test_a_goal_taken_on_and_off_does_not_send_it_to_and_fro():
    bench = Busy()
    bench.goto_engaged()
    bench.pose = (12.5, 5.0, 0.0, 0.0, 0.0, 0.0)
    for k in range(200):
        bench.busy = k // 10 % 2 == 0
        bench.loop()
    assert len({v.x_cm for _, v in bench.values[2:]}) == 1


def test_a_robot_on_a_goal_far_off_does_not_change_the_way():
    bench = Busy()
    bench.goto_engaged()
    bench.pose = (14.0 - WAIT_WITHIN_M - 0.1, 5.0, 0.0, 0.0, 0.0, 0.0)
    bench.run(0.5)
    assert bench.ctl.value().x_cm == 1400
    bench.pose = (14.0 - WAIT_WITHIN_M + 0.1, 5.0, 0.0, 0.0, 0.0, 0.0)
    bench.run(0.1)
    assert bench.ctl.value().x_cm == 1250


def test_without_refusals_hands_on_the_stick_do_not_keep_it_from_engaging():
    bench = Bench(refuses=False)
    bench.planner.refuse = "contact kind 1 in 0.10 s"
    bench.loop(engage=True, stick=Stick(0.4, 0.0))
    assert bench.ctl.engaged
    bench.loop(cmds=[("fsd.goto", 1400, 500)], stick=Stick(0.4, 0.0))
    assert bench.acks[0][1][1] == Ack.APPLIED and bench.ctl.value().x_cm == 1400


@needs_driver
@pytest.mark.parametrize("cycle", ["HUMAN:99", "REST:99", "FSD:99"])
def test_the_dash_sim_drives_to_a_hub_as_near_as_it_can(cycle):
    inst = ntcore.NetworkTableInstance.create()
    clock = SimpleNamespace(us=10**9)
    robot = SimRobot(SimWorld("2026", seed=2), Options(cycle=parse_cycle(cycle)), inst,
                     now=lambda: clock.us)  # fmt: skip
    ack = inst.getIntegerArrayTopic(c.ACK).subscribe([])
    cmd = inst.getStringArrayTopic(c.CMD).publish(ntcore.PubSubOptions(sendAll=True))

    def loop():
        robot.loop()
        clock.us += 20_000

    for _ in range(25):
        loop()
    cmd.set([str(robot.boot), "1", c.FSD_GOTO, "462", "403"])
    shown = []
    for _ in range(1500):
        loop()
        v = robot.fsd.value()
        if v.trip != Trip.NONE:
            shown.append(v)
        if v.status == Status.ARRIVED:
            break
    x, y, *_ = robot.world.pose()
    assert ack.get() == [1, Ack.APPLIED]
    assert not any(v.status == Status.UNREACHABLE for v in shown)
    assert shown[-1].status == Status.ARRIVED
    assert math.hypot(x - shown[-1].x_cm / 100, y - shown[-1].y_cm / 100) < 0.12
    assert math.hypot(x - 4.62, y - 4.03) < 1.3
    for handle in (ack, cmd, robot):
        handle.close()
    ntcore.NetworkTableInstance.destroy(inst)


@pytest.mark.build("box")
@pytest.mark.parametrize("engaged", [False, True])
@pytest.mark.parametrize("goal", [(0, 0), (700, 0), (462, 403), (463, 250)])
def test_the_app_drives_as_near_as_it_can(b, engaged, goal):  # noqa: F811
    if engaged:
        b.engage()
    assert b.send("fsd.goto", *goal) == [Ack.APPLIED]
    shown = (b.fsd.x_cm, b.fsd.y_cm)
    assert shown != goal and b.engaged and b.drive == Drive.FSD
    for _ in range(200):
        b.run(5)
        if b.fsd.status == Status.ARRIVED or not b.engaged:
            break
        assert (b.fsd.status, b.fsd.x_cm, b.fsd.y_cm) == (Status.DRIVING, *shown)
    assert b.fsd.status == Status.ARRIVED
    x, y = b.m.state.robot_pose[0, :2]
    assert math.hypot(x - shown[0] / 100, y - shown[1] / 100) < 0.12
    assert math.hypot(x - goal[0] / 100, y - goal[1] / 100) < 1.75


@pytest.mark.build("box")
def test_the_app_stops_clear_of_a_robot_that_stands_right_by_the_goal(b):  # noqa: F811
    b.place(6.5, 1.3)
    assert b.send("fsd.goto", 832, 198) == [Ack.APPLIED]
    b.run(400)
    x, y = b.fsd.x_cm / 100, b.fsd.y_cm / 100
    assert b.engaged and b.fsd.status == Status.DRIVING and math.hypot(x - 8.32, y - 1.98) < 1.0
    assert math.hypot(*(b.m.state.robot_pose[0, :2] - (x, y))) < 0.15
    trip = [v for v in (c.unpack_fsd(v) for _, v in b.log[c.FSD]) if v.trip != Trip.NONE]
    assert len({(v.x_cm, v.y_cm) for v in trip}) == 2


@pytest.mark.build("box")
def test_the_app_waits_beside_a_robot_on_the_goal_and_goes_on_when_it_leaves(b):  # noqa: F811
    def other(x, y):
        sim = b.m.sim
        q = sim._qpos_adr[1]
        sim._data.qpos[q : q + 2] = x, y
        sim._data.qvel[sim._qvel_adr[1] : sim._qvel_adr[1] + 6] = 0.0
        b.m.state = sim.state()

    other(2.8, 6.2)
    assert b.send("fsd.goto", 280, 620) == [Ack.APPLIED]
    b.run(250)
    assert b.engaged and b.fsd.status == Status.DRIVING
    x, y = b.fsd.x_cm / 100, b.fsd.y_cm / 100
    assert 1.4 < math.hypot(x - 2.8, y - 6.2) < 2.2
    assert math.hypot(*(b.m.state.robot_pose[0, :2] - (x, y))) < 0.15
    other(9.0, 1.3)
    b.run(300)
    assert b.fsd.ended == Ended.REACHED
    assert math.hypot(*(b.m.state.robot_pose[0, :2] - (2.8, 6.2))) < 0.15


@pytest.mark.parametrize("back", [0.0, 0.03, 0.06])
def test_no_goal_is_in_a_gap_between_posts_closer_than_the_bumpers(back):
    walls = [(6, -0.1, 6.2, 0.1), (6, 8.1, 6.2, 0.1), (-0.1, 4, 0.1, 4), (12.1, 4, 0.1, 4)]
    posts = [(1.06 + back, 3.32, 0.044, 0.019), (1.06 + back, 4.17, 0.044, 0.019)]
    boxes = "".join(
        f'<geom name="b{k}" type="box" pos="{x} {y} 0.5" size="{half_x} {half_y} 0.5"/>'
        for k, (x, y, half_x, half_y) in enumerate(walls + posts)
    )
    model = mujoco.MjModel.from_xml_string(f"<mujoco><worldbody>{boxes}</worldbody></mujoco>")
    field = FieldMap(model)
    inside, outside = (0.55, 3.75), (6.0, 4.0)
    assert field.clearance(0.7 + back, 3.75) >= FITS
    assert field.make_room(9.0, 5.0, inside) == (9.0, 5.0)
    assert not field.can_get_to((0.7 + back, 3.75), outside)
    for goal in ((0.0, 3.4), (0.55, 3.05), (0.55, 3.75), (0.7, 3.75), (0.0, 4.3)):
        x, y = field.make_room(*goal, outside)
        assert max(abs(x - 1.06 - back) - 0.044, min(abs(y - 3.32), abs(y - 4.17)) - 0.019) > 0.45
        assert not (x < 1.5 and 3.34 < y < 4.15), goal


def world_loop(world, cycle="REST:9999"):
    """A dash sim on `world` with every other robot parked out of the way, and a way to send it a
    goal and run it on."""
    inst = ntcore.NetworkTableInstance.create()
    clock = SimpleNamespace(us=10**9)
    robot = SimRobot(world, Options(cycle=parse_cycle(cycle)), inst, now=lambda: clock.us)
    cmd = inst.getStringArrayTopic(c.CMD).publish(ntcore.PubSubOptions(sendAll=True))
    for j, at in enumerate([(13.6, 0.6), (13.6, 1.8), (14.4, 6.2), (9.8, 0.6), (9.8, 7.5)], 1):
        world.park(j, *at)

    def send(*args):
        clock.nonce = getattr(clock, "nonce", 0) + 1
        cmd.set([str(robot.boot), str(clock.nonce), c.FSD_GOTO, *map(str, args)])

    def run(loops, until=lambda: False):
        for k in range(loops):
            robot.loop()
            clock.us += 20_000
            if until():
                return k
        return loops

    return robot, send, run


HEADINGS = [
    ((455, 111), 1786), ((572, 378), 2518), ((520, 602), -2852), ((405, 682), 1499),
    ((1612, 36), 3044), ((1601, 479), 1075), ((541, 671), -3025), ((577, 755), -2112),
    ((1071, 294), -2057), ((366, 352), 2378), ((460, 64), 900),
]  # fmt: skip


@needs_driver
@pytest.mark.parametrize(("goal", "heading"), HEADINGS)
def test_a_trip_with_a_heading_the_safety_filter_may_not_turn_to_ends(goal, heading):
    world = SimWorld("2026", seed=3)
    robot, send, run = world_loop(world)
    left = goal[0] < 827
    for j in range(1, 6):
        world.park(j, 14.5 if left else 2.0, 0.8 + 1.3 * j)
    kernel.place(world.state, world.K, 6.5 if left else 10.0, 4.0, 0.0)
    run(5)
    send(*goal, heading)
    run(10, lambda: robot.fsd.engaged)
    assert robot.fsd.engaged
    run(1200, lambda: not robot.fsd.engaged)
    v = robot.fsd.value()
    x, y, yaw, *_ = world.pose()
    assert (v.status, v.ended) == (Status.ARRIVED, Ended.REACHED), robot.fsd.target
    assert math.hypot(x - v.x_cm / 100, y - v.y_cm / 100) < 0.12
    assert abs(math.remainder(yaw - v.heading_mrad / 1000, math.tau)) < 0.06


@needs_driver
def test_the_dash_sim_takes_a_new_heading_for_the_same_point():
    world = SimWorld("2026", seed=3)
    robot, send, run = world_loop(world)
    kernel.place(world.state, world.K, 6.0, 4.0, 0.0)
    run(5)
    send(800, 500, 0)
    run(25)
    assert robot.fsd.engaged
    send(800, 500, 1571)
    run(2)
    assert world.trip == pytest.approx((8.0, 5.0, 1.571))
    run(1000, lambda: not robot.fsd.engaged)
    assert robot.fsd.ended == Ended.REACHED and world.pose()[2] == pytest.approx(1.571, abs=0.06)


def test_it_arrives_as_it_stands_once_it_is_at_rest_and_turns_no_further():
    bench = Bench(refuses=False)
    bench.goto_engaged(500, 400, 1000)
    bench.pose = (5.0, 4.0, 0.7, 0.0, 0.0, 0.3)
    bench.run(2 * c.GOTO_SETTLE_S)
    assert bench.ctl.engaged
    bench.pose = (5.0, 4.0, 0.7, 0.0, 0.0, 0.0)
    bench.run(c.GOTO_SETTLE_S - 0.1)
    assert bench.ctl.engaged
    bench.run(0.2)
    v = bench.ctl.value()
    assert (v.status, v.ended, v.heading_mrad) == (Status.ARRIVED, Ended.REACHED, 700)


HELD = [Stick(0.3, 0.0), Stick(1.0, 0.0), Stick(button=True)]
EVERY = [1, 5, 25]


@pytest.mark.parametrize("every", EVERY)
@pytest.mark.parametrize("stick", HELD)
def test_a_stream_of_goals_does_not_take_the_robot_from_a_held_stick(stick, every):
    bench = Bench(refuses=False)
    bench.run(0.2, stick=stick)
    for k in range(250):
        goals = [("fsd.goto", 1400 + k % 50, 500)] if k % every == 0 else []
        bench.loop(stick=stick, cmds=goals)
        assert not bench.ctl.engaged, k
    assert {a[1] for _, a in bench.acks} == {Ack.APPLIED}
    bench.run(0.5)
    assert not bench.ctl.engaged
    bench.loop(cmds=[("fsd.goto", 1200, 500)])
    bench.run(0.1)
    assert bench.ctl.engaged and bench.ctl.value().x_cm == 1200


@pytest.mark.parametrize("every", EVERY)
@pytest.mark.parametrize(("stick", "loops"), [(HELD[0], 5), (HELD[1], 1), (HELD[2], 1)])
def test_a_takeover_among_a_stream_of_goals_is_in_time_and_lasts(stick, loops, every):
    bench = Bench(refuses=False)
    bench.goto_engaged()
    for k in range(250):
        goals = [("fsd.goto", 1400 + k % 50, 500)] if k % every == 0 else []
        bench.loop(stick=stick, cmds=goals)
        assert bench.ctl.engaged == (k + 1 < loops), k
    for k in range(50):
        bench.loop(stick=Stick(0.1, 0.0), cmds=[("fsd.goto", 1400 + k, 500)])
        assert not bench.ctl.engaged


def test_the_drivers_own_engage_starts_at_once_with_the_stick_held_and_goes_to_the_last_goal():
    bench = Bench(refuses=False)
    stick = Stick(0.3, 0.0)
    bench.run(0.2, stick=stick)
    bench.loop(stick=stick, engage=True)
    assert bench.ctl.engaged and bench.ctl.value().trip == Trip.NONE
    bench.run(0.08, stick=stick)
    assert bench.ctl.engaged
    bench.loop(stick=stick)
    assert not bench.ctl.engaged and bench.ctl.ended == Ended.DRIVER_TAKEOVER
    bench.loop(stick=stick, cmds=[("fsd.goto", 1300, 500)])
    bench.loop(stick=stick, cmds=[("fsd.goto", 1200, 500)])
    bench.loop(stick=stick, engage=True)
    v = bench.ctl.value()
    assert bench.ctl.engaged and (v.trip, v.x_cm) == (Trip.ERRAND, 1200)


def test_a_goal_sent_while_the_stick_was_held_is_forgotten_when_it_is_let_go():
    bench = Bench(refuses=False)
    bench.run(0.2, stick=Stick(0.3, 0.0))
    bench.loop(stick=Stick(0.3, 0.0), cmds=[("fsd.goto", 1300, 500)])
    bench.loop()
    bench.loop(engage=True)
    assert bench.ctl.engaged and bench.ctl.value().trip == Trip.NONE


@pytest.mark.parametrize("stick", [Stick(1.0, 0.0), Stick(button=True)])
def test_a_yank_while_an_engage_is_pending_cancels_it(stick):
    bench = Bench(refuses=False, latency=0.1)
    bench.loop(cmds=[("fsd.goto", 1400, 500)])
    bench.loop(stick=stick)
    bench.run(0.5)
    assert not bench.ctl.engaged and [a for _, a in bench.acks] == [[81, Ack.NOT_ALLOWED]]


def test_a_goal_kept_while_the_stick_is_held_takes_the_place_of_a_pending_one():
    bench = Bench(refuses=False, latency=0.1)
    bench.loop(cmds=[("fsd.goto", 1400, 500)])
    bench.loop(stick=Stick(0.3, 0.0), cmds=[("fsd.goto", 1200, 500)])
    bench.run(0.5)
    assert not bench.ctl.engaged
    assert [a[1] for _, a in bench.acks] == [Ack.NOT_ALLOWED, Ack.APPLIED]


def test_an_engage_with_a_driving_button_held_is_handed_over():
    bench = Bench(refuses=False)
    bench.run(0.2, stick=Stick(button=True))
    bench.loop(stick=Stick(button=True), engage=True)
    assert bench.ctl.engaged
    bench.run(0.1, stick=Stick(button=True))
    assert not bench.ctl.engaged and bench.ctl.ended == Ended.DRIVER_TAKEOVER


def test_the_option_to_check_the_drivers_own_engage_is_kept():
    bench = Bench(refuses=False)
    bench.planner.refuse = "contact kind 1 in 0.10 s"
    bench.ctl.check_driver = True
    bench.loop(checked=True)
    bench.run(0.2)
    assert not bench.ctl.engaged and bench.planner.checks == [(None, Trip.NONE)]
    bench.ctl.check_driver = False
    bench.loop(checked=True)
    assert bench.ctl.engaged


@needs_driver
@pytest.mark.parametrize("every", EVERY)
@pytest.mark.parametrize("deflection", [0.3, 1.0])
def test_on_the_dash_sim_a_held_stick_keeps_the_robot_from_a_stream_of_goals(deflection, every):
    with StickRig(seed=3) as r:
        r.loop(12, y=-deflection)
        for k in range(100):
            if k % every == 0:
                r.send(c.FSD_GOTO, 800 + k % 50, 500)
            r.loop(y=-deflection)
            assert not r.robot.fsd.engaged and r.robot.drive == Drive.HUMAN, k
        assert set(a for _, a in r.acks()) == {Ack.APPLIED} and r.refusals() == []


@pytest.mark.build("box")
@pytest.mark.parametrize("every", EVERY)
@pytest.mark.parametrize("deflection", [0.3, 1.0])
@pytest.mark.parametrize("engaged", [False, True])
def test_in_the_app_a_held_stick_keeps_the_robot(b, deflection, every, engaged):  # noqa: F811
    if engaged:
        b.send("fsd.goto", 800, 500)
        assert b.engaged
    b.m.stick.axes[1] = -deflection
    b.run(6)
    for k in range(100):
        if k % every == 0:
            assert b.send("fsd.goto", 800 + k % 50, 500) == [Ack.APPLIED]
        else:
            b.run()
        assert not b.engaged and b.drive == Drive.HUMAN, k
    assert b.refusals() == [] and b.m.state.robot_last_controls[0, 0] > 0.3
    b.m.switch.toggle()
    b.run()
    assert b.engaged and b.fsd.trip == Trip.ERRAND
    b.run(6)
    assert not b.engaged
    b.m.stick.axes[1] = 0.0
    b.run(3)
    b.send("fsd.goto", 800, 500)
    assert b.engaged


@pytest.mark.build("box")
@pytest.mark.parametrize("how", ["press", "key"])
def test_in_the_app_a_cancel_wins_over_a_goal_of_the_same_tick(b, how):  # noqa: F811
    b.send("fsd.goto", 800, 500)
    b.run(30)
    if how == "key":
        b.m.switch.toggle()
        acks = [b.send("fsd.goto", 300, 300)]
    else:
        b.m.stick.press()
        acks = []
        while b.engaged:
            acks.append(b.send("fsd.goto", 300, 300))
    assert acks[-1] == [Ack.NOT_ALLOWED]
    assert not b.engaged and b.fsd.ended == Ended.DRIVER_TAKEOVER
    b.run(30)
    assert not b.engaged
    assert [s for _, s in b.m.said][-1] == "self-driving OFF: you switched it off"


def put_other(bench, x, y, yaw=0.0):
    sim = bench.m.sim
    q, v = sim._qpos_adr[1], sim._qvel_adr[1]
    sim._data.qpos[q : q + 2] = x, y
    sim._data.qpos[q + 3 : q + 7] = math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)
    sim._data.qvel[v : v + 6] = 0.0
    bench.m.state = sim.state()


@pytest.mark.build("box")
@pytest.mark.parametrize(
    ("gap", "bearing"),
    [(gap, bearing) for gap in (0.96, 1.05, 1.2) for bearing in (0, 90, 270)]
    + [(1.2, bearing) for bearing in (45, 135, 180, 225, 315)],
)
def test_the_app_reaches_a_goal_beside_a_parked_robot(b, gap, bearing):  # noqa: F811
    """Its intake is out to the front, so with less than 1.13 m there is no room before that."""
    a = math.radians(bearing)
    put_other(b, 8.27 + gap * math.cos(a), 4.0 + gap * math.sin(a))
    b.place(5.9, 5.6)
    b.run(60)  # balls under it push it about at first
    other = b.m.state.robot_pose[1].copy()
    goal = other[0] - gap * math.cos(a), other[1] - gap * math.sin(a)
    assert b.send("fsd.goto", *(round(100 * v) for v in goal)) == [Ack.APPLIED]
    for _ in range(160):
        b.run(5)
        if not b.engaged:
            break
    assert b.fsd.ended == Ended.REACHED
    assert math.dist(b.m.state.robot_pose[0, :2], goal) < 0.12
    assert np.abs(b.m.state.robot_pose[1] - other).max() < 0.02
