"""Something else than the hand-written planner behind the self-driving switch."""

from __future__ import annotations

import numpy as np
import pytest
from test_fsd_drive import Bench, config

from pwrdrive.core.sim import WRIST_CMD_BOTTOM, WRIST_CMD_TOP
from pwrdrive.dash_sim import contract as c
from pwrdrive.dash_sim.contract import Drive, Ended
from pwrdrive.fsd.crest import LEAVE_BUMP, PERCHED_TICKS
from pwrdrive.fsd.goals import Goal, Kind
from pwrdrive.fsd.path import straight
from pwrdrive.fsd.pilot import Drive as Command
from pwrdrive.fsd.pilot import Pilot
from pwrdrive.fsd.switch import hand_written
from scripts.record_fsd_feed import Match

HUB = (4.6, 4.0)


class Creeper:
    """Drives along +x at 0.5 m/s, shows no plan while a person drives, and notes its calls."""

    vx = 0.5
    maps_fuel = False

    def __init__(self, sim, field, robot):
        self.robot, self.engaged = robot, False
        self.path = self.point = self.heading = None
        self.hub_xy = HUB
        self.calls, self.ticks, self.sent = [], [], None

    def fuel_map(self):
        return None

    def warm_up(self, state):
        self.calls.append("warm_up")

    def reset(self):
        self.calls.append("reset")

    def tipped(self, state):
        return False

    def engage(self, state):
        self.engaged = True
        self.calls.append("engage")
        return ""

    def disengage(self, why="off"):
        if self.engaged:
            self.calls.append("disengage")
        self.engaged, self.path, self.point = False, None, None

    def go_to(self, x, y, heading=None):
        self.point, self.heading = Goal(Kind.POINT, x, y), heading

    def own_play(self):
        self.point = None

    def drive(self, state):
        x, y = map(float, state.robot_pose[self.robot, :2])
        self.path = straight((x, y), (x + 2.0, y), 0.5)
        return Command(vx=self.vx, intake=True)

    def commanded(self, controls, state):
        self.sent = controls.chassis[self.robot].copy(), int(state.tick)
        self.wrist = int(controls.wrist_cmd[self.robot])

    def settle(self, state):
        self.ticks.append((self.engaged, *self.sent, int(state.tick)))

    def preview(self, state):
        pass

    refresh = preview

    def ahead(self, state, points, step_s):
        x, y = state.robot_pose[self.robot, :2]
        return np.column_stack((x + 0.5 * step_s * np.arange(points), np.full(points, y)))

    def overlay(self, state):
        return {"fsd_status": "creeping"}


@pytest.fixture
def b():
    bench = Bench(make_pilot=Creeper)
    yield bench.teleop()
    bench.close()


@pytest.mark.build("box")
def test_the_switch_drives_with_the_pilot_it_is_given(b):
    pilot, switch = b.m.switch.pilot, b.m.switch
    assert isinstance(pilot, Creeper)
    x = float(b.m.state.robot_pose[0, 0])
    b.engage()
    b.run(50)
    assert b.drive == Drive.FSD and b.m.state.robot_pose[0, 0] > x + 0.2
    assert pilot.ticks[-1][1].tolist() == [0.5, 0.0, 0.0]
    path = c.unpack_path(b.log[c.PATH][-1][1])
    assert len(path) == c.PATH_POINTS and path[-1][0] - path[0][0] == pytest.approx(1.5, abs=0.02)
    assert switch.overlay(b.m.state)["fsd_status"] == "creeping"
    b.press()
    assert not b.engaged and b.fsd.ended == Ended.DRIVER_TAKEOVER
    assert "fsd_status" not in switch.overlay(b.m.state)


@pytest.mark.build("box")
def test_it_is_told_of_every_tick_whoever_drives(b):
    pilot = b.m.switch.pilot
    pilot.ticks.clear()
    b.m.stick.axes[1] = -0.6
    b.run(20)
    by_hand = pilot.ticks[-1]
    assert not by_hand[0] and by_hand[1][0] > 0.5
    b.m.stick.axes[1] = 0.0
    b.run(5)
    b.engage()
    b.run(5)
    assert pilot.ticks[-1][0]
    before, after = np.array([t[2:] for t in pilot.ticks]).T
    assert (after - before == 1).all() and (np.diff(after) == 1).all()


@pytest.mark.build("box")
def test_the_dashboard_and_the_stick_have_their_say_over_it(b):
    pilot = b.m.switch.pilot
    b.send(c.FSD_GOTO, 600, 400)
    assert b.engaged and pilot.point.xy == (6.0, 4.0)
    b.send(c.FSD_CLEAR)
    assert pilot.point is None
    b.send(c.FSD_CANCEL)
    assert not b.engaged
    b.send(c.FSD_ENGAGE)
    assert b.engaged and pilot.point is None
    b.m.stick.axes[1] = -0.6
    b.run(20)
    assert not b.engaged and b.fsd.ended == Ended.DRIVER_TAKEOVER


@pytest.mark.build("box")
def test_without_a_plan_while_a_person_drives_the_path_is_empty(b):
    b.run(30)
    assert b.drive == Drive.HUMAN and {v for _, v in b.log[c.PATH]} == {b""}


@pytest.mark.build("box")
def test_a_reset_reaches_it_before_the_next_match_does(b):
    pilot = b.m.switch.pilot
    b.engage()
    b.run(5)
    pilot.calls.clear()
    b.m.reset()
    assert pilot.calls == ["reset"] and pilot.engaged
    b.run()
    assert pilot.calls == ["reset", "disengage"] and not b.engaged


@pytest.mark.build("box")
def test_the_warm_up_is_its_own():
    m = Match(config(), make_pilot=Creeper)
    m.switch.warm_up(m.state)
    assert m.switch.pilot.calls == ["warm_up"]


@pytest.mark.build("box")
def test_the_hand_written_planner_is_the_default():
    m = Match(config())
    assert type(m.switch.pilot) is Pilot is type(hand_written(m.sim, m.switch.field, 0))


CREST, LANE = 4.6256, 2.5


def on_the_crest(b, lean):
    b.place(CREST + lean, LANE)
    b.run(25)
    assert abs(b.m.state.robot_pose[0, 0] - CREST - lean) < 0.01
    return b.engage()


@pytest.mark.build("box")
@pytest.mark.field("2026_v2")
@pytest.mark.parametrize("lean", (-0.03, 0.03))
def test_at_rest_on_a_crest_it_is_driven_off_and_then_drives_itself_again(b, lean):
    pilot, down = b.m.switch.pilot, np.sign(lean)
    on_the_crest(b, lean)
    b.run(PERCHED_TICKS)
    assert pilot.sent[0].tolist() == [down * LEAVE_BUMP, 0.0, 0.0] and pilot.wrist == WRIST_CMD_TOP
    for _ in range(250):
        b.run()
        if pilot.sent[0][0] == pilot.vx:
            break
    off = down * (b.m.state.robot_pose[0, 0] - CREST)
    assert off > 0.5 and pilot.wrist == WRIST_CMD_BOTTOM and b.engaged


@pytest.mark.build("box")
@pytest.mark.field("2026_v2")
def test_a_person_takes_over_from_the_way_off_a_crest(b):
    on_the_crest(b, -0.01)
    b.run(PERCHED_TICKS)
    assert b.m.switch.crest.hanging
    b.m.stick.axes[1] = -0.6
    b.run(20)
    sent = b.m.switch.pilot.sent[0]
    assert not b.engaged and b.fsd.ended == Ended.DRIVER_TAKEOVER
    assert sent[0] > 0.5 and not b.m.switch.crest.hanging


@pytest.mark.build("box")
@pytest.mark.field("2026_v2")
@pytest.mark.parametrize("speed", (1.5, 3.0))
def test_it_drives_over_a_bump_by_itself(b, speed):
    pilot = b.m.switch.pilot
    pilot.vx = speed
    b.place(CREST - 1.6, LANE)
    b.run(25)
    b.engage()
    for _ in range(150):
        b.run()
        assert pilot.sent[0].tolist() == [speed, 0.0, 0.0]
        if b.m.state.robot_pose[0, 0] > CREST + 0.9:
            return
    pytest.fail(f"not over the bump, at {b.m.state.robot_pose[0]}")
