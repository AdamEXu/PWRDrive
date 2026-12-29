"""Ordinary steering keeps our robot from closing both trenches or both bumps with a partner."""

import math

import numpy as np
import pytest
from test_strategist_steer import ME, SCENE, STEP, Net, begin, send

from pwrdrive.sim2d import match_game as mg
from pwrdrive.sim2d.match import MatchSim
from pwrdrive.simref.drivers import config_of
from pwrdrive.strategist import kernel as sk
from pwrdrive.strategist import steer

PARTNER, FOE = 4, 0
LOW, HIGH = (4.63, 0.64), (4.63, 7.43)
MOUTH = (3.8, 0.64)


@pytest.fixture(scope="module")
def sim():
    return MatchSim(config_of(SCENE), 1, threads=1)


def apart():
    poses = np.array([r.pose for r in SCENE.robots])
    poses[:, 0], poses[:, 2] = np.where(np.arange(6) < 3, 14.5, 1.5), 0.0
    poses[:, 1] = np.tile((2.0, 4.0, 6.0), 2)
    return poses


class Told:
    """The rule by itself: our robot and one other where they are put."""

    def __init__(self, sim, at, other=HIGH, who=PARTNER, speed=0.0, other_speed=0.0, goal=9.0):
        play = begin(sim, apart(), Net(0.0, 0.0, 0.0))
        self.v, self.F = play.V[0, mg.BLUE], play.F
        self.out, self.ago = np.zeros(5), play.brain.ago[0, ME].copy()
        self.v["track"][ME, :] = 1.5, 4.0, 0.0, 0.0
        self.v["yaw"][ME], self.v["tx"][ME] = 0.0, goal
        self.put(at, speed)
        self.see(other, other_speed, who)

    def put(self, at, speed=0.0):
        self.v["x"][ME], self.v["y"][ME] = at
        self.v["vx"][ME], self.v["vy"][ME] = speed, 0.0

    def see(self, at, speed=0.0, who=PARTNER):
        self.v["track"][ME, who] = *at, speed, 0.0

    def ask(self, seconds, ux=1.8):
        for _ in range(math.ceil(seconds / STEP)):
            got = steer.open_gate(self.v, self.F, self.out, self.ago, ME, STEP, ux, 0.1, 0.2)
        return got


GOES_ON = (1.8, 0.1, 0.2)
SOON = steer.BOTH_S + STEP


@pytest.mark.parametrize(
    "case",
    [
        dict(at=(3.0, 0.64)),
        dict(at=MOUTH, speed=1.5),
        dict(at=MOUTH, other=(2.0, 6.0)),
        dict(at=MOUTH, other_speed=2.0),
        dict(at=MOUTH, who=FOE),
        dict(at=MOUTH, other=(11.9, 7.43)),
        dict(at=MOUTH, other=(4.63, 5.56)),
    ],
    ids=["outside", "drives through", "partner away", "partner drives through", "opponent",
         "other row", "trench and bump"],
)  # fmt: skip
def test_it_goes_on(sim, case):
    assert Told(sim, **case).ask(3.0) == GOES_ON


@pytest.mark.parametrize(
    ("at", "goal", "way"),
    [(3.8, 9.0, -1.0), (4.8, 9.0, 1.0), (4.8, 1.0, -1.0), (5.4, 1.0, 1.0)],
)
def test_it_leaves_by_the_nearer_end(sim, at, goal, way):
    told = Told(sim, (at, 0.64), goal=goal)
    assert told.ask(steer.BOTH_S / 2) == GOES_ON
    ux, uy, spin = told.ask(SOON)
    assert ux == way * steer.OUT_SPEED and abs(uy) < 0.02 and spin == 0.0


def test_a_robot_behind_it_sends_it_out_ahead(sim):
    told = Told(sim, MOUTH)
    told.see((2.7, 0.64), who=FOE)
    assert told.ask(SOON)[0] == steer.OUT_SPEED


def test_both_bumps_count_too(sim):
    told = Told(sim, (3.5, 2.5), other=(3.9, 5.6))
    assert told.ask(SOON)[0] == -steer.OUT_SPEED


def out_of(sim):
    told = Told(sim, MOUTH)
    told.ask(SOON)
    told.put((3.2, 0.64))
    assert told.ask(STEP) == (0.0, 0.1, 0.2)
    assert told.ask(STEP, ux=-1.0)[0] == -1.0
    return told


def test_it_waits_until_the_other_is_open(sim):
    told = out_of(sim)
    told.see((2.0, 6.0), 1.5)
    assert told.ask(steer.PARTNER_S / steer.CLEARS + STEP) == GOES_ON


def test_one_lost_from_sight_is_still_there_for_a_while(sim):
    told = Told(sim, (3.0, 0.64))
    told.ask(STEP)
    told.see((1000.0, 1000.0))
    told.put(MOUTH)
    assert told.ask(SOON)[0] < 0.0
    told = Told(sim, (3.0, 0.64))
    told.ask(STEP)
    told.see((1000.0, 1000.0))
    told.ask(steer.PARTNER_S + STEP)
    told.put(MOUTH)
    assert told.ask(1.0) == GOES_ON


def test_a_parked_partner_does_not_hold_it_for_good(sim):
    told = out_of(sim)
    assert told.ask(steer.OUT_MOST_S) == GOES_ON
    told.put(MOUTH)
    held = [told.ask(STEP) != GOES_ON for _ in range(round(30.0 / STEP))]
    assert 0 < np.mean(held) < 0.5


def lets_go(told, foe):
    """Its way from an opponent at `foe` that a pin is counted on, having come at full speed."""
    told.see(foe, who=FOE)
    came, field = np.array((1.0, 0.0, 0.0)), told.F
    ux, uy, _ = told.ask(STEP)
    ux, uy = steer.way_out(told.v, field, ME, FOE, came, field.length, told.out[1], ux, uy)
    steer.leaves_by(told.v, field, told.out, ME, ux)
    return ux


def test_letting_a_robot_beside_it_go_it_still_leaves_the_passage(sim):
    told = Told(sim, MOUTH)
    told.ask(SOON)
    assert lets_go(told, (MOUTH[0], MOUTH[1] + 0.95)) < 0.0 and told.out[1] == -1.0


def test_a_robot_it_lets_go_at_the_nearer_end_sends_it_out_of_the_other(sim):
    told = Told(sim, MOUTH)
    told.ask(SOON)
    assert lets_go(told, (MOUTH[0] - 0.95, MOUTH[1])) > 0.0
    assert told.ask(STEP)[0] == steer.OUT_SPEED


@pytest.mark.parametrize("opens", [True, False])
def test_in_a_match(sim, opens):
    """A driver that stops in one trench while a partner is parked in the other."""
    poses = apart()
    poses[ME], poses[PARTNER] = (3.0, 0.64, 0.0), (*HIGH, 0.0)
    play = begin(sim, poses, Net(0.8, 0.0, 0.0), opens=opens, near=False)
    for _ in range(round(2.5 / STEP)):
        send(play, 9.0, 0.64, 1.8, stop=False)
        if play.V["x"][0, mg.BLUE, ME] > MOUTH[0]:
            play.policy = Net(0.0, 0.0, 0.0)
        play.step()
    assert (sim.fouls.count[0, ME].sum() == 0) == opens


@pytest.mark.parametrize("opens", [True, False])
def test_held_before_a_passage_it_does_not_count_as_caught(sim, opens):
    poses = apart()
    poses[ME], poses[PARTNER] = (3.0, 0.64, 0.0), (*HIGH, 0.0)
    play = begin(sim, poses, Net(0.8, 0.0, 0.0), opens=opens, near=False, shield=False)
    A, here = play.brain, np.array((3.0, 0.64, 0.0))
    backs = []
    for _ in range(round(1.9 / STEP)):
        if opens:
            A.out[0, ME, :4] = 1.0, -1.0, 0.5, 0.0
            A.ago[0, ME] = 0.0
        play.drive()
        play.play(sk.DECISION)
        sim.state.pose[0, ME], sim.state.vel[0, ME] = here, 0.0
        sk.copy_poses(play.V[0][mg.BLUE], sim.state, play.F, 0, mg.BLUE)
        play.sense()
        play.look()
        backs.append(A.jam[0, ME, 1] > 0.0)
        assert not opens or A.sent[0, ME, 0, 0] == 0.0
    assert any(backs) != opens


def test_it_gets_through_beside_a_parked_partner(sim):
    poses = apart()
    poses[ME], poses[PARTNER] = (3.0, 0.64, 0.0), (*HIGH, 0.0)
    play = begin(sim, poses, Net(1.0, 0.0, 0.0), near=False)
    for _ in range(round(4.0 / STEP)):
        send(play, 9.0, 0.64, 1.8, stop=False)
        play.step()
    assert play.V["x"][0, mg.BLUE, ME] > 6.0
    assert sim.fouls.count[0, ME].sum() == 0
