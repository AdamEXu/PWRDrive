"""The strategist in the dashboard simulator: it reads `fsd.stance` and says what it would do."""

import json

import ntcore
import pytest

from pwrdrive.dash_sim import contract as c
from pwrdrive.dash_sim.server import Options, SimRobot, parse_cycle
from pwrdrive.dash_sim.world import DEFAULT_DRIVER, SimWorld

pytestmark = pytest.mark.skipif(not DEFAULT_DRIVER.exists(), reason="driver.npz is missing")


def decisions(game, stance, seconds=5.0, clock=0.0):
    inst = ntcore.NetworkTableInstance.create()
    heard = []
    options = Options(cycle=parse_cycle("HUMAN:600"), teleop_clock_s=clock)
    robot = SimRobot(SimWorld(game, seed=3), options, inst,
                     on_strategy=lambda t, d: heard.append(json.loads(d)))  # fmt: skip
    cmd = inst.getStringArrayTopic(c.CMD).publish()
    for _ in range(round(seconds / c.LOOP_S)):
        if robot.loops == 10:
            cmd.set([str(robot.boot), "7", c.FSD_STANCE, str(stance)])
        robot.loop()
    robot.close()
    ntcore.NetworkTableInstance.destroy(inst)
    return [d for d in heard if d["offense"] == stance]


def test_minus_100_defends_an_opponent_and_says_so():
    heard = decisions("2026", -100)
    defending = [d for d in heard if d["mode"] == "defense"]
    assert len(defending) > 0.8 * len(heard) > 0
    assert "the slider" in defending[0]["reason"]
    assert all(d["mark"] in d["opponents"] for d in defending)
    assert all(d["reason"].startswith("defending ") for d in defending)


def test_plus_100_stays_on_offense():
    heard = decisions("2025", 100)
    assert heard and all(d["mode"] == "offense" and "the slider" in d["reason"] for d in heard)


def test_both_hubs_on_and_no_one_seen_scoring_means_offense_at_0():
    heard = decisions("2026", 0)
    assert heard and all(d["mode"] == "offense" for d in heard)
    assert all(d["v_off"] > max(g for g in d["gain"] if g is not None) for d in heard)
