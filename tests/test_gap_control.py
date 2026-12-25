from __future__ import annotations

import numpy as np
import pytest

from pwrdrive.config.models import Config, FuelConfig, MatchConfig, MechanismConfig, RobotEntry
from pwrdrive.core.sim import WRIST_CMD_BOTTOM, Controls, Sim

pytestmark = pytest.mark.build("box")

AUTO_TICKS, PAUSE_TICKS = 1000, 150
SHOOT = "scripted:auton_shoot"


def _sim(auton: str, *, lockout: bool, control: str = "human") -> Sim:
    sim = Sim(
        Config(
            seed=0,
            fuel=FuelConfig(pool_size=4, depot_count=0, chute_count=0, preload=2),
            mechanism=MechanismConfig(jam_intake_rate=0.0, jam_end_rate=0.0, jam_shover_rate=0.0),
            match=MatchConfig(practice_mode=False, strict_auto_lockout=lockout),
            robots=(
                RobotEntry(name="r", control=control, auton=auton, start_pose=(2.6, 2.0, 0.0)),
            ),
        )
    )
    sim.reset(0)
    return sim


def _queue(sim: Sim) -> list[float]:
    return [sim.intake.path_s(b) for b in sim.fuel.hoppers[0]]


def _events(sim: Sim, kind: str) -> int:
    return sum(getattr(e, "kind", None) == kind for e in sim.last_events)


def _drive_through_auto(sim: Sim, *, roller: bool, ticks: int = 150):
    """(metres driven, launches, metres the front ball went in it, current above the drivetrain)."""
    c = Controls.zeros(1)
    c.chassis[0] = [0.0, 0.6, 0.0]
    c.wrist_cmd[0] = WRIST_CMD_BOTTOM
    c.intake_active[0] = roller
    start, front, fired, amps = float(sim.state().robot_pose[0, 1]), _queue(sim)[0], 0, []
    fed = 0.0
    for t in range(ticks):
        s = sim.step(c)
        assert s.match.match_state == 1, "the match must be in AUTO"
        fired += _events(sim, "FIRED")
        if t < 50:
            if not fired:
                fed = _queue(sim)[0] - front
            amps.append(float(sim.power_state()[0][0]))
    return float(s.robot_pose[0, 1]) - start, fired, fed, np.array(amps)


def test_idle_auton_suppresses_mechanism_separately_from_chassis():
    def run(auton, lockout, roller=True, control="human"):
        return _drive_through_auto(_sim(auton, lockout=lockout, control=control), roller=roller)

    driven, fired, fed, amps = run("idle", lockout=False)
    assert driven > 1.5, "a human drives through AUTO in the sandbox"
    assert fired == 0 and fed == 0.0, "but nothing in the robot turns"
    assert np.array_equal(amps, run("idle", lockout=False, roller=False)[3]), (
        "the held roller button draws no current"
    )

    driven, fired, fed, amps = run(SHOOT, lockout=False)
    assert driven > 1.5
    assert fired == 2 and fed > 0.2, "with an auton the same commands feed and shoot"
    extra = amps - run(SHOOT, lockout=False, roller=False)[3]
    assert extra[-1] > 5.0, "and the roller draws its current"

    driven, fired, fed, _ = run("idle", lockout=True)
    assert abs(driven) < 0.01 and fired == 0 and fed == 0.0, "the lockout stops the chassis too"
    driven, fired, fed, _ = run("idle", lockout=False, control="idle")
    assert abs(driven) < 0.01 and fired == 0, "the chassis is free for a human only"
    driven, fired, fed, _ = run(SHOOT, lockout=True)
    assert driven > 1.5 and fired == 2


def test_idle_auton_ends_with_auto():
    sim = _sim("idle", lockout=False)
    c = Controls.zeros(1)
    staged = _queue(sim)
    fired = []
    for t in range(AUTO_TICKS + PAUSE_TICKS + 150):
        s = sim.step(c)
        fired += [t] * _events(sim, "FIRED")
        if t == AUTO_TICKS - 1:
            assert s.match.match_state == 1 and _queue(sim) == staged, "held to the end of AUTO"
    assert s.match.match_state == 2
    assert len(fired) == 2 and min(fired) > AUTO_TICKS + PAUSE_TICKS


@pytest.mark.old_intake
def test_idle_auton_still_takes_in_and_spits_out_balls_in_auto_pinned():
    """The ledger says no roller in AUTO. Only its current is off: intake.tick picks a ball up and
    throws one out without looking at `enabled`. No design item covers it."""
    sim = _sim("idle", lockout=False)
    loose = int(np.flatnonzero(sim.state().fuel_state == 0)[0])
    sim.fuel._activate_ball(sim._data, loose, np.array([3.8, 2.0, 0.075]), np.zeros(3))
    c = Controls.zeros(1)
    c.chassis[0], c.intake_active[0] = [0.8, 0.0, 0.0], True
    took = 0
    for _ in range(80):
        s = sim.step(c)
        took += _events(sim, "CAPTURE")
    assert s.match.match_state == 1 and took == 1 and int(s.robot_hopper[0]) == 3

    c = Controls.zeros(1)
    c.extake[0] = True
    threw = 0
    for _ in range(20):
        s = sim.step(c)
        threw += _events(sim, "EXTAKE")
    assert s.match.match_state == 1 and threw == 3 and int(s.robot_hopper[0]) == 0
