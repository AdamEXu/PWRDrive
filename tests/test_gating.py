from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from pwrdrive.config.models import Config, FuelConfig, MechanismConfig, RobotEntry
from pwrdrive.core.sim import WRIST_CMD_TOP, Controls, Sim

pytestmark = [
    pytest.mark.filterwarnings("ignore:.*ALLIANCE ZONE"),
    pytest.mark.build("box"),
    pytest.mark.old_intake,
]

TELEOP, POST = 2, 3
DRIVER, SCRIPTED = 0, 1
MATCH_TICKS = 8150
COLLECT, HOLD, UNCLOG = 80, 110, 60


def _drive_and_intake() -> Controls:
    c = Controls.zeros(2)
    c.chassis[:] = (1.0, 0.0, 0.0)
    c.intake_active[:] = True
    c.shoot[:] = True
    return c


def _unclog_and_stow() -> Controls:
    c = Controls.zeros(2)
    c.extake[:] = True
    c.wrist_cmd[:] = WRIST_CMD_TOP
    return c


def _play(idle_ticks: int, *held: tuple[Controls, int]) -> SimpleNamespace:
    """A match in which both robots stand still for ``idle_ticks``, then hold each command in
    turn. The ball lies 1 m ahead of the driver's robot."""
    robots = (
        RobotEntry(name="driver", control="human", start_pose=(7.2, 4.03, 0.0)),
        RobotEntry(name="scripted", control="scripted", start_pose=(7.2, 1.0, 0.0)),
    )
    one_ball = FuelConfig(pool_size=1, depot_count=0, chute_count=0, preload=0)
    no_jams = MechanismConfig(jam_intake_rate=0.0, jam_end_rate=0.0, jam_shover_rate=0.0)
    sim = Sim(Config(seed=0, fuel=one_ball, mechanism=no_jams, robots=robots))
    sim.reset(0)
    sim.start_match()
    for _ in range(idle_ticks):
        sim.step(Controls.zeros(2))
    log: dict[str, list] = {}
    events = []
    for command, ticks in held:
        for _ in range(ticks):
            s = sim.step(command)
            amps, power_rpm, _, _ = sim.power_state()
            path = sim.fuel.hoppers[DRIVER]
            row = {
                "match": int(s.match.match_state),
                "applied": s.robot_last_controls,
                "x": s.robot_pose[:, 0],
                "balls": int(s.robot_hopper[DRIVER]),
                "ball_at": sim.intake.path_s(path[0]) if path else np.nan,
                "intaking": int(s.robot_feed_dry[DRIVER]),
                "arm": float(sim._wrist.u[DRIVER]),
                "amps": float(amps[DRIVER]),
                "power_rpm": float(power_rpm[DRIVER]),
                "wheel_setpoint": float(s.robot_flywheel_sp[DRIVER]),
                "wheel_rpm": float(s.robot_flywheel_rpm[DRIVER, 0]),
            }
            for name, value in row.items():
                log.setdefault(name, []).append(np.copy(value))
            events += [
                (len(log["x"]) - 1, e.kind)
                for e in sim.last_events
                if getattr(e, "robot", None) == DRIVER
            ]
    return SimpleNamespace(**{k: np.array(v) for k, v in log.items()}, events=events)


@pytest.fixture(scope="module")
def ended() -> SimpleNamespace:
    """The match ends on row COLLECT, with a ball halfway up the path and every control held."""
    run = _play(
        MATCH_TICKS - COLLECT,
        (_drive_and_intake(), COLLECT + HOLD),
        (_unclog_and_stow(), UNCLOG),
    )
    assert set(run.match[:COLLECT]) == {TELEOP} and set(run.match[COLLECT:]) == {POST}
    last = COLLECT - 1
    assert run.balls[last] == 1 and 0.0 < run.ball_at[last] < 0.7, "no ball on its way up"
    assert run.x[last, DRIVER] - run.x[last - 10, DRIVER] > 0.19, "not driving at the end"
    return run


def test_human_controls_zeroed_and_mechanism_halts_after_match_end(ended):
    playing = _play(1500, (_drive_and_intake(), COLLECT + HOLD))
    assert set(playing.match) == {TELEOP}
    last, stop = COLLECT - 1, COLLECT + HOLD

    # The row of the end itself still applies the command queued one tick earlier.
    assert (playing.applied[COLLECT + 1 :, DRIVER] == (1.0, 0.0, 0.0)).all()
    assert (ended.applied[COLLECT + 1 :, DRIVER] == 0.0).all()
    assert playing.x[stop - 1, DRIVER] - playing.x[last, DRIVER] > 1.9
    assert ended.x[stop - 1, DRIVER] - ended.x[last, DRIVER] < 0.10
    assert np.ptp(ended.x[COLLECT + 40 :, DRIVER]) < 0.002

    assert [k for _, k in playing.events] == ["CAPTURE", "FIRED", "FOUL_G407"]
    assert playing.events[1][0] > COLLECT, "the ball has to leave after the row of the end"
    assert [k for _, k in ended.events] == ["CAPTURE"]
    assert (ended.balls[COLLECT:] == 1).all()
    assert (ended.ball_at[COLLECT:] == ended.ball_at[last]).all(), "the ball still moves"

    # Net of the 5.0 A idle load: roller 18.5, index 12, flywheel hold 4.7, arm on its stop 0.3.
    assert playing.amps[COLLECT] == pytest.approx(30.5, abs=0.2)
    assert ended.amps[COLLECT] == pytest.approx(-4.7, abs=0.1)
    # All that is left is the arm, held at MIDDLE with 9.8 A.
    assert ended.amps[stop - 20 :] == pytest.approx(4.8, abs=0.1)
    assert playing.intaking[COLLECT] > 50
    assert (ended.intaking[COLLECT:] == 0).all()

    # A free coast loses 0.197 of its speed a second: 2.2 s leave 65 percent.
    assert playing.power_rpm[stop - 1] == pytest.approx(2310.0, abs=5.0)
    assert ended.power_rpm[last] == pytest.approx(2310.0, abs=5.0)
    assert ended.power_rpm[stop - 1] == pytest.approx(0.65 * 2310.0, abs=20.0)
    assert (np.diff(ended.power_rpm[last:]) < 0.0).all()


def test_unclog_and_stow_do_nothing_for_a_human_robot_after_match_end(ended):
    playing = _play(1500, (_drive_and_intake(), COLLECT), (_unclog_and_stow(), UNCLOG))
    assert set(playing.match) == {TELEOP}
    assert [k for _, k in playing.events] == ["CAPTURE", "EXTAKE"]
    assert playing.balls[-1] == 0 and playing.arm[-1] > 0.15

    assert (ended.balls[-UNCLOG:] == 1).all()
    assert ended.arm[-UNCLOG:].max() < 0.1005, "the arm went above MIDDLE"
    assert ended.amps[-UNCLOG:] == pytest.approx(4.8, abs=0.1)


def test_match_end_leaves_the_queued_command_the_arm_the_shooter_wheels_and_scripted_robots_running(
    ended,
):
    # Design 4.3 stops all of these for a linked robot only.
    assert ended.applied[COLLECT, DRIVER].tolist() == [1.0, 0.0, 0.0]
    assert ended.arm[COLLECT] < 0.012 and ended.arm[-1] == pytest.approx(0.095, abs=0.005)
    assert ended.wheel_setpoint[-1] == pytest.approx(2463.0, abs=15.0)
    assert ended.wheel_rpm[-1] == pytest.approx(2463.0, abs=15.0)
    held = slice(COLLECT, COLLECT + HOLD)
    assert (ended.applied[held, SCRIPTED] == (1.0, 0.0, 0.0)).all()
    assert ended.x[held, SCRIPTED][-1] - ended.x[COLLECT, SCRIPTED] > 1.9
