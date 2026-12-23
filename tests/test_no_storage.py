"""Our robot has no hopper: what it takes in goes through and is shot."""

from __future__ import annotations

import numpy as np
import pytest

from pwrdrive.config.models import (
    Config,
    FuelConfig,
    IntakeConfig,
    MatchConfig,
    MechanismConfig,
    OurIntakeConfig,
    RobotEntry,
    ShootingConfig,
)
from pwrdrive.core.fuel import FuelState
from pwrdrive.core.intake import PathState
from pwrdrive.core.sim import Controls, Sim

DT = 0.02
CLEAN = {"jam_intake_rate": 0.0, "jam_end_rate": 0.0, "jam_shover_rate": 0.0}


def rig(balls: int, manual: bool = True, stores: bool | None = None, **mechanism) -> Sim:
    """One robot in its own zone, facing away from the hub, with `balls` laid ahead of it."""
    sim = Sim(Config(
        fuel=FuelConfig(pool_size=balls, depot_count=0, chute_count=0, preload=0),
        match=MatchConfig(practice_mode=True),
        intake=IntakeConfig(capture_rate=1.0, jam_slow_extra=0.0),
        mechanism=MechanismConfig(**(CLEAN | mechanism)),
        shooting=ShootingConfig(manual_fire=manual),
        our_intake=OurIntakeConfig(enabled=False),
        robots=(RobotEntry(name="ours", control="idle", start_pose=(2.4, 4.0345, 0.0),
                           stores_balls=stores),),
    ))  # fmt: skip
    sim.reset(0)
    sim.start_match()
    return sim


def feed(sim: Sim, ball: int) -> None:
    """Lay a loose ball in the intake."""
    x, y, _, yaw = sim._robot_pose4()[0]
    q, d = sim.fuel.qpos_slice(ball), sim.fuel.dof_slice(ball)
    at = x + 0.62 * np.cos(yaw), y + 0.62 * np.sin(yaw), 0.075
    sim._data.qpos[q.start : q.start + 3] = at
    sim._data.qvel[d] = 0.0


def drive(sim: Sim, ticks: int, intake=True, shoot=True, balls=()) -> list[tuple[int, str]]:
    """Every capture and shot, with the tick it came at; `balls` are fed one after another."""
    c, out, left = Controls.zeros(1), [], list(balls)
    c.intake_active[0], c.shoot[0] = intake, shoot
    for t in range(ticks):
        loose = [b for b in left if sim.fuel.state[b] == FuelState.IN_PLAY]
        if loose:
            feed(sim, loose[0])
        left = loose
        sim.step(c)
        out += [(t, e.kind) for e in sim.last_events
                if getattr(e, "kind", "") in ("CAPTURE", "FIRED")]  # fmt: skip
    return out


def shots(events) -> list[int]:
    return [t for t, kind in events if kind == "FIRED"]


def test_the_path_holds_five_balls_by_its_length_and_by_the_measured_gap():
    c = Config()
    assert c.in_transit == 5
    assert c.mechanism.transit_time / 0.44 == pytest.approx(5.0)
    assert c.path_limit(0) == 5


def test_only_our_robot_is_without_storage():
    c = Config(robots=tuple(RobotEntry(name=f"r{i}") for i in range(3)))
    assert [c.stores_balls(i) for i in range(3)] == [False, True, True]
    assert [c.path_limit(i) for i in range(3)] == [5, 3, 3]
    old = Config(robots=(RobotEntry(name="r", stores_balls=True),))
    assert old.stores_balls(0) and old.path_limit(0) == 3


def test_a_steady_supply_flows_at_the_measured_shot_gap():
    sim = rig(16)
    gaps = np.diff(shots(drive(sim, 420, balls=range(16)))) * DT
    assert len(gaps) >= 8
    assert np.median(gaps[2:]) == pytest.approx(0.44, abs=0.03)


@pytest.mark.parametrize("released", ["intake", "shoot"])
def test_letting_go_of_either_control_takes_no_more_in_and_shoots_what_is_inside(released):
    sim = rig(8)
    drive(sim, 60, balls=range(8))
    inside = len(sim.fuel.hoppers[0])
    assert inside >= 2
    off = drive(sim, 200, **{released: False}, balls=[b for b in range(8)
                if sim.fuel.state[b] == FuelState.IN_PLAY])  # fmt: skip
    assert [kind for _, kind in off].count("CAPTURE") == 0
    assert len(shots(off)) == inside
    assert not sim.fuel.hoppers[0]


def test_a_robot_with_storage_still_waits_for_the_trigger():
    sim = rig(1, stores=True)
    drive(sim, 10, shoot=False, balls=[0])
    assert not shots(drive(sim, 200, shoot=False)) and sim.fuel.hoppers[0] == [0]
    assert len(shots(drive(sim, 10))) == 1


def _stop_and_start(rate: float) -> Sim:
    sim = rig(3, restart_clog_rate=rate)
    drive(sim, 60, balls=range(2))
    assert sim.fuel.hoppers[0]
    gate = sim._gate_controls

    def disabled(controls):
        out = gate(controls)
        sim._gate_mask[:] = True
        return out

    sim._gate_controls = disabled
    inside = [sim.intake.path_s(b) for b in sim.fuel.hoppers[0]]
    assert drive(sim, 100) == []
    assert [sim.intake.path_s(b) for b in sim.fuel.hoppers[0]] == inside
    del sim._gate_controls
    sim._gate_mask[:] = False
    drive(sim, 1, intake=False)
    return sim


def test_balls_left_by_a_forced_stop_stay_and_can_clog_the_next_start():
    stuck = _stop_and_start(1.0)
    assert stuck.intake.path_state(stuck.fuel.hoppers[0][0]) is PathState.JAMMED_END
    assert not shots(drive(stuck, 200))
    free = _stop_and_start(0.0)
    assert free.intake.jammed_count(0) == 0
    assert len(shots(drive(free, 200))) == 2


def test_a_preload_waiting_for_the_match_is_no_forced_stop():
    sim = Sim(Config(
        fuel=FuelConfig(pool_size=8, depot_count=0, chute_count=0, preload=3),
        match=MatchConfig(practice_mode=True),
        mechanism=MechanismConfig(**CLEAN, restart_clog_rate=1.0),
        robots=(RobotEntry(name="ours", control="idle", start_pose=(2.4, 4.0345, 0.0)),),
    ))  # fmt: skip
    sim.reset(0)
    for _ in range(20):
        sim.step(Controls.zeros(1))
    sim.start_match()
    sim.step(Controls.zeros(1))
    assert sim.intake.jammed_count(0) == 0
