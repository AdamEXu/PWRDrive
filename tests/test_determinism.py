"""Determinism contract (DESIGN §3.1): same seed + config + binaries -> bit-exact
state trajectories. Two Sims, 500 ticks of identical scripted controls, qpos/qvel
compared for bit equality (not tolerance)."""

from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
import pytest

from pwrdrive.config.models import (
    ChuteConfig,
    Config,
    FuelConfig,
    MatchConfig,
    MechanismConfig,
    RobotEntry,
    ShootingConfig,
)
from pwrdrive.core.fuel import FuelState
from pwrdrive.core.sim import Controls, Sim

TICKS = 500


def _scripted(t: int, n: int) -> Controls:
    """Deterministic, non-trivial control schedule exercising translate + rotate."""
    c = Controls.zeros(n)
    for i in range(n):
        c.chassis[i, 0] = 2.5 * np.sin(0.05 * t + i)
        c.chassis[i, 1] = 1.5 * np.cos(0.03 * t + i)
        c.chassis[i, 2] = 1.0 * np.sin(0.02 * t)
    return c


def test_bit_identical_resimulation():
    cfg = Config(
        seed=7,
        robots=(
            RobotEntry(name="a", start_pose=(6.0, 4.0, 0.0)),
            RobotEntry(name="b", start_pose=(10.0, 4.0, 3.14159)),
        ),
    )
    sims = [Sim(cfg), Sim(cfg)]
    for sim in sims:
        sim.reset(7)

    checkpoints: list[list[bytes]] = [[], []]
    for t in range(TICKS):
        for k, sim in enumerate(sims):
            sim.step(_scripted(t, cfg.num_robots))
            if t % 100 == 99:
                checkpoints[k].append(
                    sim._data.qpos.tobytes() + sim._data.qvel.tobytes()
                )

    # Bit-exact at every checkpoint, not just the end.
    assert checkpoints[0] == checkpoints[1]

    # And the final public State matches bit-for-bit.
    s0, s1 = sims[0].state(), sims[1].state()
    assert s0.robot_pose.tobytes() == s1.robot_pose.tobytes()
    assert s0.robot_quat.tobytes() == s1.robot_quat.tobytes()
    assert s0.robot_vel.tobytes() == s1.robot_vel.tobytes()
    assert s0.tick == s1.tick == TICKS


STREAMS = ("_rng", "_rng_match", "_rng_shooting", "_rng_chute", "_rng_domain")


def _next_draw(stream: np.random.Generator) -> float:
    return round(float(copy.deepcopy(stream).random()), 6)


@dataclass
class _Feeds:
    """What the two streams decided, read off the published State."""

    chute: list[tuple]  # (tick, ball, vx, vy) as each ball leaves the outpost chute
    hub: list[tuple]  # (tick, ball, exit y, vx, vy) as each scored ball leaves the hub base


def _feeds(*, shots=True, chute=True, spend: str | None = None) -> _Feeds:
    """330 ticks of a robot parked by its outpost: 3 preloads shot, 7 balls fed by the chute."""
    cfg = Config(
        seed=5,
        match=MatchConfig(practice_mode=False),
        fuel=FuelConfig(pool_size=20, depot_count=0, chute_count=8, preload=3),
        mechanism=MechanismConfig(jam_end_rate=0.0),
        shooting=ShootingConfig(enabled=shots),
        chute=ChuteConfig(enabled=chute),
        robots=(RobotEntry(name="b", alliance="blue", start_pose=(1.6, 2.2, 0.0)),),
        field_file=Config().field_file.with_name("rebuilt_2026.toml"),
    )
    sim = Sim(cfg)
    before = sim.reset(5).fuel_state.copy()
    if spend is not None:
        getattr(sim, spend).random(1000)
    out = _Feeds([], [])
    for t in range(330):
        s = sim.step(Controls.zeros(1))
        for b in np.flatnonzero(s.fuel_state == FuelState.IN_PLAY):
            vx, vy = (round(float(v), 4) for v in s.fuel_vel[b, :2])
            if before[b] == FuelState.CHUTE_QUEUED:
                out.chute.append((t, int(b), vx, vy))
            elif before[b] == FuelState.IN_FLIGHT:
                out.hub.append((t, int(b), round(float(s.fuel_pos[b, 1]), 2), vx, vy))
        before = s.fuel_state.copy()
    return out


@pytest.mark.old_intake
@pytest.mark.build("box")
def test_shooting_and_chute_streams_are_independent():
    sim = Sim(Config(seed=5, fuel=FuelConfig(pool_size=20, depot_count=0, chute_count=8)))
    sim.reset(5)
    streams = [getattr(sim, name) for name in STREAMS]
    assert len({id(s) for s in streams}) == 5
    assert len({id(s.bit_generator) for s in streams}) == 5
    assert len({str(s.bit_generator.state) for s in streams}) == 5
    # Values from a22e8e9 at seed 5: they pin which spawned child serves which purpose.
    assert {name: _next_draw(getattr(sim, name)) for name in STREAMS[1:]} == {
        "_rng_match": 0.403118,
        "_rng_shooting": 0.253154,
        "_rng_chute": 0.633729,
        "_rng_domain": 0.720196,
    }

    both = _feeds()
    assert both.chute == [
        (0, 1, 1.0777, 0.2819),
        (50, 2, 0.8626, 0.5851),
        (100, 3, 0.6265, 0.4267),
        (150, 4, 0.6582, 0.3609),
        (200, 5, 0.821, 0.5592),
        (250, 6, 0.8031, 0.3104),
        (300, 7, 0.5631, 0.478),
    ]
    assert both.hub == [
        (188, 17, 4.22, 0.8496, 0.1895),
        (211, 18, 3.85, 1.235, -0.033),
        (234, 19, 3.85, 1.0099, -0.0681),
    ]

    no_shots = _feeds(shots=False)
    assert no_shots.hub == []
    assert no_shots.chute == both.chute, "taking shots changed what the chute drew"
    no_chute = _feeds(chute=False)
    assert no_chute.chute == []
    assert no_chute.hub == both.hub, "feeding the chute changed what the hub exits drew"

    shooting_spent = _feeds(spend="_rng_shooting")
    assert shooting_spent.hub != both.hub
    assert shooting_spent.chute == both.chute, "the chute reads the shooting stream"
    chute_spent = _feeds(spend="_rng_chute")
    assert chute_spent.chute != both.chute
    assert chute_spent.hub == both.hub, "the hub exits read the chute stream"
