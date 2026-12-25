from __future__ import annotations

import math

import mujoco
import numpy as np
import pytest

from pwrdrive.config.models import (
    Alliance,
    ChuteConfig,
    Config,
    FuelConfig,
    MatchConfig,
    MechanismConfig,
    RobotEntry,
)
from pwrdrive.core.fuel import FuelState
from pwrdrive.core.intake import PathState
from pwrdrive.core.match import MatchState
from pwrdrive.core.sim import Controls, Sim

pytestmark = [
    pytest.mark.filterwarnings("ignore:.*ALLIANCE ZONE"),
    pytest.mark.build("box"),
]

BLUE, RED = Alliance.BLUE, Alliance.RED
NEVER_JAMS = MechanismConfig(jam_intake_rate=0.0, jam_end_rate=0.0, jam_shover_rate=0.0)
BLUE_OUTPOST = (-0.4749, 0.6658)
RED_OUTPOST = (17.0159, 7.4032)
G = 9.81


def _sim(*robots, pool=20, queued=0, preload=0, **sections) -> Sim:
    entries = tuple(
        RobotEntry(name=f"r{i}", alliance=alliance, start_pose=pose)
        for i, (alliance, pose) in enumerate(robots)
    )
    fuel = {"pool_size": pool, "depot_count": 0, "chute_count": queued, "preload": preload}
    fuel |= sections.pop("fuel", {})
    sim = Sim(
        Config(
            seed=0,
            robots=entries,
            fuel=FuelConfig(**fuel),
            mechanism=NEVER_JAMS,
            **sections,
        )
    )
    sim.reset(0)
    return sim


def _roll_and_drop(**fuel):
    """32 balls dropped from 1 m, two rolled at 2 and 1 m/s on empty carpet, one left lying."""
    sim = _sim((BLUE, (2.0, 7.0, 0.0)), pool=35, fuel=fuel)

    def put(ball, pos, speed=0.0):
        sim.fuel._activate_ball(sim._data, ball, np.array(pos), np.array([speed, 0.0, 0.0]))

    # A ball falls 15.9 mm in the 4 ms step in which it lands, and where in that step it lands
    # decides the rebound (2 to 90 mm). The heights cover one such step evenly.
    for ball in range(32):
        height = 1.0 + 0.0159 * ball / 32
        put(ball, (6.4 + 0.4 * (ball % 8), 3.0 + 0.4 * (ball // 8), 0.075 + height))
    put(32, (6.0, 1.0, 0.0751), speed=2.0)
    put(33, (6.0, 1.6, 0.0751), speed=1.0)
    put(34, (10.0, 5.0, 0.0751))

    gap, fast, slow, speed, spin = [], [], [], [], []
    for _ in range(600):
        s = sim.step(Controls.zeros(1))
        gap.append(s.fuel_pos[:32, 2] - 0.075)
        fast.append(float(s.fuel_pos[32, 0]) - 6.0)
        slow.append(float(s.fuel_pos[33, 0]) - 6.0)
        speed.append(float(s.fuel_vel[32, 0]))
        spin.append(float(sim._data.qvel[sim.fuel.dof_slice(32)][4]))
    return sim, np.array(gap), np.array(fast), np.array(slow), np.array(speed), np.array(spin)


def _weight_on_the_carpet(sim: Sim, ball: int) -> float:
    total, force = 0.0, np.zeros(6)
    mujoco.mj_forward(sim.model, sim._data)
    for k in range(sim._data.ncon):
        con = sim._data.contact[k]
        names = {sim.model.geom(int(g)).name for g in (con.geom1, con.geom2)}
        if names == {"carpet", f"fuel{ball}_geom"}:
            mujoco.mj_contactForce(sim.model, sim._data, k, force)
            total += float(force[0])
    return total


def test_ball_bounce_coast_mass_radius_and_rolling_mode():
    sim, gap, fast, slow, speed, spin = _roll_and_drop()

    assert gap[0].min() > 0.99, "the balls were not dropped from 1 m"
    landed = (gap < 0.03).argmax(axis=0)
    assert set(landed) <= {22, 23, 24}, "1 m of free fall takes 0.45 s, 0.47 s with the drag"
    rebound = [float(gap[t:, ball].max()) for ball, t in enumerate(landed)]
    # Measured. 0.01 more or less restitution is 2 mm more or less.
    assert np.mean(rebound) == pytest.approx(0.0332, abs=0.002)
    assert np.abs(gap[-1]).max() < 0.001, "a dropped ball must come to rest"

    lying = sim.state().fuel_pos[34]
    assert float(lying[2]) == pytest.approx(0.075, abs=0.0005), "it lies on its 75 mm radius"
    assert _weight_on_the_carpet(sim, 34) / G == pytest.approx(0.215, abs=0.001)

    assert speed[99] > 0.5, "the ball was not rolling"
    assert speed[99] / spin[99] == pytest.approx(0.075, abs=0.0005), "it rolls, it does not slide"
    # 2 m/s times 0.215 kg over 0.12 N s/m is 3.58 m; after 12 s 3 cm of that are left.
    assert fast[-1] == pytest.approx(3.55, abs=0.05)
    assert slow[-1] / fast[-1] == pytest.approx(0.5, abs=0.02), "drag: half the speed, half as far"
    assert speed[299] > 0.1, "it still creeps after 6 s"

    _, _, fast, slow, speed, _ = _roll_and_drop(condim=6)
    assert fast[-1] == pytest.approx(3.12, abs=0.05)
    assert slow[-1] / fast[-1] == pytest.approx(0.25, abs=0.02), (
        "rolling resistance is a constant force: half the speed, a quarter as far"
    )
    assert abs(speed[299]) < 0.001, "it stands after 6 s"


def _feeds(sim: Sim, ticks: int, vx=lambda tick: 0.0) -> tuple[list[tuple], np.ndarray]:
    """(tick, end of the field, x, vx) of every ball a chute let out, and robot 0's track."""
    out, track = [], []
    c = Controls.zeros(sim.config.num_robots)
    before = sim.state().fuel_state.copy()
    for t in range(ticks):
        c.chassis[0] = [vx(t), 0.0, 0.0]
        s = sim.step(c)
        for b in np.flatnonzero(
            (before == FuelState.CHUTE_QUEUED) & (s.fuel_state == FuelState.IN_PLAY)
        ):
            x = float(s.fuel_pos[b, 0])
            out.append((t, "blue" if x < 8.27 else "red", x, float(s.fuel_vel[b, 0])))
        before = s.fuel_state.copy()
        track.append(s.robot_pose[0, :2].copy())
    return out, np.array(track)


def _at(outpost, dx, dy=0.0):
    return (outpost[0] + dx, outpost[1] + dy, 0.0)


def test_human_player_feed_interval_radius_alliance_and_off_switch():
    def when(*robots, ticks=120, **sections):
        fed, _ = _feeds(_sim(*robots, queued=4, **sections), ticks)
        return [(t, end) for t, end, *_ in fed]

    near_blue, near_red = _at(BLUE_OUTPOST, 2.5), _at(RED_OUTPOST, -2.5)

    fed, _ = _feeds(_sim((BLUE, near_blue), queued=4), 260)
    assert [t for t, *_ in fed] == [0, 50, 100, 150], "one ball a second until the chute is empty"
    assert all(0.1 < x < 0.3 and 0.5 < v < 1.5 for _, _, x, v in fed), "in at the blue outpost"
    assert when((RED, near_red)) == [(0, "red"), (50, "red"), (100, "red")]

    assert when((RED, near_blue)) == [], "a red robot at the blue outpost"
    assert when((BLUE, near_red)) == [], "a blue robot at the red outpost"
    assert when((RED, near_red), (BLUE, near_blue)) == [
        (t, end) for t in (0, 50, 100) for end in ("blue", "red")
    ], "the two ends feed independently"
    two = when((BLUE, near_blue), (BLUE, _at(BLUE_OUTPOST, 2.2, 1.2)))
    assert two == [(0, "blue"), (50, "blue"), (100, "blue")], "two robots, still one a second"

    assert when((BLUE, _at(BLUE_OUTPOST, 2.98))) == [(0, "blue"), (50, "blue"), (100, "blue")]
    assert when((BLUE, _at(BLUE_OUTPOST, 3.02))) == []
    assert when((BLUE, _at(BLUE_OUTPOST, 2.4, 2.4))) == [], "3.4 m away on the diagonal"

    assert when((BLUE, near_blue), chute=ChuteConfig(enabled=False)) == []


def test_human_player_stops_when_the_robot_leaves():
    sim = _sim((BLUE, _at(BLUE_OUTPOST, 3.6)), queued=8)
    fed, track = _feeds(sim, 260, vx=lambda t: -1.0 if t < 110 else 1.0)
    away = np.hypot(track[:, 0] - BLUE_OUTPOST[0], track[:, 1] - BLUE_OUTPOST[1])
    inside = np.flatnonzero(away <= 3.0)
    first, last = int(inside[0]), int(inside[-1])
    assert away.min() < 2.0 and away[-1] > 3.2 and first > 20 and last < 240
    ticks = [t for t, *_ in fed]
    assert ticks == list(range(first, last + 1, 50)), "fed from 3.0 m in until 3.0 m out"
    assert len(ticks) == 4 and ticks[-1] + 50 < 260, "a fifth ball was due while it was away"


def _launches(sim: Sim) -> list[int]:
    return [e.robot for e in sim.last_events if getattr(e, "kind", None) == "FIRED"]


def test_practice_mode_false_starts_the_match_at_reset():
    pose = (BLUE, (3.0, 2.0, 0.0))
    sim = _sim(pose, preload=3, match=MatchConfig(practice_mode=False))
    assert sim.match_running
    s = sim.step(Controls.zeros(1))
    started = [e.type.name for e in sim.last_events if hasattr(e, "type")]
    assert started.count("MATCH_START") == 1
    assert s.tick == 1 and s.match.running
    assert s.match.match_state == 1 and s.match.period == 0, "AUTO"
    assert s.match.elapsed == 0.0 and s.match.clock == 160.0

    launched = []
    for _ in range(150):
        s = sim.step(Controls.zeros(1))
        launched += _launches(sim)
    assert s.match.elapsed == pytest.approx(3.0, abs=1e-6)
    assert s.match.clock == pytest.approx(157.0, abs=1e-6)
    assert launched == [0, 0, 0], "the preloads go without a button"

    sim = _sim(pose, preload=3, match=MatchConfig(practice_mode=True))
    assert not sim.match_running
    for _ in range(151):
        s = sim.step(Controls.zeros(1))
        assert not sim.last_events
    assert not s.match.running and s.match.match_state == 0 and s.match.period == -1
    assert s.match.elapsed == 0.0 and int(s.robot_hopper[0]) == 3
    assert sim.fsm.state is MatchState.PRE_MATCH


STAGED, MOVING = [PathState.STAGED] * 3, [PathState.MOVING] * 3


def _press_before_the_match(robot: int | None, button: str = "intake_active"):
    """Both robots' preloads before and after one tick of a button, and who fired in 3 s."""
    sim = _sim((BLUE, (3.0, 2.0, 0.0)), (RED, (13.5, 6.0, math.pi)), preload=3, match=MatchConfig())
    for _ in range(60):
        s = sim.step(Controls.zeros(2))
    assert not s.match.running
    preloads = [[sim.intake.path_occupancy(i) for i in (0, 1)]]
    c = Controls.zeros(2)
    if robot is not None:
        getattr(c, button)[robot] = True
    sim.step(c)
    preloads.append([sim.intake.path_occupancy(i) for i in (0, 1)])
    fired = [0, 0]
    for _ in range(150):
        s = sim.step(Controls.zeros(2))
        for i in _launches(sim):
            fired[i] += 1
    assert not s.match.running
    return preloads, fired, s.robot_hopper.tolist()


@pytest.mark.old_intake
def test_prematch_intake_on_one_robot_unstages_every_robot_pinned():
    """SUSPECT in the ledger: robot 1's driver touches nothing and loses the AUTO volley."""
    for presser in (0, 1):
        preloads, fired, held = _press_before_the_match(presser)
        assert preloads == [[STAGED, STAGED], [MOVING, MOVING]], f"robot {presser} pressed"
        assert fired == [3, 3] and held == [0, 0]

    preloads, fired, held = _press_before_the_match(None)
    assert preloads == [[STAGED, STAGED]] * 2 and fired == [0, 0] and held == [3, 3]
    preloads, fired, held = _press_before_the_match(0, "shoot")
    assert preloads == [[STAGED, STAGED]] * 2 and fired == [0, 0] and held == [3, 3]
    preloads, fired, held = _press_before_the_match(0, "extake")
    assert preloads == [[STAGED, STAGED], [STAGED[:2], STAGED]]
    assert fired == [0, 0] and held == [2, 3]
