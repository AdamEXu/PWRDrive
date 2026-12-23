from __future__ import annotations

import math
from pathlib import Path

import mujoco
import numpy as np
import pytest

from pwrdrive.config.models import (
    Alliance,
    Config,
    FuelConfig,
    MechanismConfig,
    RobotEntry,
    RobotParams,
)
from pwrdrive.core.sim import (
    WRIST_CMD_BOTTOM,
    WRIST_CMD_MIDDLE,
    WRIST_CMD_TOP,
    Controls,
    Sim,
)

pytestmark = [
    pytest.mark.filterwarnings("ignore:.*ALLIANCE ZONE"),
    pytest.mark.build("box"),
]

NO_FUEL = FuelConfig(pool_size=0, depot_count=0, chute_count=0, preload=0)
ONE_BALL = FuelConfig(pool_size=1, depot_count=0, chute_count=0, preload=0)
OLD_FIELD = Path(Config().field_file).with_name("rebuilt_2026.toml")
UP = math.pi / 2
TICK = 0.02
BUMPER = 0.4572
ROLLER = 0.636


def _sim(*poses, fuel=NO_FUEL, field=None, **sections) -> Sim:
    robots = tuple(RobotEntry(name=f"r{i}", start_pose=p) for i, p in enumerate(poses))
    extra = {} if field is None else {"field_file": field}
    sim = Sim(Config(seed=0, fuel=fuel, robots=robots, **sections, **extra))
    sim.reset(0)
    return sim


def _old_field(robots) -> Config:
    return Config(seed=0, fuel=NO_FUEL, field_file=OLD_FIELD, robots=robots)


def _controls(*chassis, wrist=WRIST_CMD_BOTTOM) -> Controls:
    c = Controls.zeros(len(chassis))
    c.chassis[:] = chassis
    c.wrist_cmd[:] = wrist
    return c


def _touching(sim: Sim, robot: int = 0) -> set[tuple[str, str]]:
    data, model, body = sim._data, sim.model, sim._body_ids[robot]
    pairs = set()
    for k in range(data.ncon):
        a, b = int(data.contact.geom1[k]), int(data.contact.geom2[k])
        for own, other in ((a, b), (b, a)):
            if model.geom_bodyid[own] == body:
                pairs.add((model.geom(own).name, model.geom(other).name))
    return pairs


def _others(sim: Sim, robot: int = 0) -> set[str]:
    return {other for _, other in _touching(sim, robot)}


LAPS = {
    "+x": ((5.95, 4.03, 0.0), (1.0, 0.0)),
    "-x": ((10.59, 4.03, math.pi), (-1.0, 0.0)),
    "+y": ((8.27, 0.73, UP), (0.0, 1.0)),
    "-y": ((8.27, 7.33, -UP), (0.0, -1.0)),
}


def _lap(start, heading, **params) -> dict:
    """1.5 s of a command above the limit, then a release, straight ahead on clear carpet."""
    sim = _sim(start, robot_params=RobotParams(**params))
    heading = np.array(heading)
    speed, along, bus, amps, touched = [], [], [], [], set()
    for t in range(115):
        command = 5.0 if t < 75 else 0.0
        s = sim.step(_controls([*(command * heading), 0.0]))
        _, current, volts = sim.module_drive_state()
        speed.append(float(s.robot_vel[0, :2] @ heading))
        along.append(float(s.robot_pose[0, :2] @ heading))
        bus.append(float(volts[0]))
        amps.append(float(np.abs(current[0]).max()))
        touched |= _others(sim)
    assert touched == {"carpet"}, f"the lane is not clear: {touched}"
    return {k: np.array(v) for k, v in
            {"speed": speed, "along": along, "bus": bus, "amps": amps}.items()}  # fmt: skip


@pytest.fixture(scope="module")
def laps() -> dict[str, dict]:
    return {name: _lap(*lap) for name, lap in LAPS.items()}


def test_the_speed_limit_is_the_same_in_every_direction(laps):
    for name, lap in laps.items():
        assert lap["speed"][74] == pytest.approx(3.52, abs=0.03), f"top speed toward {name}"
    freed = _lap(*LAPS["-y"], max_vel=5.0)
    assert freed["speed"][74] > 3.65, "the motor, not the command limit, set the top speed"


@pytest.mark.parametrize("latency", [0, 1, 2])
@pytest.mark.parametrize("axis", [0, 1, 2])
def test_a_command_acts_after_the_configured_whole_ticks(axis, latency):
    params = {} if latency == 1 else {"command_latency_ticks": latency}
    sim = _sim((8.27, 4.03, 0.0), robot_params=RobotParams(**params))
    command = np.zeros(3)
    command[axis] = (3.0, 3.0, 7.0)[axis]
    wheels = []
    for _ in range(4):
        sim.step(_controls(command))
        wheels.append(float(np.abs(sim.module_state()[1]).max()))
    asked = (3.0, 3.0, 7.0 * 0.41309)[axis]
    assert wheels == pytest.approx([0.0] * latency + [asked] * (4 - latency), abs=1e-3)


def test_launch_has_the_speed_and_the_battery_draw_of_four_14_amp_modules(laps):
    for name, lap in laps.items():
        got = lap["speed"][[4, 9, 24]]
        assert got == pytest.approx([0.607, 1.139, 2.240], rel=0.02), f"launch toward {name}"
        drawn = (11.42 - lap["bus"][24]) / 0.050 / 4.0
        assert drawn == pytest.approx(14.0, abs=0.2), f"supply amps of a module toward {name}"


def test_a_release_at_full_speed_stops_in_the_same_length_along_both_field_axes(laps):
    for name, lap in laps.items():
        assert lap["speed"][74] > 3.4, f"never at speed toward {name}"
        stopped = 75 + int(np.argmax(np.abs(lap["speed"][75:]) < 0.05))
        assert (stopped - 74) * TICK == pytest.approx(0.48, abs=0.03), f"stop time toward {name}"
        length = lap["along"][-1] - lap["along"][74]
        assert length == pytest.approx(0.733, abs=0.025), f"stop length toward {name}"
        assert lap["amps"][78:85] == pytest.approx(70.0, abs=0.1), "the brakes are not at the limit"


@pytest.mark.parametrize("turn", [1.0, -1.0])
def test_a_released_spin_coasts_49_degrees(turn):
    sim = _sim((8.27, 4.03, 0.0))
    for _ in range(60):
        s = sim.step(_controls([0.0, 0.0, turn * 9.0]))
    assert turn * s.robot_vel[0, 5] == pytest.approx(7.65, abs=0.05), "not at the yaw limit"
    rate = [turn * float(sim.step(_controls([0.0, 0.0, 0.0])).robot_vel[0, 5]) for _ in range(30)]
    assert math.degrees(sum(rate) * TICK) == pytest.approx(48.8, abs=2.0)
    assert abs(rate[-1]) < 0.01


def test_braking_charges_the_battery_above_its_idle_voltage(laps):
    for name, lap in laps.items():
        assert lap["bus"][:75].max() < 11.43, "above idle before any braking"
        assert 14.2 < lap["bus"][75:].max() <= 14.6, f"braking from a run toward {name}"


def test_the_bus_covers_63_percent_of_a_load_step_in_40_ms():
    sim = _sim((8.27, 4.03, 0.0))
    for _ in range(10):
        sim.step(_controls([0.0, 0.0, 0.0]))
    volts = [float(sim.power_state()[2][0])]
    assert volts[0] == pytest.approx(11.42, abs=0.01)
    c = _controls([0.0, 0.0, 0.0])
    c.intake_active[0] = True
    for _ in range(6):
        sim.step(c)
        assert float(sim.power_state()[0][0]) == pytest.approx(61.0, abs=0.3), "not one step"
        volts.append(float(sim.power_state()[2][0]))
    drop = (volts[0] - np.array(volts)) / (61.0 * 0.050)
    assert drop[2] == pytest.approx(0.63, abs=0.04)
    assert drop[6] > 0.93


def _raise_the_arm(**battery) -> tuple[Sim, list[bool]]:
    """The rising arm is a steady load of 19.7 A on a robot that stands still."""
    sim = _sim((8.27, 4.03, 0.0), robot_params=RobotParams(**battery))
    out = []
    for _ in range(45):
        sim.step(_controls([0.0, 0.0, 0.0], wrist=WRIST_CMD_MIDDLE))
        out.append(bool(sim.power_state()[3][0]))
    assert float(sim._wrist.u[0]) > 0.02, "the arm did not rise"
    return sim, out


@pytest.mark.parametrize(("settles_at", "trips"), [(6.80, False), (6.70, True)])
def test_the_brownout_trips_at_6_75_volts(settles_at, trips):
    # The model refuses a pack this weak at the shipped 40 ms: its bus would oscillate.
    weak = {"battery_r_pack": (11.42 - settles_at) / 19.7, "battery_tau": 0.1}
    sim, out = _raise_the_arm(**weak)
    assert (int(sim.brownout_count()[0]) > 0) is trips and any(out) is trips
    if not trips:
        assert float(sim.power_state()[2][0]) == pytest.approx(settles_at, abs=0.03)


@pytest.mark.parametrize(("idle_volts", "returns"), [(7.4, False), (7.6, True)])
def test_a_browned_out_robot_comes_back_above_7_5_volts_only(idle_volts, returns):
    sim, out = _raise_the_arm(battery_v_oc=idle_volts)
    assert int(sim.brownout_count()[0]) >= 1, "the arm did not brown the robot out"
    assert (False in out[out.index(True) :]) is returns


def test_wrist_and_roller_draw_their_amps_in_the_running_sim():
    sim = _sim((2.0, 4.03, 0.0), fuel=ONE_BALL)

    def draw(ticks, wrist, *, intake=False, extake=False):
        c = _controls([0.0, 0.0, 0.0], wrist=wrist)
        c.intake_active[0], c.extake[0] = intake, extake
        out = []
        for _ in range(ticks):
            sim.step(c)
            out.append(float(sim.power_state()[0][0]))
        return np.array(out)

    rest = draw(10, WRIST_CMD_BOTTOM)
    assert rest == pytest.approx(0.0, abs=0.2), "the idle robot is the reference"
    for direction in ({"intake": True}, {"extake": True}):
        roller = draw(20, WRIST_CMD_BOTTOM, **direction)
        assert roller[:7] == pytest.approx(61.0, abs=0.3), f"inrush, {direction}"
        assert roller[8:] == pytest.approx(18.5, abs=0.3), f"running, {direction}"
        assert draw(5, WRIST_CMD_BOTTOM) == pytest.approx(0.0, abs=0.2)
    # The idle reference holds the 0.3 A of the arm on its stop, so 20 A shows as 19.7 A.
    rising = draw(50, WRIST_CMD_MIDDLE)
    assert float(sim._wrist.u[0]) > 0.05, "the arm did not rise"
    assert rising[3:] == pytest.approx(19.7, abs=0.05)
    assert draw(60, WRIST_CMD_MIDDLE)[-1] == pytest.approx(9.5, abs=0.1), "holding at MIDDLE"


def test_the_climber_draws_2_2_amps_from_the_start_of_endgame():
    entry = RobotEntry(name="r0", start_pose=(2.0, 4.03, 0.0), auton="idle")
    sim = Sim(Config(seed=0, fuel=NO_FUEL, robots=(entry,)))
    sim.reset(0)
    sim.start_match()
    sim._match_start_tick -= 6400  # 128 s in: two seconds before ENDGAME
    clock, draw = [], []
    for _ in range(150):
        s = sim.step(_controls([0.0, 0.0, 0.0]))
        clock.append(s.match.clock)
        draw.append(float(sim.power_state()[0][0]))
    clock, draw = np.array(clock), np.array(draw)
    assert clock[0] > 31.0 and clock[-1] < 29.5, "the match did not run into ENDGAME"
    assert draw[clock > 30.05] == pytest.approx(0.0, abs=0.05)
    assert draw[clock < 29.95] == pytest.approx(2.2, abs=0.05)


def _strip_field(folder: Path, name: str) -> Path:
    text = OLD_FIELD.read_text()
    text += f"""
[[towers]]
name = "{name}"
kind = "box"
alliance = "blue"
center = [8.27, 4.03]
half = [1.6, 0.15, 0.05]
"""
    path = folder / f"{name}.toml"
    path.write_text(text)
    return path


@pytest.mark.parametrize(("name", "mu"), [("plate_strip", 0.35), ("bump_strip", 0.15)])
def test_a_robot_sliding_on_its_frame_brakes_with_the_drag_of_what_it_lies_on(tmp_path, name, mu):
    sim = _sim((8.27, 6.0, 0.0), field=_strip_field(tmp_path, name))
    for _ in range(100):
        sim.step(_controls([0.0, 0.0, 0.0], wrist=WRIST_CMD_MIDDLE))
    q, v = sim._qpos_adr[0], sim._qvel_adr[0]
    # The strip is 0.1 m high and fits between the wheels: they hang 0.04 m above the carpet.
    sim._data.qpos[q : q + 3] = (7.2, 4.03, 0.25 + 0.04)
    for _ in range(25):
        sim.step(_controls([0.0, 0.0, 0.0], wrist=WRIST_CMD_MIDDLE))
    sim._data.qvel[v] = 1.5
    speed = []
    for _ in range(12):
        s = sim.step(_controls([0.0, 0.0, 0.0], wrist=WRIST_CMD_MIDDLE))
        assert _others(sim) == {name}, "the robot is not lying on the strip alone"
        assert float(sim._drivetrain.frame_load_share()[0]) == 1.0
        speed.append(float(s.robot_vel[0, 0]))
    braking = -np.polyfit(np.arange(11) * TICK, speed[1:], 1)[0]
    assert braking == pytest.approx(mu * 9.81, rel=0.05)


def test_a_pushed_idle_robot_creeps_at_0_41_metres_per_second():
    sim = _sim((8.27, 2.0, UP), (8.27, 3.3, UP))
    still = [0.0, 0.0, 0.0]
    for _ in range(150):
        sim.step(_controls(still, still, wrist=WRIST_CMD_TOP))
    gaps = []
    y0 = float(sim.state().robot_pose[1, 1])
    for _ in range(150):
        s = sim.step(_controls([0.0, 3.5, 0.0], still, wrist=WRIST_CMD_TOP))
        gaps.append(float(s.robot_pose[1, 1] - s.robot_pose[0, 1]))
    assert ("robot1_box", "robot0_box") in _touching(sim, 1), "bumper to bumper is the scene"
    assert float(s.robot_vel[1, 1]) == pytest.approx(0.407, abs=0.03)
    assert float(s.robot_pose[1, 1]) - y0 == pytest.approx(1.15, abs=0.07)
    # 0.9144 m is two half bumpers. The first knock may go 1 cm deep, a steady push nothing.
    assert min(gaps) > 0.900
    assert min(gaps[40:]) > 0.912


def test_each_robot_is_driven_with_its_own_measured_speed():
    sim = _sim((6.8, 1.0, UP), (8.27, 4.03, UP), (9.74, 7.0, UP))
    up, still, down = [0.0, 3.5, 0.0], [0.0, 0.0, 0.0], [0.0, -3.5, 0.0]
    start = sim.state().robot_pose.copy()
    for _ in range(60):
        s = sim.step(_controls(up, still, down, wrist=WRIST_CMD_TOP))
    assert s.robot_vel[0, 1] > 3.0, "the first robot has to be at speed"
    moved = s.robot_pose - start
    assert np.abs(moved[1]).max() < 0.001
    assert moved[2, 1] == pytest.approx(-moved[0, 1], abs=0.01)
    assert s.robot_vel[2, 1] == pytest.approx(-s.robot_vel[0, 1], abs=0.01)


def test_a_ball_pinched_on_a_wall_gives_way_and_does_not_hold_the_robot_off():
    sim = _sim((1.5, 6.9, 0.0), fuel=ONE_BALL)
    sim.fuel._activate_ball(sim._data, 0, np.array([0.05 + 0.076, 6.9, 0.075]), np.zeros(3))
    for _ in range(150):
        s = sim.step(_controls([-1.0, 0.0, 0.0], wrist=WRIST_CMD_TOP))
        if "fuel0_geom" in _others(sim):
            break
    first = float(s.robot_pose[0, 0]) - BUMPER - 0.05
    assert first == pytest.approx(0.15, abs=0.03), "the bumper did not meet the ball at the wall"
    lift = 0.0
    for _ in range(150):
        s = sim.step(_controls([-3.5, 0.0, 0.0], wrist=WRIST_CMD_TOP))
        lift = max(lift, float(s.robot_z[0]) - 0.25)
    ball = sim.fuel.positions(sim._data)[0]
    assert abs(ball[1] - 6.9) < 0.05 and ball[0] < 0.3, f"the ball left the pinch: {ball}"
    assert float(s.robot_pose[0, 0]) - BUMPER - 0.05 < 0.01
    assert lift < 0.01


def test_the_intake_capsule_moves_with_the_arm_not_with_the_command():
    sim = _sim((8.27, 4.03, 0.0))
    gid = sim.model.geom("robot0_intake").id
    path = []
    for wrist, ticks in ((WRIST_CMD_TOP, 150), (WRIST_CMD_BOTTOM, 100)):
        for _ in range(ticks):
            sim.step(_controls([0.0, 0.0, 0.0], wrist=wrist))
            path.append(sim.model.geom_pos[gid].copy())
    path = np.array(path)
    assert path[0] == pytest.approx([0.507, 0.001, -0.132], abs=0.003), "BOTTOM"
    assert path[50] == pytest.approx([0.475, 0.001, 0.110], abs=0.02), "on the way up"
    assert path[149] == pytest.approx([0.184, 0.001, 0.236], abs=0.005), "TOP"
    assert path[-1] == pytest.approx([0.509, 0.001, -0.125], abs=0.003), "BOTTOM again"
    # 0.845 rot/s, the fastest the arm goes, times the 0.287 m from hinge to roller is 30 mm a tick.
    assert np.linalg.norm(np.diff(path, axis=0), axis=1).max() < 0.031


def test_a_trench_leg_stops_the_roller_before_the_bumper():
    sim = _sim((4.6256, 0.56, UP))
    for _ in range(80):
        s = sim.step(_controls([0.0, 1.0, 0.0]))
    assert ("robot0_intake", "trench_blue_low_leg_hi") in _touching(sim)
    assert float(s.robot_vel[0, 1]) == pytest.approx(0.0, abs=0.01)
    assert 1.2774 - float(s.robot_pose[0, 1]) == pytest.approx(ROLLER, abs=0.015)


@pytest.mark.parametrize(
    ("wrist", "reach", "part"),
    [(WRIST_CMD_BOTTOM, ROLLER, "robot0_intake"), (WRIST_CMD_TOP, BUMPER, "robot0_box")],
)
def test_the_roller_meets_another_robot_before_the_bumper_does(wrist, reach, part):
    sim = _sim((8.27, 2.0, UP), (8.27, 3.8, 0.0))
    still = [0.0, 0.0, 0.0]
    poses = [wrist, WRIST_CMD_TOP]
    for _ in range(150):
        sim.step(_controls(still, still, wrist=poses))
    met = None
    for _ in range(100):
        s = sim.step(_controls([0.0, 1.0, 0.0], still, wrist=poses))
        met = met or next((p for p in _touching(sim) if p[1] == "robot1_box"), None)
    assert met == (part, "robot1_box")
    gap = float(s.robot_pose[1, 1] - s.robot_pose[0, 1])
    assert gap == pytest.approx(reach + BUMPER, abs=0.03)


def _ram_the_wall(sim: Sim, speed: float) -> tuple[float, float]:
    """(closing speed, damage) of one hit on the red wall, leaned on until it is fully counted."""
    before = float(sim.state().robot_intake_damage[0])
    hits = int(sim.state().robot_intake_impacts[0])
    closing = 0.0
    for _ in range(300):
        last = float(sim.state().robot_vel[0, 0])
        s = sim.step(_controls([speed, 0.0, 0.0]))
        if int(s.robot_intake_impacts[0]) > hits:
            closing = last
            break
    assert closing > 0.0, "the intake never hit the wall"
    for _ in range(50):
        s = sim.step(_controls([speed, 0.0, 0.0]))
    return closing, float(s.robot_intake_damage[0]) - before


@pytest.mark.old_intake
def test_damage_of_a_hit_grows_with_the_square_of_the_speed_above_1_2():
    for speed, damage in ((1.5, 0.030), (2.1, 0.258), (2.9, 0.912)):
        closing, got = _ram_the_wall(_sim((13.2, 6.0, 0.0)), speed)
        assert closing == pytest.approx(speed, abs=0.03)
        assert got == pytest.approx(damage, abs=0.012), f"a {closing:.2f} m/s hit"


@pytest.mark.old_intake
def test_the_intake_is_destroyed_at_1_0_and_not_before():
    sim = _sim((13.2, 6.0, 0.0))
    _ram_the_wall(sim, 2.9)
    s = sim.state()
    assert 0.88 < float(s.robot_intake_damage[0]) < 1.0
    assert not s.robot_intake_destroyed[0], "written off early"
    for _ in range(70):
        sim.step(_controls([-2.0, 0.0, 0.0]))
    _ram_the_wall(sim, 2.1)
    s = sim.state()
    assert float(s.robot_intake_damage[0]) > 1.0 and s.robot_intake_destroyed[0]


@pytest.mark.parametrize("destroyed", [False, True])
def test_a_destroyed_intake_still_picks_up_a_ball(destroyed):
    calm = MechanismConfig(jam_intake_rate=0.0, jam_end_rate=0.0, jam_shover_rate=0.0)
    sim = _sim((13.2, 6.0, 0.0), fuel=ONE_BALL, mechanism=calm)
    if destroyed:
        _ram_the_wall(sim, 3.4)
    assert bool(sim.state().robot_intake_destroyed[0]) is destroyed
    x, y = (float(v) for v in sim.state().robot_pose[0, :2])
    if destroyed:
        while x > 14.0:
            x = float(sim.step(_controls([-2.0, 0.0, 0.0])).robot_pose[0, 0])
        for _ in range(40):
            s = sim.step(_controls([0.0, 0.0, 0.0]))
        x, y = (float(v) for v in s.robot_pose[0, :2])
    sim.fuel._activate_ball(sim._data, 0, np.array([x + 1.0, y, 0.075]), np.zeros(3))
    c = _controls([0.8, 0.0, 0.0])
    c.intake_active[0] = True
    carried = [int(sim.step(c).robot_hopper[0]) for _ in range(90)]
    assert max(carried) == 1, "the ball was not picked up"


def test_a_hit_counts_the_speed_of_the_robot_that_comes_in():
    sim = _sim((8.27, 3.0, UP), (8.27, 7.0, 0.0))
    still = [0.0, 0.0, 0.0]
    poses = [WRIST_CMD_BOTTOM, WRIST_CMD_TOP]
    for _ in range(150):
        sim.step(_controls(still, still, wrist=poses))
    impulse = None
    for _ in range(120):
        before = sim.state().robot_vel[:, 1].copy()
        s = sim.step(_controls(still, [0.0, -2.4, 0.0], wrist=poses))
        hit = [e for e in sim.last_events if getattr(e, "kind", None) == "INTAKE_IMPACT"]
        if hit and impulse is None:
            impulse = hit[0].data
            assert before == pytest.approx([0.0, -2.41], abs=0.03), "the victim must stand still"
    assert impulse is not None, "a 2.4 m/s hit on a standing intake was not noticed"
    assert impulse[:2] == (0, 1)
    assert impulse[2] == pytest.approx(57 * 2.41, abs=3)
    assert float(s.robot_intake_damage[0]) > 0.3


def test_one_long_drag_on_the_ramp_is_one_strike_of_a_sixth():
    sim = _sim((3.1, 2.71, 0.0))
    ramp = sim.model.geom("bump_blue_low_ramp_lo").id
    held, damage, before, drag = 0, 0.0, 0.0, None
    for _ in range(400):
        s = sim.step(_controls([0.3, 0.0, 0.0]))
        touched = _others(sim)
        if "bump_blue_low_crest" in touched:
            break
        now = sim._impact_episodes.get((0, ramp))
        if now is not drag:
            # The roller hops once as it gets over the lip at the toe: a strike of its own.
            drag, held, before = now, 0, damage
        held += "bump_blue_low_ramp_lo" in touched
        damage = float(s.robot_intake_damage[0])
    assert held > 50 and drag.j > 4 * 60.0, "the drag was not long"
    assert damage - before == pytest.approx(1 / 6, abs=0.002)
    assert before < 1 / 6


def _approach_the_trench(yaw, raise_ticks, wrist=WRIST_CMD_TOP, y=0.6387, speed=3.0):
    sim = _sim((2.8, y, yaw), field=OLD_FIELD)
    for _ in range(raise_ticks):
        sim.step(_controls([0.0, 0.0, 0.0], wrist=wrist))
    for _ in range(160):
        before = sim.state()
        s = sim.step(_controls([speed, 0.0, 0.0], wrist=wrist))
        strike = [e for e in sim.last_events if getattr(e, "kind", None) == "TRENCH_STRIKE"]
        if strike:
            return before, s, strike[0].data[2] / 1000.0
    return before, s, None


def test_a_trench_strike_leaves_the_robot_standing_where_it_was():
    before, after, _ = _approach_the_trench(0.0, 160)
    assert float(before.robot_vel[0, 0]) > 2.3, "the robot was not at speed"
    assert after.robot_pose[0] == pytest.approx(before.robot_pose[0], abs=1e-9)
    assert after.robot_vel[0] == pytest.approx(np.zeros(6), abs=1e-9)
    assert after.robot_intake_destroyed[0]


def test_an_arm_on_its_way_up_strikes_the_trench_from_0_175():
    _, after, u = _approach_the_trench(0.0, 60, wrist=WRIST_CMD_MIDDLE)
    assert u is None and float(after.robot_pose[0, 0]) > 5.3, "MIDDLE must pass"
    assert float(after.robot_intake_damage[0]) == 0.0
    # With 20 ticks the robot is already under the slab when the arm comes to 0.175.
    for raise_ticks, height, tol in ((20, 0.177, 0.003), (35, 0.184, 0.01), (50, 0.255, 0.01)):
        _, after, u = _approach_the_trench(0.0, raise_ticks)
        assert u == pytest.approx(height, abs=tol), f"raised for {raise_ticks} ticks"
        assert after.robot_intake_destroyed[0]


def test_a_sideways_robot_strikes_with_the_end_of_its_roller():
    _, after, u = _approach_the_trench(-UP, 160, y=0.8, speed=1.5)
    assert u is not None and after.robot_intake_destroyed[0]
    assert abs(float(after.robot_pose[0, 2]) + UP) < 0.02, "the robot turned"
    # The slab starts at x = 4.029 and the roller reaches 0.337 m to each side.
    assert 4.029 - float(after.robot_pose[0, 0]) == pytest.approx(0.337, abs=0.06)


# Middles of the CAD's ramp plates, which reach 0.928 m to each side.
BUMPS = {
    "bump_blue_low": (4.6256, 2.5123),
    "bump_blue_high": (4.6256, 5.5567),
    "bump_red_low": (11.9154, 2.5123),
    "bump_red_high": (11.9154, 5.5567),
}


@pytest.mark.parametrize("name", BUMPS)
def test_the_bump_is_two_15_degree_ramps_to_0_165_from_a_15_mm_lip(name):
    cx, cy = BUMPS[name]
    sim = _sim((8.27, 4.03, 0.0))
    hit = np.zeros(1, dtype=np.int32)

    def height(x, y):
        start, down = np.array([x, y, 1.0]), np.array([0.0, 0.0, -1.0])
        return 1.0 - mujoco.mj_ray(sim.model, sim._data, start, down, None, 1, -1, hit)

    for y in (cy - 0.91, cy, cy + 0.91):
        for side in (-1.0, 1.0):
            assert height(cx + side * 0.003, y) == pytest.approx(0.1654, abs=5e-4), "crest"
            assert height(cx + side * 0.563, y) == pytest.approx(0.0157, abs=5e-4), "lip"
            assert height(cx + side * 0.565, y) == pytest.approx(0.0, abs=5e-4), "past the toe"
            slope = [height(cx + side * d, y) for d in np.arange(0.01, 0.561, 0.05)]
            ideal = [0.1654 - math.tan(math.radians(15.0)) * (d - 0.0041)
                     for d in np.arange(0.01, 0.561, 0.05)]  # fmt: skip
            assert slope == pytest.approx(ideal, abs=1e-3), f"ramp at side {side:+.0f}, y={y:.2f}"


def test_a_2_m_s_crossing_leans_16_degrees_and_rises_0_11_m():
    sim = _sim((2.9, 2.71, 0.0))
    nose_up, height, crossed = 0.0, 0.0, False
    for _ in range(200):
        s = sim.step(_controls([2.0, 0.0, 0.0], wrist=WRIST_CMD_MIDDLE))
        w, x, y, z = s.robot_quat[0]
        nose_up = max(nose_up, math.degrees(math.asin(2.0 * (x * z - w * y))))
        height = max(height, float(s.robot_z[0]) - 0.25)
        crossed = crossed or float(s.robot_pose[0, 0]) > 5.9
    assert crossed, "the robot did not cross"
    assert nose_up == pytest.approx(16.3, abs=1.0)
    assert height == pytest.approx(0.109, abs=0.01)


TRENCHES = {
    "trench_blue_low": (4.6256, 0.0500, 1.2774),
    "trench_blue_high": (4.6256, 6.8056, 8.0190),
    "trench_red_low": (11.9154, 0.0500, 1.2774),
    "trench_red_high": (11.9154, 6.8056, 8.0190),
}


@pytest.mark.parametrize("name", TRENCHES)
def test_the_trench_opening_is_as_wide_as_the_cad_and_covered_all_the_way(name):
    x, low, high = TRENCHES[name]
    sim = _sim((x, (low + high) / 2, 0.0), field=OLD_FIELD)
    for push, stop in ((1.0, high - BUMPER), (-1.0, low + BUMPER)):
        for _ in range(60):
            s = sim.step(_controls([0.0, push, 0.0]))
        assert abs(float(s.robot_vel[0, 1])) < 0.02 and len(_others(sim)) > 1, "not at a side"
        assert float(s.robot_pose[0, 1]) == pytest.approx(stop, abs=0.01), f"side {push:+.0f}"
    hit = np.zeros(1, dtype=np.int32)
    for y in np.linspace(low + 0.02, high - 0.02, 9):
        for dx in (-0.57, 0.0, 0.57):
            up = mujoco.mj_ray(sim.model, sim._data, np.array([x + dx, y, 0.52]),
                               np.array([0.0, 0.0, 1.0]), None, 1, -1, hit)  # fmt: skip
            above = sim.model.geom(int(hit[0])).name if up >= 0.0 else "nothing"
            assert above == f"{name}_ceiling", f"y={y:.2f}"
            assert 0.52 + up == pytest.approx(0.5652, abs=1e-4)


DEPOTS = {"blue": (0.3429, 5.9649, -1.0), "red": (16.1981, 2.1041, 1.0)}


def test_every_robot_drives_over_the_curb_of_both_depots_as_over_carpet():
    for order in (("blue", "red"), ("red", "blue")):
        poses, commands = [], []
        for side in order:
            x, y, way = DEPOTS[side]
            poses.append((x - way * 1.6, y, 0.0 if way > 0 else math.pi))
            commands.append([way * 1.0, 0.0, 0.0])
        sim = _sim(*poses, field=OLD_FIELD)
        still = [[0.0, 0.0, 0.0]] * 2
        for _ in range(150):
            sim.step(_controls(*still, wrist=WRIST_CMD_TOP))
        heights = ([], [])
        for _ in range(110):
            s = sim.step(_controls(*commands, wrist=WRIST_CMD_TOP))
            for robot, side in enumerate(order):
                if f"alliance_wall_{side}" not in _others(sim, robot):
                    heights[robot].append(float(s.robot_z[robot]))
        for robot, side in enumerate(order):
            # Wheels that meet the 25 mm curb move the robot 14 mm up and down.
            assert len(heights[robot]) > 60 and np.ptp(heights[robot]) < 0.0015, f"robot {robot}"
            x, _, way = DEPOTS[side]
            face = way * (float(s.robot_pose[robot, 0]) - x) + BUMPER
            assert face == pytest.approx(0.343 - 0.05, abs=0.02), f"robot {robot}, {side} depot"


@pytest.mark.parametrize("side", DEPOTS)
def test_the_curb_holds_a_slow_ball_on_all_open_sides(side):
    x, y, way = DEPOTS[side]
    for heading, reach in (((-way, 0), 0.343), ((0, 1), 0.533), ((0, -1), 0.533)):
        for speed, held in ((0.5, True), (1.5, False)):
            sim = _sim((8.27, 4.03, 0.0), fuel=ONE_BALL, field=OLD_FIELD)
            out = np.array([*heading, 0.0], dtype=float)
            start = np.array([x, y, 0.075]) + out * (reach - 0.2)
            sim.fuel._activate_ball(sim._data, 0, start, speed * out)
            far = 0.0
            for _ in range(75):
                sim.step(_controls([0.0, 0.0, 0.0]))
                ball = sim.fuel.positions(sim._data)[0]
                far = max(far, float((ball - np.array([x, y, 0.0])) @ out))
            assert far > reach - 0.1, "the ball never came to the curb"
            assert (far < reach + 0.01) is held, f"{side} {heading} {speed} m/s: {far:.3f}"


def test_the_field_file_is_the_only_source_of_the_field(tmp_path):
    text = OLD_FIELD.read_text()
    for old, new in (
        ("length = 16.5410 ", "length = 17.5410 "),
        ("width = 8.0690 ", "width = 9.0690 "),
        ("wall_height = 0.508 ", "wall_height = 0.608 "),
        ("carpet_friction = [1.0,", "carpet_friction = [0.7,"),
        ("center = [15.9990, 4.3234]", "center = [15.7990, 4.4234]"),
    ):
        assert text.count(old) == 1, old
        text = text.replace(old, new)
    moved = tmp_path / "moved.toml"
    moved.write_text(text)
    red = tuple(RobotEntry(name=f"r{i}", alliance=Alliance.RED) for i in range(2))
    sim = Sim(Config(seed=0, fuel=NO_FUEL, robots=red, field_file=moved))
    s = sim.reset(0)
    model = sim.model
    carpet = model.geom("carpet")
    assert carpet.pos[:2] == pytest.approx([17.5410 / 2, 9.0690 / 2], abs=1e-3)
    assert carpet.size[:2] == pytest.approx([17.5410 / 2 + 1, 9.0690 / 2 + 1], abs=1e-3)
    assert carpet.friction[0] == pytest.approx(0.7)
    assert model.geom("guardrail_low_y").size[2] * 2 == pytest.approx(0.608)
    assert model.geom("tower_red").pos[:2] == pytest.approx([15.7990, 4.4234])
    assert s.robot_pose[:, 0] == pytest.approx(17.5410 - 2.4, abs=1e-3)
    assert s.robot_pose[:, 1].mean() == pytest.approx(9.0690 / 2, abs=1e-3)


@pytest.mark.parametrize("alliance", ["blue", "red"])
def test_a_lone_robot_faces_the_open_gap_beside_the_hub(alliance):
    entry = RobotEntry(name="r0", alliance=Alliance(alliance))
    sim = Sim(_old_field((entry,)))
    s = sim.reset(0)
    way = 1.0 if alliance == "blue" else -1.0
    x = 2.4 if alliance == "blue" else 14.141
    assert s.robot_pose[0, :2] == pytest.approx([x, 5.5585], abs=0.002)
    assert math.cos(float(s.robot_pose[0, 2])) == pytest.approx(way, abs=1e-6)
    for _ in range(100):
        s = sim.step(_controls([way * 3.0, 0.0, 0.0], wrist=WRIST_CMD_MIDDLE))
    assert way * (float(s.robot_pose[0, 0]) - x) > 3.0, "the way ahead is blocked"


def test_two_alliances_line_up_on_their_start_lines():
    placed = (3.0, 1.0, 0.5)
    robots = [RobotEntry(name=f"b{i}", alliance=Alliance.BLUE) for i in range(3)]
    robots += [RobotEntry(name=f"r{i}", alliance=Alliance.RED) for i in range(2)]
    robots.insert(1, RobotEntry(name="set", alliance=Alliance.BLUE, start_pose=placed))
    s = Sim(_old_field(tuple(robots[:1] + robots[2:]))).reset(0)
    blue, red = s.robot_pose[:3], s.robot_pose[3:]
    assert blue[:, :2] == pytest.approx(
        np.array([[2.4, 1.3], [2.4, 4.0345], [2.4, 6.769]]), abs=0.002)  # fmt: skip
    assert red[:, :2] == pytest.approx(
        np.array([[14.141, 2.6673], [14.141, 5.4018]]), abs=0.002)  # fmt: skip
    assert np.cos(blue[:, 2]) == pytest.approx(1.0) and np.cos(red[:, 2]) == pytest.approx(-1.0)

    s = Sim(_old_field((robots[1], robots[0], robots[2]))).reset(0)
    assert s.robot_pose[0] == pytest.approx(placed, abs=0.002)
    assert s.robot_pose[1:, 1] == pytest.approx([2.6673, 5.4018], abs=0.002)


def test_the_built_model_runs_the_pinned_solver():
    sim = _sim((8.27, 4.03, 0.0))
    opt = sim.model.opt
    got = {
        "solver": mujoco.mjtSolver(opt.solver).name,
        "iterations": int(opt.iterations),
        "timestep": float(opt.timestep),
        "integrator": mujoco.mjtIntegrator(opt.integrator).name,
        "cone": mujoco.mjtCone(opt.cone).name,
        "jacobian": mujoco.mjtJacobian(opt.jacobian).name,
        "warmstart": not opt.disableflags & mujoco.mjtDisableBit.mjDSBL_WARMSTART,
    }
    assert got == {
        "solver": "mjSOL_NEWTON",
        "iterations": 20,
        "timestep": 0.004,
        "integrator": "mjINT_IMPLICITFAST",
        "cone": "mjCONE_PYRAMIDAL",
        "jacobian": "mjJAC_SPARSE",
        "warmstart": True,
    }
    before = float(sim._data.time)
    sim.step(_controls([0.0, 0.0, 0.0]))
    assert float(sim._data.time) - before == pytest.approx(0.02), "five steps in a tick"


def test_all_six_robots_have_the_same_57_kilograms():
    entries = [RobotEntry(name=f"r{i}", alliance=Alliance.BLUE if i < 3 else Alliance.RED)
               for i in range(6)]  # fmt: skip
    sim = Sim(Config(seed=0, fuel=NO_FUEL, robots=tuple(entries)))
    sim.reset(0)
    bodies = [sim.model.body(f"robot{i}").id for i in range(6)]
    assert sim.model.body_mass[bodies] == pytest.approx(57.0)
    assert sim.model.body_inertia[bodies, 2] == pytest.approx(6.4)
    # The robot stands 2 mm into its soft wheels.
    assert sim._data.xipos[bodies, 2] == pytest.approx(0.25, abs=0.004)
