"""What a real NT4 client reads from ``FakeRobotNTServer`` (ledger IO-01 to IO-06)."""

from __future__ import annotations

import math
import threading
import time
from dataclasses import replace

import numpy as np
import pytest
from nt_rig import (
    ELAPSED,
    HUD,
    ROOT,
    Client,
    serving,
    stamped,
    until,
)

from pwrdrive.config.models import Config, FuelConfig, RobotEntry
from pwrdrive.core.sim import Controls, Sim, State
from pwrdrive.fakerobot.odometry import OdometryConfig

pytestmark = pytest.mark.build("box")

FRAMES = 4
EXACT_ODOMETRY = OdometryConfig(drift_per_m=0.0, noise_xy=0.0, gyro_bias=0.0, noise_theta=0.0)

POSES = {
    "Odometry/Pose": "struct:Pose2d",
    "Odometry/Pose_arr": "double[]",
    "Global/TruePose": "struct:Pose2d",
    "Global/TruePose_arr": "double[]",
    "Global/TruePose3d": "struct:Pose3d",
    "Global/TruePose3d_arr": "double[]",
    "Drivetrain/ChassisSpeeds": "struct:ChassisSpeeds",
    "Drivetrain/ChassisSpeeds_arr": "double[]",
}
FUSED = {"Global/pose": "struct:Pose2d", "Global/pose_arr": "double[]"}
MECHANISMS = {
    "Turret/PositionRot": "double",
    "Turret/ErrorRot": "double",
    "IntakeSubsystem/WristPosition": "double",
    "IntakeSubsystem/Deployed": "boolean",
    "Mechanism/PathOccupancy": "int",
    "Mechanism/IntakeImpacts": "int",
    "Mechanism/IntakeDamage": "double",
    "Shooter/VelocityRPM": "double",
    "Shooter/TargetRPM": "double",
    "Shooter/IsSpunUp": "boolean",
}
MATCH = {
    "MatchState": "int",
    "Period": "int",
    "Shift": "int",
    "Running": "boolean",
    "ClockSeconds": "double",
    "ElapsedSeconds": "double",
    "GameDataLatched": "boolean",
    "GameData": "int",
}
PER_ALLIANCE = {
    "HubStatus": "int",
    "HubActive": "boolean",
    "HubDeactivatedAt": "double",
    "MatchPoints": "int",
    "AutoFuel": "int",
    "TeleopFuel": "int",
    "TowerPoints": "int",
    "FoulPoints": "int",
    "RankingPoints": "int",
}
MATCH_STATUS = {f"{ROOT}/MatchStatus/{k}": v for k, v in MATCH.items()} | {
    f"{ROOT}/MatchStatus/{side}/{k}": v for side in ("Red", "Blue") for k, v in PER_ALLIANCE.items()
}
MATCHHUD = {
    f"{HUD}/robot_pose_x_m": "double",
    f"{HUD}/robot_pose_y_m": "double",
    f"{HUD}/robot_heading_rad": "double",
    f"{HUD}/is_red_alliance": "boolean",
    f"{HUD}/match_phase": "int",
}


def make_sim(*robots: dict) -> Sim:
    entries = tuple(RobotEntry(name=f"r{i}", **r) for i, r in enumerate(robots))
    fuel = FuelConfig(pool_size=8, depot_count=0, chute_count=0, preload=0)
    sim = Sim(Config(robots=entries, fuel=fuel))
    sim.reset(0)
    return sim


@pytest.fixture(scope="module")
def six() -> Sim:
    return make_sim(
        *({"start_pose": (6.2 + 2.0 * (i % 3), 2.0 + 4.0 * (i // 3), 0.0)} for i in range(6))
    )


def assert_shown(client: Client, types: dict[str, str], expected: dict[str, object]) -> None:
    """Every topic of ``types`` comes to hold its expected value. 1e-6 is what turning float32
    radians into turns costs; neighbouring values differ by at least a thousand times that."""
    assert types.keys() == expected.keys()

    def wrong() -> dict[str, tuple]:
        found = {t: client.read(t, kind) for t, kind in types.items()}
        return {
            t: (found[t], want)
            for t, want in expected.items()
            if found[t] is None or found[t] != pytest.approx(want, rel=0, abs=1e-6)
        }

    until(lambda: not wrong())
    assert wrong() == {}, "topic: (read, expected)"


def assert_told_apart(types: dict[str, str], frames: list[dict[str, object]]) -> None:
    """No topic could pass with another topic's values, or with one value for ever."""
    seen: dict[tuple, str] = {}
    for topic, kind in types.items():
        story = (kind, *(str(f[topic]) for f in frames))
        assert len(set(story[1:])) > 1, f"{topic} never changes"
        assert story not in seen, f"{topic} and {seen[story]} always hold the same value"
        seen[story] = topic


# IO-01


def _steady_spans(stamps: list[float], seconds: float = 5.0) -> list[float]:
    """The rates of the disjoint spans of ``seconds`` with 45 to 55 stamps a second and no gap of
    100 ms."""
    rates, first = [], 0
    for last in range(1, len(stamps)):
        if stamps[last] - stamps[last - 1] >= 0.1:
            first = last
        while stamps[last] - stamps[first] >= seconds:
            rate = (last - first) / (stamps[last] - stamps[first])
            if 45.0 <= rate <= 55.0:
                rates.append(rate)
                first = last
            else:
                first += 1
    return rates


def _describe(stamps: list[float]) -> str:
    gaps = np.diff(stamps)
    if len(gaps) == 0:
        return "no stream"
    return f"{1 / gaps.mean():.1f} Hz, longest gap {1000 * gaps.max():.0f} ms"


def test_publish_rate_is_45_to_55_hz_over_5_s(six):
    """The stamps are the publisher's own, so a slow network or reader is not seen. A stall of the
    machine is told from a wrong rate by a bare 50 Hz timer thread in the same process: the claim
    fails once that timer has held the same limits for three spans of 5 s while the publisher has
    not held them for one."""
    stop = threading.Event()
    timer: list[float] = []

    def keep_time() -> None:
        due = time.perf_counter()
        while not stop.is_set():
            timer.append(time.perf_counter())
            due = max(due + 0.02, timer[-1])
            time.sleep(max(0.0, due - time.perf_counter()))

    def feed(server, hz: float) -> None:
        base, tick, due = six.state(), 0, time.perf_counter()
        while not stop.is_set():
            tick += 1
            server.publish(stamped(base, 0.001 * tick, tick=tick))
            due = max(due + 1.0 / hz, time.perf_counter())
            time.sleep(max(0.0, due - time.perf_counter()))

    with serving(six) as (at_app_rate, client_a), serving(six) as (flooded, client_b):
        streams: dict[str, list[float]] = {"fed at 50 Hz": [], "fed at 200 Hz": []}
        subs = [c.every_value(ELAPSED, "double") for c in (client_a, client_b)]
        threads = [
            threading.Thread(target=feed, args=(at_app_rate, 50.0)),
            threading.Thread(target=feed, args=(flooded, 200.0)),
            threading.Thread(target=keep_time),
        ]
        for t in threads:
            t.start()
        try:
            deadline = time.perf_counter() + 180.0
            while time.perf_counter() < deadline:
                time.sleep(0.25)
                for stamps, sub in zip(streams.values(), subs, strict=True):
                    stamps += [v.server_time() / 1e6 for v in sub.readQueue()]
                held = {name: _steady_spans(stamps[1:]) for name, stamps in streams.items()}
                if all(held.values()) or len(_steady_spans(list(timer))) >= 3:
                    break
        finally:
            stop.set()
            for t in threads:
                t.join()
    found = {name: _describe(stamps[1:]) for name, stamps in streams.items()}
    assert all(held.values()), (
        f"no 5 s at 45 to 55 Hz without a gap of 100 ms: {found}; bare timer {_describe(timer)}"
    )


# IO-02


def test_multi_robot_topics_use_robot_i_prefixes(six):
    per_robot = POSES | FUSED | MECHANISMS
    shared = MATCH_STATUS | MATCHHUD
    assert (len(per_robot), len(shared)) == (20, 31)

    pair = make_sim({"start_pose": (6.2, 2.0, 0.0)}, {"start_pose": (8.0, 6.0, 0.0)})
    for sim, count in ((pair, 2), (six, 6)):
        with serving(sim) as (_server, client):
            names = {f"{ROOT}/Robot{i}/{t}": k for i in range(count) for t, k in per_robot.items()}
            until(lambda c=client, want=names | shared: c.topics() == want)
            assert client.topics() == names | shared
            for i in range(count):
                topic = f"{ROOT}/Robot{i}/Global/TruePose_arr"
                assert until(lambda t=topic: client.read(t, "double[]")), f"no value on {topic}"
                x_y = client.read(topic, "double[]")[:2]
                assert x_y == pytest.approx(sim.config.robots[i].start_pose[:2], abs=0.05)

    with serving(make_sim({"start_pose": (6.2, 2.0, 0.0)})) as (_server, client):
        bare = {f"{ROOT}/{t}": k for t, k in per_robot.items()}
        until(lambda: client.topics() == bare | shared)
        assert client.topics() == bare | shared


# IO-03


def _quaternion(roll: float, pitch: float, yaw: float) -> list[float]:
    cr, sr = math.cos(roll / 2), math.sin(roll / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    return [
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    ]


def _posed(sim: Sim, k: int, tick: int) -> tuple[State, list[dict[str, list[float]]]]:
    """Frame ``k``: six tilted robots with no two numbers alike, and those numbers by name."""
    state, n = stamped(sim.state(), 0.5 + k, tick=tick), sim.config.num_robots
    robots = []
    for i in range(n):
        yaw = -2.9 + 0.95 * i + 0.11 * k
        robots.append(
            {
                "pose": [1.51 + 2.0 * i + 0.17 * k, 0.83 + 1.1 * i + 0.13 * k, yaw],
                "z": 0.052 + 0.013 * i + 0.003 * k,
                "quat": _quaternion(0.21 + 0.03 * i, -0.33 + 0.02 * i - 0.01 * k, yaw),
                "linear": [3.7 - 1.3 * i - 0.21 * k, -2.6 + 0.9 * i + 0.31 * k, 7.1 + 0.1 * i],
                "angular": [8.2 + 0.1 * i, 9.3 + 0.1 * i, 5.4 - 1.7 * i - 0.41 * k],
            }
        )
    state.robot_pose = np.array([r["pose"] for r in robots])
    state.robot_z = np.array([r["z"] for r in robots])
    state.robot_quat = np.array([r["quat"] for r in robots])
    state.robot_vel = np.array([r["linear"] + r["angular"] for r in robots])
    return state, robots


def test_pose_struct_and_array_topics_decode_to_state_values_for_every_robot(six):
    types = {f"{ROOT}/Robot{i}/{t}": k for i in range(6) for t, k in POSES.items()}
    arrays = {t: k for t, k in types.items() if t.endswith("_arr")}
    odometry = [[0.0, 0.0, 0.0]] * 6
    frames = []
    with serving(six, odometry_config=EXACT_ODOMETRY) as (server, client):
        # The last frame has an older tick than the one before it: the sim was reset.
        for k, tick in enumerate((0, 1, 2, 3, 1)):
            state, robots = _posed(six, k, tick)
            expected = {}
            for i, r in enumerate(robots):
                (vx, vy, _), omega = r["linear"], r["angular"][2]
                x, y, yaw = r["pose"] if k in (0, 4) else odometry[i]
                yaw = math.remainder(yaw + 0.02 * omega, math.tau)
                odometry[i] = [x + 0.02 * vx, y + 0.02 * vy, yaw]
                for name, value in (
                    ("Odometry/Pose", odometry[i]),
                    ("Global/TruePose", r["pose"]),
                    ("Global/TruePose3d", [*r["pose"][:2], r["z"], *r["quat"]]),
                    ("Drivetrain/ChassisSpeeds", [vx, vy, omega]),
                ):
                    expected[f"{ROOT}/Robot{i}/{name}"] = value
                    expected[f"{ROOT}/Robot{i}/{name}_arr"] = value
            frames.append(expected)
            server.publish(state)
            assert_shown(client, types, expected)
    assert_told_apart(arrays, frames)

    _assert_chassis_speeds_are_in_the_world_frame()


def _assert_chassis_speeds_are_in_the_world_frame() -> None:
    """Pinned, SPEC Appendix B finding 22b: the topic is named and read as robot relative."""
    headings = (2.0, -0.8, 1.3)
    sim = make_sim(*({"start_pose": (6.5, 1.6 + 2.4 * i, h)} for i, h in enumerate(headings)))
    drive = Controls.zeros(3)
    drive.chassis[:, 0] = 2.0
    for _ in range(40):
        before = sim.step(drive)
    for _ in range(10):
        after = sim.step(drive)
    names = [f"{ROOT}/Robot{i}/{{}}".format for i in range(3)]
    speeds = {n("Drivetrain/ChassisSpeeds"): "struct:ChassisSpeeds" for n in names}
    poses = {n("Global/TruePose_arr"): "double[]" for n in names}

    with serving(sim) as (server, client):
        read = []
        for state in (before, after):
            server.publish(state)
            assert_shown(
                client,
                poses | speeds,
                {t: list(state.robot_pose[i]) for i, t in enumerate(poses)}
                | {t: list(state.robot_vel[i][[0, 1, 5]]) for i, t in enumerate(speeds)},
            )
            read.append([client.read(t, k) for t, k in (poses | speeds).items()])
    for i, heading in enumerate(headings):
        (x0, y0, _), (x1, y1, yaw) = read[0][i], read[1][i]
        vx, vy, _omega = read[1][3 + i]
        assert yaw == pytest.approx(heading, abs=0.1)
        moved = ((x1 - x0) / 0.2, (y1 - y0) / 0.2)
        assert moved[0] > 1.5, "the robot was meant to be driving down the field"
        # 0.15 m/s: the speed changes a little over the 0.2 s that the pose is differenced over.
        assert (vx, vy) == pytest.approx(moved, abs=0.15)
        forward = vx * math.cos(yaw) + vy * math.sin(yaw)
        assert abs(vx - forward) > 0.5, "world and robot frame must differ clearly here"


# IO-04


def _mechanisms(sim: Sim, k: int) -> tuple[State, dict[str, object]]:
    state, n = stamped(sim.state(), 10.5 + k, tick=k), sim.config.num_robots
    expected: dict[str, object] = {}
    for i in range(n):
        turret = -0.45 + 0.15 * i + 0.02 * k
        error = (-1) ** i * (0.011 + 0.007 * i + 0.0013 * k)
        damage = 0.21 + 0.11 * i + 0.013 * k
        mean_rpm, target = 2200.0 + 100.0 * i + 7.0 * k, 5000.0 + 100.0 * i + 9.0 * k
        deployed, spun_up = bool((i + 1) >> k & 1), bool((i + 8) >> k & 1)
        # Fuel in the path counts as deployed whatever the wrist does.
        cause = (i + k) % 3
        wrist_down = deployed and cause != 0
        path = (3 + 2 * i + 20 * k) if deployed and cause != 1 else 0

        state.robot_turret[i] = math.tau * (turret + (1.0 if i % 2 else 0.0))
        state.robot_turret_err[i] = math.tau * error
        state.robot_intake_down[i] = wrist_down
        state.robot_hopper[i] = path
        state.robot_intake_impacts[i] = 40 + 10 * i + k
        state.robot_intake_damage[i] = damage
        state.robot_flywheel_rpm[i] = (mean_rpm - 150.0, mean_rpm + 150.0)
        state.robot_flywheel_sp[i] = target
        state.robot_spun_up[i] = spun_up
        for name, value in {
            "Turret/PositionRot": turret,
            "Turret/ErrorRot": error,
            "IntakeSubsystem/WristPosition": 0.0 if deployed else 0.1,
            "IntakeSubsystem/Deployed": deployed,
            "Mechanism/PathOccupancy": path,
            "Mechanism/IntakeImpacts": 40 + 10 * i + k,
            "Mechanism/IntakeDamage": damage,
            "Shooter/VelocityRPM": mean_rpm,
            "Shooter/TargetRPM": target,
            "Shooter/IsSpunUp": spun_up,
        }.items():
            expected[f"{ROOT}/Robot{i}/{name}"] = value
    return state, expected


def test_every_mechanism_topic_decodes_to_the_state_value(six):
    types = {f"{ROOT}/Robot{i}/{t}": k for i in range(6) for t, k in MECHANISMS.items()}
    frames, causes = [], set()
    with serving(six) as (server, client):
        for k in range(FRAMES):
            state, expected = _mechanisms(six, k)
            causes |= set(zip(state.robot_intake_down.tolist(), (state.robot_hopper > 0).tolist(),
                              strict=True))  # fmt: skip
            frames.append(expected)
            server.publish(state)
            assert_shown(client, types, expected)
    assert_told_apart(types, frames)
    assert len(causes) == 4, "wrist down or not, with and without fuel in the path"


# IO-05


def test_match_status_shared_and_per_alliance_values(six):
    m = f"{ROOT}/MatchStatus"
    shared = {
        "MatchState": (1, 2, 0, 3),
        "Period": (0, 3, -1, 6),
        "Shift": (4, 1, 0, 2),
        "Running": (True, True, False, False),
        "ClockSeconds": (159.25, 101.5, 160.0, 0.0),
        "ElapsedSeconds": (0.75, 58.5, 0.0, 161.0),
        "GameDataLatched": (False, True, True, False),
        "GameData": (-1, 0, 1, 0),
    }
    # (red, blue), the order of the arrays in State.match
    sides = {
        "HubStatus": ((1, 2, 0, 4), (3, 4, 0, 1)),
        "HubActive": ((True, False, False, False), (False, True, False, True)),
        "HubDeactivatedAt": ((-1.0, 55.5, 30.25, 80.5), (31.75, -1.0, 56.5, 105.25)),
        "MatchPoints": ((21, 122, 223, 324), (425, 526, 627, 728)),
        "AutoFuel": ((11, 12, 13, 14), (15, 16, 17, 18)),
        "TeleopFuel": ((31, 32, 33, 34), (35, 36, 37, 38)),
        "TowerPoints": ((41, 42, 43, 44), (45, 46, 47, 48)),
        "FoulPoints": ((51, 52, 53, 54), (55, 56, 57, 58)),
        "RankingPoints": ((6, 5, 4, 2), (3, 6, 1, 5)),
    }
    assert set(shared) == set(MATCH) and set(sides) == set(PER_ALLIANCE)
    fields = {
        "MatchState": "match_state",
        "Period": "period",
        "Shift": "shift",
        "Running": "running",
        "ClockSeconds": "clock",
        "ElapsedSeconds": "elapsed",
        "GameDataLatched": "game_data_latched",
        "GameData": "game_data",
        "HubStatus": "hub_status",
        "HubActive": "hub_active",
        "HubDeactivatedAt": "hub_deactivated_at",
        "MatchPoints": "match_points",
        "AutoFuel": "auto_fuel",
        "TeleopFuel": "teleop_fuel",
        "TowerPoints": "tower_points",
        "FoulPoints": "foul_points",
        "RankingPoints": "rp_total",
    }
    base, frames = six.state(), []
    with serving(six) as (server, client):
        for k in range(FRAMES):
            block = {fields[t]: v[k] for t, v in shared.items()}
            for t, (red, blue) in sides.items():
                kind = getattr(base.match, fields[t]).dtype
                block[fields[t]] = np.array([red[k], blue[k]], dtype=kind)
            expected = {f"{m}/{t}": v[k] for t, v in shared.items()}
            expected |= {f"{m}/Red/{t}": red[k] for t, (red, _) in sides.items()}
            expected |= {f"{m}/Blue/{t}": blue[k] for t, (_, blue) in sides.items()}
            frames.append(expected)
            server.publish(replace(base.copy(), tick=k, match=replace(base.match, **block)))
            assert_shown(client, MATCH_STATUS, expected)
    assert_told_apart(MATCH_STATUS, frames)


# IO-06


@pytest.fixture(scope="module")
def red_leads() -> Sim:
    return make_sim(
        {"alliance": "red", "start_pose": (6.2, 2.0, 0.0)},
        {"alliance": "blue", "start_pose": (8.0, 6.0, 0.0)},
    )


def test_matchhud_topics_all_five_values(six, red_leads):
    assert [r.alliance.value for r in red_leads.config.robots] == ["red", "blue"]
    assert six.config.robots[0].alliance.value == "blue"
    for sim, is_red in ((red_leads, True), (six, False)):
        frames = []
        with serving(sim) as (server, client):
            for k, phase in enumerate((1, 3, 0, 2)):
                state, robots = _posed(sim, k, k)
                state.match.match_state = phase
                x, y, heading = robots[0]["pose"]
                values = (x, y, heading, is_red, phase)
                frames.append(dict(zip(MATCHHUD, values, strict=True)))
                server.publish(state)
                assert_shown(client, MATCHHUD, frames[-1])
        changing = {t: k for t, k in MATCHHUD.items() if not t.endswith("is_red_alliance")}
        assert_told_apart(changing, frames)
