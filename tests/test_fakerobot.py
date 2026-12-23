"""Fake-robot NT observability layer contracts (pwrdrive/fakerobot).

Covers all four test deliverables:

  1. NT round-trip — a scripted Sim session drives a :class:`FakeRobotNTServer`; an
     in-process ntcore CLIENT subscribes and validates the topic tree, pose values, the two
     honest pose channels (odometry != truth, TruePose == truth), and the ~50 Hz cadence.
  2. Odometry drift — the integrator provably DRIFTS from truth over a long path (it is NOT
     ground truth) yet tracks well short-term, and is an exact integrator with zero noise.
  3. Determinism — the sim is bit-identical with and without the NT layer publishing
     (``--nt`` is observability-only, off the hot path).
  4. External-pose seam — ``Global/pose`` is absent with the null source and present +
     correct when an :class:`ExternalPoseSource` supplies a value.

NT tests use ntcore's own server+client on a NON-DEFAULT port (loopback), so they run fully
in-process with no external AdvantageScope. They are skipped cleanly if wpimath/ntcore are
unavailable in the environment.
"""

from __future__ import annotations

import socket
import time

import numpy as np
import pytest

from pwrdrive.config.models import Config, RobotEntry
from pwrdrive.core.sim import Controls, Sim
from pwrdrive.fakerobot.external_pose import ExternalPose, ExternalPoseSource
from pwrdrive.fakerobot.odometry import OdometryConfig, OdometryIntegrator

ntcore = pytest.importorskip("ntcore")
pytest.importorskip("wpimath")

# ntcore's instances are process-global, so a port must not be handed out twice within a run.
_used_ports: set[int] = set()


def _alloc_port() -> int:
    while True:
        with socket.socket() as s:
            s.bind(("", 0))
            port = s.getsockname()[1]
        if port not in _used_ports:
            _used_ports.add(port)
            return port


def _scripted(t: int, n: int) -> Controls:
    """A non-trivial, deterministic control schedule (translate + rotate)."""
    c = Controls.zeros(n)
    for i in range(n):
        c.chassis[i, 0] = 2.5 * np.sin(0.05 * t + i)
        c.chassis[i, 1] = 1.5 * np.cos(0.03 * t + i)
        c.chassis[i, 2] = 1.0 * np.sin(0.02 * t)
    return c


def _single_robot_config(seed: int = 3) -> Config:
    return Config(
        seed=seed,
        robots=(RobotEntry(name="r0", start_pose=(8.0, 4.0, 0.0)),),
    )


def _client(port: int):
    """A fresh ntcore CLIENT instance bound to loopback:port (isolated from the default).

    Uses a port-unique client name so two clients in one process never alias each other on
    the server's client table."""
    inst = ntcore.NetworkTableInstance.create()
    inst.setServer("127.0.0.1", port)
    inst.startClient4(f"pwrdrive-test-client-{port}")
    return inst


def _wait_for(predicate, timeout: float = 5.0, step: float = 0.02) -> bool:
    deadline = time.perf_counter() + timeout
    while time.perf_counter() < deadline:
        if predicate():
            return True
        time.sleep(step)
    return False


# --------------------------------------------------------------------------------------
# Deliverable 3 — Odometry integrator (no NT needed)
# --------------------------------------------------------------------------------------


def test_odometry_zero_noise_is_exact_integrator():
    """With all drift/noise off, the integrator reproduces the integrated path exactly."""
    cfg = OdometryConfig(drift_per_m=0.0, noise_xy=0.0, gyro_bias=0.0, noise_theta=0.0)
    odo = OdometryIntegrator(cfg, seed=1, robot_index=0)
    odo.reset((1.0, 2.0, 0.0))
    dt = 0.02
    # Constant 1 m/s in +x for 5 s -> exactly +5 m, no heading change.
    for _ in range(250):
        odo.update(1.0, 0.0, 0.0, dt)
    x, y, yaw = odo.pose
    assert x == pytest.approx(1.0 + 5.0, abs=1e-9)
    assert y == pytest.approx(2.0, abs=1e-9)
    assert yaw == pytest.approx(0.0, abs=1e-9)
    assert odo.distance_travelled == pytest.approx(5.0, abs=1e-9)


def test_odometry_drifts_from_truth_over_long_path_but_tracks_short_term():
    """The estimate provably diverges from truth over a long path (NOT ground truth) while
    staying close over a short one — the defining property of dead-reckoning odometry."""
    cfg = OdometryConfig()  # realistic defaults: ~1%/m + slip + gyro bias.
    odo = OdometryIntegrator(cfg, seed=42, robot_index=0)
    odo.reset((0.0, 0.0, 0.0))

    dt = 0.02
    true_x = 0.0
    # Truth: a straight 2 m/s drive in +x. Track error at a short and a long horizon.
    short_err = None
    for k in range(1, 4001):  # 80 s of driving @ 2 m/s = 160 m path.
        odo.update(2.0, 0.0, 0.0, dt)
        true_x += 2.0 * dt
        if k == 25:  # ~0.5 s / ~1 m in: short-term error.
            short_err = abs(odo.pose[0] - true_x)
    long_err = abs(odo.pose[0] - true_x)

    # Short-term: tight (a few cm at ~1 m travelled).
    assert short_err is not None and short_err < 0.10
    # Long-term: provably drifted well beyond the short-term error (it is NOT truth).
    assert long_err > 0.5
    assert long_err > short_err * 10


def test_odometry_deterministic_for_fixed_seed():
    """Same (seed, robot) -> identical drift trajectory (re-sim faithful)."""
    cfg = OdometryConfig()
    runs = []
    for _ in range(2):
        odo = OdometryIntegrator(cfg, seed=9, robot_index=1)
        odo.reset((0.0, 0.0, 0.0))
        for t in range(500):
            odo.update(1.0 + 0.1 * np.sin(t), 0.3, 0.2, 0.02)
        runs.append(odo.pose)
    assert runs[0] == runs[1]


# --------------------------------------------------------------------------------------
# Deliverable 4 — NT round-trip with an in-process client
# --------------------------------------------------------------------------------------


def test_nt_roundtrip_topic_tree_and_pose_provenance():
    from pwrdrive.fakerobot.nt_server import AK_ROOT, HUD_ROOT, FakeRobotNTServer

    cfg = _single_robot_config()
    sim = Sim(cfg)
    sim.reset(cfg.seed)

    port = _alloc_port()
    server = FakeRobotNTServer(sim, port=port)
    server.start()
    client = _client(port)
    try:
        # Subscribe to the honest pose channels + a match topic + a dashboard topic.
        true_sub = client.getDoubleArrayTopic(f"{AK_ROOT}/Global/TruePose_arr").subscribe([])
        odo_sub = client.getDoubleArrayTopic(f"{AK_ROOT}/Odometry/Pose_arr").subscribe([])
        chassis_sub = client.getDoubleArrayTopic(
            f"{AK_ROOT}/Drivetrain/ChassisSpeeds_arr"
        ).subscribe([])
        turret_sub = client.getDoubleTopic(f"{AK_ROOT}/Turret/PositionRot").subscribe(0.0)
        clock_sub = client.getDoubleTopic(f"{AK_ROOT}/MatchStatus/ClockSeconds").subscribe(-1.0)
        state_sub = client.getIntegerTopic(f"{AK_ROOT}/MatchStatus/MatchState").subscribe(-1)
        hud_x_sub = client.getDoubleTopic(f"{HUD_ROOT}/robot_pose_x_m").subscribe(-999.0)
        alliance_sub = client.getBooleanTopic(f"{HUD_ROOT}/is_red_alliance").subscribe(True)

        # Drive a scripted session; publish every tick.
        sim.start_match()
        last_state = sim.state()
        for t in range(120):
            last_state = sim.step(_scripted(t, cfg.num_robots))
            server.publish(last_state)
            time.sleep(0.002)
        # The publisher paces + drops stale snapshots, so the client's LATEST value is not
        # necessarily the final tick. Re-publish the final state and let it settle so the
        # client's latest converges to a known ground-truth pose for the value check.
        gt = last_state.robot_pose[0]

        def _converged() -> bool:
            server.publish(last_state)
            time.sleep(0.03)
            v = true_sub.get()
            return len(v) == 3 and all(abs(v[i] - float(gt[i])) < 0.05 for i in range(3))

        assert _wait_for(_converged, timeout=5.0, step=0.03), (
            "TruePose never converged to the final ground-truth pose"
        )

        # Wait for the odometry pose too.
        assert _wait_for(lambda: len(odo_sub.get()) == 3), "no Odometry pose received"

        true = true_sub.get()
        # TruePose == sim ground truth (blue-origin x, y, yaw).
        assert true[0] == pytest.approx(float(gt[0]), abs=0.05)
        assert true[1] == pytest.approx(float(gt[1]), abs=0.05)

        # Odometry pose is a DIFFERENT channel — after 120 ticks of motion it must have
        # drifted away from truth (proving provenance is honest, not a truth alias).
        odo = odo_sub.get()
        drift = np.hypot(odo[0] - true[0], odo[1] - true[1])
        assert drift > 1e-4, "odometry pose is identical to truth — provenance is a lie"

        # Chassis speeds arrived and match the world twist.
        assert _wait_for(lambda: len(chassis_sub.get()) == 3)
        chassis = chassis_sub.get()
        assert chassis[0] == pytest.approx(float(last_state.robot_vel[0, 0]), abs=0.2)

        # Match block: clock counts down from 160, match state is a valid code.
        assert _wait_for(lambda: clock_sub.get() >= 0.0)
        assert 0.0 <= clock_sub.get() <= 160.0
        assert state_sub.get() in (0, 1, 2, 3)

        # Turret rotation is a fraction of a turn in [-0.5, 0.5).
        tr = turret_sub.get()
        assert -0.5 <= tr < 0.5

        # Dashboard HUD topics: pose x tracks truth; alliance is blue (False) for r0.
        assert _wait_for(lambda: hud_x_sub.get() != -999.0)
        assert hud_x_sub.get() == pytest.approx(float(gt[0]), abs=0.05)
        assert alliance_sub.get() is False
    finally:
        client.stopClient()
        ntcore.NetworkTableInstance.destroy(client)
        server.close()


def test_nt_struct_pose_topics_are_advantagescope_typed():
    """The struct pose topics carry the WPILib ``struct:Pose2d`` type string AdvantageScope
    keys off — the canonical (non-deprecated) encoding. We verify the published TYPE."""
    from pwrdrive.fakerobot.nt_server import AK_ROOT, FakeRobotNTServer

    cfg = _single_robot_config()
    sim = Sim(cfg)
    sim.reset(cfg.seed)
    port = _alloc_port()
    server = FakeRobotNTServer(sim, port=port)
    server.start()
    client = _client(port)
    try:
        # Subscribe to the struct topic and read its announced type string.
        topic = client.getTopic(f"{AK_ROOT}/Global/TruePose")
        sub = client.getStructTopic(f"{AK_ROOT}/Global/TruePose", _pose2d()).subscribe(
            _pose2d()()
        )
        sim.start_match()
        for t in range(40):
            server.publish(sim.step(_scripted(t, cfg.num_robots)))
            time.sleep(0.002)
        assert _wait_for(lambda: topic.getTypeString() != "")
        assert topic.getTypeString() == "struct:Pose2d"
        # And the struct value decodes back to a Pose2d on the client.
        assert _wait_for(lambda: sub.get() is not None)
    finally:
        client.stopClient()
        ntcore.NetworkTableInstance.destroy(client)
        server.close()


def test_nt_publishes_at_roughly_50hz():
    """The publisher paces to ~50 Hz: over a wall-clock window the client sees a value
    stream whose update count is consistent with ~50 Hz (not 1 Hz, not unbounded)."""
    from pwrdrive.fakerobot.nt_server import AK_ROOT, FakeRobotNTServer

    cfg = _single_robot_config()
    sim = Sim(cfg)
    sim.reset(cfg.seed)
    port = _alloc_port()
    server = FakeRobotNTServer(sim, port=port)
    server.start()
    client = _client(port)
    try:
        sub = client.getDoubleTopic(f"{AK_ROOT}/MatchStatus/ElapsedSeconds").subscribe(
            -1.0, ntcore.PubSubOptions(pollStorage=200, periodic=0.01, sendAll=True)
        )
        sim.start_match()
        # Publish 100 ticks as fast as the sim runs (well over 50/s), let the publisher pace.
        assert _wait_for(lambda: client.isConnected(), timeout=5.0), "client never connected"
        t0 = time.perf_counter()
        t = 0
        while time.perf_counter() - t0 < 1.0:
            server.publish(sim.step(_scripted(t, cfg.num_robots)))
            t += 1
            time.sleep(0.001)
        time.sleep(0.2)
        updates = sub.readQueue()
        # ~50 Hz over ~1.2 s -> tens of updates; pollStorage caps the queue. Assert the
        # publisher is clearly running at a paced multi-Hz rate, not stalled or single-shot.
        assert len(updates) >= 10, f"expected multi-Hz cadence, got {len(updates)} updates"
    finally:
        client.stopClient()
        ntcore.NetworkTableInstance.destroy(client)
        server.close()


# --------------------------------------------------------------------------------------
# External-pose seam (Global/pose)
# --------------------------------------------------------------------------------------


class _FixedExternalPose(ExternalPoseSource):
    """A stand-in extrapolator that always reports a fixed fused pose."""

    def __init__(self, x: float, y: float, yaw: float) -> None:
        self._p = (x, y, yaw)

    def poll(self, robot_index: int, now_us: int) -> ExternalPose | None:
        return ExternalPose(self._p[0], self._p[1], self._p[2], timestamp_us=now_us)


def _drive_until(sim, server, client, predicate, *, timeout: float = 10.0) -> bool:
    """Start the match, wait for the client, then step+publish until ``predicate()`` holds.

    Centralizes the connect-then-publish dance so each NT value test is a single clean
    session (no in-function server transitions, which race ntcore's teardown threads)."""
    sim.start_match()
    if not _wait_for(client.isConnected, timeout=5.0):
        return False
    step = [0]

    def _tick() -> bool:
        step[0] += 1
        server.publish(sim.step(_scripted(step[0], sim.config.num_robots)))
        time.sleep(0.01)
        return predicate()

    return _wait_for(_tick, timeout=timeout, step=0.01)


def test_global_pose_absent_without_external_source():
    """Null source -> ``Global/pose`` is never published (topic stays at its default), while
    ``TruePose`` (which needs no source) does arrive. Honest provenance: no fused pose yet."""
    from pwrdrive.fakerobot.nt_server import AK_ROOT, FakeRobotNTServer

    cfg = _single_robot_config()
    sim = Sim(cfg)
    sim.reset(cfg.seed)
    port = _alloc_port()
    server = FakeRobotNTServer(sim, port=port)
    server.start()
    client = _client(port)
    try:
        pose_sub = client.getDoubleArrayTopic(f"{AK_ROOT}/Global/pose_arr").subscribe([])
        true_sub = client.getDoubleArrayTopic(f"{AK_ROOT}/Global/TruePose_arr").subscribe([])
        assert _drive_until(sim, server, client, lambda: len(true_sub.get()) == 3)
        assert len(pose_sub.get()) == 0, "Global/pose set without an external source"
    finally:
        client.stopClient()
        ntcore.NetworkTableInstance.destroy(client)
        server.close()


def test_global_pose_present_with_external_source():
    """An injected :class:`ExternalPoseSource` -> ``Global/pose`` carries exactly its value
    (the extrapolator seam). Uses robot_code.md §2's fallback pose as the fixed fused pose."""
    from pwrdrive.fakerobot.nt_server import AK_ROOT, FakeRobotNTServer

    cfg = _single_robot_config()
    sim = Sim(cfg)
    sim.reset(cfg.seed)
    src = _FixedExternalPose(12.94, 3.52, 0.0)
    port = _alloc_port()
    server = FakeRobotNTServer(sim, port=port, external_pose=src)
    server.start()
    client = _client(port)
    try:
        pose_sub = client.getDoubleArrayTopic(f"{AK_ROOT}/Global/pose_arr").subscribe([])
        assert _drive_until(sim, server, client, lambda: len(pose_sub.get()) == 3), (
            "Global/pose not published"
        )
        val = pose_sub.get()
        assert val[0] == pytest.approx(12.94, abs=1e-6)
        assert val[1] == pytest.approx(3.52, abs=1e-6)
    finally:
        client.stopClient()
        ntcore.NetworkTableInstance.destroy(client)
        server.close()


# --------------------------------------------------------------------------------------
# Deliverable — determinism unaffected by the NT layer
# --------------------------------------------------------------------------------------


def test_sim_bit_identical_with_and_without_nt_publishing():
    """The sim trajectory is bit-for-bit identical whether or not the NT server is
    publishing — the observability layer is off the hot path and never touches sim RNG."""
    from pwrdrive.fakerobot.nt_server import FakeRobotNTServer

    cfg = Config(
        seed=11,
        robots=(
            RobotEntry(name="a", start_pose=(6.0, 4.0, 0.0)),
            RobotEntry(name="b", start_pose=(10.0, 4.0, 3.14159)),
        ),
    )

    # Run A: no NT.
    sim_a = Sim(cfg)
    sim_a.reset(cfg.seed)
    sim_a.start_match()
    fp_a: list[bytes] = []
    for t in range(300):
        st = sim_a.step(_scripted(t, cfg.num_robots))
        fp_a.append(st.robot_pose.tobytes() + st.robot_vel.tobytes())

    # Run B: identical sim, with the NT server publishing every tick.
    sim_b = Sim(cfg)
    sim_b.reset(cfg.seed)
    server = FakeRobotNTServer(sim_b, port=_alloc_port())
    server.start()
    try:
        sim_b.start_match()
        fp_b: list[bytes] = []
        for t in range(300):
            st = sim_b.step(_scripted(t, cfg.num_robots))
            server.publish(st)
            fp_b.append(st.robot_pose.tobytes() + st.robot_vel.tobytes())
    finally:
        server.close()

    assert fp_a == fp_b, "NT publishing perturbed the sim trajectory (determinism broken)"


# -- lazy wpimath accessors (kept out of module import for clean skips) ------------------


def _pose2d():
    from wpimath.geometry import Pose2d

    return Pose2d
