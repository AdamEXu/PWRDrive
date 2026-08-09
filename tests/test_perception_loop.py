"""Perception-in-the-loop seam tests (perception_plan.md §5, Wave D/E).

Covers the host-side halves of the loop WITHOUT the emulated Pi network:
  * odometry publisher — proto round-trip through the team's REAL generated bindings,
    robot-frame/midpoint-heading semantics matched to the EKF's odometry_processor;
  * pose subscriber — RobotPosition decode, direction-vector → yaw (all quadrants),
    the ExternalPoseSource seam (freshness, robot gating) fed by a fake message;
  * frame bridge — camera→VM/port mapping (the load-bearing topology) and the feeder
    wire protocol against a local fake receiver;
  * determinism — physics bit-identical with the full PerceptionStack attached
    (offline transports) vs without: the whole stack is observation-only.

The live-network E2E (real april-server + pos-extrapolator, kill-switch, error
percentiles) is the §6 acceptance run — see perception_plan.md §8 for its results.
"""

from __future__ import annotations

import math
import socket
import threading
import time

import numpy as np
import pytest

from pwrdrive.fakerobot.autobahn_bridge import (
    ODOMETRY_SENSOR_ID,
    ExtrapolatorFix,
    ExtrapolatorPoseSource,
    OdometrySample,
    build_odometry_message,
    direction_to_yaw,
    parse_robot_position,
    sample_from_estimates,
    wrap_pi,
)
from pwrdrive.fakerobot.external_pose import ExternalPose

cv2 = pytest.importorskip("cv2")

from pwrdrive.perception.bridge import (  # noqa: E402 (needs cv2)
    DEFAULT_CAMERA_ENDPOINTS,
    FRAME_HDR,
    HANDSHAKE,
    MAGIC,
    VERSION,
    FeederSink,
)

# --------------------------------------------------------------------------------------
# Odometry publisher — proto round-trip through the REAL generated bindings
# --------------------------------------------------------------------------------------


def test_odometry_message_roundtrip_real_bindings():
    """Serialize with our builder, decode with the team's generated GeneralSensorData —
    the exact classes the pos-extrapolator runs `FromString` with on pi-main."""
    from pwrdrive.perception.proto.sensor.general_sensor_data_pb2 import (
        GeneralSensorData,
        SensorName,
    )

    s = OdometrySample(
        x=14.437, y=4.781, yaw=0.5, vx_robot=1.25, vy_robot=-0.5,
        dx_robot=0.025, dy_robot=-0.01, dt_s=0.02, omega=0.3, timestamp_ms=1_783_000_000_123,
    )
    decoded = GeneralSensorData.FromString(build_odometry_message(s))

    assert decoded.sensor_name == SensorName.ODOMETRY
    assert decoded.sensor_id == ODOMETRY_SENSOR_ID  # the real OdometrySubsystem's "odom"
    assert decoded.timestamp == 1_783_000_000_123  # ms wall clock (int64)
    assert decoded.WhichOneof("data") == "odometry"
    od = decoded.odometry
    assert od.position.position.x == pytest.approx(14.437, abs=1e-5)
    assert od.position.position.y == pytest.approx(4.781, abs=1e-5)
    # direction is cos/sin of the estimate heading (the OdometrySubsystem convention).
    assert od.position.direction.x == pytest.approx(math.cos(0.5), abs=1e-6)
    assert od.position.direction.y == pytest.approx(math.sin(0.5), abs=1e-6)
    assert od.velocity.x == pytest.approx(1.25, abs=1e-6)
    assert od.velocity.y == pytest.approx(-0.5, abs=1e-6)
    assert od.position_change.x == pytest.approx(0.025, abs=1e-6)
    assert od.position_change.y == pytest.approx(-0.01, abs=1e-6)
    assert od.time_change_s == pytest.approx(0.02, abs=1e-6)
    assert od.omega == pytest.approx(0.3, abs=1e-6)


def test_sample_from_estimates_matches_ekf_midpoint_reconstruction():
    """The EKF integrates position_change about the heading midpoint
    (odometry_processor._predict_odometry). Feeding our sample through that exact math,
    starting from the previous estimate, must land on the new estimate — so the EKF's
    dead-reckoning path reproduces the integrator's path."""
    rng = np.random.default_rng(7)
    for _ in range(50):
        prev = (rng.uniform(0, 16), rng.uniform(0, 8), rng.uniform(-np.pi, np.pi))
        pose = (
            prev[0] + rng.normal(0, 0.05),
            prev[1] + rng.normal(0, 0.05),
            wrap_pi(prev[2] + rng.normal(0, 0.05)),
        )
        dt = 0.02
        s = sample_from_estimates(prev, pose, dt)

        # _predict_odometry, verbatim semantics:
        theta_mid = prev[2] + 0.5 * s.omega * dt
        c, si = math.cos(theta_mid), math.sin(theta_mid)
        x = prev[0] + c * s.dx_robot - si * s.dy_robot
        y = prev[1] + si * s.dx_robot + c * s.dy_robot
        theta = wrap_pi(prev[2] + s.omega * dt)
        assert x == pytest.approx(pose[0], abs=1e-9)
        assert y == pytest.approx(pose[1], abs=1e-9)
        assert wrap_pi(theta - pose[2]) == pytest.approx(0.0, abs=1e-9)


def test_odometry_velocity_is_robot_frame():
    """velocity.x/y must be ROBOT-frame (the EKF stores it as vx_robot/vy_robot and
    rotates by the fused heading). Pure +x world motion at yaw=90deg is robot-frame -y...
    actually +x world at heading +90deg means the robot moves along its -y axis."""
    prev = (0.0, 0.0, math.pi / 2)
    pose = (0.1, 0.0, math.pi / 2)  # +10 cm world-x in one tick, heading +90deg
    s = sample_from_estimates(prev, pose, 0.02)
    assert s.vx_robot == pytest.approx(0.0, abs=1e-9)
    assert s.vy_robot == pytest.approx(-5.0, abs=1e-9)  # 0.1 m / 0.02 s along robot -y


# --------------------------------------------------------------------------------------
# Pose subscriber — RobotPosition decode + direction-vector -> yaw
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("dx", "dy", "yaw"),
    [
        (1.0, 0.0, 0.0),
        (0.0, 1.0, math.pi / 2),
        (-1.0, 0.0, math.pi),
        (0.0, -1.0, -math.pi / 2),
        (math.cos(2.5), math.sin(2.5), 2.5),  # second quadrant
        (math.cos(-2.5), math.sin(-2.5), -2.5),  # third quadrant
        (0.7071, -0.7071, -math.pi / 4),
    ],
)
def test_direction_to_yaw_quadrants(dx, dy, yaw):
    assert wrap_pi(direction_to_yaw(dx, dy) - yaw) == pytest.approx(0.0, abs=1e-4)


def _robot_position_bytes(x, y, yaw, ts_ms=1234.5):
    from pwrdrive.perception.proto.util.position_pb2 import RobotPosition

    msg = RobotPosition()
    msg.timestamp = ts_ms
    msg.confidence = 1.0
    msg.position_2d.position.x = x
    msg.position_2d.position.y = y
    msg.position_2d.direction.x = math.cos(yaw)
    msg.position_2d.direction.y = math.sin(yaw)
    msg.position_2d.velocity.x = 0.5
    msg.position_2d.velocity.y = -0.25
    msg.position_2d.rotation_speed_rad_s = 0.1
    return msg.SerializeToString()


def test_parse_robot_position_decodes_the_real_proto():
    fix = parse_robot_position(_robot_position_bytes(3.25, 6.5, 2.75), recv_wall=100.0)
    assert fix.x == pytest.approx(3.25, abs=1e-5)
    assert fix.y == pytest.approx(6.5, abs=1e-5)
    assert wrap_pi(fix.yaw - 2.75) == pytest.approx(0.0, abs=1e-5)  # quadrant-correct
    assert fix.vx == pytest.approx(0.5, abs=1e-6)
    assert fix.omega == pytest.approx(0.1, abs=1e-6)
    assert fix.recv_wall == 100.0


def test_extrapolator_pose_source_seam():
    """A fake autobahn message drives the ExternalPoseSource end of the seam: fresh fix
    -> ExternalPose for robot 0; stale fix -> None; other robots -> None."""
    src = ExtrapolatorPoseSource(max_age_s=0.5)
    assert src.poll(0, 0) is None  # no fix yet -> Global/pose stays absent

    fix = parse_robot_position(_robot_position_bytes(10.0, 2.0, -1.0))
    src.offer(fix)
    pose = src.poll(0, 0)
    assert isinstance(pose, ExternalPose)
    assert pose.x == pytest.approx(10.0, abs=1e-5)
    assert pose.y == pytest.approx(2.0, abs=1e-5)
    assert wrap_pi(pose.yaw + 1.0) == pytest.approx(0.0, abs=1e-5)
    assert src.poll(1, 0) is None  # only robot 0 is perception-instrumented

    stale = ExtrapolatorFix(
        x=1, y=2, yaw=0, vx=0, vy=0, omega=0, timestamp_ms=0, recv_wall=time.time() - 10.0
    )
    src.offer(stale)
    assert src.poll(0, 0) is None  # stale -> honest "no fresh fix"


# --------------------------------------------------------------------------------------
# Frame bridge — topology + wire protocol
# --------------------------------------------------------------------------------------


def test_bridge_camera_mapping_matches_pi_topology():
    """The load-bearing camera->VM/port map (infra/pis/README.md): left cams to
    agatha-king (.3), right cams to tynan (.4); front on :5010 (video10), rear on :5011
    (video11) — which the in-VM udev rules map to the real /dev/usb_camN paths."""
    assert DEFAULT_CAMERA_ENDPOINTS == {
        "front_left": ("192.168.252.3", 5010),
        "rear_left": ("192.168.252.3", 5011),
        "front_right": ("192.168.252.4", 5010),
        "rear_right": ("192.168.252.4", 5011),
    }


class _FakeReceiver:
    """Minimal stand-in for infra/pis/receiver/receiver.py: one accept, handshake +
    framed MJPG reads (same structs)."""

    def __init__(self):
        self.srv = socket.socket()
        self.srv.bind(("127.0.0.1", 0))
        self.srv.listen(1)
        self.port = self.srv.getsockname()[1]
        self.handshake = None
        self.frames: list[tuple[int, bytes]] = []
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _recvall(self, conn, n):
        buf = b""
        while len(buf) < n:
            chunk = conn.recv(n - len(buf))
            if not chunk:
                raise ConnectionError
            buf += chunk
        return buf

    def _run(self):
        conn, _ = self.srv.accept()
        try:
            self.handshake = HANDSHAKE.unpack(self._recvall(conn, HANDSHAKE.size))
            while len(self.frames) < 3:
                length, stamp_ns = FRAME_HDR.unpack(self._recvall(conn, FRAME_HDR.size))
                self.frames.append((stamp_ns, self._recvall(conn, length)))
        except (ConnectionError, OSError):
            pass
        finally:
            conn.close()

    def close(self):
        self.srv.close()


def test_feeder_sink_wire_protocol_against_fake_receiver():
    """FeederSink speaks the exact receiver protocol: PWRD handshake declaring MJPG
    800x600, then (u32 len, u64 stamp_ns, jpeg) per frame; the jpeg decodes back to the
    pushed frame."""
    rx = _FakeReceiver()
    sink = FeederSink({"front_left": ("127.0.0.1", rx.port)}, jpeg_quality=95)
    try:
        frame = np.zeros((600, 800, 3), np.uint8)
        frame[100:200, 300:400] = (0, 255, 0)
        t0 = time.time()
        deadline = time.time() + 5.0
        while len(rx.frames) < 3 and time.time() < deadline:
            sink.push("front_left", frame, time.time())
            time.sleep(0.02)
        assert rx.handshake is not None, "receiver never got the handshake"
        magic, version, w, h, pixfmt, _ = rx.handshake
        assert magic == MAGIC and version == VERSION
        assert (w, h) == (800, 600)
        assert pixfmt.rstrip(b"\x00") == b"MJPG"
        assert len(rx.frames) >= 3
        stamp_ns, jpeg = rx.frames[0]
        assert stamp_ns >= int(t0 * 1e9) - int(1e9)
        decoded = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        assert decoded.shape == (600, 800, 3)
        # green block survives JPEG (quality 95) to within a wide tolerance
        assert decoded[150, 350, 1] > 200 and decoded[150, 350, 0] < 60
        # unmapped cameras are counted, never raise
        sink.push("nonexistent_cam", frame, time.time())
        assert sink.stats()["unmapped"] == 1
    finally:
        sink.close()
        rx.close()


def test_feeder_sink_survives_dead_endpoint():
    """A dead/unreachable receiver must cost only that camera's freshness: push never
    blocks or raises, errors are counted, close() returns promptly."""
    sink = FeederSink(
        {"front_left": ("127.0.0.1", 1)}, connect_timeout=0.2, reconnect_delay=0.05
    )
    try:
        frame = np.zeros((600, 800, 3), np.uint8)
        t0 = time.perf_counter()
        for _ in range(5):
            sink.push("front_left", frame, time.time())
            time.sleep(0.05)
        assert time.perf_counter() - t0 < 2.0  # pushes were O(1), not blocking connects
        deadline = time.time() + 3.0
        while sink.stats()["cameras"]["front_left"]["errors"] == 0 and time.time() < deadline:
            time.sleep(0.05)
        st = sink.stats()["cameras"]["front_left"]
        assert st["errors"] >= 1 and st["connected"] is False and st["sent"] == 0
    finally:
        sink.close()


# --------------------------------------------------------------------------------------
# Determinism — the whole stack is observation-only
# --------------------------------------------------------------------------------------


class _NullBridge:
    """Offline stand-in for AutobahnBridge (no network; same duck-typed surface)."""

    def __init__(self):
        self.pose_source = ExtrapolatorPoseSource()
        self.samples: list[OdometrySample] = []
        self.tags_received = 0

    def start(self, timeout=None):  # noqa: ARG002
        pass

    def publish_odometry(self, sample):
        self.samples.append(sample)
        # Exercise the real serializer on every tick (decoding is covered above).
        build_odometry_message(sample)

    def close(self):
        pass

    def stats(self):
        return {
            "odometry_sent": len(self.samples),
            "odometry_dropped": 0,
            "poses_received": 0,
            "tags_received": 0,
            "last_pose_age_s": None,
            "connected": True,
        }


class _CountingSink:
    def __init__(self):
        self.count = 0

    def push(self, camera_name, frame_bgr, t_wall):  # noqa: ARG002
        assert frame_bgr.shape == (600, 800, 3) and frame_bgr.dtype == np.uint8
        self.count += 1

    def close(self):
        pass


def _run_traj(config, ticks: int, with_stack: bool):
    """One scripted run; returns (qpos trajectory hash inputs, frames seen, odo samples)."""
    from pwrdrive.app.cli import _try_build_visual
    from pwrdrive.core.sim import Controls, Sim
    from pwrdrive.perception.orchestrator import PerceptionStack, PerceptionStackConfig

    visual = _try_build_visual(config)
    sim = Sim(config, visual=visual)
    state = sim.reset(config.seed)
    stack = None
    sink = _CountingSink()
    bridge = _NullBridge()
    if with_stack:
        stack = PerceptionStack(
            sim,
            PerceptionStackConfig(nt=False, frame_rate_hz=60.0),
            sink=sink,
            bridge=bridge,
        )
        stack.start()
        stack.start_headless()
    traj = []
    try:
        for k in range(ticks):
            controls = Controls.zeros(config.num_robots)
            controls.chassis[0, 0] = 1.2 * math.sin(k * 0.05)
            controls.chassis[0, 1] = 0.6 * math.cos(k * 0.03)
            controls.chassis[0, 2] = 0.4 * math.sin(k * 0.02)
            state = sim.step(controls)
            if stack is not None:
                stack.on_tick(state)
                stack.publish_snapshot(state)
                stack.check_health()
            traj.append(np.array(sim._data.qpos, copy=True))  # noqa: SLF001
        if stack is not None:
            # Exercise the kill-switch hook mid-run too (visual-only by contract).
            stack.set_tags_visible(False)
            stack.publish_snapshot(state)
            time.sleep(0.1)
            stack.set_tags_visible(True)
    finally:
        if stack is not None:
            stack.close()
    return np.stack(traj), sink.count, len(bridge.samples)


@pytest.mark.skipif(
    not __import__("pwrdrive.assets.meshes", fromlist=["DEFAULT_BUILD_DIR"])
    .DEFAULT_BUILD_DIR.joinpath("robot", "manifest.json")
    .exists(),
    reason="needs the CAD build cache (make assets)",
)
def test_physics_bit_identical_with_perception_stack():
    """§6 determinism gate: the full stack (frame export worker + odometry publisher +
    kill-switch toggle, offline transports) leaves the physics trajectory BIT-identical."""
    from pwrdrive.config import load_config

    config = load_config(None)
    config = config.model_copy(
        update={"render": config.render.model_copy(update={"meshes": True})}
    )
    ticks = 120
    traj_off, frames_off, odo_off = _run_traj(config, ticks, with_stack=False)
    traj_on, frames_on, odo_on = _run_traj(config, ticks, with_stack=True)

    assert frames_off == 0 and odo_off == 0
    assert odo_on == ticks  # one odometry publish per tick (~50 Hz)
    assert frames_on > 0  # the export worker actually rendered + pushed
    assert traj_on.shape == traj_off.shape
    assert np.array_equal(traj_on, traj_off), "physics diverged with the stack attached"
