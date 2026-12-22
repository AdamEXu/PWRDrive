"""Autobahn bridge: the fake robot's roboRIO-side pub/sub link to the real Pi backend.

Plays the REAL robot's communication role (backend_recon §3/§7) against the emulated Pi
network: connects as a client to pi-main's autobahn node (the roboRIO's role), publishes
``robot/odometry`` as the real ``GeneralSensorData``/``OdometryData`` proto at the real
~50 Hz cadence, and subscribes to ``pos-extrapolator/robot-position`` (``RobotPosition``
proto) — the EKF's fused pose — exposing it through the fake-robot NT layer's
:class:`~pwrdrive.fakerobot.external_pose.ExternalPoseSource` seam.

Odometry semantics (byte-for-byte the real ``OdometrySubsystem`` message, recon §7, and
matched to the EKF's ``odometry_processor``):

  * source is the fake-robot odometry INTEGRATOR (the drifting estimate) — NEVER sim
    ground truth. The published stream is exactly what a real RIO would know.
  * ``position.position.x/y`` — the integrator's field pose estimate (m). The EKF ignores
    it for state correction (prediction-only input), published for fidelity.
  * ``position.direction.x/y`` — cos/sin of the estimate heading.
  * ``velocity.x/y`` — ROBOT-frame chassis velocity (m/s). The EKF stores it as its
    control (``vx_robot``/``vy_robot``) and rotates by the fused heading for the world
    velocity, so robot-frame is load-bearing.
  * ``position_change.x/y`` — ROBOT-frame translation since the last publish (the real
    robot's kinematics ``Twist2d`` dx/dy). The EKF world-integrates it about the heading
    midpoint (``theta + omega·dt/2``), so we derive it from consecutive integrator poses
    with the same midpoint convention — the EKF's dead-reckoning path then reproduces the
    integrator's drifting path exactly (up to the initial offset the tags correct).
  * ``time_change_s`` — seconds between publishes; ``omega`` — heading rate (rad/s).
  * ``GeneralSensorData``: ``sensor_name=ODOMETRY``, ``sensor_id="odom"``,
    ``timestamp = System.currentTimeMillis()`` → ``int(time.time()*1000)`` (the
    pos-extrapolator time-converter keys sensor-clock offsets off this).

Pose semantics: ``RobotPosition.position_2d`` carries position x/y (m), world velocity,
and **heading as a direction vector** (cos, sin) — ``yaw = atan2(direction.y,
direction.x)`` (quadrant-correct); ``timestamp`` is the extrapolator's wall clock in ms.
Frame is the tag map's — WPILib blue-origin, same as the sim's — so no transform.

Threading: one background thread runs an asyncio loop that owns the ``autobahn_client``
websocket (``autobahn-client==0.1.4``, wire-verified against the Rust node —
infra/pis/autobahn/README.md). ``publish_odometry`` is thread-safe (physics/orchestrator
thread → ``call_soon_threadsafe``) and never blocks; when the link is down the client
drops-and-reconnects (its own maintenance task). All counters are surfaced via
``stats()`` for the ``--perception`` status line.
"""

from __future__ import annotations

import asyncio
import contextlib
import math
import threading
import time
from dataclasses import dataclass

from pwrdrive.fakerobot.external_pose import ExternalPose
from pwrdrive.perception.proto.sensor.general_sensor_data_pb2 import (
    GeneralSensorData,
    SensorName,
)
from pwrdrive.perception.proto.util.position_pb2 import RobotPosition

# Topics (backend_recon §3; the team's message_config).
ODOMETRY_TOPIC = "robot/odometry"
ROBOT_POSITION_TOPIC = "pos-extrapolator/robot-position"
APRILTAG_TOPIC = "apriltag/tag"

# pi-main's autobahn node — the roboRIO connects to the first discovered Pi's node;
# in the emulated network that is pi-main (infra/pis/autobahn/README.md).
PI_MAIN_AUTOBAHN = ("192.168.252.2", 8080)

# The real robot's odometry sensor id (OdometrySubsystem: sensor_id = "odom").
ODOMETRY_SENSOR_ID = "odom"


def wrap_pi(angle: float) -> float:
    """Wrap a radian angle into [-pi, pi)."""
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


# ------------------------------------------------------------------------------------
# Pure proto builders / parsers (unit-tested against the real generated bindings)
# ------------------------------------------------------------------------------------


@dataclass(frozen=True)
class OdometrySample:
    """One odometry publish, all in the semantics documented in the module docstring."""

    x: float
    y: float
    yaw: float
    vx_robot: float
    vy_robot: float
    dx_robot: float
    dy_robot: float
    dt_s: float
    omega: float
    timestamp_ms: int


def sample_from_estimates(
    prev_pose: tuple[float, float, float],
    pose: tuple[float, float, float],
    dt_s: float,
    *,
    timestamp_ms: int | None = None,
) -> OdometrySample:
    """Derive one publish from two consecutive odometry-integrator poses.

    Uses the EKF's own midpoint-heading convention (``odometry_processor``:
    ``theta_mid = theta + omega·dt/2``) to rotate the world-frame delta into the robot
    frame, so the EKF's reconstruction of the path is exactly the integrator's path."""
    x0, y0, yaw0 = (float(v) for v in prev_pose)
    x1, y1, yaw1 = (float(v) for v in pose)
    dyaw = wrap_pi(yaw1 - yaw0)
    omega = dyaw / dt_s if dt_s > 0 else 0.0
    theta_mid = yaw0 + 0.5 * dyaw
    c, s = math.cos(theta_mid), math.sin(theta_mid)
    dx_w, dy_w = x1 - x0, y1 - y0
    # R(-theta_mid) @ world delta -> robot-frame delta.
    dx_r = c * dx_w + s * dy_w
    dy_r = -s * dx_w + c * dy_w
    inv_dt = (1.0 / dt_s) if dt_s > 0 else 0.0
    return OdometrySample(
        x=x1,
        y=y1,
        yaw=yaw1,
        vx_robot=dx_r * inv_dt,
        vy_robot=dy_r * inv_dt,
        dx_robot=dx_r,
        dy_robot=dy_r,
        dt_s=float(dt_s),
        omega=omega,
        timestamp_ms=int(time.time() * 1000) if timestamp_ms is None else int(timestamp_ms),
    )


def build_odometry_message(sample: OdometrySample) -> bytes:
    """Serialize one odometry publish as the real proto (GeneralSensorData/OdometryData)."""
    msg = GeneralSensorData(
        sensor_name=SensorName.ODOMETRY,
        sensor_id=ODOMETRY_SENSOR_ID,
        timestamp=sample.timestamp_ms,
    )
    od = msg.odometry
    od.position.position.x = sample.x
    od.position.position.y = sample.y
    od.position.direction.x = math.cos(sample.yaw)
    od.position.direction.y = math.sin(sample.yaw)
    od.velocity.x = sample.vx_robot
    od.velocity.y = sample.vy_robot
    od.position_change.x = sample.dx_robot
    od.position_change.y = sample.dy_robot
    od.time_change_s = sample.dt_s
    od.omega = sample.omega
    return msg.SerializeToString()


@dataclass(frozen=True)
class ExtrapolatorFix:
    """One decoded pos-extrapolator output (RobotPosition), plus local receive time."""

    x: float
    y: float
    yaw: float
    vx: float
    vy: float
    omega: float
    timestamp_ms: float
    recv_wall: float


def direction_to_yaw(dir_x: float, dir_y: float) -> float:
    """Heading direction vector → yaw (rad, CCW+). Quadrant-correct via atan2."""
    return math.atan2(dir_y, dir_x)


def parse_robot_position(payload: bytes, *, recv_wall: float | None = None) -> ExtrapolatorFix:
    """Decode a ``pos-extrapolator/robot-position`` message (the real RobotPosition proto)."""
    msg = RobotPosition.FromString(payload)
    if msg.WhichOneof("position") != "position_2d":
        raise ValueError(f"unexpected RobotPosition variant: {msg.WhichOneof('position')!r}")
    p = msg.position_2d
    return ExtrapolatorFix(
        x=float(p.position.x),
        y=float(p.position.y),
        yaw=direction_to_yaw(float(p.direction.x), float(p.direction.y)),
        vx=float(p.velocity.x),
        vy=float(p.velocity.y),
        omega=float(p.rotation_speed_rad_s),
        timestamp_ms=float(msg.timestamp),
        recv_wall=time.time() if recv_wall is None else float(recv_wall),
    )


# ------------------------------------------------------------------------------------
# ExternalPoseSource over the latest fix
# ------------------------------------------------------------------------------------


class ExtrapolatorPoseSource:
    """:class:`ExternalPoseSource` fed by the extrapolator's latest ``RobotPosition``.

    Only robot 0 is perception-instrumented (one set of cameras, one odometry stream), so
    ``poll`` answers for robot 0 only. A fix older than ``max_age_s`` (wall clock at
    receive) returns ``None`` — the honest "estimator lost/stale" signal, mirroring the
    real robot's pose-freshness handling. Thread-safe: ``offer`` is called from the
    autobahn listener, ``poll`` from the NT publisher thread."""

    def __init__(self, *, robot_index: int = 0, max_age_s: float = 0.5) -> None:
        self._robot_index = int(robot_index)
        self._max_age_s = float(max_age_s)
        self._lock = threading.Lock()
        self._fix: ExtrapolatorFix | None = None
        self.poses_received = 0

    def offer(self, fix: ExtrapolatorFix) -> None:
        with self._lock:
            self._fix = fix
            self.poses_received += 1

    def latest(self) -> ExtrapolatorFix | None:
        with self._lock:
            return self._fix

    def last_age_s(self) -> float | None:
        """Seconds since the newest fix arrived (None if never)."""
        fix = self.latest()
        return None if fix is None else max(time.time() - fix.recv_wall, 0.0)

    def poll(self, robot_index: int, now_us: int) -> ExternalPose | None:  # noqa: ARG002
        if robot_index != self._robot_index:
            return None
        fix = self.latest()
        if fix is None or (time.time() - fix.recv_wall) > self._max_age_s:
            return None
        return ExternalPose(x=fix.x, y=fix.y, yaw=fix.yaw)


# ------------------------------------------------------------------------------------
# The bridge (asyncio client on a background thread)
# ------------------------------------------------------------------------------------


class AutobahnBridge:
    """Host-side autobahn client thread: odometry OUT, extrapolator pose (+ tag stats) IN.

    Lifecycle::

        bridge = AutobahnBridge()            # pi-main:8080 by default
        bridge.start(timeout=5.0)            # connect + subscribe (raises on timeout)
        bridge.publish_odometry(sample)      # physics thread, ~50 Hz, never blocks
        pose_src = bridge.pose_source        # ExternalPoseSource for the NT server
        bridge.close()
    """

    def __init__(
        self,
        host: str = PI_MAIN_AUTOBAHN[0],
        port: int = PI_MAIN_AUTOBAHN[1],
        *,
        pose_max_age_s: float = 0.5,
        count_tags: bool = True,
    ) -> None:
        self._host, self._port = host, int(port)
        self.pose_source = ExtrapolatorPoseSource(max_age_s=pose_max_age_s)
        self._count_tags = count_tags
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._client = None
        self._ready = threading.Event()
        self._startup_error: BaseException | None = None
        self.odometry_sent = 0
        self.odometry_dropped = 0
        self.tags_received = 0
        self._closed = False

    # -- lifecycle ---------------------------------------------------------------------

    def start(self, timeout: float = 5.0) -> None:
        """Start the client thread; block until connected+subscribed (or raise)."""
        if self._thread is not None:
            return
        self._thread = threading.Thread(target=self._run, name="autobahn-bridge", daemon=True)
        self._thread.start()
        if not self._ready.wait(timeout):
            raise TimeoutError(
                f"autobahn bridge: no connection to {self._host}:{self._port} in {timeout}s"
            )
        if self._startup_error is not None:
            raise RuntimeError("autobahn bridge failed to start") from self._startup_error

    def close(self) -> None:
        self._closed = True
        loop = self._loop
        if loop is not None and loop.is_running():
            loop.call_soon_threadsafe(loop.stop)
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None

    def _run(self) -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        self._loop = loop
        try:
            loop.run_until_complete(self._setup())
            self._ready.set()
            loop.run_forever()
        except BaseException as exc:  # noqa: BLE001 (surfaced via start())
            self._startup_error = exc
            self._ready.set()
        finally:
            # Graceful teardown: cancel the client's listener/maintenance tasks and let
            # them unwind before closing the loop (else asyncio warns about pending tasks).
            with contextlib.suppress(Exception):  # best-effort teardown
                pending = [t for t in asyncio.all_tasks(loop) if not t.done()]
                for t in pending:
                    t.cancel()
                if pending:
                    loop.run_until_complete(
                        asyncio.gather(*pending, return_exceptions=True)
                    )
                loop.run_until_complete(loop.shutdown_asyncgens())
            loop.close()

    async def _setup(self) -> None:
        from autobahn_client.client import Autobahn
        from autobahn_client.util import Address

        client = Autobahn(Address(self._host, self._port))
        await client.begin()
        if not client.is_connected():
            raise ConnectionError(f"autobahn node unreachable at {self._host}:{self._port}")
        self._client = client

        async def on_pose(payload: bytes) -> None:
            # A malformed message must not kill the listener.
            with contextlib.suppress(Exception):
                self.pose_source.offer(parse_robot_position(payload))

        await client.subscribe(ROBOT_POSITION_TOPIC, on_pose)

        if self._count_tags:

            async def on_tag(payload: bytes) -> None:  # noqa: ARG001
                self.tags_received += 1

            await client.subscribe(APRILTAG_TOPIC, on_tag)

    # -- publishing ----------------------------------------------------------------------

    def publish_odometry(self, sample: OdometrySample) -> None:
        """Serialize + publish one odometry sample (thread-safe, never blocks)."""
        loop, client = self._loop, self._client
        if loop is None or client is None or self._closed or not loop.is_running():
            self.odometry_dropped += 1
            return
        payload = build_odometry_message(sample)

        def _do() -> None:
            asyncio.ensure_future(self._publish(payload))

        try:
            loop.call_soon_threadsafe(_do)
        except RuntimeError:  # loop already closed mid-shutdown
            self.odometry_dropped += 1

    async def _publish(self, payload: bytes) -> None:
        try:
            await self._client.publish(ODOMETRY_TOPIC, payload)
            self.odometry_sent += 1
        except Exception:  # noqa: BLE001 (client reconnects; count and move on)
            self.odometry_dropped += 1

    # -- observability ---------------------------------------------------------------------

    def stats(self) -> dict:
        return {
            "odometry_sent": self.odometry_sent,
            "odometry_dropped": self.odometry_dropped,
            "poses_received": self.pose_source.poses_received,
            "tags_received": self.tags_received,
            "last_pose_age_s": self.pose_source.last_age_s(),
            "connected": bool(self._client is not None and self._client.is_connected()),
        }
