"""The real ``AutobahnBridge`` against a local node that speaks the wire protocol of the Rust one
(autobahn/proto/message.proto) and can be made to go away (ledger IO-09)."""

from __future__ import annotations

import contextlib
import errno
import math
import socket
import struct
import threading

import pytest
from nt_rig import until
from websockets.asyncio.client import ClientConnection
from websockets.frames import Frame, Opcode
from websockets.http11 import Request
from websockets.server import ServerProtocol

from pwrdrive.fakerobot.autobahn_bridge import AutobahnBridge, OdometrySample
from pwrdrive.fakerobot.external_pose import ExternalPose
from pwrdrive.perception.proto.sensor.general_sensor_data_pb2 import GeneralSensorData, SensorName
from pwrdrive.perception.proto.util.position_pb2 import RobotPosition

PI_MAIN = ("192.168.252.2", 8080)
PUBLISH, SUBSCRIBE = 2, 3
ODOMETRY, POSITION, TAGS = "robot/odometry", "pos-extrapolator/robot-position", "apriltag/tag"


def _varint(n: int) -> bytes:
    out = b""
    while n > 0x7F:
        out, n = out + bytes([n & 0x7F | 0x80]), n >> 7
    return out + bytes([n])


def _read_varint(raw: bytes, at: int) -> tuple[int, int]:
    value = shift = 0
    while True:
        byte, at = raw[at], at + 1
        value, shift = value | (byte & 0x7F) << shift, shift + 7
        if byte < 0x80:
            return value, at


def _publish_message(topic: str, payload: bytes) -> bytes:
    name = topic.encode()
    head = b"\x08" + _varint(PUBLISH) + b"\x12" + _varint(len(name)) + name
    return head + b"\x1a" + _varint(len(payload)) + payload


def _parse_message(raw: bytes) -> tuple[int, str, bytes]:
    """(message_type = 1, topic = 2, payload = 3)."""
    fields, at = {1: 0, 2: b"", 3: b""}, 0
    while at < len(raw):
        tag, at = _read_varint(raw, at)
        number, wire_type = tag >> 3, tag & 7
        assert (number, wire_type) in {(1, 0), (2, 2), (3, 2)}, f"not on this wire: {raw!r}"
        fields[number], at = _read_varint(raw, at)
        if wire_type == 2:
            size = fields[number]
            fields[number], at = raw[at : at + size], at + size
    return fields[1], fields[2].decode(), fields[3]


class Connection:
    def __init__(self, sock: socket.socket) -> None:
        self.subscribed: list[str] = []
        self.published: list[tuple[str, bytes]] = []
        self.said_goodbye = threading.Event()
        self.ended = threading.Event()
        self._sock, self._protocol, self._lock = sock, ServerProtocol(), threading.Lock()
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self) -> None:
        try:
            while data := self._sock.recv(65536):
                with self._lock:
                    self._protocol.receive_data(data)
                    for event in self._protocol.events_received():
                        self._handle(event)
                    self._flush()
        except OSError:
            pass
        finally:
            self.ended.set()

    def _handle(self, event) -> None:
        if isinstance(event, Request):
            self._protocol.send_response(self._protocol.accept(event))
        elif isinstance(event, Frame) and event.opcode is Opcode.CLOSE:
            self.said_goodbye.set()
        elif isinstance(event, Frame) and event.opcode is Opcode.BINARY:
            kind, topic, payload = _parse_message(bytes(event.data))
            if kind == SUBSCRIBE:
                self.subscribed.append(topic)
            elif kind == PUBLISH:
                self.published.append((topic, payload))

    def _flush(self) -> None:
        # An empty chunk asks to end the TCP connection: that is left to cut().
        self._sock.sendall(b"".join(self._protocol.data_to_send()))

    def send(self, topic: str, payload: bytes) -> None:
        with self._lock:
            if topic in self.subscribed:
                self._protocol.send_binary(_publish_message(topic, payload))
                self._flush()

    def begin_close(self) -> None:
        with self._lock:
            self._protocol.send_close(1001)
            self._flush()

    def cut(self) -> None:
        """Ends the TCP connection with a reset."""
        with contextlib.suppress(OSError):
            self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
            self._sock.shutdown(socket.SHUT_RD)
        self.ended.wait(10.0)
        self._sock.close()


class FakeNode:
    """pi-main's node. Down, every call to it is refused, as it is when the process is not there."""

    def __init__(self) -> None:
        self.connections: list[Connection] = []
        self.calls: set[tuple[str, int]] = set()
        self._listener: socket.socket | None = None

    def up(self) -> None:
        self._listener = socket.create_server(("127.0.0.1", 0))
        threading.Thread(target=self._accept, args=(self._listener,), daemon=True).start()

    def _accept(self, listener: socket.socket) -> None:
        while True:
            try:
                sock, _ = listener.accept()
            except OSError:
                return
            self.connections.append(Connection(sock))

    def address(self) -> tuple[str, int]:
        if self._listener is None:
            raise ConnectionRefusedError(errno.ECONNREFUSED, "the node is down")
        return self._listener.getsockname()

    def down(self) -> None:
        listener, self._listener = self._listener, None
        if listener is not None:
            listener.close()


def _sample(k: int) -> OdometrySample:
    return OdometrySample(
        x=3.5 + k, y=1.25, yaw=2.0, vx_robot=0.75, vy_robot=-0.5, dx_robot=0.015,
        dy_robot=-0.01, dt_s=0.02, omega=0.625, timestamp_ms=1_700_000_000_000 + k,
    )  # fmt: skip


def _fix(x: float, y: float, yaw: float) -> bytes:
    fix = RobotPosition()
    fix.position_2d.position.x, fix.position_2d.position.y = x, y
    fix.position_2d.direction.x, fix.position_2d.direction.y = math.cos(yaw), math.sin(yaw)
    return fix.SerializeToString()


def _stamps(connection: Connection) -> list[int]:
    assert {topic for topic, _ in connection.published} <= {ODOMETRY}
    messages = [GeneralSensorData.FromString(p) for _, p in connection.published]
    return [m.timestamp - 1_700_000_000_000 for m in messages]


@pytest.fixture
def node(monkeypatch):
    """pi-main's address leads here, and nothing leaves this machine."""
    node = FakeNode()
    real_connect = socket.socket.connect

    def connect(sock, address):
        if isinstance(address, tuple) and str(address[0]).startswith("192.168."):
            node.calls.add(address[:2])
            address = node.address()
        return real_connect(sock, address)

    monkeypatch.setattr(socket.socket, "connect", connect)
    yield node
    node.down()
    for connection in node.connections:
        connection.cut()


def test_connect_subscribe_reconnect_and_drop_count_against_a_local_fake_node(node, monkeypatch):
    sends = []
    real_send = ClientConnection.send

    async def send(connection, message, *args, **kwargs):
        sends.append(message)
        return await real_send(connection, message, *args, **kwargs)

    monkeypatch.setattr(ClientConnection, "send", send)

    with pytest.raises(RuntimeError, match="failed to start"):
        AutobahnBridge().start(timeout=30.0)
    assert node.calls == {PI_MAIN}

    node.up()
    bridge = AutobahnBridge()
    bridge.start(timeout=30.0)
    try:
        _exercise(node, bridge, sends)
    finally:
        bridge.close()
    dropped = bridge.stats()["odometry_dropped"]
    bridge.publish_odometry(_sample(99))
    assert bridge.stats()["odometry_dropped"] == dropped + 1


def _exercise(node: FakeNode, bridge: AutobahnBridge, sends: list) -> None:
    def counts() -> tuple[int, int]:
        stats = bridge.stats()
        return stats["odometry_sent"], stats["odometry_dropped"]

    def assert_pose_flows(connection: Connection, x: float, y: float, yaw: float) -> None:
        def poll():
            connection.send(POSITION, _fix(x, y, yaw))
            pose = bridge.pose_source.poll(0, 0)
            return pose is not None and pose.x == pytest.approx(x) and pose

        assert until(poll), "no fused pose came through"
        pose = poll()
        assert isinstance(pose, ExternalPose)
        assert (pose.x, pose.y, pose.yaw) == pytest.approx((x, y, yaw), abs=1e-6)
        assert bridge.pose_source.poll(1, 0) is None, "only robot 0 carries the Pis"

    assert until(lambda: node.connections and len(node.connections[0].subscribed) == 2)
    first = node.connections[0]
    assert sorted(first.subscribed) == [TAGS, POSITION]
    assert bridge.stats()["connected"] is True

    bridge.publish_odometry(_sample(0))
    assert until(lambda: first.published)
    ((topic, payload),) = first.published
    message = GeneralSensorData.FromString(payload)
    od = message.odometry
    assert topic == ODOMETRY
    assert (message.sensor_name, message.sensor_id) == (SensorName.ODOMETRY, "odom")
    assert message.timestamp == 1_700_000_000_000
    assert [
        od.position.position.x, od.position.position.y,
        od.position.direction.x, od.position.direction.y,
        od.velocity.x, od.velocity.y, od.position_change.x, od.position_change.y,
        od.time_change_s, od.omega,
    ] == pytest.approx(
        [3.5, 1.25, math.cos(2.0), math.sin(2.0), 0.75, -0.5, 0.015, -0.01, 0.02, 0.625], abs=1e-6
    )  # fmt: skip
    assert until(lambda: counts() == (1, 0)), counts()

    first.send(POSITION, b"\xff not a RobotPosition")
    assert_pose_flows(first, 12.5, 6.25, 2.2)
    for _ in range(3):
        first.send(TAGS, _fix(1.0, 1.0, 0.0))
    assert until(lambda: bridge.stats()["tags_received"] == 3)
    assert bridge.pose_source.latest().x == pytest.approx(12.5), "tags are counted, not used"

    # The node says goodbye and keeps the socket open: what is published now cannot be delivered.
    first.begin_close()
    assert first.said_goodbye.wait(10.0)
    node.down()
    already = len(sends)
    for k in (1, 2, 3):
        bridge.publish_odometry(_sample(k))
    assert until(lambda: len(sends) == already + 3)
    first.cut()
    assert until(lambda: sum(counts()) == 4), counts()
    assert counts() == (1, 3), (
        "(sent, dropped) with the autobahn_client of uv.lock; the one patched by "
        "infra/pis/autobahn/patch_client.sh hides these drops and gives (4, 0)"
    )
    assert until(lambda: bridge.stats()["connected"] is False)
    assert until(lambda: bridge.pose_source.poll(0, 0) is None), "a pose outlived the link"

    # Today a sample published while the link is down is counted as sent: autobahn_client logs it
    # and returns, so the bridge sees no failure.
    for k in (4, 5, 6, 7):
        bridge.publish_odometry(_sample(k))
    assert until(lambda: sum(counts()) == 8), counts()
    assert counts() == (5, 3)
    assert len(node.connections) == 1
    assert _stamps(first) == [0]

    node.up()
    assert until(lambda: len(node.connections) == 2 and len(node.connections[1].subscribed) == 2)
    second = node.connections[1]
    assert sorted(second.subscribed) == [TAGS, POSITION]
    assert until(lambda: bridge.stats()["connected"] is True)
    assert_pose_flows(second, 4.75, 3.125, -1.1)
    second.send(TAGS, b"")
    assert until(lambda: bridge.stats()["tags_received"] == 4)
    bridge.publish_odometry(_sample(8))
    assert until(lambda: second.published)
    assert _stamps(second) == [8], "samples of the outage are not sent late"
    assert until(lambda: counts() == (6, 3)), counts()
