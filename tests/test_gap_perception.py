"""The AprilTag kill switch, measured in the pixels of the tags, and the perception status line."""

from __future__ import annotations

import contextlib
import json
import math
import os
import re
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path

os.environ["SDL_VIDEODRIVER"] = "dummy"
os.environ["SDL_AUDIODRIVER"] = "dummy"
os.environ["PWRDRIVE_NO_JOYSTICK"] = "1"

import cv2
import numpy as np
import pygame
import pytest
from cli_rig import PiNetwork, decode

from pwrdrive.app.cli import _try_build_visual
from pwrdrive.config import load_config
from pwrdrive.config.models import RobotEntry
from pwrdrive.core.sim import Sim
from pwrdrive.perception.calibration import CAMERA_CALIB
from pwrdrive.perception.orchestrator import (
    PerceptionStack,
    PerceptionStackConfig,
    run_perception_headless,
)
from pwrdrive.render.pipeline import RenderPipeline

pytestmark = pytest.mark.build("cad")

FIELD_MAP = Path(__file__).parent.parent / "assets" / "field" / "2026-rebuilt-welded.json"
TAG_M, PANEL_M = 0.1651, 0.2667
ROBOT = (1.8, 2.2, 0.0)
MOUNTS = {
    "front_left": (0.0813, 0.324, 0.4747, 45.0),
    "front_right": (0.136, -0.324, 0.4937, -52.904),
    "rear_left": (-0.0813, 0.324, 0.2527, 135.0),
    "rear_right": (-0.297, -0.297, 0.2527, 225.0),
}
SEEN = {
    "front_left": [25, 26],
    "front_right": [28],
    "rear_left": [31, 32],
    "rear_right": [29, 30],
}
SEEN_BY_THE_DRIVER = [23, 25, 26, 28]
PATIENCE_S = 120.0


def wait(ready: Callable[[], object], what: str) -> None:
    end = time.monotonic() + PATIENCE_S
    while not ready():
        assert time.monotonic() < end, f"waited {PATIENCE_S} s for {what}"
        time.sleep(0.002)


def cad_config():
    config = load_config(None)
    fuel = {"pool_size": 8, "depot_count": 0, "chute_count": 0, "preload": 0}
    robot = RobotEntry(name="robot0", alliance="blue", control="idle", start_pose=ROBOT)
    return config.model_copy(
        update={
            "render": config.render.model_copy(update={"meshes": True}),
            "fuel": config.fuel.model_copy(update=fuel),
            "robots": (robot,),
        }
    )


@pytest.fixture(scope="module")
def sim() -> Sim:
    config = cad_config()
    visual = _try_build_visual(config)
    assert visual is not None, "the CAD build is missing: run `make assets`"
    return Sim(config, visual=visual)


# ---------------------------------------------------------------------------------------- PER-03


def tag_corners(edge: float) -> dict[int, np.ndarray]:
    """Lower right, lower left, upper left, upper right (the reader's order) of a square of ``edge``
    on every tag, as somebody in front of it sees them."""
    corners = {}
    for tag in json.loads(FIELD_MAP.read_text())["tags"]:
        t, q = tag["pose"]["translation"], tag["pose"]["rotation"]["quaternion"]
        yaw = 2 * math.atan2(q["Z"], q["W"])
        left = np.array([math.sin(yaw), -math.cos(yaw), 0.0]) * edge / 2
        up = np.array([0.0, 0.0, edge / 2])
        middle = np.array([t["x"], t["y"], t["z"]])
        corners[tag["ID"]] = middle + [-up - left, -up + left, up + left, up - left]
    return corners


def camera_pixels(camera: str, points: np.ndarray) -> np.ndarray | None:
    x, y, z, yaw = MOUNTS[camera]
    yaw = math.radians(yaw)
    d = points - [ROBOT[0] + x, ROBOT[1] + y, z]
    ahead = d[:, 0] * math.cos(yaw) + d[:, 1] * math.sin(yaw)
    right = d[:, 0] * math.sin(yaw) - d[:, 1] * math.cos(yaw)
    if (np.abs(right) > 1.2 * ahead).any():
        return None
    # Today the exported picture is centred on (400, 300). The calibration that the Pis undo it with
    # has its centre up to 40 pixels lower.
    K = CAMERA_CALIB[camera].K.copy()
    shift = K[:2, 2] - (400, 300)
    rays = np.stack([right, -d[:, 2], ahead], axis=1)
    return cv2.projectPoints(rays, np.zeros(3), np.zeros(3), K, CAMERA_CALIB[camera].dist)[0][
        :, 0
    ] - shift


def driver_pixels(points: np.ndarray) -> np.ndarray:
    """1600x900 from the middle of the blue wall: 0.75 m behind it, 2.2 m up, 100 degrees wide,
    aimed at the carpet 6.004 m into the field."""
    ahead, left, up = points[:, 0] + 0.75, points[:, 1] - 8.069 / 2, points[:, 2] - 2.2
    down = math.atan2(2.2, 6.004 + 0.75)
    depth = ahead * math.cos(down) - up * math.sin(down)
    height = ahead * math.sin(down) + up * math.cos(down)
    focal = 800 / math.tan(math.radians(50))
    return np.stack([800 - focal * left / depth, 450 - focal * height / depth], axis=1)


def tags_in(frame: np.ndarray) -> dict[int, np.ndarray]:
    """Id and corners of the tags that OpenCV's own tag36h11 reader finds."""
    family = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    corners, ids, _ = cv2.aruco.ArucoDetector(family).detectMarkers(grey)
    if ids is None:
        return {}
    return {int(i): c.reshape(4, 2) for i, c in zip(ids.ravel(), corners, strict=True)}


def mask_of(frame: np.ndarray, polygon: np.ndarray, grow: int = 0) -> np.ndarray:
    mask = np.zeros(frame.shape[:2], np.uint8)
    cv2.fillConvexPoly(mask, np.round(polygon).astype(np.int32), 1)
    return cv2.dilate(mask, np.ones((2 * grow + 1, 2 * grow + 1), np.uint8)) == 1


def contrast(frame: np.ndarray, polygon: np.ndarray) -> float:
    grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)[mask_of(frame, polygon)]
    return float(np.ptp(np.percentile(grey, [5, 95])))


@dataclass
class Views:
    """The four exported frames and the driver's window, all BGR, of one unmoving state."""

    stack: PerceptionStack
    pipeline: RenderPipeline
    state: object
    exported: dict[str, list[np.ndarray]]
    export_worker: object

    def look(self, *, tags: bool) -> tuple[dict[str, np.ndarray], np.ndarray]:
        self.stack.set_tags_visible(tags)
        # Twice: with a shared model the first window frame may be drawn before the switch acts.
        for _ in range(2):
            self.pipeline.topdown_frames.take()
            count = {camera: len(self.exported[camera]) for camera in MOUNTS}
            self.stack.publish_snapshot(self.state)
            self.pipeline.publish(self.state)
            wait(lambda n=count: self._drawn(n), "the four cameras and the window")
            window = self.pipeline.topdown_frames.take().payload
        rgb = np.transpose(pygame.surfarray.array3d(window), (1, 0, 2))
        return {c: self.exported[c][-1] for c in MOUNTS}, rgb[:, :, ::-1].copy()

    def _drawn(self, count: dict[str, int]) -> bool:
        self.stack.check_health()
        self.pipeline.check_health()
        assert self.export_worker is None or self.export_worker.error is None
        return self.pipeline.topdown_frames.peek() is not None and all(
            len(self.exported[c]) > count[c] for c in MOUNTS
        )


class NoBridge:
    def start(self, timeout: float) -> None: ...

    def close(self) -> None: ...


@contextlib.contextmanager
def views(sim: Sim, *, windowed: bool) -> Iterator[Views]:
    """``windowed`` wires the export as ``pwrdrive run --perception`` does, else as --headless."""
    exported: dict[str, list[np.ndarray]] = {camera: [] for camera in MOUNTS}

    class Sink:
        def push(self, camera, frame, _t):
            exported[camera].append(frame)

    state = sim.reset(0)
    config = PerceptionStackConfig(nt=False)
    stack = PerceptionStack(sim, config, sink=Sink(), bridge=NoBridge())
    pipeline = RenderPipeline(sim, view="driver")
    worker = None
    try:
        if windowed:
            worker = stack.attach(pipeline)
            worker.start()
        else:
            stack.start_headless()
        pipeline.start()
        yield Views(stack, pipeline, state, exported, worker)
    finally:
        pipeline.close()
        if worker is not None:
            worker.stop()
        stack.close()


def test_tag_kill_switch_removes_tags_from_exported_pixels_only(sim):
    groups = sim.model.geom_group.copy()
    with views(sim, windowed=False) as v:
        cameras, window = v.look(tags=True)
        cameras_off, window_off = v.look(tags=False)
        assert np.array_equal(sim.model.geom_group, groups), "the switch reached the sim's model"
        cameras_again, window_again = v.look(tags=True)

    black, panel = tag_corners(TAG_M), tag_corners(PANEL_M)
    for camera, ids in SEEN.items():
        on, off = cameras[camera], cameras_off[camera]
        found = tags_in(on)
        assert sorted(found) == ids, camera
        assert tags_in(off) == {}, f"{camera} still shows a tag"
        for i in ids:
            here = camera_pixels(camera, black[i])
            assert found[i] == pytest.approx(here, abs=3), f"tag {i} is not where {camera} has it"
            assert contrast(on, here) > 60, f"tag {i} in {camera}"
            assert contrast(off, here) < 10, f"something is left of tag {i} in {camera}"
        changed = (on != off).any(axis=2)
        for corners in panel.values():
            if (polygon := camera_pixels(camera, corners)) is not None:
                changed &= ~mask_of(on, polygon, grow=3)
        assert not changed.any(), f"{camera} lost more than its tags"
        assert np.array_equal(cameras_again[camera], on), f"{camera} did not get its tags back"

    assert np.array_equal(window_off, window), "the switch reached the window"
    assert np.array_equal(window_again, window)
    found = tags_in(window_off)
    assert sorted(found) == SEEN_BY_THE_DRIVER
    for i, corners in found.items():
        assert corners == pytest.approx(driver_pixels(black[i]), abs=3), f"tag {i} in the window"
        assert contrast(window_off, driver_pixels(black[i])) > 60


def test_tag_kill_switch_of_a_windowed_run_leaves_the_tags_in_the_window(sim):
    with views(sim, windowed=True) as v:
        cameras, window = v.look(tags=True)
        assert {c: sorted(tags_in(f)) for c, f in cameras.items()} == SEEN
        assert sorted(tags_in(window)) == SEEN_BY_THE_DRIVER
        cameras, window = v.look(tags=False)
    assert not any(tags_in(f) for f in cameras.values()), "the switch did nothing"
    lost = sorted(set(SEEN_BY_THE_DRIVER) - set(tags_in(window)))
    assert lost == [], f"the window lost tags {lost}"


def test_headless_run_hides_the_tags_from_t_off_until_t_on(capsys):
    ticks, hidden = 30, range(10, 20)
    received = {}

    def stand_still(t: float) -> tuple[float, float, float]:
        k = round(t / 0.02)
        wait(lambda: min(map(len, received.values())) >= k, f"the frames of tick {k - 1}")
        assert {len(f) for f in received.values()} == {k}, "one frame a tick for each camera"
        return 0.0, 0.0, 0.0

    with PiNetwork(up=True) as network:
        received.update(network.frames)
        assert len(received) == 4
        records = run_perception_headless(
            cad_config(),
            ticks * 0.02,
            stack_config=PerceptionStackConfig(nt=False),
            command_fn=stand_still,
            kill_switch=(0.2, 0.4),
            status_every_s=0.2,
        )

    addresses = {
        "front_left": ("192.168.252.3", 5010),
        "rear_left": ("192.168.252.3", 5011),
        "front_right": ("192.168.252.4", 5010),
        "rear_right": ("192.168.252.4", 5011),
    }
    black = tag_corners(TAG_M)
    for camera, address in addresses.items():
        assert len(received[address]) >= ticks - 1, "the last frame may be cut off by the end"
        for k, jpeg in enumerate(received[address]):
            frame = decode(jpeg)
            seen = [contrast(frame, camera_pixels(camera, black[i])) for i in SEEN[camera]]
            if k in hidden:
                assert max(seen) < 10 and tags_in(frame) == {}, f"{camera} shows a tag at tick {k}"
            else:
                assert min(seen) > 60 and tags_in(frame), f"{camera} shows no tag at tick {k}"

    assert [r.tags_visible for r in records] == [k not in hidden for k in range(ticks)]
    lines = re.findall(r"\[ *(\S+)s\] (perception: .*)", capsys.readouterr().out)
    assert [t for t, _ in lines] == ["0.2", "0.4"]
    assert "warming up" in lines[0][1]
    reading = STATUS.fullmatch(lines[1][1])
    assert reading and reading["link"] == "up"
    assert all(float(reading[f]) > 0 for f in ("fl", "fr", "rl", "rr", "poses", "odom"))


# ---------------------------------------------------------------------------------------- PER-04

STATUS = re.compile(
    r"perception: frames/s \[fl:(?P<fl>\d+) fr:(?P<fr>\d+) rl:(?P<rl>\d+) rr:(?P<rr>\d+)\]"
    r" \| tags/s (?P<tags>\d+\.\d) \| poses/s (?P<poses>\d+\.\d) \| odom/s (?P<odom>\d+)"
    r" \| last pose (?:(?P<age_ms>\d+)ms|never) \| autobahn (?P<link>up|DOWN)"
)


class Pis(PiNetwork):
    """The Pi network with a node that says only what the test tells it to."""

    NODE = ("192.168.252.2", 8080)

    def _serve_autobahn(self, address):
        from autobahn_client.proto.message_pb2 import AbstractMessage, MessageType, TopicMessage
        from websockets.exceptions import ConnectionClosed
        from websockets.sync.server import serve

        self.odometry = 0
        self.subscribers = {}

        def talk(ws) -> None:
            with contextlib.suppress(ConnectionClosed):
                for raw in ws:
                    kind = AbstractMessage.FromString(raw).message_type
                    if kind == MessageType.SUBSCRIBE:
                        self.subscribers[TopicMessage.FromString(raw).topic] = ws
                    elif kind == MessageType.PUBLISH:
                        self.odometry += 1

        server = serve(talk, "127.0.0.1", 0)
        self._servers.append(server)
        self._local[address] = server.socket.getsockname()[1]
        threading.Thread(target=server.serve_forever, daemon=True).start()

    def say(self, topic: str, payload: bytes) -> None:
        from autobahn_client.proto.message_pb2 import MessageType, PublishMessage

        message = PublishMessage(message_type=MessageType.PUBLISH, topic=topic, payload=payload)
        self.subscribers[topic].send(message.SerializeToString())

    def unplug_the_node(self) -> None:
        del self._local[self.NODE]
        for ws in set(self.subscribers.values()):
            ws.close()


@dataclass
class Reading:
    before: float
    after: float
    fields: dict[str, str | None]

    @property
    def age_s(self) -> float:
        return int(self.fields["age_ms"]) / 1000


def read(stack: PerceptionStack) -> Reading:
    before = time.time()
    line = stack.status_line()
    after = time.time()
    match = STATUS.fullmatch(line)
    assert match, line
    return Reading(before, after, match.groupdict())


def assert_rates(start: Reading, end: Reading, **counts: int) -> None:
    """The printed rates are these counts over the time between the two lines."""
    shortest, longest = end.before - start.after, end.after - start.before
    for name in ("fl", "fr", "rl", "rr", "tags", "poses", "odom"):
        count, printed = counts.get(name, 0), float(end.fields[name])
        half = 0.0501 if name in ("tags", "poses") else 0.501
        assert count / longest - half <= printed <= count / shortest + half, (
            f"{name}/s reads {printed} for {count} in {shortest:.3f} s"
        )


def test_status_line_reports_frames_tags_poses_rates_age_and_link(sim):
    from pwrdrive.core.sim import Controls
    from pwrdrive.perception.proto.util.position_pb2 import RobotPosition

    pose = RobotPosition()
    pose.position_2d.position.x, pose.position_2d.direction.x = 3.0, 1.0
    cameras = {"fl": "front_left", "fr": "front_right", "rl": "rear_left", "rr": "rear_right"}
    sim.reset(0)
    with Pis(up=True) as network:
        stack = PerceptionStack(sim, PerceptionStackConfig(nt=False))
        try:
            stack.start(connect_timeout=PATIENCE_S)
            stack.start_headless()
            wait(lambda: len(network.subscribers) == 2, "both subscriptions")

            def sent(camera: str) -> int:
                return stack.sink.stats()["cameras"][camera]["sent"]

            before = time.time()
            assert stack.status_line() == "perception: warming up (rates need two samples)"
            opened = Reading(before, time.time(), {})

            for frame in range(1, 7):
                for _ in range(3):
                    state = sim.step(Controls.zeros(1))
                    stack.on_tick(state)
                stack.publish_snapshot(state)
                wait(lambda n=frame: all(sent(c) == n for c in cameras.values()), "a frame each")
                stack.check_health()
            assert [len(f) for f in network.frames.values()] == [6] * 4
            wait(lambda: stack.bridge.stats()["odometry_sent"] == 18, "the odometry to be sent")
            wait(lambda: network.odometry == 18, "the odometry to arrive")
            running = read(stack)
            assert_rates(opened, running, fl=6, fr=6, rl=6, rr=6, odom=18)
            assert running.fields["age_ms"] is None, "no pose yet: never"
            assert running.fields["link"] == "up"

            # A different number for every field, so that none can pass for another.
            extra = {"fl": 10, "fr": 20, "rl": 30, "rr": 40}
            picture = np.zeros((600, 800, 3), np.uint8)
            for key, camera in cameras.items():
                for n in range(extra[key]):
                    stack.sink.push(camera, picture, time.time())
                    wait(lambda c=camera, n=n: sent(c) == 6 + n + 1, f"a frame of {camera}")
            for _ in range(7):
                network.say("apriltag/tag", b"")
            for _ in range(3):
                posed = time.time()
                network.say("pos-extrapolator/robot-position", pose.SerializeToString())
            wait(lambda: stack.bridge.stats()["tags_received"] == 7, "the tags")
            wait(lambda: stack.bridge.stats()["poses_received"] == 3, "the poses")
            fed = read(stack)
            assert_rates(running, fed, **extra, tags=7, poses=3)
            assert 0.0 <= fed.age_s <= fed.after - posed + 0.001

            time.sleep(0.4)
            silent = read(stack)
            assert_rates(fed, silent)
            grown = silent.age_s - fed.age_s
            assert silent.before - fed.after - 0.001 <= grown <= silent.after - fed.before + 0.001
            assert grown > 0.39
            assert silent.fields["link"] == "up"

            network.unplug_the_node()
            wait(lambda: not stack.bridge.stats()["connected"], "the link to go down")
            cut = read(stack)
            assert cut.fields["link"] == "DOWN"
            assert_rates(silent, cut)
            assert cut.age_s >= silent.age_s
        finally:
            stack.close()
