"""Drives ``pwrdrive.app.cli.main`` from the outside: argv, SDL key state, sockets and files."""

from __future__ import annotations

import contextlib
import ctypes
import io
import math
import os
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Generator, Iterator
from dataclasses import dataclass, field
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
os.environ.setdefault("PWRDRIVE_NO_JOYSTICK", "1")

import cv2
import ntcore
import numpy as np
import pygame
import pytest

import pwrdrive.app.cli as cli
from pwrdrive.core.sim import Controls, Sim, State
from pwrdrive.fakerobot import nt_server
from pwrdrive.fakerobot.nt_server import FakeRobotNTServer
from pwrdrive.perception.bridge import FRAME_HDR, HANDSHAKE

REPO = Path(cli.__file__).resolve().parents[2]
PRE, AUTO, TELEOP = 0, 1, 2
CAMERAS = ("front_left", "front_right", "rear_left", "rear_right")
Script = Callable[["Session"], Generator[None, None, None]]


NO_FUEL = "pool_size = 8\ndepot_count = 0\nchute_count = 0\npreload = 0"


def write_config(
    path: Path,
    *,
    top: str = "",
    render: str = "",
    robots: str = "",
    fuel: str = NO_FUEL,
    size: tuple[int, int] = (320, 180),
) -> Path:
    """A small window, no loose fuel, and robot 0 on the keyboard unless told otherwise."""
    robots = robots or '[[robots]]\nname = "r0"\nalliance = "blue"\ncontrol = "human"\n'
    path.write_text(
        f"{top}\n[render]\nwidth = {size[0]}\nheight = {size[1]}\n{render}\n"
        f"[fuel]\n{fuel}\n{robots}"
    )
    return path


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def listening(port: int) -> bool:
    with socket.socket() as s:
        s.settimeout(1.0)
        return s.connect_ex(("127.0.0.1", port)) == 0


def run_process(*argv: str, cwd: Path, timeout: float = 120.0, **env: str):
    path = os.pathsep.join(p for p in (str(REPO), os.environ.get("PYTHONPATH", "")) if p)
    return subprocess.run(
        [sys.executable, "-m", "pwrdrive.app.cli", *map(str, argv)],
        cwd=cwd,
        env=os.environ | {"PYTHONPATH": path} | env,
        capture_output=True,
        text=True,
        timeout=timeout,
    )


class SdlKeys:
    """Writes SDL's own key-state array: posted events do not update it."""

    def __init__(self) -> None:
        lib = ctypes.CDLL(pygame.key.__file__)
        lib.SDL_GetKeyboardState.restype = ctypes.POINTER(ctypes.c_uint8)
        lib.SDL_GetScancodeFromKey.argtypes = [ctypes.c_int32]
        self._state = lib.SDL_GetKeyboardState(None)
        self._scancode = lib.SDL_GetScancodeFromKey
        self._held: set[int] = set()

    def hold(self, *keys: int) -> None:
        """Exactly these keys are down from now on."""
        for key in self._held | set(keys):
            self._state[self._scancode(key)] = int(key in keys)
        self._held = set(keys)


@dataclass
class Session:
    """One windowed run. ``states[i]`` is what tick i produced from ``controls[i]``."""

    keys: SdlKeys
    output: io.StringIO
    code: int | None = None
    sim: Sim | None = None
    states: list[State] = field(default_factory=list)
    controls: list[Controls] = field(default_factory=list)
    servers: list[FakeRobotNTServer] = field(default_factory=list)
    closed: list[FakeRobotNTServer] = field(default_factory=list)

    @property
    def text(self) -> str:
        return self.output.getvalue()

    def notes(self, *words: str) -> list[str]:
        return [ln for ln in self.text.splitlines()
                if ln.startswith("note:") and all(w in ln for w in words)]  # fmt: skip

    def press(self, key: int) -> None:
        pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=key))

    def window(self) -> np.ndarray:
        return np.transpose(pygame.surfarray.array3d(pygame.display.get_surface()), (1, 0, 2))


class FakePad:
    """One controller on the USB bus, as ``pygame.joystick`` reports it. ``inits`` counts how often
    the app asked SDL to look for controllers; the machine's real ones are never enumerated."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, *, forward: float) -> None:
        from pygame._sdl2 import controller

        self.inits = 0
        self._forward = forward

        def init() -> None:
            self.inits += 1

        monkeypatch.setattr(pygame.joystick, "init", init)
        monkeypatch.setattr(pygame.joystick, "get_init", lambda: self.inits > 0)
        monkeypatch.setattr(pygame.joystick, "get_count", lambda: 1)
        monkeypatch.setattr(pygame.joystick, "Joystick", lambda _index: self)
        monkeypatch.setattr(controller, "init", lambda: None)
        monkeypatch.setattr(controller, "is_controller", lambda _index: False)

    def init(self) -> None: ...

    def get_instance_id(self) -> int:
        return 7

    def get_name(self) -> str:
        return "Xbox Wireless Controller"

    def get_guid(self) -> str:
        return "guid"

    def get_numaxes(self) -> int:
        return 6

    def get_numbuttons(self) -> int:
        return 16

    def get_axis(self, axis: int) -> float:
        return {1: -self._forward, 2: -1.0, 4: -1.0, 5: -1.0}.get(axis, 0.0)

    def get_button(self, _button: int) -> int:
        return 0


def threads_named(prefix: str) -> list[str]:
    return sorted(t.name for t in threading.enumerate() if t.name.startswith(prefix))


def run_app(argv: list, script: Script, *, limit_s: float = 240.0) -> Session:
    """``main(argv)`` in this process. ``script`` resumes once per loop iteration, and the window
    is closed when it ends. The 50 Hz wait is dropped, nothing else. An app that dies fails the
    test: staying up is part of every claim made here."""
    session = Session(SdlKeys(), io.StringIO())
    real_step, real_clock = Sim.step, pygame.time.Clock
    real_start, real_close = FakeRobotNTServer.start, FakeRobotNTServer.close
    deadline = time.monotonic() + limit_s
    plan = script(session)
    done = False

    def step(sim, controls):
        session.sim = sim
        session.controls.append(Controls(**{k: np.copy(v) for k, v in vars(controls).items()}))
        state = real_step(sim, controls)
        session.states.append(state.copy())
        return state

    def start(server):
        real_start(server)
        session.servers.append(server)

    def close(server):
        real_close(server)
        session.closed.append(server)

    class Clock:
        def __init__(self):
            self._real = real_clock()

        def tick(self, _fps=0):
            nonlocal done
            if not done:
                assert time.monotonic() < deadline, f"script did not end in {limit_s} s"
                try:
                    next(plan)
                except StopIteration:
                    done = True
                    pygame.event.post(pygame.event.Event(pygame.QUIT))
            return self._real.tick()

    with pytest.MonkeyPatch.context() as mp, contextlib.redirect_stdout(session.output):
        mp.setattr(Sim, "step", step)
        mp.setattr(FakeRobotNTServer, "start", start)
        mp.setattr(FakeRobotNTServer, "close", close)
        mp.setattr(pygame.time, "Clock", Clock)
        if nt_server.NT4_DEFAULT_PORT == 5810:  # a real robot's port: never bound by a test
            mp.setattr(nt_server, "NT4_DEFAULT_PORT", free_port())
        try:
            session.code = cli.main([str(a) for a in argv])
        except Exception as exc:
            if isinstance(exc, AssertionError):
                raise
            raise AssertionError(f"the app died with {type(exc).__name__}") from exc
        finally:
            session.keys.hold()
    return session


def ticks(n: int) -> Generator[None, None, None]:
    for _ in range(n):
        yield


def until(condition: Callable[[], bool], what: str, seconds: float = 120.0):
    end = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < end, f"waited {seconds} s for {what}"
        yield


def jpegs(folder: Path, camera: str = CAMERAS[-1]) -> list[Path]:
    return sorted(folder.glob(f"{camera}_*.jpg"))


@contextlib.contextmanager
def nt_client(port: int) -> Iterator[Callable[[str], list[float]]]:
    """Reads a double array topic of the server on ``port``; [] while it has no value."""
    inst = ntcore.NetworkTableInstance.create()
    inst.startClient4("test")
    inst.setServer("127.0.0.1", port)
    subs: dict[str, object] = {}

    def read(name: str) -> list[float]:
        if name not in subs:
            subs[name] = inst.getDoubleArrayTopic(f"/AdvantageKit/RealOutputs/{name}").subscribe([])
        return list(subs[name].get())

    try:
        yield read
    finally:
        inst.stopClient()
        ntcore.NetworkTableInstance.destroy(inst)


class PiNetwork:
    """The emulated Pi network as the app's sockets see it. Every connect to 192.168.252.x is
    recorded, then reaches a local stand-in (``up``) or fails as an unplugged network does. Nothing
    ever leaves this machine."""

    PREFIX = "192.168.252."
    POSE = (12.5, 6.25)

    def __init__(self, *, up: bool) -> None:
        self.up = up
        self.attempts: list[tuple[str, int]] = []
        self.topics: list[str] = []
        self.frames: dict[tuple[str, int], list[bytes]] = {}
        self._local: dict[tuple[str, int], int] = {}
        self._servers: list = []
        self._patch = pytest.MonkeyPatch()

    def __enter__(self) -> PiNetwork:
        if self.up:
            self._serve_autobahn(("192.168.252.2", 8080))
            for host in ("192.168.252.3", "192.168.252.4"):
                for port in (5010, 5011):
                    self._serve_camera((host, port))
        real_connect = socket.socket.connect

        def connect(sock, address):
            if isinstance(address, tuple) and str(address[0]).startswith(self.PREFIX):
                self.attempts.append(address[:2])
                if address[:2] not in self._local:
                    raise OSError(51, "Network is unreachable")
                address = ("127.0.0.1", self._local[address[:2]])
            return real_connect(sock, address)

        self._patch.setattr(socket.socket, "connect", connect)
        return self

    def __exit__(self, *_exc) -> None:
        self._patch.undo()
        for server in self._servers:
            server.close() if isinstance(server, socket.socket) else server.shutdown()

    def _serve_autobahn(self, address: tuple[str, int]) -> None:
        from autobahn_client.proto.message_pb2 import (
            AbstractMessage,
            MessageType,
            PublishMessage,
            TopicMessage,
        )
        from websockets.exceptions import ConnectionClosed
        from websockets.sync.server import serve

        from pwrdrive.fakerobot.autobahn_bridge import ROBOT_POSITION_TOPIC
        from pwrdrive.perception.proto.util.position_pb2 import RobotPosition

        fix = RobotPosition()
        fix.position_2d.position.x, fix.position_2d.position.y = self.POSE
        fix.position_2d.direction.x, fix.position_2d.direction.y = math.cos(1.0), math.sin(1.0)
        reply = PublishMessage(
            message_type=MessageType.PUBLISH,
            topic=ROBOT_POSITION_TOPIC,
            payload=fix.SerializeToString(),
        ).SerializeToString()

        def talk(ws) -> None:
            wants_pose = False
            with contextlib.suppress(ConnectionClosed):
                for raw in ws:
                    kind = AbstractMessage.FromString(raw).message_type
                    if kind == MessageType.SUBSCRIBE:
                        wants_pose |= TopicMessage.FromString(raw).topic == ROBOT_POSITION_TOPIC
                    elif kind == MessageType.PUBLISH:
                        self.topics.append(PublishMessage.FromString(raw).topic)
                        if wants_pose:
                            ws.send(reply)

        server = serve(talk, "127.0.0.1", 0)
        self._servers.append(server)
        self._local[address] = server.socket.getsockname()[1]
        threading.Thread(target=server.serve_forever, daemon=True).start()

    def _serve_camera(self, address: tuple[str, int]) -> None:
        listener = socket.create_server(("127.0.0.1", 0))
        self._servers.append(listener)
        self._local[address] = listener.getsockname()[1]
        frames = self.frames.setdefault(address, [])

        def exactly(conn, n: int) -> bytes:
            data = b""
            while len(data) < n:
                chunk = conn.recv(n - len(data))
                if not chunk:
                    raise ConnectionError
                data += chunk
            return data

        def receive() -> None:
            with contextlib.suppress(OSError):
                while True:
                    conn, _ = listener.accept()
                    with conn, contextlib.suppress(OSError):
                        exactly(conn, HANDSHAKE.size)
                        while True:
                            size, _stamp = FRAME_HDR.unpack(exactly(conn, FRAME_HDR.size))
                            frames.append(exactly(conn, size))

        threading.Thread(target=receive, daemon=True).start()


def decode(jpeg: bytes) -> np.ndarray:
    return cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
