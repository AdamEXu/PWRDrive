"""A ``FakeRobotNTServer`` on a free port, read over the wire by an NT4 client that is proven to be
talking to that server: ntcore never says that a port was taken."""

from __future__ import annotations

import contextlib
import random
import socket
import struct
import time
from collections.abc import Callable, Iterator
from dataclasses import replace

import ntcore

from pwrdrive.core.sim import Sim, State
from pwrdrive.fakerobot.nt_server import FakeRobotNTServer

ROOT = "/AdvantageKit/RealOutputs"
HUD = "/matchhud/state"
ELAPSED = f"{ROOT}/MatchStatus/ElapsedSeconds"
CLOCK = f"{ROOT}/MatchStatus/ClockSeconds"
PATIENCE = 20.0

# A destroyed ntcore instance gives its number to the next one, and FakeRobotNTServer.close() leaves
# its publishers alive: collected later, they unpublish topics of whoever has the number then. The
# same goes for subscribers.
_NEVER_COLLECTED: list[object] = []


def free_port() -> int:
    while True:
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        if port not in (5810, 6810):
            return port


def until(ready: Callable[[], object], seconds: float = PATIENCE) -> bool:
    deadline = time.perf_counter() + seconds
    while not ready():
        if time.perf_counter() > deadline:
            return False
        time.sleep(0.005)
    return True


def stamped(state: State, stamp: float, *, tick: int = 0) -> State:
    """state with a number on both match clocks that says which server a reading came from."""
    match = replace(state.match.copy(), elapsed=stamp, clock=stamp)
    return replace(state.copy(), tick=tick, match=match)


class Client:
    def __init__(self, port: int) -> None:
        self.inst = ntcore.NetworkTableInstance.create()
        self.inst.startClient4(f"nt-rig-{port}")
        self.inst.setServer("127.0.0.1", port)
        options = ntcore.PubSubOptions(topicsOnly=True)
        self._announcements = ntcore.MultiSubscriber(self.inst, ["/"], options)
        self._latest: dict[str, ntcore.GenericSubscriber] = {}
        self._subs: list[ntcore.GenericSubscriber] = []
        _NEVER_COLLECTED.append(self)

    def _subscribe(self, topic: str, type_string: str, **options):
        options = ntcore.PubSubOptions(periodic=0.01, **options)
        sub = self.inst.getTopic(topic).genericSubscribe(type_string, options)
        self._subs.append(sub)
        return sub

    def every_value(self, topic: str, type_string: str):
        """A subscriber whose ``readQueue`` misses nothing."""
        return self._subscribe(
            topic, type_string, sendAll=True, keepDuplicates=True, pollStorage=100_000
        )

    def topics(self) -> dict[str, str]:
        """Name and type of every topic announced so far, without the struct schemas."""
        found = {t.name: t.type_str for t in self.inst.getTopicInfo()}
        return {t: k for t, k in found.items() if not t.startswith("/.schema/")}

    def read(self, topic: str, type_string: str):
        """The latest value, None before the first. A struct is unpacked here, not by wpimath:
        Pose2d, Pose3d and ChassisSpeeds are little endian doubles and nothing else."""
        if topic not in self._latest:
            self._latest[topic] = self._subscribe(topic, type_string)
        value = self._latest[topic].get()
        if not value.isValid():
            return None
        raw = value.value()
        if type_string.startswith("struct:"):
            return list(struct.unpack(f"<{len(raw) // 8}d", raw))
        return list(raw) if type_string.endswith("[]") else raw

    def owns(self, stamp: float) -> bool:
        return until(
            lambda: stamp in (self.read(ELAPSED, "double"), self.read(CLOCK, "double")), 60.0
        )

    def close(self) -> None:
        self.inst.stopClient()
        ntcore.NetworkTableInstance.destroy(self.inst)


@contextlib.contextmanager
def started(sim: Sim, **kwargs) -> Iterator[tuple[FakeRobotNTServer, Client]]:
    port = free_port()
    server = FakeRobotNTServer(sim, port=port, **kwargs)
    _NEVER_COLLECTED.append(server)
    server.start()
    client = Client(port)
    try:
        yield server, client
    finally:
        client.close()
        server.close()


@contextlib.contextmanager
def serving(sim: Sim, **kwargs) -> Iterator[tuple[FakeRobotNTServer, Client]]:
    """``started``, after the client has read back a random stamp published by this very server."""
    with started(sim, **kwargs) as (server, client):
        stamp = random.uniform(1e3, 1e6)
        server.publish(stamped(sim.state(), stamp))
        assert client.owns(stamp), "the client never read this server's own stamp"
        yield server, client
