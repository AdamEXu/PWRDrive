"""NT-STARTUP-HARNESS: what the NT publisher thread does before the app publishes for the first time."""

from __future__ import annotations

import random
import threading
import time
from dataclasses import dataclass

import pytest
from nt_rig import stamped, started

from pwrdrive.config.models import Config, FuelConfig, RobotEntry
from pwrdrive.core.sim import Sim
from pwrdrive.fakerobot import nt_server

RELEASE_WAITS = 1_000
RELEASE_SECONDS = 0.5


@dataclass(frozen=True)
class Startup:
    waits_before_publish: int
    seconds_before_publish: float
    published: bool
    waits_after_publish: int  # in RELEASE_SECONDS, once the first state is out


def measure_startup(monkeypatch: pytest.MonkeyPatch) -> Startup:
    """Starts a server and publishes nothing until its reader has asked the mailbox for a state
    ``RELEASE_WAITS`` times or ``RELEASE_SECONDS`` have passed, whichever is first."""
    waits, enough = [0], threading.Event()
    real_wait = nt_server._StateBus.wait_newer

    def counted(bus, last_seq, timeout):
        waits[0] += 1
        if waits[0] >= RELEASE_WAITS:
            enough.set()
        return real_wait(bus, last_seq, timeout)

    monkeypatch.setattr(nt_server._StateBus, "wait_newer", counted)
    fuel = FuelConfig(pool_size=8, depot_count=0, chute_count=0, preload=0)
    sim = Sim(Config(robots=(RobotEntry(name="r0"),), fuel=fuel))
    state = sim.reset(0)
    with started(sim) as (server, client):
        begin = time.perf_counter()
        enough.wait(RELEASE_SECONDS)
        before, elapsed = waits[0], time.perf_counter() - begin
        stamp = random.uniform(1e3, 1e6)
        server.publish(stamped(state, stamp))
        published = client.owns(stamp)
        settled = waits[0]
        time.sleep(RELEASE_SECONDS)
        return Startup(before, elapsed, published, waits[0] - settled)


@pytest.mark.build("box")
def test_the_reader_spins_until_the_first_publish_and_waits_properly_after_it(monkeypatch):
    """Control for A-RT-4, which allows 2 waits: the mailbox starts at sequence 0 and its reader
    asks for anything newer than -1, so every wait returns at once with nothing."""
    seen = measure_startup(monkeypatch)
    assert seen.waits_before_publish >= RELEASE_WAITS, f"the start-up spin is gone: {seen}"
    assert seen.published, "the first state never reached a client"
    # The publisher waits 0.2 s at a time.
    assert 1 <= seen.waits_after_publish <= 10, f"the reader spins after a publish too: {seen}"
