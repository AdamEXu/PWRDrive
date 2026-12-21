"""Connects to a running simulator over NT4 as the dashboard would and checks what it reads."""

import json
import math
import socket
import struct
import subprocess
import sys
import time

import ntcore
import numpy as np
import pytest

from pwrdrive.dash_sim import contract as c
from pwrdrive.dash_sim import record
from pwrdrive.dash_sim.world import DEFAULT_DRIVER

pytestmark = pytest.mark.skipif(not DEFAULT_DRIVER.exists(), reason="driver.npz is missing")

CYCLE = "PARKED:4,FSD:6,HUMAN:6"
READ_S = 15.0


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="module")
def session(tmp_path_factory):
    port = free_port()
    wpilog = tmp_path_factory.mktemp("nt") / "run.wpilog"
    sim = subprocess.Popen(
        [sys.executable, "-m", "pwrdrive.dash_sim", "--port", str(port), "--cycle", CYCLE,
         "--teleop-clock", "140", "--seed", "4", "--seconds", "120", "--record", str(wpilog)],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )  # fmt: skip
    inst = ntcore.NetworkTableInstance.create()
    try:
        opts = ntcore.PubSubOptions(
            sendAll=True, pollStorage=5000, periodic=0.01, keepDuplicates=True
        )
        raw = {n: inst.getRawTopic(n).subscribe(c.TOPICS[n].type_string, b"", opts)
               for n in (c.STATE, c.CLOCK, c.MOTION, c.PATH)}  # fmt: skip
        hello = inst.getIntegerArrayTopic(c.HELLO).subscribe([], opts)
        ack = inst.getIntegerArrayTopic(c.ACK).subscribe([], opts)
        options = inst.getStringArrayTopic(c.AUTO_OPTIONS).subscribe([], opts)
        selected = inst.getStringTopic(c.AUTO_SELECTED).subscribe("", opts)
        schemas = {s.name: inst.getRawTopic(f"/.schema/{s.type_string}").subscribe(
            "structschema", b"") for s in c.STRUCTS}  # fmt: skip
        cmd = inst.getStringArrayTopic(c.CMD).publish(ntcore.PubSubOptions(sendAll=True))
        inst.setServer("127.0.0.1", port)
        inst.startClient4("dash-sim-test")
        deadline = time.monotonic() + 90
        while not hello.get():
            if time.monotonic() > deadline or sim.poll() is not None:
                pytest.fail("no /dash/hello from the simulator")
            time.sleep(0.05)
        connected = time.monotonic()
        boot = hello.get()[4]
        got = {n: [] for n in raw} | {"ack": [], "selected": [], "lag": []}
        plan = [(1.0, [str(boot), "11", "auto.select", "Middle"]),
                (2.0, [str(boot), "11", "auto.select", "Left"]),
                (2.5, [str(boot + 1), "12", "auto.select", "Left"]),
                (2.7, [str(boot), "13", "auto.select", "Nowhere"]),
                (2.9, [str(boot), "x", "auto.select", "Left"]),
                (3.0, [str(boot), "0", "auto.select", "Left"]),
                (3.1, [str(boot), "14", "drive.turbo"]),
                (3.2, ["boot", "15", "auto.select", "Left"]),
                (3.3, [str(boot), "15", "auto.select", "Left"])]  # fmt: skip
        while time.monotonic() - connected < READ_S:
            t = time.monotonic() - connected
            while plan and plan[0][0] <= t:
                cmd.set(plan.pop(0)[1])
            now = ntcore._now()
            for n, sub in raw.items():
                for v in sub.readQueue():
                    got[n].append((v.serverTime, v.value))
                    got["lag"].append(now - v.time)
            got["ack"] += [list(v.value) for v in ack.readQueue()]
            got["selected"] += [v.value for v in selected.readQueue()]
            time.sleep(0.01)
        types = {n: inst.getTopic(n).getTypeString() for n in c.TOPICS}
        out = {
            "got": got,
            "hello": list(hello.get()),
            "types": types,
            "schemas": {k: bytes(s.get()).decode() for k, s in schemas.items()},
            "options": list(options.get()),
        }
        sim.terminate()
        sim.wait(timeout=20)
        yield out | {"record": record.read(wpilog)}
    finally:
        ntcore.NetworkTableInstance.destroy(inst)
        sim.terminate()
        sim.wait(timeout=20)


def test_hello_and_types(session):
    h = session["hello"]
    assert h[:4] == [1, 1, 2027, 0] and h[5] == 15 and 0 <= h[4] < 2**31
    for name, topic in c.TOPICS.items():
        assert session["types"][name] == topic.type_string, name
    assert session["schemas"] == {s.name: s.schema for s in c.STRUCTS}
    assert session["options"] == ["Left", "Middle", "Right"]


def test_state_switches(session):
    drives = [c.unpack_state(v)[0] for _, v in session["got"][c.STATE]]
    assert drives[drives.index(c.Drive.FSD) :][:2] == [c.Drive.FSD, c.Drive.HUMAN]
    assert 0 not in drives


def rate(times) -> float:
    t = np.asarray(times) / 1e6
    return (len(t) - 1) / (t[-1] - t[0])


def test_measured_rates(session):
    g = session["got"]
    states = {t: c.unpack_state(v)[0] for t, v in g[c.STATE]}
    fsd_at = min(t for t, d in states.items() if d == c.Drive.FSD)
    motion = [t for t, _ in g[c.MOTION]]
    enabled = [t for t in motion if t >= fsd_at]
    parked = [t for t in motion if t < fsd_at]
    assert rate(enabled) == pytest.approx(50, rel=0.03)
    if len(parked) > 2:
        assert rate(parked) == pytest.approx(5, rel=0.1)
    paths = [t for t, v in g[c.PATH] if v]
    assert rate(paths) == pytest.approx(10, rel=0.05)
    clocks = [(t, c.unpack_clock(v)) for t, v in g[c.CLOCK]]
    ticking = [t for t, v in clocks if v[0] == c.Period.TELEOP]
    assert rate(ticking) == pytest.approx(1, rel=0.05)
    print(f"motion {rate(enabled):.2f} Hz enabled, {rate(parked) if len(parked) > 2 else 0:.2f} "
          f"Hz parked; path {rate(paths):.2f} Hz; clock {rate(ticking):.3f} Hz")  # fmt: skip
    gaps = np.diff(enabled) / 1e3
    assert gaps.max() < 25


def test_timestamps_are_fresh(session):
    lag = np.array(session["got"]["lag"]) / 1e3
    assert lag.min() > -50 and np.percentile(lag, 99) < 500


def test_path_spacing_and_meaning(session):
    g = session["got"]
    motion = {t: c.unpack_motion(v) for t, v in g[c.MOTION]}
    states = sorted((t, c.unpack_state(v)[0]) for t, v in g[c.STATE])
    fsd = [(t, d) for t, d in states if d == c.Drive.FSD][0][0]
    human = [(t, d) for t, d in states if d == c.Drive.HUMAN and t > fsd][0][0]
    errors = []
    for t, v in g[c.PATH]:
        points = c.unpack_path(v)
        assert len(points) == c.PATH_POINTS
        assert points[0] == pytest.approx(motion[t][:2], abs=1e-6)
        if fsd <= t and t + 3_000_000 < human:
            for k, p in enumerate(points):
                near = min(motion, key=lambda s, k=k: abs(s - (t + k * 200_000)))
                assert abs(near - (t + k * 200_000)) < 2_000
                errors.append(math.dist(p, motion[near][:2]))
    assert len(errors) > 100
    assert np.percentile(errors, 90) < 0.3


def test_acks(session):
    assert session["got"]["ack"] == [
        [11, 0], [11, 1], [12, 4], [13, 2], [-1, 5], [-1, 5], [14, 3], [15, 5], [15, 0]
    ]  # fmt: skip
    assert session["got"]["selected"][0] == "" and session["got"]["selected"][-1] == "Left"


def test_the_recording_has_every_value_at_its_nt_timestamp(session):
    log, got = session["record"], session["got"]
    for name in (c.STATE, c.CLOCK, c.MOTION, c.PATH):
        read = [(t, bytes(v)) for t, v in got[name]]
        logged = log["NT:" + name].records
        first, last = read[0][0], read[-1][0]
        assert len(read) >= 3
        assert read == sorted(r for r in logged if first <= r[0] <= last), name
    acks = [list(struct.unpack(f"<{len(v) // 8}q", v)) for _, v in log["NT:" + c.ACK].records]
    assert acks == got["ack"]
    assert len(log["NT:" + c.CMD].records) == 9
    connections = [json.loads(v) for _, v in log["NTConnection"].records]
    assert [x["connected"] for x in connections][:1] == [True]
