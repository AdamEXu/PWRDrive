"""Connects to a running simulator over NT4 as the dashboard would and checks what it reads."""

import json
import math
import os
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

CYCLE = "PARKED:4,FSD:6,HUMAN:6"
SEED = "8"  # no other robot comes within 3 m of ours while it is parked
COMPILE_S = 1800.0  # 217 s measured in a checkout without a numba cache, at load 34
STARTUP_S = 90.0
RUN_S = 60.0
CMD_GAP_S = 0.1
GOTO_AFTER_ENGAGE_S = 4.6
FSD_CMD_GAP_S = 0.3
HUMAN_READ_S = 5.0


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def command(port: int, seconds: str, *more: str) -> list[str]:
    return [sys.executable, "-m", "pwrdrive.dash_sim", "--port", str(port), "--cycle", CYCLE,
            "--teleop-clock", "140", "--seed", SEED, "--seconds", seconds, *more]  # fmt: skip


def compile_kernels(log) -> None:
    """A short run fills numba's on-disk cache, so that STARTUP_S measures only the start."""
    with log.open("w") as out:
        try:
            done = subprocess.run(command(free_port(), "0.1"), stdout=out,
                                  stderr=subprocess.STDOUT, timeout=COMPILE_S)  # fmt: skip
        except subprocess.TimeoutExpired:
            pytest.fail(f"compiling the simulator's kernels took over {COMPILE_S:.0f} s at load"
                        f" {os.getloadavg()[0]:.0f}; /dash was never tested")  # fmt: skip
    if done.returncode:
        pytest.fail(f"the simulator cannot start, exit {done.returncode}:\n{tail(log)}")


def tail(log) -> str:
    return "\n".join(log.read_text().splitlines()[-15:])


@pytest.fixture(scope="module")
def session(tmp_path_factory):
    folder = tmp_path_factory.mktemp("nt")
    wpilog, log = folder / "run.wpilog", folder / "sim.log"
    compile_kernels(folder / "compile.log")
    port = free_port()
    with log.open("w") as out:
        sim = subprocess.Popen(command(port, "120", "--record", str(wpilog)), stdout=out,
                               stderr=subprocess.STDOUT)  # fmt: skip
    inst = ntcore.NetworkTableInstance.create()
    try:
        opts = ntcore.PubSubOptions(
            sendAll=True, pollStorage=5000, periodic=0.01, keepDuplicates=True
        )
        raw = {n: inst.getRawTopic(n).subscribe(c.TOPICS[n].type_string, b"", opts)
               for n in (c.STATE, c.CLOCK, c.MOTION, c.PATH, c.PATH_META, c.ROBOTS,
                         c.FSD)}  # fmt: skip
        group = ntcore.PubSubOptions(sendAll=True, pollStorage=5000, periodic=0.1,
                                     keepDuplicates=True)  # fmt: skip
        dashboard = {n: inst.getRawTopic(n).subscribe(c.TOPICS[n].type_string, b"", group)
                     for n in (c.PATH, c.PATH_META)}  # fmt: skip
        plain = ntcore.PubSubOptions(sendAll=True, pollStorage=5000, periodic=0.1)
        dashboard["filtered " + c.PATH_META] = inst.getRawTopic(c.PATH_META).subscribe(
            c.TOPICS[c.PATH_META].type_string, b"", plain
        )
        hello = inst.getIntegerArrayTopic(c.HELLO).subscribe([], opts)
        ack = inst.getIntegerArrayTopic(c.ACK).subscribe([], opts)
        options = inst.getStringArrayTopic(c.AUTO_OPTIONS).subscribe([], opts)
        selected = inst.getStringTopic(c.AUTO_SELECTED).subscribe("", opts)
        schemas = {s.name: inst.getRawTopic(f"/.schema/{s.type_string}").subscribe(
            "structschema", b"") for s in c.STRUCTS}  # fmt: skip
        cmd = inst.getStringArrayTopic(c.CMD).publish(ntcore.PubSubOptions(sendAll=True))
        inst.setServer("127.0.0.1", port)
        inst.startClient4("dash-sim-test")
        deadline = time.monotonic() + STARTUP_S
        while not hello.get():
            if sim.poll() is not None:
                pytest.fail(f"the simulator exited {sim.returncode} before hello:\n{tail(log)}")
            if time.monotonic() > deadline:
                pytest.fail(f"no /dash/hello in {STARTUP_S:.0f} s from a compiled, running"
                            f" simulator at load {os.getloadavg()[0]:.0f}:\n{tail(log)}")
            time.sleep(0.05)
        boot = str(hello.get()[4])
        got = {n: [] for n in raw} | {"ack": [], "ack_t": [], "selected": [], "lag": []}
        got |= {"dashboard " + n: [] for n in dashboard}
        parked_plan = [[boot, "11", "auto.select", "Middle"],
                       [boot, "11", "auto.select", "Left"],
                       [str(int(boot) + 1), "12", "auto.select", "Left"],
                       [boot, "13", "auto.select", "Nowhere"],
                       [boot, "x", "auto.select", "Left"],
                       [boot, "0", "auto.select", "Left"],
                       [boot, "14", "drive.turbo"],
                       ["boot", "15", "auto.select", "Left"],
                       [boot, "15", "auto.select", "Left"]]  # fmt: skip
        fsd_plan = [(16, [boot, "16", "fsd.goto", "800", "400"]),
                    (17, [boot, "17", "fsd.stance", "30"]),
                    (18, [boot, "18", "fsd.clear"])]  # fmt: skip
        drive = engaged_at = handback_at = awaited = None
        engaged_loops = human_loops = 0
        sent_at = -math.inf
        fsd_next = round(GOTO_AFTER_ENGAGE_S / c.LOOP_S)
        deadline = time.monotonic() + RUN_S
        while human_loops < round(HUMAN_READ_S / c.LOOP_S):
            if time.monotonic() > deadline or sim.poll() is not None:
                pytest.fail(f"no {HUMAN_READ_S} s of HUMAN after FSD within {RUN_S} s of hello")
            now = ntcore._now()
            for n, sub in raw.items():
                for v in sub.readQueue():
                    got[n].append((v.serverTime, v.value))
                    got["lag"].append(now - v.time)
                    if n == c.STATE:
                        drive = c.unpack_state(v.value)[0]
                        if drive == c.Drive.FSD and engaged_at is None:
                            engaged_at = v.serverTime
                        if drive == c.Drive.HUMAN and engaged_at and handback_at is None:
                            handback_at = v.serverTime
                    elif n == c.MOTION:
                        engaged_loops += engaged_at is not None and v.serverTime >= engaged_at
                        human_loops += handback_at is not None and v.serverTime >= handback_at
            for n, sub in dashboard.items():
                got["dashboard " + n] += [(v.serverTime, v.value) for v in sub.readQueue()]
            for v in ack.readQueue():
                got["ack"].append(list(v.value))
                got["ack_t"].append(v.serverTime)
                if v.value[0] == awaited:
                    awaited, fsd_next = None, engaged_loops + round(FSD_CMD_GAP_S / c.LOOP_S)
            got["selected"] += [v.value for v in selected.readQueue()]
            if parked_plan and drive is not None and drive != c.Drive.PARKED:
                pytest.fail(f"PARKED ended with {len(parked_plan)} auto.select commands unsent")
            if parked_plan and got["selected"] and time.monotonic() - sent_at >= CMD_GAP_S:
                cmd.set(parked_plan.pop(0))
                sent_at = time.monotonic()
            if fsd_plan and handback_at is not None:
                pytest.fail(f"FSD ended with {len(fsd_plan)} fsd.* commands unsent")
            if fsd_plan and engaged_at is not None and engaged_loops >= fsd_next:
                awaited, value = fsd_plan.pop(0)
                cmd.set(value)
                fsd_next = math.inf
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
    assert h[:4] == [1, 3, 2027, 0] and h[5] == 127 and 0 <= h[4] < 2**31
    for name, topic in c.TOPICS.items():
        unpublished = name in (c.FSD_REFUSAL, c.FUEL)
        assert session["types"][name] == ("" if unpublished else topic.type_string), name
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
    still = [math.hypot(m[3], m[4]) <= c.MOVING_SPEED and abs(m[5]) <= c.MOVING_SPEED
             for m in (c.unpack_motion(v) for t, v in g[c.MOTION] if t < fsd_at)]  # fmt: skip
    assert all(still), "another robot moved ours while it was parked"
    assert rate(enabled) == pytest.approx(50, rel=0.03)
    assert len(parked) > 5
    assert rate(parked) == pytest.approx(5, rel=0.1)
    paths = [t for t, v in g[c.PATH] if v]
    assert rate(paths) == pytest.approx(10, rel=0.05)
    clocks = [(t, c.unpack_clock(v)) for t, v in g[c.CLOCK]]
    ticking = [t for t, v in clocks if v[0] == c.Period.TELEOP]
    assert rate(ticking) == pytest.approx(1, rel=0.05)
    print(f"motion {rate(enabled):.2f} Hz enabled, {rate(parked):.2f} Hz parked;"
          f" path {rate(paths):.2f} Hz; clock {rate(ticking):.3f} Hz")  # fmt: skip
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
        if fsd <= t and t + 3_000_000 < min(human, fsd + 4_500_000):
            for k, p in enumerate(points):
                near = min(motion, key=lambda s, k=k: abs(s - (t + k * 200_000)))
                assert abs(near - (t + k * 200_000)) < 2_000
                errors.append(math.dist(p, motion[near][:2]))
    assert len(errors) > 100
    assert np.percentile(errors, 90) < 0.3


def test_acks(session):
    assert session["got"]["ack"] == [
        [11, 0], [11, 1], [12, 4], [13, 2], [-1, 5], [-1, 5], [14, 3], [15, 5], [15, 0],
        [16, 0], [17, 0], [18, 0],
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
    assert len(log["NT:" + c.CMD].records) == 12
    connections = [json.loads(v) for _, v in log["NTConnection"].records]
    assert [x["connected"] for x in connections][:1] == [True]


def test_robots(session):
    g = session["got"]
    assert session["types"][c.ROBOTS] == "struct:DashRobot[]"
    times = [t for t, _ in g[c.ROBOTS]]
    assert rate(times) == pytest.approx(10, rel=0.05)
    states = sorted((t, c.unpack_state(v)[0]) for t, v in g[c.STATE])
    fsd_at = min(t for t, d in states if d == c.Drive.FSD)
    assert rate([t for t in times if t < fsd_at]) == pytest.approx(10, rel=0.1)
    seen = set()
    for _, v in g[c.ROBOTS]:
        robots = c.unpack_robots(v)
        assert len(robots) <= c.MAX_ROBOTS
        ids = [r[0] for r in robots]
        assert 0 not in ids and len(set(ids)) == len(ids)
        assert all(-90 <= r[6] <= 89 or r[6] == -128 for r in robots)
        assert all(r[8] <= 100 for r in robots)
        seen.update(ids)
    assert seen


def test_path_meta_pairs_with_every_path_value_on_the_raw_timestamp(session):
    g = session["got"]
    assert session["types"][c.PATH_META] == "struct:DashPathMeta"
    paths, metas = [t for t, _ in g[c.PATH]], [t for t, _ in g[c.PATH_META]]
    assert len(paths) > 100 and paths == metas
    for name in ("path", "meta"):
        assert len(set(paths if name == "path" else metas)) == len(paths)
    slow_paths = [t for t, _ in g["dashboard " + c.PATH]]
    slow_metas = [t for t, _ in g["dashboard " + c.PATH_META]]
    common = [t for t in paths if slow_paths and slow_paths[0] <= t <= slow_paths[-1]]
    assert slow_paths == slow_metas == common, "a 0.1 s subscription with all sees every value"
    filtered = g["dashboard filtered " + c.PATH_META]
    assert len(filtered) < len(slow_metas), "repeats reach the client: keepDuplicates is set"
    assert all(a[1] != b[1] for a, b in zip(filtered, filtered[1:], strict=False))
    for _, v in g[c.PATH_META]:
        m = c.unpack_meta(v)
        assert m[7] == 255 and 0 <= m[5] <= 150 and m[2] <= 3 and m[3] <= 4


def test_fsd_transitions(session):
    g = session["got"]
    assert session["types"][c.FSD] == "struct:DashFsd"
    fsd = [(t, c.unpack_fsd(v)) for t, v in g[c.FSD]]
    states = {t: c.unpack_state(v)[0] for t, v in g[c.STATE]}
    assert fsd[0][1] == c.START_FSD
    engage = min(t for t, d in states.items() if d == c.Drive.FSD)
    handback = min(t for t, d in states.items() if d == c.Drive.HUMAN and t > engage)
    by_time = dict(fsd)
    assert by_time[engage] == c.FsdValue(c.Status.DRIVING)
    errand = [(t, v) for t, v in fsd if v.trip == c.Trip.ERRAND]
    assert errand and errand[0][1].x_cm == 800 and errand[0][1].y_cm == 400
    acks = dict(zip((a[0] for a in g["ack"]), g["ack_t"], strict=True))
    assert acks[16] == errand[0][0]
    assert by_time[acks[17]].offense == 30
    assert by_time[acks[18]] == c.FsdValue(c.Status.DRIVING, c.Trip.NONE, 30)
    assert by_time[handback] == c.FsdValue(offense=30, ended=c.Ended.DRIVER_TAKEOVER)
