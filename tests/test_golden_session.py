"""A-BASE-1: scripted sessions of the real app loop reproduce the digests captured from a22e8e9."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import subprocess
import sys
import typing

import golden_lib as gl
import numpy as np
import pytest

from pwrdrive.core.sim import WRIST_CMD_TOP, Controls, MatchStateBlock, Sim, State
from pwrdrive.record.reader import SessionReader

AUTO, TELEOP, POST_MATCH, PRE_MATCH = 1, 2, 3, 0
MAX_SPEED = 3.5
MAX_TURN = 7.6051

# The CAD scene costs about twice the box per tick, and its physics is only kept as a record, so
# the suite replays this much of the CAD match: AUTO, TRANSITION and most of SHIFT 1. The whole
# match is compared by `scripts/golden_capture.py check`, or here with PWRDRIVE_GOLDEN_FULL=1.
CAD_MATCH_TICKS = 2700

PHYSICS_BUILD_1 = "e9a7d670e3e12040f0e6aeac2e208491b89eedea705b161a572a51ad77570730"


def _session(scenario_id: str, variant: str = "box", ticks: int | None = None):
    @pytest.fixture(scope="module")
    def run(tmp_path_factory):
        whole = os.environ.get("PWRDRIVE_GOLDEN_FULL") == "1"
        return gl.run_session(
            scenario_id,
            variant,
            ticks=None if whole else ticks,
            workdir=tmp_path_factory.mktemp(scenario_id),
        )

    return run


keys = _session("G-KEYS")
pad = _session("G-PAD")
match = _session("G-MATCH")
reset = _session("G-RESET")
autostart = _session("G-AUTOSTART")
autostart_control = _session("G-AUTOSTART-CONTROL")
manualfire = _session("G-MANUALFIRE")
manualfire_control = _session("G-MANUALFIRE-CONTROL")
strict_human = _session("G-STRICT-HUMAN")
cad_keys = _session("G-KEYS", "cad")
cad_match = _session("G-MATCH", "cad", CAD_MATCH_TICKS)


def assert_equals_capture(session: gl.Session) -> None:
    golden = gl.newest(session.scenario.id, session.variant)
    assert golden is not None, f"no committed golden for {session.scenario.id}"
    assert gl.new_leaves(golden, session) == []
    differences = gl.compare(golden, gl.freeze(session, like=golden))
    assert not differences, "\n".join(
        [gl.report(golden, differences), gl.distance_from_capture(session)]
    )


def epochs(session: gl.Session) -> list[tuple[int, str]]:
    return [(e["tick"], e["kind"]) for e in session.epochs]


def assert_driver_idle_before(session: gl.Session, tick: int, ticks: int = 20) -> None:
    window = slice(tick - ticks, tick + 1)
    assert not session["chassis"][window, 0].any()
    for name in ("intake_active", "extake", "shoot"):
        assert not session[name][window, 0].any(), f"{name} is on at tick {tick}"


def assert_every_key_did_its_job(s: gl.Session) -> None:
    pressed = {entry[2] for entry in s.scenario.timeline}
    assert pressed == {*"wasdqexzfmrch", "left", "right", "space"}

    command = s["chassis"][:, 0]
    held_alone = {
        "a": (140, (0, MAX_SPEED, 0)),
        "d": (160, (0, -MAX_SPEED, 0)),
        "left": (200, (0, 0, MAX_TURN)),
        "right": (280, (0, 0, -MAX_TURN)),
        "w": (500, (MAX_SPEED, 0, 0)),
        "q": (760, (0, 0, MAX_TURN)),
        "e": (900, (0, 0, -MAX_TURN)),
        "s": (1380, (-MAX_SPEED, 0, 0)),
    }
    for key, (tick, wanted) in held_alone.items():
        assert command[tick] == pytest.approx(wanted, abs=1e-4), key
    assert s["shoot"][985, 0] and s["extake"][620, 0]
    assert s["wrist_cmd"][1100, 0] == WRIST_CMD_TOP
    assert s["intake_active"][449:451, 0].tolist() == [False, True]
    assert s["intake_active"][999:1001, 0].tolist() == [True, False]

    yaw = np.unwrap(s["pose"][:2700, 0, 2])
    assert yaw[800] - yaw[720] > 1.0
    assert yaw[970] - yaw[810] < -1.0
    assert s["shot_exit"].sum() >= 1
    assert len(s.event_ticks("CAPTURE")) >= 1
    assert len(s.event_ticks("EXTAKE")) >= 1
    # TOP is 0.338 rotations and the arm hangs just under it; MIDDLE is 0.100.
    assert s["wrist"][:, 0].max() > 0.32
    assert s.changes("help_visible") == [(10, False), (40, True), (80, False)]
    # R comes last and with the intake off, so that a fix of the R latch cannot move this golden.
    assert epochs(s) == [(0, "reset"), (2000, "match_start"), (2700, "reset")]
    assert_driver_idle_before(s, 2000)
    assert_driver_idle_before(s, 2700)


@pytest.mark.build("box")
def test_g_keys_every_key_acts_and_every_stream_equals_the_capture(keys):
    assert keys.mesh_count == 0
    assert_every_key_did_its_job(keys)
    # Without the CAD scene there is no camera panel, and C says so instead of opening it.
    assert [bool(t) for _, t in keys.changes("toasts")] == [True, False, True, False]
    assert {t for t, _ in keys.changes("toasts")} >= {100, 320}
    assert keys.changes("window_size") == []
    assert_equals_capture(keys)


@pytest.mark.build("box")
def test_g_pad_a_hot_plugged_pad_takes_over_and_every_stream_equals_the_capture(pad):
    assert pad.changes("source_labels") == [(200, ("pad0:xbox",)), (900, ("keyboard",))]
    xy = pad["pose"][:, 0, :2]
    assert np.linalg.norm(xy[199] - xy[0]) < 0.01
    assert np.linalg.norm(xy[899] - xy[200]) > 0.4
    # The stick is still pushed when the cable goes, and nobody touches the keyboard until 950.
    assert pad["chassis"][899, 0, 0] < -1.0
    assert not pad["chassis"][900:950, 0].any()
    assert pad["chassis"][970, 0].tolist() == [0.0, MAX_SPEED, 0.0]
    assert_equals_capture(pad)


@pytest.mark.build("box")
def test_g_match_a_whole_match_and_a_restart_equal_the_capture_on_every_stream(match):
    assert match.mesh_count == 0
    assert match.changes("match_state") == [
        (100, AUTO),
        (1100, TELEOP),
        (8100, POST_MATCH),
        (8200, AUTO),
    ]
    # AUTO, TRANSITION, SHIFT 1 to 4, ENDGAME, none, AUTO again.
    assert [p for _, p in match.changes("period")] == [0, 1, 2, 3, 4, 5, 6, -1, 0]
    red, blue = match["points"][8099]
    assert red > 0 and blue > 0
    teleop = match["hub_active"][1100:8100]
    assert not teleop[:, 0].all() and not teleop[:, 1].all()

    assert epochs(match) == [
        (0, "reset"),
        (100, "match_start"),
        (8200, "reset"),
        (8200, "match_start"),
    ]
    assert match.epochs[0]["state"] == match.epochs[2]["state"]
    # F-PHASE must not move this golden, so the driver touches nothing but M until TELEOP. The AUTO
    # routine of battleroom.toml does drive robot 0.
    assert [list(entry) for entry in match.scenario.timeline if entry[0] < 1100] == [
        [100, "tap", "m"]
    ]
    assert_driver_idle_before(match, 100, ticks=100)
    assert_driver_idle_before(match, 8200)

    travelled = np.linalg.norm(np.diff(match["pose"][1200:3500, 0, :2], axis=0), axis=1).sum()
    assert travelled > 5.0
    # The driver holds W and A through the end of the match; the robot must stop listening.
    assert match["chassis"][8110, 0].any() and match["applied"][8090, 0].any()
    assert not match["applied"][8102:8130, 0].any()
    assert len(match["sim_tick"]) == 8700
    assert_equals_capture(match)


@pytest.mark.build("box")
def test_g_reset_r_twice_during_a_recording_equals_the_capture_on_every_stream(reset):
    resets = [e for e in reset.epochs if e["kind"] == "reset"]
    assert [(e["tick"], e["sim_tick"]) for e in resets] == [(0, 0), (400, 0), (700, 0)]
    assert len({e["state"] for e in resets}) == 1
    assert np.linalg.norm(reset["pose"][399, 0, :2] - reset["pose"][400, 0, :2]) > 4.0
    # The intake switch survives R today (P1's latch fix changes this golden). It then feeds the
    # preloads through the shooter before anybody presses M.
    assert reset["intake_active"][399:700, 0].all()
    fired_before_m = [t for t in reset.event_ticks("FIRED") if 400 <= t < 550]
    assert len(fired_before_m) == 3

    recording = SessionReader(reset.record_path)
    assert recording.num_ticks == 900
    ticks = [recording.state_at(row).tick for row in (0, 399, 400, 699, 700, 899)]
    assert ticks == [1, 400, 1, 300, 1, 200]
    assert_equals_capture(reset)


@pytest.mark.build("box")
def test_autostart_variant_is_auto_on_tick_1_and_pre_match_without_the_flag(
    autostart, autostart_control
):
    for session in (autostart, autostart_control):
        assert session.trace["sim_tick"][0] == 1
        assert session.scenario.resolved_config("box", 4)["match"] == {"rules": "old"}
    assert autostart.trace["match_state"][0] == AUTO
    assert autostart_control.trace["match_state"][0] == PRE_MATCH


@pytest.mark.build("box")
def test_g_autostart_equals_the_capture_on_every_stream(autostart):
    assert epochs(autostart) == [(0, "reset"), (0, "match_start")]
    assert set(autostart.trace["match_state"]) == {AUTO}
    assert len(autostart.event_ticks("FIRED")) == 3
    assert_equals_capture(autostart)


@pytest.mark.build("box")
def test_g_autostart_control_never_starts_and_equals_the_capture_on_every_stream(
    autostart_control,
):
    assert epochs(autostart_control) == [(0, "reset")]
    assert set(autostart_control.trace["match_state"]) == {PRE_MATCH}
    assert autostart_control.events == []
    moved = autostart_control["pose"][-1, 0, 0] - autostart_control["pose"][0, 0, 0]
    assert moved > 0.4
    assert_equals_capture(autostart_control)


@pytest.mark.build("box")
def test_g_manualfire_a_ball_leaves_only_while_f_is_held_and_equals_the_capture(manualfire):
    fired = manualfire.event_ticks("FIRED")
    assert len(fired) == 3
    assert all(manualfire["shoot"][t, 0] for t in fired)
    # F at 20 to 60 finds nothing ready, because the match has not started.
    assert min(fired) >= 300
    assert "press the trigger" in manualfire.trace["shot_message"][299]
    assert_equals_capture(manualfire)


@pytest.mark.build("box")
def test_g_manualfire_control_fires_by_itself_and_equals_the_capture(manualfire_control):
    fired = manualfire_control.event_ticks("FIRED")
    assert len(fired) == 3
    assert not any(manualfire_control["shoot"][t, 0] for t in fired)
    assert max(fired) < 300
    assert manualfire_control["shoot"][305, 0]
    assert_equals_capture(manualfire_control)


@pytest.mark.build("box")
def test_g_strict_human_leaks_two_ticks_into_auto_and_equals_the_capture(strict_human):
    states, applied = strict_human.trace["match_state"], strict_human["applied"][:, 0, 0]
    commanded = strict_human["chassis"][:, 0, 0]
    assert (states[99], states[100]) == (PRE_MATCH, AUTO)
    assert commanded[50:101] == pytest.approx(2.5, abs=0.001)
    # F-PHASE closes this leak: today the driver still moves the robot on two ticks of AUTO. The
    # AUTO routine then drives the other way, although the stick is held until tick 180.
    assert applied[100:102] == pytest.approx(2.5, abs=0.001)
    assert applied[102:180].max() < -1.8
    assert_equals_capture(strict_human)


# The first two pin the accidental physics of the unmodified CAD build and go when F-SPLIT lands.
# The last two say what F-SPLIT must deliver, and are known defects until then.


@pytest.mark.build("cad")
def test_g_cadhist_keys_accidental_physics_equals_its_own_capture(cad_keys):
    assert cad_keys.mesh_count > 200
    assert_every_key_did_its_job(cad_keys)
    wide, narrow = cad_keys.trace["window_size"][0], cad_keys.trace["window_size"][200]
    assert wide[0] - narrow[0] == 320
    assert cad_keys.changes("window_size") == [(100, narrow), (320, wide)]
    assert min(cad_keys.frames_rendered.values()) > 0
    assert_equals_capture(cad_keys)


@pytest.mark.build("cad")
def test_g_cadhist_match_accidental_physics_equals_its_own_capture(cad_match):
    assert cad_match.mesh_count > 200
    assert cad_match.changes("match_state")[:2] == [(100, AUTO), (1100, TELEOP)]
    assert [p for _, p in cad_match.changes("period")][:3] == [0, 1, 2]
    assert (cad_match["points"][2600] > 0).all()
    assert not cad_match["hub_active"][1600:2700].all()
    assert_equals_capture(cad_match)


def assert_twins(cad: gl.Session, box: gl.Session) -> None:
    assert (cad.mesh_count > 200, box.mesh_count) == (True, 0)
    differences = gl.compare(gl.freeze(box), gl.freeze(cad), ignore_leaves=gl.WINDOW_LEAVES)
    n = min(CAD_MATCH_TICKS, len(cad["pose"])) if cad.scenario.id == "G-MATCH" else 3000
    gap, tick = gl.position_gap(cad["pose"][:n], box["pose"][:n])
    first = {d.stream: d.first_tick for d in differences}
    assert not differences, (
        f"the CAD scene changes the physics: first differing tick {first}; "
        f"robots up to {gap:.3f} m apart at tick {tick}"
    )


@pytest.mark.build("box", "cad")
def test_g_cad_keys_equals_its_box_twin_on_every_stream(cad_keys, keys):
    assert_twins(cad_keys, keys)


@pytest.mark.build("box", "cad")
def test_g_cad_match_equals_its_box_twin_on_every_stream(cad_match, match):
    assert_twins(cad_match, match)


def _leaf_names(cls, prefix: str = "") -> list[str]:
    names = []
    for name, kind in typing.get_type_hints(cls).items():
        if dataclasses.is_dataclass(kind):
            names += _leaf_names(kind, f"{prefix}{name}.")
        else:
            names.append(prefix + name)
    return names


def test_every_golden_covers_every_field_of_state_and_controls():
    state = _leaf_names(State)
    assert len(state) == 43
    assert _leaf_names(Controls) == ["schema", *gl.CONTROL_LEAVES]
    assert len(_leaf_names(MatchStateBlock)) == 18
    found = sorted(gl.GOLDEN.glob("*/*/*.toml"))
    assert len(found) >= 11
    for path in found:
        golden = gl.Golden.load(path)
        assert golden.leaves("D_state") == state, path
        assert golden.leaves("D_controls") == list(gl.CONTROL_LEAVES), path
        assert golden.leaves("D_drive") == list(gl.DRIVE_LEAVES), path
        assert golden.leaves("D_ui") == list(gl.UI_LEAVES), path


def _one_bit_off(value):
    if isinstance(value, np.ndarray):
        flat = bytearray(value.tobytes())
        lowest_byte_of_middle_item = value.size // 2 * value.itemsize
        flat[lowest_byte_of_middle_item] ^= 1
        return np.frombuffer(bytes(flat), value.dtype).reshape(value.shape)
    if isinstance(value, bool):
        return not value
    if isinstance(value, int):
        return value ^ 1
    if isinstance(value, float):
        return float(np.nextafter(value, np.inf))
    return value[:-1] + chr(ord(value[-1]) ^ 1)


def _with_leaf(obj, name: str, change):
    head, _, rest = name.partition(".")
    value = getattr(obj, head)
    new = _with_leaf(value, rest, change) if rest else change(value)
    return dataclasses.replace(obj, **{head: new})


def _digests_of(states: list[State], controls: list[Controls]) -> gl.Session:
    session = gl.Session(gl.Scenario.load("G-AUTOSTART"), "box")
    for state, sent in zip(states, controls, strict=True):
        session.digests.add("D_state", gl.leaves(state))
        session.digests.add("D_controls", gl.leaves(sent))
        for stream in ("D_events", "D_drive", "D_ui"):
            session.digests.add(stream, {"nothing": b""})
    return session


@pytest.mark.build("box")
def test_one_changed_bit_in_any_field_is_named_with_its_tick_and_stream():
    sim = Sim(gl_config())
    sim.reset(0)
    controls = [Controls.zeros(1) for _ in range(4)]
    states = [sim.step(c) for c in controls]
    golden = gl.freeze(_digests_of(states, controls))
    assert gl.compare(golden, gl.freeze(_digests_of(states, controls))) == []

    for stream, rows in (("D_state", states), ("D_controls", controls)):
        for name in golden.leaves(stream):
            changed = list(rows)
            changed[2] = _with_leaf(rows[2], name, _one_bit_off)
            pair = (changed, controls) if stream == "D_state" else (states, changed)
            found = gl.compare(golden, gl.freeze(_digests_of(*pair)))
            assert [(d.stream, d.first_tick, d.last_tick) for d in found] == [(stream, 2, 2)], name
            assert found[0].leaves == (name,)
            assert (
                golden.header["streams"][stream]["leaves"][name]
                != (gl.freeze(_digests_of(*pair)).header["streams"][stream]["leaves"][name])
            )


def gl_config():
    from pwrdrive.config import load_config

    return load_config(None)


@pytest.mark.build("box")
def test_a_bit_planted_in_a_running_session_is_reported_at_its_tick_and_stream(monkeypatch):
    real_step, real_drive = Sim.step, Sim.module_drive_state
    count = {"ticks": 0}

    def step(sim, controls):
        state = real_step(sim, controls)
        if count["ticks"] == 37:
            state.fuel_vel = _one_bit_off(state.fuel_vel)
        count["ticks"] += 1
        return state

    def module_drive_state(sim):
        speed, current, volts = real_drive(sim)
        return speed, _one_bit_off(current) if count["ticks"] == 42 else current, volts

    monkeypatch.setattr(Sim, "step", step)
    monkeypatch.setattr(Sim, "module_drive_state", module_drive_state)
    golden = gl.newest("G-AUTOSTART", "box")
    live = gl.freeze(gl.run_session("G-AUTOSTART", ticks=60), like=golden)
    found = {d.stream: d for d in gl.compare(golden, live)}
    assert set(found) == {"D_state", "D_drive"}, gl.report(golden, list(found.values()))
    state, drive = found["D_state"], found["D_drive"]
    assert (state.first_tick, state.count, state.leaves) == (37, 1, ("fuel_vel",))
    assert (drive.first_tick, drive.count) == (41, 1)
    assert drive.leaves == ("module_drive_state.stator_current",)
    assert "D_state first differs at tick 37 in fuel_vel" in gl.report(golden, [state])


def test_two_processes_agree_whatever_the_hash_seed_and_the_speed_of_the_renderer(tmp_path):
    runs = {"fast": ("1", "60", "0"), "slow": ("2", "4", "0.4")}
    processes = {}
    for name, (seed, fps, delay) in runs.items():
        command = [sys.executable, str(gl.REPO / "tests" / "golden_lib.py"), "G-MANUALFIRE-CONTROL"]
        command += ["box", str(tmp_path / name), "--expect-root", str(gl.REPO)]
        command += ["--render-fps", fps, "--render-delay", delay]
        processes[name] = subprocess.Popen(
            command,
            env=os.environ | {"PYTHONHASHSEED": seed},
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
    frames, goldens = {}, {}
    for name, process in processes.items():
        out, err = process.communicate()
        assert process.returncode == 0, err[-3000:]
        run = json.loads(next(x for x in out.splitlines() if x.startswith("RUN "))[4:])
        assert run["hash_seed"] == runs[name][0]
        frames[name] = run["frames_rendered"]["topdown"]
        goldens[name] = gl.Golden.load(tmp_path / name / "G-MANUALFIRE-CONTROL.toml")
    assert frames["fast"] > 3 * frames["slow"] > 0
    differences = gl.compare(goldens["fast"], goldens["slow"])
    assert not differences, gl.report(goldens["fast"], differences)
    assert goldens["fast"].header["events"]["FIRED"] == 3


def test_the_committed_goldens_keep_the_delta_rule():
    files = sorted((gl.GOLDEN / "1").glob("*/*.*"))
    digest = hashlib.sha256()
    for path in files:
        digest.update(f"{path.relative_to(gl.GOLDEN)} ".encode())
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    assert digest.hexdigest() == PHYSICS_BUILD_1, (
        "the goldens of physics build 1 changed. They are the baseline: capture a new build, "
        "with the DELTA file that allows the change."
    )
    assert gl.delta_problems() == []


DELTA = """
fix = "F-TEST"
physics_build = 2

[[may_change]]
scenario = "G-AUTOSTART"
variant = "box"
streams = ["D_ui"]
first_tick = {first}
last_tick = 249
"""
SILENT = """
[[must_not_change]]
scenario = "G-MANUALFIRE"
variant = "box"
"""


@pytest.mark.parametrize(
    ("delta", "stream", "problem"),
    [
        (None, "D_ui", "physics build 2 has no DELTA file"),
        (DELTA.format(first=120) + SILENT, "D_ui", None),
        (DELTA.format(first=121) + SILENT, "D_ui", "does not allow G-AUTOSTART (box): D_ui"),
        (DELTA.format(first=120) + SILENT, "D_state", "does not allow G-AUTOSTART (box): D_state"),
        (DELTA.format(first=120), "D_ui", "says nothing about G-MANUALFIRE (box)"),
    ],
    ids=["no delta", "allowed", "too early", "other stream", "silent about a scenario"],
)
def test_a_changed_golden_needs_a_delta_file_that_allows_it(tmp_path, delta, stream, problem):
    for name in ("G-AUTOSTART", "G-MANUALFIRE"):
        gl.newest(name, "box").save(tmp_path / "1" / "box")
    changed = gl.newest("G-AUTOSTART", "box")
    changed.tick[stream][120] ^= 1
    changed.leaf[stream][120, 0] ^= 1
    changed.save(tmp_path / "2" / "box")
    if delta:
        (tmp_path / "DELTA-F-TEST.toml").write_text(delta)
    problems = gl.delta_problems(tmp_path)
    if problem is None:
        assert problems == []
    else:
        assert len(problems) == 1 and problem in problems[0], problems
