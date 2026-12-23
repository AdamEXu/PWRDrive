"""``pwrdrive run`` and ``pwrdrive replay`` from their argv: every flag goes through ``main``."""

from __future__ import annotations

import re
import shutil
import socket
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pygame
import pytest
from cli_rig import (
    AUTO,
    CAMERAS,
    PRE,
    REPO,
    TELEOP,
    FakePad,
    PiNetwork,
    decode,
    free_port,
    jpegs,
    listening,
    nt_client,
    run_app,
    run_process,
    threads_named,
    ticks,
    until,
    write_config,
)

import pwrdrive.app.cli as cli
from pwrdrive.core.sim import Sim
from pwrdrive.fakerobot import nt_server
from pwrdrive.perception import orchestrator
from pwrdrive.perception.calibration import CAMERA_CALIB
from pwrdrive.record.reader import SessionReader
from pwrdrive.render import pipeline as render_pipeline
from pwrdrive.render.cameras import FeedRenderer

MAX_VEL = 3.5
FIELD_LENGTH, FIELD_WIDTH = 16.541, 8.069

BOX = "meshes = false"
CAD = "meshes = true\nfeeds_on = false"
ONE_IDLE = """
[[robots]]
name = "r0"
control = "idle"
auton = "idle"
start_pose = [2.4, 2.0, 0.0]
"""
TWO_CAMERA_ROBOTS = """
[[robots]]
name = "driver"
control = "human"
start_pose = [2.4, 6.5, 0.0]
[[robots]]
name = "first camera robot"
cameras = true
start_pose = [3.0, 2.0, 0.0]
[[robots]]
name = "second camera robot"
alliance = "red"
cameras = true
start_pose = [14.1, 6.8, 3.0]
"""


def _read_png(path: Path) -> np.ndarray:
    return cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB).astype(int)


def _px(width: int, height: int, x: float, y: float) -> tuple[int, int]:
    """World metres to pixels of the full field view with its 0.5 m border."""
    half_height = max(FIELD_WIDTH / 2 + 0.5, (FIELD_LENGTH / 2 + 0.5) * height / width)
    per_metre = height / (2 * half_height)
    return (
        round(width / 2 + (x - FIELD_LENGTH / 2) * per_metre),
        round(height / 2 - (y - FIELD_WIDTH / 2) * per_metre),
    )


def _camera_view(sim: Sim, robot: int, camera: str) -> np.ndarray:
    renderer = FeedRenderer(sim, robot)
    try:
        return renderer.render(camera)[:, :, ::-1].copy()
    finally:
        renderer.close()


def _error(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.abs(a.astype(int) - b.astype(int)).mean())


# --config


def _field_copy(path: Path, friction: float) -> None:
    text = (REPO / "assets/field/rebuilt_2026.toml").read_text()
    assert "carpet_friction = [1.0, " in text
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text.replace("carpet_friction = [1.0, ", f"carpet_friction = [{friction}, "))


@pytest.mark.build("box")
def test_relative_field_file_resolves_against_config_dir_then_repo(tmp_path, monkeypatch):
    elsewhere = tmp_path / "cwd"
    configs = tmp_path / "configs"
    relative = "assets/field/rebuilt_2026.toml"
    _field_copy(elsewhere / relative, 0.25)
    configs.mkdir()
    config = write_config(configs / "c.toml", top=f'field_file = "{relative}"', render=BOX)
    monkeypatch.chdir(elsewhere)

    def carpet_friction() -> float:
        sim = run_app(["run", "--config", config], lambda _s: ticks(1)).sim
        return float(sim.model.geom("carpet").friction[0])

    assert carpet_friction() == 1.0
    _field_copy(configs / relative, 0.625)
    assert carpet_friction() == 0.625


def test_unknown_toml_key_is_rejected_with_the_key_named(tmp_path):
    config = write_config(tmp_path / "c.toml", top="sead = 1", render="feed_fpz = 24")
    out = tmp_path / "out"
    bad = run_process("run", "--config", config, "--headless", "--frames", "1", "--out", out,
                      cwd=tmp_path)  # fmt: skip
    assert bad.returncode == 1
    lines = bad.stderr.splitlines()
    assert "render.feed_fpz" in lines
    assert "sead" in lines
    assert "Extra inputs are not permitted" in bad.stderr
    assert not out.exists()


def test_missing_config_exits_2_without_traceback(tmp_path, monkeypatch, capsys):
    missing = tmp_path / "absent.toml"
    result = run_process("run", "--config", missing, "--nt", "--nt-port", str(free_port()),
                         cwd=tmp_path)  # fmt: skip
    assert result.returncode == 2
    assert "Traceback" not in result.stdout + result.stderr
    assert result.stderr.splitlines() == [f"error: config file not found: {missing}"]

    started: list[str] = []

    def spy(owner, name: str, label: str) -> None:
        real = getattr(owner, name)
        monkeypatch.setattr(owner, name, lambda *a, **k: (started.append(label), real(*a, **k))[1])

    spy(pygame.display, "set_mode", "window")
    spy(Sim, "__init__", "model")
    spy(nt_server.FakeRobotNTServer, "start", "nt server")

    flags = ["--nt", "--nt-port", free_port(), "--perception"]
    with PiNetwork(up=False) as network:
        assert cli.main(["run", "--config", str(missing), *map(str, flags)]) == 2
        assert started == []
        assert network.attempts == []

        present = write_config(tmp_path / "c.toml", render=BOX)
        assert run_app(["run", "--config", present, *flags], lambda _s: ticks(1)).code == 0
        assert sorted(started) == ["model", "nt server", "window"]


# --headless


@pytest.mark.build("cad")
def test_headless_frames_writes_three_pngs_with_hud(tmp_path):
    config = write_config(tmp_path / "c.toml", size=(960, 540))
    out, session = tmp_path / "out", tmp_path / "s.parquet"
    # A video driver that does not exist: opening a window would end the process with an error.
    result = run_process("run", "--config", config, "--headless", "--frames", "61", "--out", out,
                         "--record", session, cwd=tmp_path, SDL_VIDEODRIVER="none")  # fmt: skip
    assert result.returncode == 0, result.stderr
    names = ["frame_00000.png", "frame_00030.png", "frame_00060.png"]
    assert sorted(p.name for p in out.iterdir()) == names

    recording = SessionReader(session)
    assert recording.num_ticks == 61
    assert recording.rebuild_config().match.practice_mode
    assert recording.header.match_start_tick == 0
    assert recording.state_at(0).match.match_state == AUTO

    bare = cli.run_headless(cli.load_config(config), 61, tmp_path / "bare", hud=False)
    assert [p.name for p in bare] == names
    frames = [_read_png(out / name) for name in names]
    fields = [_read_png(p) for p in bare]
    for frame, field in zip(frames, fields, strict=True):
        assert frame.shape == (540, 960, 3)
        assert _banner_rows(frame) > 0
        assert _banner_rows(field) == 0
        # Below the banner and above the robot panel the HUD draws nothing.
        assert _error(frame[260:480], field[260:480]) < 0.5
    for a, b in ((0, 1), (1, 2), (0, 2)):
        for shots in (fields, frames):
            moved = np.abs(shots[a].astype(int) - shots[b]).max()
            assert moved > 25, "the field did not change between frames"


def _banner_rows(frame: np.ndarray) -> int:
    """Rows that are one saturated colour from edge to edge: the rule under the phase banner."""
    band = frame[168:260]
    flat = (band == band[:, :1]).all(axis=(1, 2))
    vivid = band[:, 0].max(axis=1) - band[:, 0].min(axis=1) > 100
    return int((flat & vivid).sum())


@pytest.mark.build("cad")
def test_headless_arc_fallback_moves_robot0_when_all_idle(tmp_path):
    """The arc is a TELEOP source: in AUTO (the first 20 s) robot 0 runs its auton, not the arc."""
    with_scripted = (
        ONE_IDLE
        + """
[[robots]]
name = "r1"
control = "scripted"
auton = "idle"
start_pose = [2.4, 6.5, 0.0]
"""
    )

    def drive(name: str, robots: str) -> tuple[np.ndarray, list]:
        config = write_config(tmp_path / f"{name}.toml", robots=robots)
        app = run_app(
            ["run", "--config", config, "--headless", "--frames", 1060, "--out", tmp_path / name],
            lambda _s: ticks(0),
        )
        assert len(app.states) == 1060
        phases = [app.states[t].match.match_state for t in (0, 990, 1000, 1059)]
        assert phases == [AUTO, AUTO, TELEOP, TELEOP]
        return np.array([c.chassis for c in app.controls]), [s.robot_pose[0] for s in app.states]

    commands, poses = drive("idle", ONE_IDLE)
    # Tick 0 is commanded from the state before the match started, so one arc command slips in.
    assert (commands[1:1001, 0] == 0.0).all()
    assert (commands[1001:, 0] == [2.0, 0.5, 0.6]).all()
    assert np.hypot(*(poses[990] - poses[0])[:2]) < 0.05
    dx, _dy, turned = poses[1059] - poses[990]
    assert dx > 0.5
    assert turned > 0.2

    commands, poses = drive("scripted", with_scripted)
    assert (commands[:, 0] == 0.0).all()
    assert (commands[1001:, 1] != 0.0).any(), "robot 1 was meant to be driving"
    assert np.hypot(*(poses[1059] - poses[990])[:2]) < 0.05


# --view


@pytest.mark.build("cad")
def test_view_driver_renders_and_drops_feed_panel(tmp_path):
    from pwrdrive.render.driver_view import DriverViewRenderer
    from pwrdrive.render.topdown import TopDownRenderer

    robot = '[[robots]]\nname = "r0"\ncontrol = "human"\nstart_pose = [8.27, 2.5, 0.0]\n'
    config = write_config(
        tmp_path / "c.toml", robots=robot, size=(960, 540),
        render="meshes = true\nfeed_panel_width = 40",
    )  # fmt: skip

    below_banner = np.s_[260:480, 0:960]

    def look(view: str, renderer_type, *args, width: int):
        seen = SimpleNamespace()

        def script(app):
            yield
            assert app.window().shape == (540, width, 3)
            app.press(pygame.K_z)
            yield from until(lambda: _settled(app, 0), "the settled robot")
            renderer = renderer_type(app.sim, *args)
            seen.field = renderer.render().astype(int)
            renderer.close()

            def painted() -> bool:
                return _error(app.window()[below_banner], seen.field[below_banner]) < 1.0

            yield from until(painted, "a frame of the view asked for")
            yield from ticks(20)
            seen.window = app.window().astype(int)
            seen.threads = [t.name for t in threading.enumerate()]
            seen.robot = app.states[-1].robot_pose[0]

        assert run_app(["run", "--config", config, *view.split()], script).code == 0
        return seen

    driver = look("--view driver", DriverViewRenderer, "blue", width=960)
    top = look("", TopDownRenderer, width=960 + 40)

    feed_threads = {"feeds-a", "feeds-b", "panel"}
    assert feed_threads.isdisjoint(driver.threads)
    assert feed_threads <= set(top.threads)

    x, y = _px(960, 540, *driver.robot[:2])
    marker = np.s_[y - 32 : y - 20, x - 10 : x + 11]
    assert _error(driver.window[below_banner], driver.field[below_banner]) < 0.5
    assert _error(driver.window[marker], driver.field[marker]) < 0.5
    assert _error(top.window[marker], top.field[marker]) > 40

    for seen in (driver, top):
        assert _banner_rows(seen.window[:, :960]) > 0
        assert _banner_rows(seen.field) == 0
        assert seen.field.std() > 10, "the view is blank"
    assert _error(driver.field, top.field) > 10

    for flags, seen, other in (([], top, driver), (["--view", "driver"], driver, top)):
        out = tmp_path / f"headless{len(flags)}"
        argv = ["run", "--config", config, "--headless", "--frames", 1, "--out", out, *flags]
        run_app(argv, lambda _s: ticks(0))
        frame = _read_png(out / "frame_00000.png")
        assert _error(frame[below_banner], seen.field[below_banner]) < 1.0
        assert _error(frame[below_banner], other.field[below_banner]) > 10


def _settled(app, since: int) -> bool:
    recent = app.states[since:]
    return len(recent) > 40 and np.ptp([s.robot_pose[0] for s in recent[-40:]], axis=0).max() < 1e-3


# controllers


@pytest.mark.build("box")
def test_no_pad_flag_builds_no_controller_manager(tmp_path, monkeypatch):
    config = write_config(tmp_path / "c.toml", render=BOX)
    monkeypatch.delenv("PWRDRIVE_NO_JOYSTICK")
    with_pad, pad = _hold_w_against_a_pad(monkeypatch, config)
    assert pad.inits == 1
    assert with_pad.controls[-1].chassis[0, 0] == pytest.approx(-MAX_VEL)
    assert "R0 r0 [blue] <- pad0:xbox" in with_pad.text

    keyboard, pad = _hold_w_against_a_pad(monkeypatch, config, "--no-pad")
    assert pad.inits == 0
    assert keyboard.controls[-1].chassis[0, 0] == MAX_VEL
    assert "R0 r0 [blue] <- keyboard" in keyboard.text
    assert keyboard.notes("--no-pad") == [
        "note: controllers disabled (--no-pad); the keyboard drives"
    ]
    moved = [s.states[-1].robot_pose[0, 0] - s.states[0].robot_pose[0, 0]
             for s in (with_pad, keyboard)]  # fmt: skip
    assert moved[0] < -0.2
    assert moved[1] > 0.2


@pytest.mark.build("box")
def test_no_joystick_env_skips_sdl_joystick_init(tmp_path, monkeypatch):
    config = write_config(tmp_path / "c.toml", render=BOX)
    monkeypatch.setenv("PWRDRIVE_NO_JOYSTICK", "1")
    without, pad = _hold_w_against_a_pad(monkeypatch, config)
    assert pad.inits == 0
    assert "(no controller detected" in without.text, "the controller manager was not running"
    assert without.controls[-1].chassis[0, 0] == MAX_VEL

    monkeypatch.delenv("PWRDRIVE_NO_JOYSTICK")
    control, pad = _hold_w_against_a_pad(monkeypatch, config)
    assert pad.inits == 1
    assert control.controls[-1].chassis[0, 0] == pytest.approx(-MAX_VEL)


def _hold_w_against_a_pad(monkeypatch, config: Path, *flags: str):
    """W asks for +x while a plugged-in pad's stick asks for -x: the sign says who drives."""
    pad = FakePad(monkeypatch, forward=-1.0)

    def script(app):
        app.keys.hold(pygame.K_w)
        yield from ticks(40)

    return run_app(["run", "--config", config, *flags], script), pad


# --record


@pytest.mark.build("box")
def test_record_flag_records_through_the_app_loop_and_resimulates(tmp_path, monkeypatch):
    fuel = "pool_size = 60\ndepot_count = 6\nchute_count = 6\npreload = 4"
    config = write_config(tmp_path / "c.toml", top="seed = 5", render=BOX, fuel=fuel)
    path = tmp_path / "s.parquet"

    def script(app):
        yield from ticks(10)
        app.keys.hold(pygame.K_w)
        yield from ticks(30)
        app.press(pygame.K_m)
        app.keys.hold(pygame.K_a, pygame.K_q, pygame.K_SPACE)
        yield from ticks(60)
        app.keys.hold(pygame.K_s, pygame.K_x, pygame.K_z)
        yield from ticks(60)
        app.keys.hold()
        yield from ticks(20)

    app = run_app(["run", "--config", config, "--record", path], script)
    assert len(app.states) > 180
    assert path.exists(), "nothing was recorded"
    recording = SessionReader(path)
    assert recording.num_ticks == len(app.states)
    assert recording.header.seed == 5
    assert recording.header.raw["dropped_ticks"] == 0

    fields = ("chassis", "intake_active", "extake", "shoot", "wrist_cmd")
    for t, given in enumerate(app.controls):
        written = recording.controls_at(t)
        for name in fields:
            np.testing.assert_array_equal(getattr(written, name), getattr(given, name), name)
    driven = {tuple(recording.controls_at(t).chassis[0, :2]) for t in range(len(app.states))}
    assert driven == {(0.0, 0.0), (MAX_VEL, 0.0), (0.0, MAX_VEL), (-MAX_VEL, 0.0)}

    started = recording.header.match_start_tick
    assert app.states[started - 1].match.match_state == PRE
    assert app.states[started].match.match_state == AUTO
    assert any(e.kind == "FIRED" for e in recording.events)

    again = Sim(recording.rebuild_config())
    again.reset(recording.header.seed)
    for t, lived in enumerate(app.states):
        if t == started:
            again.start_match()
        state = again.step(recording.controls_at(t))
        for name in ("robot_pose", "robot_vel", "robot_quat", "fuel_pos", "fuel_vel", "fuel_state"):
            expected = getattr(lived, name)
            np.testing.assert_array_equal(getattr(state, name), expected, f"{name} tick {t}")
            np.testing.assert_array_equal(
                getattr(recording.state_at(t), name), expected, f"recorded {name} tick {t}"
            )
        assert state.match.match_points.tolist() == lived.match.match_points.tolist()

    monkeypatch.chdir(tmp_path)
    bare = run_app(["run", "--config", config, "--record"], lambda _s: ticks(3))
    written = sorted((tmp_path / "sessions").glob("*[0-9].parquet"))
    assert len(written) == 1
    assert re.fullmatch(r"\d{8}-\d{6}_5\.parquet", written[0].name)
    assert SessionReader(written[0]).num_ticks == len(bare.states)


# --nt


@pytest.mark.build("box")
def test_nt_flag_starts_server_and_a_bind_failure_is_only_a_note(tmp_path, monkeypatch):
    config = write_config(tmp_path / "c.toml", render=BOX)

    def drive(*flags, look=lambda app: ticks(0)):
        def script(app):
            app.keys.hold(pygame.K_w)
            yield from ticks(20)
            yield from look(app)
            before = len(app.states)
            yield from ticks(20)
            assert len(app.states) >= before + 20
            assert app.states[-1].robot_pose[0, 0] > app.states[0].robot_pose[0, 0] + 0.2

        return run_app(["run", "--config", config, *flags], script)

    def sees_robot(port: int):
        def look(app):
            assert app.servers, "no NT server was started"
            yield from until(lambda: listening(port), f"a server on port {port}", seconds=30)
            with nt_client(port) as read:
                yield from until(lambda: read("Global/TruePose_arr"), "a pose over NT")
                x, y, _yaw = read("Global/TruePose_arr")
                assert app.states[0].robot_pose[0, 0] <= x <= app.states[-1].robot_pose[0, 0]
                assert y == pytest.approx(app.states[-1].robot_pose[0, 1], abs=0.05)

        return look

    assert nt_server.NT4_DEFAULT_PORT == 5810
    default = free_port()
    monkeypatch.setattr(nt_server, "NT4_DEFAULT_PORT", default)

    port = free_port()
    served = drive("--nt", "--nt-port", port, look=sees_robot(port))
    assert len(served.notes("NT4 fake-robot server on", f":{port} ")) == 1
    assert not listening(port), "the server outlived the app"

    drive("--nt", look=sees_robot(default))
    without = drive()
    assert without.servers == []
    assert without.notes("NT") == []

    # ntcore binds on its own thread and never reports a taken port, so today the one note claims
    # the server is up while nothing is served.
    with socket.create_server(("0.0.0.0", 0)) as owner:
        taken = owner.getsockname()[1]

        def look(_app):
            with nt_client(taken) as read:
                for _ in range(50):
                    assert read("Global/TruePose_arr") == []
                    yield

        blocked = drive("--nt", "--nt-port", taken, look=look)
    assert len(blocked.notes("NT")) == 1
    assert len(blocked.notes("NT4 fake-robot server on", f":{taken} ")) == 1

    failed = drive("--nt", "--nt-port", "-1")
    assert failed.servers == []
    assert len(failed.notes("NT")) == 1
    assert len(failed.notes("fake-robot NT server failed to start")) == 1
    assert "continuing without --nt" in failed.text


# --cameras-export and the camera robot


class WorkerClock:
    """``time`` as the export worker sees it: its own work costs nothing, so the time it has slept
    is the pace it asks for, however busy the machine is. Every other thread gets the real clock."""

    def __init__(self) -> None:
        self.slept = 0.0

    @staticmethod
    def _mine() -> bool:
        return threading.current_thread().name == "cameras-export"

    def perf_counter(self) -> float:
        return self.slept if self._mine() else time.perf_counter()

    def sleep(self, seconds: float) -> None:
        if self._mine():
            self.slept += seconds
        else:
            time.sleep(seconds)


def _more_frames(app, folder: Path, count: int):
    """The app never notices when the export worker dies, so a dead one is looked for here."""
    assert app.notes("camera export ->"), "the export did not start"
    have = len(jpegs(folder))

    def arrived() -> bool:
        assert threads_named("cameras-export"), "the export worker is gone"
        return len(jpegs(folder)) >= have + count

    yield from until(arrived, f"{count} more frames in {folder}")


@pytest.mark.build("cad")
def test_cameras_export_flag_writes_distorted_jpegs_of_the_camera_robot_at_cadence(
    tmp_path, monkeypatch
):
    config = write_config(tmp_path / "c.toml", render=CAD, robots=TWO_CAMERA_ROBOTS)
    out = tmp_path / "frames"
    clock = WorkerClock()
    monkeypatch.setattr(render_pipeline, "time", clock)

    def script(app):
        yield from until(lambda: _settled(app, 0), "the settled robots")
        yield from _more_frames(app, out, 24)

    app = run_app(["run", "--config", config, "--cameras-export", out], script)
    assert app.notes("camera export ->") == [
        f"note: camera export -> {out} (4 cams @30fps, real distortion)"
    ]
    assert {p.name.rsplit("_", 1)[0] for p in out.iterdir()} == set(CAMERAS)

    # Exactly 30 without the machine's load in it, less the one frame in 24 the worker may have
    # waited for but not written when the app closed.
    assert clock.slept > 0, "the export never waited"
    rate = (len(jpegs(out)) - 1) / clock.slept
    assert rate == pytest.approx(30.0, rel=0.05)

    for camera in CAMERAS:
        exported = cv2.imread(str(jpegs(out, camera)[-1]))
        assert exported.shape == (600, 800, 3)
        flat = _camera_view(app.sim, 1, camera)
        calibration = CAMERA_CALIB[camera]
        middle = np.s_[60:540, 80:720]
        undistorted = cv2.undistort(exported, calibration.K, calibration.dist)
        straight = _error(undistorted[middle], flat[middle])
        bent = _error(exported[middle], flat[middle])
        # Measured 1.45 to 2.0; an undistorted JPEG gives less than 1. The lens bends little
        # (k1 = 0.05) and JPEG noise is in both numbers, so the ratio cannot be large.
        assert bent > 1.25 * straight, f"{camera}: {bent:.2f} exported, {straight:.2f} undistorted"


@pytest.mark.build("cad")
def test_camera_robot_selection_and_export_with_panel_closed_and_in_driver_view(tmp_path):
    config = write_config(
        tmp_path / "c.toml", render="meshes = true", robots=TWO_CAMERA_ROBOTS, size=(640, 360)
    )

    def shows_robot_1(picture: np.ndarray, app) -> None:
        errors = [
            _error(picture, cv2.resize(_camera_view(app.sim, robot, "front_left"),
                                       picture.shape[1::-1], interpolation=cv2.INTER_AREA))
            for robot in (1, 2)
        ]  # fmt: skip
        first, second = errors
        assert first < 0.5 * second, f"off by {first:.1f} from robot 1, {second:.1f} from robot 2"

    out = tmp_path / "topdown"

    def close_panel(app):
        app.press(pygame.K_z)
        yield from until(
            lambda: _settled(app, 0) and app.window()[60:260, 640:].std() > 10, "the feeds"
        )
        yield from ticks(30)
        assert app.window().shape[1] == 640 + 320
        shows_robot_1(app.window()[42:282, 640:, ::-1], app)
        app.press(pygame.K_c)
        yield from until(lambda: app.window().shape[1] == 640, "the panel to close")
        yield from _more_frames(app, out, 5)
        assert app.window().shape[1] == 640

    app = run_app(["run", "--config", config, "--cameras-export", out], close_panel)
    shows_robot_1(decode(jpegs(out, "front_left")[-1].read_bytes()), app)

    folder = []

    def driver_view(app):
        yield from until(lambda: _settled(app, 0), "the settled robots")
        assert app.notes("camera export ->"), "the export did not start"
        folder.append(Path(app.notes("camera export ->")[0].split()[4]))
        yield from _more_frames(app, folder[0], 5)
        assert app.window().shape[1] == 640
        assert threads_named("feeds-") == []

    try:
        app = run_app(
            ["run", "--config", config, "--view", "driver", "--cameras-export"], driver_view
        )
        shows_robot_1(decode(jpegs(folder[0], "front_left")[-1].read_bytes()), app)
    finally:
        for path in folder:
            shutil.rmtree(path)


# --perception


def _run_perception(config: Path, flags: list, *, up: bool, look):
    with PiNetwork(up=up) as network:
        port = free_port()

        def script(app):
            with nt_client(port) as read:
                yield from look(app, network, read)
            yield from ticks(5)
            assert len(app.servers) - len(app.closed) == int(listening(port))

        app = run_app(["run", "--config", config, "--nt-port", port, *flags], script)
        assert not listening(port), "an NT server outlived the app"
        assert app.closed == app.servers
        return app, network


@pytest.mark.build("cad")
def test_perception_startup_failure_prints_one_note_keeps_ticking_and_owns_one_nt_server(tmp_path):
    config = write_config(tmp_path / "c.toml", render=CAD)

    def working(app, network, read):
        assert len(app.notes("perception loop up")) == 1
        yield from until(lambda: read("Global/pose_arr"), "the Pis' pose over NT")
        assert read("Global/pose_arr")[:2] == pytest.approx(PiNetwork.POSE, abs=1e-5)
        yield from until(lambda: network.topics.count("robot/odometry") >= 30, "odometry")
        yield from until(lambda: all(network.frames.values()), "a frame from every camera")
        assert decode(network.frames["192.168.252.3", 5010][0]).shape == (600, 800, 3)

    app, network = _run_perception(config, ["--perception"], up=True, look=working)
    assert len(network.frames) == 4
    assert len(app.servers) == 1
    assert app.notes("failed") == []
    assert threads_named("autobahn-bridge") == []

    before = threads_named("feeder-")

    def fallen_back(app, _network, read):
        assert app.servers, "the fallback started no NT server"
        app.keys.hold(pygame.K_w)
        yield from until(lambda: read("Global/TruePose_arr"), "the robot over NT")
        ticked = len(app.states)
        yield from ticks(50)
        assert len(app.states) >= ticked + 50
        assert app.states[-1].robot_pose[0, 0] > app.states[0].robot_pose[0, 0] + 0.5
        assert read("Global/pose_arr") == []

    app, network = _run_perception(config, ["--perception"], up=False, look=fallen_back)
    assert ("192.168.252.2", 8080) in network.attempts, "the app never tried to reach the Pis"
    assert len(app.servers) == 1
    assert app.notes("perception") == [
        "note: perception stack failed to start (autobahn bridge failed to start); "
        "continuing without it"
    ]
    # The stack that failed to start is dropped without close(): its four senders never end.
    assert len(threads_named("feeder-")) == len(before) + 4


@pytest.mark.build("cad")
def test_perception_headless_runs_against_offline_fakes(tmp_path, monkeypatch):
    config = write_config(tmp_path / "c.toml", robots=ONE_IDLE)
    count = 510
    now = [0.0]
    steps = []
    real_step = Sim.step

    def costly_step(sim, controls):
        steps.append(now[0])
        now[0] += 0.300 if len(steps) == 100 else 0.007
        return real_step(sim, controls)

    monkeypatch.setattr(Sim, "step", costly_step)
    monkeypatch.setattr(
        orchestrator,
        "time",
        SimpleNamespace(
            perf_counter=lambda: now[0],
            time=lambda: now[0],
            sleep=lambda seconds: now.__setitem__(0, now[0] + seconds),
        ),
    )
    with PiNetwork(up=True) as network:
        argv = ["run", "--config", config, "--perception", "--headless", "--nt-port", free_port()]
        app = run_app([*argv, "--frames", count], lambda _s: ticks(0))
        end = time.monotonic() + 30
        while not all(network.frames.values()) and time.monotonic() < end:
            time.sleep(0.05)

    assert app.code == 0
    assert len(app.states) == count
    # 7 ms ticks and one 300 ms stall: the loop sleeps the rest of each 20 ms and catches up.
    assert now[0] == pytest.approx(count * 0.020, rel=0.01)

    lines = [ln for ln in app.text.splitlines() if "] perception: " in ln]
    assert [ln[: ln.index("]") + 1] for ln in lines] == ["[   5.0s]", "[  10.0s]"]
    # The first line can only say that a rate needs two samples.
    assert "warming up" in lines[0]
    assert re.search(r"frames/s \[.*\] \| tags/s .* \| autobahn up$", lines[1])

    speeds = np.array([c.chassis[0] for c in app.controls])
    # A sine of 0.8 m/s with a 14 s period along x: full speed at 3.5 s, standing at 7 s.
    assert speeds[175, 0] == pytest.approx(0.8, abs=1e-3)
    assert speeds[350, 0] == pytest.approx(0.0, abs=1e-3)
    xs = [s.robot_pose[0, 0] for s in app.states]
    assert 1.0 < max(xs) - min(xs) < 3.6
    assert {s.match.match_state for s in app.states} == {PRE}

    assert len(app.servers) == 1
    assert app.closed == app.servers
    assert network.topics.count("robot/odometry") > 0
    assert all(network.frames.values()), "a camera never reached its Pi"


@pytest.mark.build("cad")
def test_perception_export_nt_precedence_matrix(tmp_path):
    config = write_config(tmp_path / "c.toml", render=CAD)
    cases = [(p, e, n, True) for p in (0, 1) for e in (0, 1) for n in (0, 1)]
    cases += [(1, 1, 0, False), (1, 0, 1, False)]

    for perception, export, nt, up in cases:
        case = f"perception={perception} export={export} nt={nt} network={up}"
        out = tmp_path / case.replace(" ", "_")
        flags = ["--perception"] * perception + ["--nt"] * nt
        flags += ["--cameras-export", out] * export
        pis_get_frames = bool(perception and up)
        files_get_frames = bool(export and not pis_get_frames)

        def look(app, network, read, *, out=out, pis=pis_get_frames, files=files_get_frames):
            assert len(app.notes("perception loop up")) == int(pis), out
            if pis:
                yield from until(lambda: all(network.frames.values()), f"frames at the Pis, {out}")
            elif files:
                yield from _more_frames(app, out, 2)
            if app.servers:
                yield from until(lambda: read("Global/TruePose_arr"), f"NT, {out}")
            if pis:
                yield from until(lambda: read("Global/pose_arr"), f"the Pis' pose, {out}")
            yield from ticks(20)
            assert bool(read("Global/pose_arr")) == pis

        app, network = _run_perception(config, flags, up=up, look=look)
        assert len(app.servers) == int(perception or nt), case
        assert any(network.frames.values()) == pis_get_frames, case
        assert out.exists() == files_get_frames, case
        assert len(app.notes("camera export ->")) == int(files_get_frames), case
        fell_back = int(perception and not up)
        assert len(app.notes("perception stack failed to start")) == fell_back, case
        assert bool(network.attempts) == bool(perception), case


# replay


def test_replay_missing_file_exits_2_with_one_line(tmp_path):
    missing = tmp_path / "absent.parquet"
    result = run_process("replay", missing, cwd=tmp_path)
    assert result.returncode == 2
    assert result.stderr.splitlines() == [f"error: replay file not found: {missing}"]
    assert "Traceback" not in result.stdout


@pytest.mark.build("box")
def test_replay_subcommand_parses_and_opens_a_recording(tmp_path):
    robot = '[[robots]]\nname = "r0"\ncontrol = "human"\nstart_pose = [8.27, 2.5, 0.0]\n'

    def record(name: str, key: int, size: tuple[int, int]) -> Path:
        config = write_config(tmp_path / f"{name}.toml", render=BOX, robots=robot, size=size)

        def script(app):
            app.keys.hold(key)
            yield from ticks(60)

        run_app(["run", "--config", config, "--record", tmp_path / f"{name}.parquet"], script)
        return tmp_path / f"{name}.parquet"

    east = record("east", pygame.K_w, (960, 540))
    west = record("west", pygame.K_s, (800, 450))

    for file, (width, height), sign in ((east, (960, 540), 1), (west, (800, 450), -1)):
        recording = SessionReader(file)
        seen: list[tuple[float, float]] = []

        def script(app, *, file=file, size=(width, height), seen=seen):
            yield
            assert pygame.display.get_caption()[0] == f"PWRDrive REPLAY \N{EM DASH} {file.name}"
            assert app.window().shape == (size[1], size[0], 3)
            seen.append(_blue_robot(app.window()))
            app.press(pygame.K_END)
            yield from ticks(3)
            seen.append(_blue_robot(app.window()))

        app = run_app(["replay", file], script)
        assert app.code == 0
        assert app.states == [], "a replay must not step the physics"
        assert len(seen) == 2, "the replay window never opened"
        for tick, (x, y) in zip((0, recording.num_ticks - 1), seen, strict=True):
            pose = recording.state_at(tick).robot_pose[0]
            assert (x, y) == pytest.approx(_px(width, height, *pose[:2]), abs=4)
        assert sign * (seen[1][0] - seen[0][0]) > 20


def _blue_robot(window: np.ndarray) -> tuple[float, float]:
    band = window[270:].astype(int)
    blue = (band[..., 2] > 100) & (band[..., 0] < 40) & (band[..., 1] < 40)
    ys, xs = np.nonzero(blue)
    assert len(xs) > 50, "no blue robot in the picture"
    return (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2 + 270
