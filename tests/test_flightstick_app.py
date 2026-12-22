"""`pwrdrive run --flightstick`: the real windowed loop fed HID reports."""

from __future__ import annotations

import numpy as np
import pytest
from flightstick_rig import MS, TWIST, Rig, X, Y
from test_app_e2e import AppDriver, _dummy_video_available

import pwrdrive.app.cli as cli
from pwrdrive.config import load_config
from pwrdrive.config.models import RobotEntry
from pwrdrive.control.flightstick import INTAKE

pygame = pytest.importorskip("pygame")
needs_video = pytest.mark.skipif(
    not _dummy_video_available(), reason="SDL dummy video driver unavailable"
)


def primitives():
    config = load_config(None)
    return config.model_copy(update={"render": config.render.model_copy(update={"meshes": False})})


class Session(AppDriver):
    """The app with a flightstick: `hold(frame, ...)` sets what the stick reports from then on,
    one report per sim tick on a clock that moves 20 ms per tick."""

    def __init__(self, rig: Rig):
        super().__init__()
        self.rig = rig
        self.axes, self.buttons = {}, ()
        self.log: list = []
        self.every.append(lambda _: self._tick())

    def _tick(self):
        if self.rig.bus.plugged:
            self.rig.put(self.axes, self.buttons, after_ms=20)
        else:
            self.rig.now += 20 * MS

    def hold(self, frame, axes=None, buttons=()):
        self.at(frame, lambda _: self.__dict__.update(axes=axes or {}, buttons=buttons))

    def drive(self, monkeypatch, frames, config=None, **kwargs):
        config = config or primitives()
        inner = cli._controls_from_sources

        def spy(sources, state, *a):
            controls = inner(sources, state, *a)
            self.log.append((state.robot_pose[0].copy(), controls.chassis[0].copy(),
                             bool(controls.intake_active[0]),
                             cli._source_labels(config, sources, None)[0]))  # fmt: skip
            return controls

        monkeypatch.setattr(cli, "_controls_from_sources", spy)
        self.at(frames, lambda d: d.quit())
        self.run(config, stick=self.rig.reader, **kwargs)


@needs_video
def test_the_loop_drives_by_the_stick_alone(monkeypatch, capsys):
    monkeypatch.delenv("PWRDRIVE_NO_JOYSTICK", raising=False)

    def no_pads(*_):
        raise AssertionError("the pad code must not touch the flightstick")

    monkeypatch.setattr(pygame.joystick, "init", no_pads)
    monkeypatch.setattr(cli, "ControllerManager", no_pads)
    with Rig() as rig:
        s = Session(rig)
        s.hold(40, {TWIST: -0.5})
        s.hold(80)
        s.hold(120, {X: 1.0})
        s.hold(160)
        s.hold(200, {Y: -1.0})
        s.hold(240)
        s.hold(280, buttons=(INTAKE,))
        s.hold(320)

        def unplug(_):
            rig.bus.plugged = False
            rig.lose()

        s.hold(360, {Y: 1.0}, (INTAKE,))
        s.at(380, unplug)
        s.at(420, lambda _: rig.bus.replug())
        s.drive(monkeypatch, 460)
        top = rig.params.max_vel

    pose = np.array([p for p, *_ in s.log])
    cmd = np.array([c for _, c, *_ in s.log])
    intake = np.array([i for *_, i, _ in s.log])
    label = [w for *_, w in s.log]
    moved = lambda a, b: pose[b] - pose[a]  # noqa: E731

    assert np.abs(cmd[2:40]).max() == 0 and np.abs(moved(20, 40)[:2]).max() < 1e-3
    turned = moved(40, 110)[2]
    assert (cmd[45:80, 2] > 0).all() and np.abs(cmd[45:80, :2]).max() == 0 and turned > 0.5
    assert np.allclose(cmd[125:160], [0, -top, 0]) and np.allclose(cmd[205:240], [top, 0, 0])
    assert moved(120, 160)[1] < -0.5 and abs(moved(120, 160)[0]) < 0.3
    assert moved(200, 240)[0] > 0.5 and abs(moved(200, 240)[1]) < 0.3
    assert not intake[:280].any() and intake[283:320].all() and not intake[325:360].any()
    assert intake[365:380].all() and np.allclose(cmd[365:380], [-top, 0, 0])
    assert np.abs(cmd[383:420]).max() == 0 and not intake[383:420].any()
    assert set(label[383:420]) == {"FLIGHTSTICK LOST"}
    assert np.allclose(cmd[430:458], [-top, 0, 0]) and label[440] == "flightstick"
    assert "TRIGGER" in capsys.readouterr().out


@needs_video
def test_a_red_robot_is_driven_through_auto_with_forward_away_from_its_own_wall(monkeypatch):
    red = RobotEntry(name="robot0", alliance="red", control="human")
    config = primitives().model_copy(update={"robots": (red,)})
    with Rig() as rig:
        s = Session(rig)
        s.hold(10, {Y: -1.0})
        s.at(40, lambda d: d.grabs.update(match=d.state().match.match_state))
        s.drive(monkeypatch, 50, config, auto_start=True)
        assert s.grabs["match"] == cli._MATCH_STATE_AUTO
        assert np.allclose([c for _, c, *_ in s.log[15:50]], [-rig.params.max_vel, 0, 0])


@needs_video
def test_full_deflection_drives_the_same_path_bit_for_bit_as_the_stock_keyboard(monkeypatch):
    legs = [
        (20, {TWIST: -1.0}, pygame.K_q),
        (30, {}, None),
        (60, {X: 1.0}, pygame.K_d),
        (90, {}, None),
        (100, {Y: -1.0}, pygame.K_w),
        (130, {TWIST: 1.0, Y: 1.0}, (pygame.K_e, pygame.K_s)),
        (150, {}, None),
    ]
    with Rig() as rig:
        by_stick = Session(rig)
        for frame, axes, _ in legs:
            by_stick.hold(frame - 1, axes)
        by_stick.drive(monkeypatch, 180)

    monkeypatch.undo()
    by_keys, path = AppDriver(), []
    by_keys.every.append(lambda d: path.append(d.state().robot_pose[0].copy()))

    def press(keys):
        by_keys.keys.down = set(keys if isinstance(keys, tuple) else [keys] if keys else [])

    for frame, _, keys in legs:
        by_keys.at(frame, lambda _, keys=keys: press(keys))
    by_keys.at(180, lambda d: d.quit())
    by_keys.run(primitives(), pads=False)

    stick_path = np.array([p for p, *_ in by_stick.log])[1:180]
    assert np.abs(stick_path[-1] - stick_path[0]).max() > 0.5
    assert np.array_equal(stick_path, np.array(path)[1:180])


@pytest.fixture
def launched(monkeypatch):
    calls = []
    monkeypatch.setattr(cli, "run_windowed", lambda *_, **k: calls.append(k))
    return calls


def test_without_the_flag_nothing_opens_the_stick_and_pads_work_as_before(launched, monkeypatch):
    monkeypatch.setattr(cli, "HidApi", lambda: pytest.fail("opened the stick unasked"))
    assert cli.main(["run"]) == 0
    assert launched[0]["stick"] is None and launched[0]["pads"] is True


def test_the_flag_reads_the_stick_for_the_session_and_then_lets_go(launched, monkeypatch):
    with Rig() as rig:
        monkeypatch.setattr(cli, "HidApi", lambda: rig.reader._hid)
        assert cli.main(["run", "--flightstick"]) == 0
        assert not launched[0]["stick"]._thread.is_alive()


def test_the_flag_needs_the_window():
    with pytest.raises(SystemExit):
        cli.main(["run", "--flightstick", "--headless", "--frames", "1"])
