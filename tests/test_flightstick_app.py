"""`pwrdrive run --flightstick`: the real windowed loop fed HID reports."""

from __future__ import annotations

import numpy as np
import pytest
from flightstick_rig import MS, TWIST, FakeHid, Rig, X, Y, wait_for
from test_app_e2e import AppDriver, _dummy_video_available

import pwrdrive.app.cli as cli
from pwrdrive.config import load_config
from pwrdrive.config.models import MatchConfig, RobotEntry, ShootingConfig
from pwrdrive.control.flightstick import (
    EXTAKE,
    INTAKE,
    SHOOT,
    STOW,
    Buttons,
    FlightstickSource,
)
from pwrdrive.core.sim import WRIST_CMD_AUTO, WRIST_CMD_TOP
from pwrdrive.render.pipeline import RenderPipeline

pygame = pytest.importorskip("pygame")
needs_video = pytest.mark.skipif(
    not _dummy_video_available(), reason="SDL dummy video driver unavailable"
)


def primitives():
    config = load_config(None)
    robot = config.robots[0].model_copy(update={"start_pose": (2.4, 5.5585, 0.0)})
    render = config.render.model_copy(update={"meshes": False})
    return config.model_copy(update={"render": render, "robots": (robot,)})


class Session(AppDriver):
    """The app with a flightstick: `hold(frame, ...)` sets what the stick reports from then on,
    one report per sim tick. The stick's clock and the app's move 20 ms per tick."""

    def __init__(self, rig: Rig):
        super().__init__()
        self.rig = rig
        self.axes, self.buttons = {}, ()
        self.silent = False
        self.log: list = []
        self.mechanisms: list = []
        self.toasts: list = []
        self.phases: list[int] = []
        self.every.append(lambda _: self._tick())

    def _tick(self):
        if self.rig.bus.plugged and not self.silent:
            self.rig.put(self.axes, self.buttons, after_ms=20)
        else:
            self.rig.now += 20 * MS

    def hold(self, frame, axes=None, buttons=()):
        self.at(frame, lambda _: self.__dict__.update(axes=axes or {}, buttons=buttons))

    def unplug(self):
        self.rig.bus.plugged = False
        self.rig.lose()

    def drive(self, monkeypatch, frames, config=None, **kwargs):
        config = config or primitives()
        inner = cli._controls_from_sources

        def spy(sources, state, *a):
            controls = inner(sources, state, *a)
            self.phases.append(int(state.match.match_state))
            self.log.append((state.robot_pose[0].copy(), controls.chassis[0].copy(),
                             bool(controls.intake_active[0]),
                             cli._source_labels(config, sources, None)[0]))  # fmt: skip
            self.mechanisms.append((bool(controls.extake[0]), bool(controls.shoot[0]),
                                    int(controls.wrist_cmd[0])))  # fmt: skip
            return controls

        publish = RenderPipeline.publish

        def shown(pipeline, state, **k):
            self.toasts.append(k["overlay"].toasts)
            publish(pipeline, state, **k)

        monkeypatch.setattr(cli, "_controls_from_sources", spy)
        monkeypatch.setattr(RenderPipeline, "publish", shown)
        monkeypatch.setattr(pygame.time, "get_ticks", lambda: self.frame * 20)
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
        s.hold(360, {Y: 1.0}, (INTAKE,))
        s.at(380, lambda s: s.unplug())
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
def test_a_red_robot_is_driven_through_auto_with_forward_away_from_its_own_wall(
    monkeypatch, capsys
):
    red = RobotEntry(name="robot0", alliance="red", control="human")
    config = primitives().model_copy(update={"robots": (red,)})
    with Rig() as rig:
        s = Session(rig)
        s.hold(10, {Y: -1.0})
        s.at(40, lambda d: d.grabs.update(match=d.state().match.match_state))
        s.drive(monkeypatch, 50, config, auto_start=True)
        assert s.grabs["match"] == cli._MATCH_STATE_AUTO
        assert np.allclose([c for _, c, *_ in s.log[15:50]], [-rig.params.max_vel, 0, 0])
        assert "RED alliance: push = -x" in capsys.readouterr().out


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


@needs_video
def test_the_lost_stick_message_stays_steady_and_goes_when_the_stick_is_back(monkeypatch):
    with Rig() as rig:
        s = Session(rig)
        s.at(20, lambda s: s.unplug())
        s.at(480, lambda _: rig.bus.replug())
        s.drive(monkeypatch, 520)
    lost = [cli._STICK_LOST_TOAST in t for t in s.toasts]
    assert not any(lost[:20]) and all(lost[22:480]) and not any(lost[482:])


@needs_video
def test_extake_stow_and_manual_fire_reach_the_robot(monkeypatch):
    config = primitives().model_copy(update={"shooting": ShootingConfig(manual_fire=True)})
    with Rig() as rig:
        s = Session(rig)
        for frame, button in ((20, EXTAKE), (60, STOW), (100, SHOOT)):
            s.hold(frame, buttons=(button,))
            s.hold(frame + 20)
        s.drive(monkeypatch, 140, config, auto_start=True)
    extake, shoot, wrist = (np.array(column) for column in zip(*s.mechanisms, strict=True))
    for on, start in ((extake, 20), (wrist == WRIST_CMD_TOP, 60), (shoot, 100)):
        assert on[start + 1 : start + 20].all()
        assert not on[:start].any() and not on[start + 23 :].any()
    assert set(wrist) == {WRIST_CMD_AUTO, WRIST_CMD_TOP}


@needs_video
def test_the_keyboard_drives_the_loop_until_the_sticks_first_report(monkeypatch):
    with Rig() as rig:
        s = Session(rig)
        s.silent = True
        s.at(5, lambda s: s.keys.down.add(pygame.K_w))
        s.at(40, lambda s: s.__dict__.update(silent=False))
        s.drive(monkeypatch, 60)
        top = rig.params.max_vel
    cmd = np.array([c for _, c, *_ in s.log])
    label = [w for *_, w in s.log]
    assert np.allclose(cmd[7:40], [top, 0, 0]) and np.abs(cmd[42:]).max() == 0
    assert set(label[:40]) == {"keyboard (no flightstick)"} and set(label[42:]) == {"flightstick"}


@needs_video
def test_strict_auto_locks_the_stick_out_and_teleop_starts_on_its_newest_state(monkeypatch):
    follow, followed = Buttons.follow, []
    monkeypatch.setattr(Buttons, "follow", lambda b, s: (followed.append(s), follow(b, s))[1])
    poll, polls = FlightstickSource.poll, []
    monkeypatch.setattr(
        FlightstickSource, "poll", lambda s: (poll(s), polls.append(len(followed)))[0]
    )
    robot = RobotEntry(name="robot0", alliance="blue", control="human", auton="idle")
    config = primitives().model_copy(
        update={"robots": (robot,), "match": MatchConfig(strict_auto_lockout=True)}
    )
    with Rig() as rig:
        s = Session(rig)
        s.hold(10, {Y: 1.0}, (EXTAKE,))
        s.hold(500, {Y: -1.0}, (INTAKE,))
        s.drive(monkeypatch, 1020, config, auto_start=True)
        top = rig.params.max_vel
    teleop = s.phases.index(cli._MATCH_STATE_AUTO + 1)
    locked_out = slice(1, teleop)
    assert teleop > 990 and set(s.phases[locked_out]) == {cli._MATCH_STATE_AUTO}
    cmd = np.array([c for _, c, *_ in s.log])
    intake = np.array([i for *_, i, _ in s.log])
    extake = np.array([e for e, *_ in s.mechanisms])
    assert np.abs(cmd[:teleop]).max() == 0 and not intake[:teleop].any() and not extake.any()
    assert np.allclose(cmd[teleop:], [top, 0, 0]) and intake[teleop:].all()
    in_teleop = polls[teleop - len(s.log) :]
    assert len(polls) - len(in_teleop) <= 1 and in_teleop[0] <= 4


@pytest.fixture
def launch(monkeypatch):
    """`cli.main` on the real windowed loop, on primitives and the SDL dummy display."""
    monkeypatch.delenv("PWRDRIVE_NO_JOYSTICK", raising=False)
    monkeypatch.setattr(cli, "_resolve_meshes", lambda *_: (primitives(), None))
    real = cli.run_windowed

    def launch(argv, driver):
        def windowed(config, **kwargs):
            monkeypatch.setattr(cli, "run_windowed", real)
            driver.run(config, **kwargs)

        monkeypatch.setattr(cli, "run_windowed", windowed)
        return cli.main(argv)

    return launch


class NoPads:
    """A pad manager that finds no pad, and counts itself."""

    def __init__(self, made):
        made.append(self)
        self.slots = ()

    def __getattr__(self, name):
        return {
            "connection_status": dict,
            "drain_messages": list,
            "any_pad_connected": lambda: False,
        }.get(name, lambda *_, **__: None)


@needs_video
def test_without_the_flag_nothing_opens_the_stick_and_pads_work_as_before(launch, monkeypatch):
    pads = []
    monkeypatch.setattr(cli, "HidApi", lambda: pytest.fail("opened the stick unasked"))
    monkeypatch.setattr(cli, "ControllerManager", lambda *_, **__: NoPads(pads))
    d = AppDriver()
    d.at(5, lambda d: d.quit())
    assert launch(["run"], d) == 0
    assert len(pads) == 1 and d.frame > 5


@needs_video
@pytest.mark.parametrize("ending", ["quit", "ctrl-c"])
def test_the_flag_reads_the_stick_for_the_session_and_then_lets_go(
    launch, monkeypatch, capsys, ending
):
    bus, readers = FakeHid(), []
    monkeypatch.setattr(cli, "HidApi", bus.api)
    monkeypatch.setattr(cli, "ControllerManager", lambda *_, **__: pytest.fail("pads started"))
    start = cli.StickReader.start
    monkeypatch.setattr(cli.StickReader, "start", lambda r: (readers.append(r), start(r))[1])
    d = AppDriver()

    def end(d):
        assert readers[0]._thread.is_alive()
        assert wait_for(lambda: bus.opened == 1) and bus.closed == 0
        if ending == "ctrl-c":
            raise KeyboardInterrupt
        d.quit()

    d.at(5, end)
    if ending == "ctrl-c":
        with pytest.raises(KeyboardInterrupt):
            launch(["run", "--flightstick"], d)
    else:
        assert launch(["run", "--flightstick"], d) == 0
    assert not readers[0]._thread.is_alive()
    assert (bus.opened, bus.closed, bus.exclusive, bus.forbidden) == (1, 1, [False], [])
    assert "BLUE alliance: push = +x" in capsys.readouterr().out


def test_the_flag_needs_the_window():
    with pytest.raises(SystemExit):
        cli.main(["run", "--flightstick", "--headless", "--frames", "1"])
