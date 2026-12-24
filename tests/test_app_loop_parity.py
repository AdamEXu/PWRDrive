"""What the windowed loop does each tick with devices, sources, the window and the driver's text."""

from __future__ import annotations

import itertools
import math
import threading
import time
from dataclasses import replace

import numpy as np
import pygame
import pytest
from app_rig import AUTO, PRE, TELEOP, App, box_config
from pygame._sdl2 import controller

from pwrdrive.config.models import RobotEntry
from pwrdrive.control.scripted import AutonShootSource, ScriptedSource
from pwrdrive.core import aiming
from pwrdrive.render.driver_view import DriverViewRenderer
from pwrdrive.render.feeds_panel import FeedsPanel
from pwrdrive.render.pipeline import RenderPipeline, RenderWorker
from pwrdrive.render.topdown import TopDownRenderer

box = pytest.mark.build("box")
OUTSIDE_ZONE = pytest.mark.filterwarnings("ignore:.*outside its own (blue|red) ALLIANCE ZONE")
STILL = [0, 0, 0]
FORWARD, LEFT, SPIN = [3.5, 0, 0], [0, 3.5, 0], 7.605
FAST = {"solver": {"substeps": 1}}


def entry(name, control, pose, **kw):
    return RobotEntry(name=name, control=control, start_pose=pose, **kw)


def commands(app, robot, start=0, stop=None):
    return np.array([t.controls.chassis[robot] for t in app.ticks[start:stop]])


def pose(app, tick, robot):
    return app.ticks[tick].state.robot_pose[robot]


def velocity(app, tick, robot):
    return app.ticks[tick].state.robot_vel[robot]


class Screen:
    """What the loop hands the renderers each tick: the HUD labels, and which robot shot."""

    def __init__(self, monkeypatch) -> None:
        self.labels: list[tuple[str, ...]] = []
        self.shots: list[list[tuple[str, int, tuple]]] = []
        self.pipeline = None
        publish = RenderPipeline.publish

        def watched(pipeline, state, **kw):
            snap = publish(pipeline, state, **kw)
            self.pipeline = pipeline
            self.labels.append(snap.labels)
            shots = [e for e in pipeline._sim.last_events if hasattr(e, "kind")]
            self.shots.append([(str(e.kind), int(e.robot), tuple(e.data)) for e in shots])
            return snap

        monkeypatch.setattr(RenderPipeline, "publish", watched)


class Pad:
    """An Xbox pad at rest: sticks on axes 0, 1 and 3, 4, triggers at -1 on 2 and 5."""

    def __init__(self) -> None:
        self.axes = [0.0, 0.0, -1.0, 0.0, 0.0, -1.0]
        self.instance = -1

    def init(self) -> None: ...

    def get_instance_id(self) -> int:
        return self.instance

    def get_name(self) -> str:
        return "Xbox Series X Controller"

    def get_guid(self) -> str:
        return "0300"

    def get_numaxes(self) -> int:
        return len(self.axes)

    def get_numbuttons(self) -> int:
        return 12

    def get_axis(self, axis: int) -> float:
        return self.axes[axis]

    def get_button(self, button: int) -> int:
        return 0


class Usb:
    """The pads SDL sees. Stands in for pygame.joystick only: the app's own backend, manager and
    event queue are real. As in SDL, starting the subsystem posts an event per pad present, and a
    pad that comes back has a new instance id."""

    def __init__(self, monkeypatch, *present: Pad) -> None:
        self._ids = itertools.count(40)
        self.pads: list[Pad] = []
        self.calls: list[str] = []
        self._started = False
        monkeypatch.delenv("PWRDRIVE_NO_JOYSTICK", raising=False)
        monkeypatch.setattr(pygame.joystick, "init", self._start)
        monkeypatch.setattr(pygame.joystick, "get_init", lambda: self._started)
        monkeypatch.setattr(pygame.joystick, "get_count", self._count)
        monkeypatch.setattr(pygame.joystick, "Joystick", self._open)
        monkeypatch.setattr(controller, "init", lambda: None)
        monkeypatch.setattr(controller, "is_controller", lambda index: False)
        for pad in present:
            self._connect(pad)

    def _connect(self, pad: Pad) -> int:
        pad.instance = next(self._ids)
        self.pads.append(pad)
        return len(self.pads) - 1

    def _start(self) -> None:
        self.calls.append("joystick.init")
        if not self._started:
            self._started = True
            for index in range(len(self.pads)):
                self._added(index)

    def _count(self) -> int:
        self.calls.append("joystick.get_count")
        return len(self.pads)

    def _open(self, index: int) -> Pad:
        self.calls.append("joystick.open")
        return self.pads[index]

    def _added(self, index: int) -> None:
        pygame.event.post(pygame.event.Event(pygame.JOYDEVICEADDED, device_index=index))

    def plug(self, pad: Pad) -> None:
        self._added(self._connect(pad))

    def unplug(self, pad: Pad) -> None:
        self.pads.remove(pad)
        gone = pygame.event.Event(pygame.JOYDEVICEREMOVED, instance_id=pad.instance)
        pygame.event.post(gone)


@pytest.mark.build("box", "cad")
def test_window_scaled_size_and_notice_under_a_small_desktop(monkeypatch, capsys):
    screen = Screen(monkeypatch)

    def start(desktop, script, **render):
        monkeypatch.setattr(pygame.display, "get_desktop_sizes", lambda: [desktop])
        render = {"width": 1600, "height": 900, "fps": 5} | render
        app = App().run(box_config(render=render), script)
        window, model = app.ticks[0].window, screen.pipeline._sim.model
        drawn = screen.pipeline._sim.config.render
        assert window[1] == drawn.height
        compiled = (model.vis.global_.offwidth, model.vis.global_.offheight)
        assert compiled == (drawn.width, drawn.height), "the model was compiled for another size"
        notices = [ln for ln in capsys.readouterr().out.splitlines() if "scaled to fit" in ln]
        return app, window, notices

    def look(app):
        yield 1

    # 16 px and 96 px are kept for the window frame, so 1600x900 just fits the second one.
    for roomy in ((2560, 1440), (1616, 996)):
        _, window, notices = start(roomy, look, meshes=False)
        assert window == (1600, 900) and notices == [], f"on a {roomy} desktop"

    _, window, notices = start((1920, 756), look, meshes=False)
    assert window == (1172, 660), "a low desktop"
    assert window[0] / window[1] == pytest.approx(16 / 9, abs=0.005)
    assert notices == [
        "note: window scaled to fit the display: top-down 1600x900 -> 1172x660 "
        "(desktop 1920x756, feed panel 0px)"
    ]

    def open_panel(app):
        yield 1
        yield from app.tap(pygame.K_c)
        yield 1

    app, window, notices = start((1440, 900), open_panel, meshes=True, feeds_on=False)
    assert window == (1104, 620), "room for the closed feed panel was not kept"
    assert window[0] / window[1] == pytest.approx(16 / 9, abs=0.005)
    assert app.ticks[-1].window == (1424, 620), "the panel opens inside the 1440 px desktop"
    assert notices == [
        "note: window scaled to fit the display: top-down 1600x900 -> 1104x620 "
        "(desktop 1440x900, feed panel 320px)"
    ]


@box
def test_human_drives_in_pre_match_through_the_app():
    config = box_config(
        others=(
            entry("blue1", "scripted", (2.4, 1.3, 0.0)),
            entry("red2", "idle", (14.1, 1.3, math.pi), alliance="red"),
        )
    )

    def script(app):
        yield 5
        app.down(pygame.K_w)
        yield 45
        app.up(pygame.K_w)
        app.mark("m")
        yield from app.tap(pygame.K_m)
        yield 44

    app = App().run(config, script)
    m = app.marks["m"]
    assert app.match_states() == [PRE] * m + [AUTO] * (len(app.ticks) - m)
    assert (app.ticks[0].state.fuel_state == 0).all(), "no loose ball for the script to go for"
    assert (commands(app, 0, 5, m) == FORWARD).all()
    assert pose(app, m - 1, 0)[0] - pose(app, 0, 0)[0] > 1.0, "the driver's robot did not move"
    for robot, sign in ((1, 1), (2, -1)):
        assert not commands(app, robot, 0, m).any(), f"robot {robot} was commanded before M"
        assert not any(t.controls.intake_active[robot] for t in app.ticks[:m])
        still = np.abs([pose(app, k, robot) - pose(app, 0, robot) for k in range(m)]).max()
        assert still < 0.001, f"robot {robot} moved {still} before M"
        assert (np.abs(commands(app, robot, m + 1)[:, 0] - sign * 3.5) < 0.001).all()
        went = sign * (pose(app, -1, robot) - pose(app, m, robot))[0]
        assert went > 0.5, f"M did not set robot {robot} off"


@box
def test_unplugged_pad_human_falls_back_to_auton_in_sandbox_auto(monkeypatch):
    others = (
        entry("blue1", "human", (2.4, 1.0, 0.0), pad="pad0"),
        entry("blue2", "human", (2.4, 4.9, 0.0), pad="pad1", auton="idle"),
    )
    config = box_config(robot={"start_pose": (2.4, 7.0, 0.0)}, others=others)

    def script(app):
        yield 5
        app.mark("m")
        yield from app.tap(pygame.K_m)
        yield 49

    def drive(*pads):
        Usb(monkeypatch, *pads)
        app = App().run(config, script)
        assert app.marks["m"] == 5 and app.match_states(5) == [AUTO] * 51
        assert not commands(app, 0).any(), "the keyboard robot ran an auton"
        assert not commands(app, 2).any(), 'auton = "idle" drove'
        moved = [pose(app, -1, r) - pose(app, 4, r) for r in range(3)]
        assert np.abs([moved[0], moved[2]]).max() < 0.001
        return app, moved[1]

    pad = Pad()
    pad.axes[0] = -1.0
    plugged, (dx, dy, _) = drive(pad)
    assert (commands(plugged, 1) == LEFT).all(), "a live pad drives before and through AUTO"
    assert not any(t.controls.intake_active[1] for t in plugged.ticks)
    assert dy > 1.0 and abs(dx) < 0.5

    unplugged, (dx, dy, _) = drive()
    assert not commands(unplugged, 1, 0, 6).any(), "no auton before AUTO"
    assert np.allclose(commands(unplugged, 1, 6, 26), FORWARD, atol=0.001)
    assert np.allclose(commands(unplugged, 1, 26), FORWARD, atol=0.2)
    assert all(t.controls.intake_active[1] for t in unplugged.ticks[6:])
    assert dx > 1.0 and abs(dy) < 0.3, "the auton did not drive out for a ball"


@box
def test_mid_session_pad_swap_in_the_real_loop(monkeypatch):
    usb = Usb(monkeypatch)
    first, second = Pad(), Pad()
    first.axes[3] = 1.0
    second.axes[1] = -1.0
    config = box_config(
        robot={"start_pose": (6.2, 6.5, 0.0)},
        others=(entry("blue1", "human", (6.2, 2.0, 0.0), pad="pad0"),),
    )
    keys, idle = [0, 0, SPIN], STILL
    pad_spin, pad_forward = [0, 0, -SPIN], FORWARD
    phases = [
        ("no pad", None, keys, idle),
        ("pad 0 in", lambda: usb.plug(first), keys, pad_spin),
        ("pad 1 in", lambda: usb.plug(second), pad_forward, pad_spin),
        ("pad 1 out", lambda: usb.unplug(second), keys, pad_spin),
        ("pad 0 out", lambda: usb.unplug(first), keys, idle),
        ("pad 0 back", lambda: usb.plug(first), keys, pad_spin),
    ]
    length = 40

    def script(app):
        yield 5
        app.down(pygame.K_q)
        for name, change, *_ in phases:
            if change:
                change()
            app.mark(name)
            yield length

    app = App().run(config, script)
    for name, _, *expected in phases:
        at = app.marks[name]
        for robot, command in enumerate(expected):
            got = commands(app, robot, at, at + length)
            wrong = np.flatnonzero(np.abs(got - command).max(axis=1) > 0.001)
            assert not len(wrong), f"{name}: robot {robot} got {got[wrong[0]]} at +{wrong[0]}"
            end = velocity(app, at + length - 1, robot)
            assert end[5] == pytest.approx(command[2], abs=0.8), f"{name}: robot {robot} turns"
            assert end[0] > 1.5 if command[0] else abs(end[0]) < 0.3, f"{name}: robot {robot}"


@box
def test_second_human_robot_without_a_pad_idles(monkeypatch):
    others = [entry(f"blue{i}", "human", (6.2, 0.8 + 2.1 * i, 0.0)) for i in (1, 2, 3)]
    config = box_config(
        robot={"control": "idle", "start_pose": (6.2, 0.8, 0.0)}, others=tuple(others)
    )

    def script(app):
        app.down(pygame.K_w)
        yield 30

    def drive(expected, *pads):
        Usb(monkeypatch, *pads)
        app = App().run(config, script)
        for robot, command in enumerate(expected):
            got = commands(app, robot, 1)
            assert (got == command).all(), f"robot {robot} got {got[0]}, not {command}"
            dx, dy, _ = pose(app, -1, robot) - pose(app, 0, robot)
            moved = [dx > 0.4, dy > 0.4] if any(command) else [abs(dx) > 0.001, abs(dy) > 0.001]
            assert moved == [bool(c) for c in command[:2]], f"robot {robot} moved {dx}, {dy}"

    drive([STILL, FORWARD, STILL, STILL])
    pad = Pad()
    pad.axes[0] = -1.0
    drive([STILL, LEFT, FORWARD, STILL], pad)


@pytest.mark.build("box", "cad")
def test_dead_render_worker_stops_the_app_with_an_error(monkeypatch):
    def fail_in_worker(owner, method, config):
        broken = OSError("the picture could not be drawn")
        app, deaths, drawn = App(), [], []
        draw = getattr(owner, method)

        def dying(self, *args, **kw):
            if isinstance(threading.current_thread(), RenderWorker):
                if len(drawn) == 2:
                    deaths.append(app.now)
                    raise broken
                drawn.append(app.now)
            return draw(self, *args, **kw)

        def script(app):
            while not deaths:
                yield 1
            yield 200

        with monkeypatch.context() as mp:
            mp.setattr(owner, method, dying)
            with pytest.raises(RuntimeError) as stopped:
                app.run(config, script, max_ticks=6000, real_clock=True)
        assert len(deaths) == 1 and len(drawn) == 2
        assert stopped.value.__cause__ is broken
        # One second of the 50 Hz loop.
        assert app.now - deaths[0] <= 50, "the loop ran on with a frozen picture"
        assert not [t for t in threading.enumerate() if isinstance(t, RenderWorker)]
        return str(stopped.value)

    assert fail_in_worker(TopDownRenderer, "render_from", box_config()) == (
        "render worker 'topdown' died"
    )
    cad = box_config(render={"meshes": True, "width": 320, "height": 180, "feed_fps": 24})
    assert fail_in_worker(FeedsPanel, "render_surface", cad) == "render worker 'panel' died"


SPINUP = "holding fire \N{EM DASH} shooter still spinning up; give it a moment"
SLEWING = (
    "holding fire \N{EM DASH} turret still slewing; stop whipping the chassis to let it settle"
)
NEVER_UP = (
    "the ball never got up to the hub opening \N{EM DASH} the wheels were short of speed"
)
TOO_LOW = "the ball hit the hub on the way in: it came in too low"
INACTIVE = (
    "hub inactive \N{EM DASH} your shift is next (shots don't score until it's active)"
)
BLUE_HUB = np.array([4.6256, 4.0345])
OPENING_Z = 1.8288
SHOWN = 125  # 2.5 s


def messages(app):
    return [t.overlay.shot_msg for t in app.ticks]


def unstage_then(key, delay, hold):
    """SPACE lets the preload into the path before the match; ``key`` goes down ``delay`` later."""

    def script(app):
        yield 5
        yield from app.tap(pygame.K_SPACE)
        yield delay
        if key:
            app.down(key)
        yield hold

    return script


def shots_of(app):
    return [(i, d[0]) for i, t in enumerate(app.ticks) for k, d in t.events if k == "FIRED"]


def opening_offset(app, fired, ball):
    """(long, left) of the hub centre where the ball, left to fly, comes down through the height of
    the opening: from where the State shows it on two ticks. None if it never gets that high."""
    muzzle, p, after = (app.ticks[fired + k].state.fuel_pos[ball].astype(float) for k in range(3))
    v = (after - p) / 0.02 + [0, 0, 9.81 * 0.01]
    assert v[2] > 1.0, "the ball is not in flight"
    root = v[2] ** 2 - 2 * 9.81 * (OPENING_Z - p[2])
    if root < 0:
        return None
    off = (p + v * (v[2] + math.sqrt(root)) / 9.81)[:2] - BLUE_HUB
    ahead = (BLUE_HUB - muzzle[:2]) / np.hypot(*(BLUE_HUB - muzzle[:2]))
    return float(off @ ahead), float(off @ [-ahead[1], ahead[0]])


@pytest.mark.old_intake
@box
@OUTSIDE_ZONE
def test_held_and_missed_shot_feedback_wording(monkeypatch):
    def shoot(start, key, delay, hold, preload=1):
        config = box_config(robot={"start_pose": start}, fuel={"preload": preload})
        app = App().run(config, unstage_then(key, delay, hold))
        return app, shots_of(app), messages(app)

    clean, fired, said = shoot((2.4, 5.56, 0.0), None, 0, 200)
    assert len(fired) == 1 and len(clean.kinds("ARRIVAL")) == 1
    assert set(said) == {None}, "a shot that went in was explained"

    held = [
        ((3.4, 4.0, 0.0), pygame.K_s, 40, SPINUP),
        ((2.2, 4.0, 0.0), pygame.K_q, 60, SLEWING),
    ]
    for start, key, delay, text in held:
        app, fired, said = shoot(start, key, delay, 240)
        holds = app.kinds("HELD")
        assert len(holds) > 10 and [f for f, _ in fired] == [holds[-1] + 1], text
        for k in holds:
            state = app.ticks[k].state
            slewing = abs(state.robot_turret_err[0]) > 0.08
            assert (state.robot_spun_up[0], slewing) == (text == SLEWING, text == SLEWING)
        start, end = holds[0], holds[-1] + SHOWN
        assert said == [None] * start + [text] * (end - start) + [None] * (len(said) - end)

    true_aim = aiming.shot

    def aim_off(by=0.0, distance=None):
        def shot(*args, **kwargs):
            s = true_aim(*args, **kwargs)
            return replace(s, turret=s.turret + by, azimuth=s.azimuth + by,
                           distance=distance or s.distance)  # fmt: skip

        monkeypatch.setattr(aiming, "shot", shot)

    missed = [
        ((2.4, 4.0, 0.0), None, 0, -0.3, "missed 0.7 m right of the hub", 1, -0.7),
        ((2.4, 4.0, 0.0), None, 0, 0.3, "missed 0.7 m left of the hub", 1, 0.7),
        ((9.77, 2.5, 0.0), pygame.K_w, 80, 0.0, "missed 1.4 m short of the hub", 0, -1.4),
        ((2.2, 4.0, 0.0), pygame.K_w, 0, 0.0, "missed 0.7 m long of the hub", 0, 0.7),
    ]
    for start, key, delay, by, text, axis, metres in missed:
        aim_off(by)
        app, fired, said = shoot(start, key, delay, 340 - delay)
        offset = opening_offset(app, *fired[0])
        # 0.05 is the rounding of the words; a ball that only just clears the opening's height
        # is off by up to as much again when read from two positions.
        assert offset[axis] == pytest.approx(metres, abs=0.1), f"the ball went {offset}, not {text}"
        assert abs(offset[axis]) > abs(offset[1 - axis])
        down = app.kinds("MISSED")
        assert len(down) == len(fired) == 1
        end = down[0] + SHOWN
        assert said[:end] == [None] * down[0] + [text] * (end - down[0])
        assert said[end] is None, f"after {text}"

    aim_off(distance=1.65)
    app, fired, said = shoot((2.4, 4.0, 0.0), None, 0, 250, preload=2)
    assert opening_offset(app, *fired[1]) is None, "the second ball got up there"
    assert [said[t] for t in app.kinds("MISSED")] == [TOO_LOW, NEVER_UP]
    aim_off()

    screen = Screen(monkeypatch)
    at_the_hub = entry("blue1", "scripted", (5.8, 4.0, 0.0))
    parked = {"start_pose": (2.4, 6.9, 0.0)}
    config = box_config(robot=parked, others=(at_the_hub,), fuel={"preload": 4})

    def watch(app):
        yield 160

    app = App().run(config, watch, auto_start=True)
    by_robot = [[k for tick in screen.shots for k, r, _ in tick if r == i] for i in (0, 1)]
    assert by_robot[0].count("FIRED") >= 3 and not {"HELD", "MISSED"} & set(by_robot[0])
    assert "MISSED" in by_robot[1]
    assert set(messages(app)) == {None}, "the driver was told about another robot's shot"

    config = box_config(
        robot={"stores_balls": True}, shooting={"manual_fire": True}, fuel={"preload": 2}, **FAST
    )

    def two_shots(app):
        yield 200
        app.mark("auto")
        yield from app.tap(pygame.K_f)
        # Shift 1 starts at 30 s; a ball still scores for 3 s after the hub goes off.
        yield 1500
        app.mark("shift")
        yield from app.tap(pygame.K_f)
        yield 80

    app = App().run(config, two_shots, auto_start=True, max_ticks=2000)
    assert [f for f, _ in shots_of(app)] == [app.marks["auto"], app.marks["shift"]]
    (scored_at, scored), (lost_at, lost) = [
        (i, d[2]) for i, t in enumerate(app.ticks) for k, d in t.events if k == "ARRIVAL"
    ]
    assert scored and not lost
    assert app.ticks[lost_at].state.match.hub_status[1] == 4, "blue's hub was not inactive"
    said = messages(app)
    assert INACTIVE not in said[:lost_at] and said[scored_at] is not None
    assert set(said[lost_at:]) == {INACTIVE}


@box
def test_event_pump_runs_before_first_hid_enumeration(monkeypatch):
    screen = Screen(monkeypatch)
    usb = Usb(monkeypatch, Pad())
    for module, name in (
        (pygame.display, "init"),
        (pygame.display, "set_mode"),
        (pygame.event, "pump"),
        (pygame.event, "get"),
    ):
        call = getattr(module, name)

        def noted(*args, _call=call, _name=f"{module.__name__}.{name}", **kw):
            usb.calls.append(_name)
            return _call(*args, **kw)

        monkeypatch.setattr(module, name, noted)

    everything = pygame.display.init
    monkeypatch.setattr(pygame, "init", lambda: usb.calls.append("pygame.init") or everything())

    def script(app):
        yield 2

    App().run(box_config(), script)
    assert "pygame.init" not in usb.calls, "pygame.init enumerates the pads with no window"
    window, started, counted, opened = (
        usb.calls.index(c)
        for c in ("pygame.display.set_mode", "joystick.init", "joystick.get_count", "joystick.open")
    )
    assert window < started < counted < opened, usb.calls
    pumps = {"pygame.event.pump", "pygame.event.get"}
    assert pumps & set(usb.calls[window:started]), f"no pump before the pads: {usb.calls}"
    assert pumps & set(usb.calls[started:counted]), f"no pump before the count: {usb.calls}"
    assert usb.calls.count("joystick.init") == 1
    assert screen.labels[0] == ("pad0:xbox",), "the pad that was plugged in was not found"


@box
def test_labels_and_auto_mask_rebuild_on_device_change(monkeypatch):
    screen = Screen(monkeypatch)
    first, second = Pad(), Pad()
    usb = Usb(monkeypatch, first)
    first.axes[3] = 1.0
    second.axes[3] = -1.0
    config = box_config(
        robot={"start_pose": (2.4, 6.9, 0.0)},
        others=(entry("red1", "human", (14.1, 1.3, math.pi), pad="pad0", alliance="red"),),
    )
    cw, ccw, auton = [0, 0, -SPIN], [0, 0, SPIN], [-3.5, 0, 0]
    phases = [
        (None, ("keyboard", "pad0:xbox"), STILL, cw),
        # The HUD says idle although the auton is driving.
        (lambda: usb.unplug(first), ("keyboard", "idle"), STILL, auton),
        (lambda: usb.plug(second), ("keyboard", "pad0:xbox"), STILL, ccw),
        (lambda: usb.plug(first), ("pad1:xbox", "pad0:xbox"), cw, ccw),
        (lambda: usb.unplug(second), ("pad1:xbox", "keyboard"), cw, STILL),
    ]
    changes = []

    def script(app):
        yield 3
        yield from app.tap(pygame.K_m)
        yield 6
        for change, *_ in phases:
            if change:
                change()
            changes.append(app.now)
            yield 12

    app = App().run(config, script)
    assert set(app.match_states(changes[0])) == {AUTO}
    for at, (_, labels, *expected) in zip(changes, phases, strict=True):
        assert screen.labels[at : at + 12] == [labels] * 12, f"the labels after tick {at}"
        for robot, command in enumerate(expected):
            got = commands(app, robot, at, at + 12)
            assert np.allclose(got, command, atol=0.1), f"{labels}: robot {robot} got {got[0]}"
    intake = [bool(t.controls.intake_active[1]) for t in app.ticks]
    assert [k for k, on in enumerate(intake) if on] == list(range(changes[1], changes[2]))


@box
def test_scripted_sources_observe_the_current_state_just_before_poll(monkeypatch):
    app, calls = App(), []
    for source in (ScriptedSource, AutonShootSource):
        observe, poll = source.observe, source.poll

        def seen(self, obs, _observe=observe):
            calls.append((app.now, "observe", self, obs))
            return _observe(self, obs)

        def polled(self, _poll=poll):
            command = _poll(self)
            calls.append((app.now, "poll", self, command))
            return command

        monkeypatch.setattr(source, "observe", seen)
        monkeypatch.setattr(source, "poll", polled)
    config = box_config(
        robot={"start_pose": (2.4, 6.9, 0.0)},
        others=(
            entry("blue1", "scripted", (2.4, 1.3, 0.0)),
            entry("red2", "scripted", (14.1, 6.7, math.pi), alliance="red"),
            entry("red3", "idle", (14.1, 1.3, math.pi), alliance="red"),
            entry("red4", "idle", (14.1, 4.0, math.pi), alliance="red", auton="idle"),
        ),
        **FAST,
    )

    def script(app):
        yield 5
        yield from app.tap(pygame.K_m)
        yield 60
        app.mark("reset")
        yield from app.tap(pygame.K_r)
        yield 3
        yield from app.tap(pygame.K_m)
        yield 1060

    app.run(config, script)
    reset = app.marks["reset"]
    assert app.match_states()[-1] == TELEOP and len(app.resets) == 2
    shown = [app.resets[0], *(t.state for t in app.ticks)]
    shown[reset] = app.resets[1]
    scripted = {PRE: [1, 2], AUTO: [1, 2, 3], TELEOP: [1, 2]}
    fresh = {(kind, r): 0 for kind in (ScriptedSource, AutonShootSource) for r in (1, 2, 3)}
    todo = iter(calls)
    for k, tick in enumerate(app.ticks):
        state, before = shown[k], shown[max(k - 1, 0)]
        phase = int(state.match.match_state)
        for robot in scripted[phase]:
            at, what, source, obs = next(todo)
            assert (at, what) == (k, "observe"), f"tick {k} robot {robot}: {what} of tick {at}"
            assert isinstance(source, AutonShootSource if phase == AUTO else ScriptedSource)
            loose = state.fuel_pos[state.fuel_state == 0][:, :2]
            assert [obs.x, obs.y, obs.yaw] == state.robot_pose[robot].tolist(), f"tick {k}"
            assert np.array_equal(obs.fuel_xy, loose), f"tick {k}: the balls are not today's"
            assert (obs.hopper, obs.feed_dry, obs.match_running) == (
                state.robot_hopper[robot], state.robot_feed_dry[robot], phase != PRE,
            ), f"tick {k} robot {robot}"  # fmt: skip
            fresh[type(source), robot] += obs.x != before.robot_pose[robot][0]
            at, what, polled_source, command = next(todo)
            assert (at, what) == (k, "poll") and polled_source is source
            assert tick.controls.chassis[robot].tolist() == [command.vx, command.vy, command.omega]
            assert tick.controls.intake_active[robot] == command.intake_active
    assert next(todo, None) is None, "a source was polled that should not have been"
    del fresh[ScriptedSource, 3]
    assert min(fresh.values()) > 40, f"the states hardly changed: {fresh}"


@box
def test_driver_view_alliance_follows_the_first_human_robot(monkeypatch):
    screen, eyes = Screen(monkeypatch), []
    build = DriverViewRenderer.__init__

    def built(self, *args, **kw):
        build(self, *args, **kw)
        eyes.append(self.eye)

    monkeypatch.setattr(DriverViewRenderer, "__init__", built)

    def look(third):
        config = box_config(
            robot={"control": "scripted", "start_pose": (2.4, 1.3, 0.0)},
            others=(
                entry("blue1", "idle", (2.4, 4.0, 0.0)),
                entry("blue2", "scripted", (2.4, 6.5, 0.0)),
                entry("red3", third, (14.1, 1.3, math.pi), alliance="red"),
                entry("blue4", "human", (2.4, 2.7, 0.0)),
            ),
            render={"meshes": False, "width": 640, "height": 360, "fps": 10},
        )
        pictures = []

        def script(app):
            yield 1
            yield from app.tap(pygame.K_p)
            drawn = screen.pipeline.frame_counts()["driver"]
            while screen.pipeline.frame_counts()["driver"] < drawn + 3:
                time.sleep(0.01)
                yield 1
            yield 2
            pictures.append(pygame.surfarray.array3d(pygame.display.get_surface()).astype(int))

        eyes.clear()
        App().run(config, script, view="driver", max_ticks=6000)
        r, g, b = np.moveaxis(pictures[0], 2, 0)
        red = int(((r > 60) & (r > 3 * g) & (r > 3 * b)).sum())
        blue = int(((b > 60) & (b > 3 * g) & (b > 3 * r)).sum())
        return [(e.pos[0], e.forward[0]) for e in eyes], red, blue

    stands, red, blue = look("human")
    assert len(stands) == 2, "the first picture and the worker's"
    assert all(x > 16.54 and ahead < -0.9 for x, ahead in stands), f"red stands at {stands}"
    control, red_from_blue, blue_from_blue = look("scripted")
    assert all(x < 0 and ahead > 0.9 for x, ahead in control)
    assert red > red_from_blue + 500, "red's own robot is not in front of its driver"
    assert blue_from_blue > blue + 500
