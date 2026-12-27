from __future__ import annotations

import contextlib
import dataclasses
import json
import math
import os
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import mujoco
import numpy as np
import pygame
import pytest
from app_rig import AUTO, PRE, TELEOP, App, box_config
from cli_rig import run_app, ticks, until
from nt_rig import ROOT, serving
from nt_rig import until as eventually
from test_app_loop_parity import Pad, Usb

import pwrdrive.app.cli as cli
from pwrdrive.app import replay
from pwrdrive.assets import meshes, scene
from pwrdrive.config.models import (
    Config,
    FuelConfig,
    Lighting,
    MatchConfig,
    MechanismConfig,
    RenderConfig,
    RobotEntry,
    RobotParams,
    ShootingConfig,
    ShotPolicy,
)
from pwrdrive.core.sim import WRIST_CMD_TOP, Controls, Sim
from pwrdrive.dynamics import from_mechanism_config, from_robot_params
from pwrdrive.dynamics.wrist import WristParams, WristState
from pwrdrive.fakerobot.external_pose import ExternalPose
from pwrdrive.perception import frame_export
from pwrdrive.perception.calibration import CAMERA_CALIB
from pwrdrive.record.reader import SessionReader
from pwrdrive.record.writer import ParquetRecorder
from pwrdrive.render import cameras, pipeline
from pwrdrive.render.hud import HudOverlayState, HudRenderer
from pwrdrive.render.topdown import TopDownRenderer
from pwrdrive.sim2d import params as sim2d_params
from scripts import gen_field_from_cad

box = pytest.mark.build("box")
cad = pytest.mark.build("cad")
OUTSIDE_ZONE = pytest.mark.filterwarnings("ignore:.*ALLIANCE ZONE")
STILL = [0.0, 0.0, 0.0]
FORWARD, LEFT, SPIN = [3.5, 0.0, 0.0], [0.0, 3.5, 0.0], [0.0, 0.0, 7.605]
FAST = {"substeps": 1}


def entry(name, control, pose, **kw) -> RobotEntry:
    return RobotEntry(name=name, control=control, start_pose=pose, **kw)


def commands(app: App, robot: int, start: int = 0, stop: int | None = None) -> np.ndarray:
    return np.array([t.controls.chassis[robot] for t in app.ticks[start:stop]])


def key(code: int) -> None:
    pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=code))


def picture() -> np.ndarray:
    return np.transpose(pygame.surfarray.array3d(pygame.display.get_surface()), (1, 0, 2))


# APP-01, KEY-10, LOOP


@box
def test_run_without_a_config_is_one_blue_robot_on_the_keyboard_and_504_balls(monkeypatch):
    monkeypatch.setattr(cli, "_build_cache_present", lambda: False)
    shown: list[np.ndarray] = []
    flips = [0]
    flip = pygame.display.flip

    def watched():
        flips[0] += 1
        if flips[0] % 10 == 1:
            shown.append(picture()[300:700:4, :900:4].astype(int))
        flip()

    monkeypatch.setattr(pygame.display, "flip", watched)

    def script(app):
        yield from ticks(3)
        app.press(pygame.K_w)
        yield from ticks(3)
        app.keys.hold(pygame.K_w)
        yield from ticks(40)
        app.keys.hold()
        seen = len(shown)
        yield from until(lambda: len(shown) > seen + 1, "a refresh of the window", 30.0)
        yield from until(
            lambda: (np.abs(shown[-1] - shown[0]).max(axis=2) > 60).sum() > 200,
            "a picture of the robot elsewhere than at the start",
            60.0,
        )

    app = run_app(["run"], script)
    assert app.code == 0
    first, last = app.states[0], app.states[-1]
    assert app.sim.robot_alliance_names == ["blue"] and len(first.robot_pose) == 1
    assert len(first.fuel_pos) == 504
    assert first.robot_pose[0, 0] < 4.0, "blue starts on the low x side"
    assert (np.array([c.chassis[0] for c in app.controls[7:45]]) == FORWARD).all()
    assert last.robot_pose[0, 0] - first.robot_pose[0, 0] > 1.0, "W did not drive the robot"
    assert flips[0] >= len(app.states), "a tick passed without the window being refreshed"


HELP_KEYS = {"h": pygame.K_h, "?": pygame.K_QUESTION, "/": pygame.K_SLASH}


@box
@pytest.mark.parametrize("name", HELP_KEYS)
def test_each_help_key_opens_and_closes_the_help_and_the_timer_leaves_it_alone(name):
    marks = {}

    def script(app):
        yield 3
        for step in ("closed", "opened", "closed again", "opened again"):
            key(HELP_KEYS[name])
            yield 2
            marks[step] = app.now - 1
        app.clock.now += 6000.0
        yield 3
        marks["after the timer"] = app.now - 1

    app = App().run(box_config(), script)
    help_up = [t.overlay.help_visible for t in app.ticks]
    assert all(help_up[:3]), "the first launch help never showed"
    got = {step: help_up[at] for step, at in marks.items()}
    assert got == {"closed": False, "opened": True, "closed again": False,
                   "opened again": True, "after the timer": True}  # fmt: skip


@box
def test_any_other_key_dismisses_the_first_launch_help_at_once():
    def run(press):
        def script(app):
            yield 10
            if press:
                key(pygame.K_w)
            yield 20
            app.clock.now += 6000.0
            yield 3

        app = App().run(box_config(), script)
        return [t.overlay.help_visible for t in app.ticks]

    assert run(False)[:30] == [True] * 30, "without a key the help stays up for five seconds"
    assert not run(False)[-1], "and then goes by itself"
    help_up = run(True)
    assert help_up[:10] == [True] * 10 and not any(help_up[11:])


@box
def test_the_window_shows_its_own_view_before_the_first_tick(monkeypatch):
    def first_shown(**how):
        shown = []
        flip = pygame.display.flip
        app = App()

        def watched():
            if not shown:
                shown.append((len(app.ticks), picture().astype(int)))
            flip()

        with monkeypatch.context() as mp:
            mp.setattr(pygame.display, "flip", watched)
            app.run(box_config(render={"meshes": False, "width": 640, "height": 360}),
                    lambda app: ticks_of(3), **how)  # fmt: skip
        done, shot = shown[0]
        assert done == 0, f"{done} ticks ran before the window showed anything ({how})"
        assert shot.mean() > 8.0 and shot.std() > 8.0, f"the window opened black ({how})"
        return app, shot

    def apart(a, b):
        return np.abs(a - b)[150:].mean()

    _, field = first_shown()
    started, at_once = first_shown(auto_start=True)
    assert started.match_states()[0] == AUTO
    _, driver = first_shown(view="driver")
    assert apart(at_once, field) < 0.05
    assert apart(driver, field) > 0.3, "the driver view opened on the top down one"


def ticks_of(n: int):
    for _ in range(n):
        yield 1


DRIVERS = {
    "robot": {"start_pose": (2.4, 7.0, 0.0)},
    "others": (
        entry("on the pad", "human", (2.4, 4.9, 0.0), pad="pad0"),
        entry("idle in teleop", "idle", (2.4, 1.0, 0.0)),
    ),
    "solver": FAST,
}


def _through_auto(held: bool) -> App:
    pad = Pad()

    def script(app):
        yield 2
        key(pygame.K_m)
        yield 3
        if held:
            for k in (pygame.K_w, pygame.K_q, pygame.K_z, pygame.K_x):
                app.down(k)
            pad.axes[0] = -1.0
        yield 1300

    config = box_config(match={"strict_auto_lockout": True}, **DRIVERS)
    with pytest.MonkeyPatch.context() as mp:
        Usb(mp, pad)
        return App().run(config, script)


@pytest.fixture(scope="module")
def strict_hands_off() -> App:
    return _through_auto(False)


@pytest.fixture(scope="module")
def strict_controls_held() -> App:
    return _through_auto(True)


def _auto(app: App) -> tuple[int, int]:
    states = app.match_states()
    start, stop = states.index(AUTO), states.index(TELEOP)
    assert stop - start == 1150, "AUTO is 20 s and the pause 3 s"
    return start, stop


@box
def test_strict_lockout_holds_for_every_robot_to_the_last_tick_of_auto(
    strict_hands_off, strict_controls_held
):
    start, stop = _auto(strict_controls_held)
    assert _auto(strict_hands_off) == (start, stop)
    for at in range(start + 1, stop):
        a, b = strict_hands_off.ticks[at].controls, strict_controls_held.ticks[at].controls
        for name in ("chassis", "intake_active", "extake", "shoot", "wrist_cmd"):
            assert np.array_equal(getattr(a, name), getattr(b, name)), (
                f"the drivers changed {name} {(at - start) * 0.02:.2f} s into AUTO"
            )
    for robot, asked in ((0, [3.5, 0.0, 7.605]), (1, LEFT)):
        held = commands(strict_controls_held, robot, stop + 1)
        assert np.allclose(held, asked, atol=0.001), f"robot {robot} is not driven in TELEOP"
        assert not commands(strict_hands_off, robot, stop + 1).any()


@box
def test_strict_auto_runs_the_auton_of_every_robot_whatever_drives_it_later(strict_controls_held):
    start, stop = _auto(strict_controls_held)
    for robot in range(3):
        auton = commands(strict_controls_held, robot, start + 1, stop)
        assert np.allclose(auton[:20], FORWARD, atol=0.001), f"robot {robot} ran no auton"
        assert all(
            t.controls.intake_active[robot] for t in strict_controls_held.ticks[start + 1 :][:20]
        )
    assert not commands(strict_controls_held, 2, stop + 1).any()


def _idle_auton(*, strict: bool, control: str = "human", auton: str = "idle") -> Sim:
    sim = Sim(Config(
        fuel=FuelConfig(pool_size=4, depot_count=0, chute_count=0, preload=2),
        match=MatchConfig(practice_mode=False, strict_auto_lockout=strict),
        robots=(entry("r", control, (2.6, 2.0, 0.0), auton=auton),),
    ))  # fmt: skip
    sim.reset(0)
    return sim


def _pushed_through_auto(sim: Sim, n: int = 100) -> SimpleNamespace:
    """Every control pressed for n ticks of AUTO: what the robot did."""
    c = Controls.zeros(1)
    c.chassis[0], c.intake_active[0] = [0.0, 0.6, 1.5], True
    before = sim.state().robot_pose[0].copy()
    fired, hopper, arm = 0, [], []
    for _ in range(n):
        s = sim.step(c)
        assert s.match.match_state == AUTO
        fired += sum(getattr(e, "kind", "") == "FIRED" for e in sim.last_events)
        hopper.append(int(s.robot_hopper[0]))
        arm.append(float(sim._wrist.u[0]))
    moved = np.abs(s.robot_pose[0] - before)
    return SimpleNamespace(moved=moved, fired=fired, hopper=hopper, arm=np.array(arm))


@box
@pytest.mark.parametrize("control", ["human", "scripted"])
def test_an_idle_auton_robot_does_not_move_turn_shoot_or_lower_its_arm_in_strict_auto(control):
    free = _pushed_through_auto(_idle_auton(strict=True, auton="scripted:auton_shoot"))
    assert free.moved[1] > 0.5 and free.moved[2] > 1.0 and free.fired >= 1
    assert free.hopper[-1] < 2 and np.abs(free.arm - 0.005).max() < 0.001

    held = _pushed_through_auto(_idle_auton(strict=True, control=control))
    assert held.moved.max() < 0.001, f"moved (x, y, yaw) by {held.moved}"
    assert held.fired == 0 and held.hopper == [2] * 100
    assert held.arm[-1] == pytest.approx(0.100, abs=0.01), "the arm did not stay at MIDDLE"


@box
def test_a_human_with_an_idle_auton_keeps_the_preloads_through_a_sandbox_auto():
    held = _pushed_through_auto(_idle_auton(strict=False))
    assert held.moved[1] > 0.5, "the sandbox lets the human drive"
    assert held.fired == 0 and held.hopper == [2] * 100


@box
def test_a_toast_lasts_four_seconds_and_a_repeat_is_not_stacked():
    def script(app):
        yield 5
        for _ in range(3):
            key(pygame.K_c)
            yield 10
        yield 230

    app = App().run(box_config(), script)
    shown = [t.overlay.toasts for t in app.ticks]
    first = next(i for i, t in enumerate(shown) if t)
    assert "feed" in shown[first][0]
    assert {len(t) for t in shown[first : first + 199]} == {1}, "gone early, or stacked"
    assert not any(shown[first + 201 :]), "the toast outlived its four seconds"


def test_the_newest_four_toasts_are_the_ones_on_screen():
    words = ["alpha one", "bravo two", "charlie three", "delta four", "echo five", "foxtrot six"]
    ux = cli.AppUxState(feeds_available=False)
    for i, w in enumerate(words):
        ux.toast(w, 0.1 * i)
    assert ux.overlay(1.0).toasts == tuple(words[-4:])

    hud = HudRenderer()

    def drawn(toasts):
        return _hud(hud, _match_state(TELEOP), HudOverlayState(), toasts=toasts).astype(int)

    five = drawn(words[:5])
    assert np.array_equal(five, drawn(words[1:5])), "not the newest four"
    assert not np.array_equal(five, drawn(words[2:5])), "one of the newest four is missing"
    assert not np.array_equal(five, drawn(words[:4]))


CACHES = {"both": ("robot", "field"), "robot": ("robot",), "field": ("field",), "none": ()}


@pytest.mark.parametrize("line", ["", "meshes = true", "meshes = false"])
@pytest.mark.parametrize("cache", CACHES)
def test_main_resolves_the_meshes_from_the_cache_unless_the_config_says(
    tmp_path, monkeypatch, cache, line
):
    build = tmp_path / "build"
    for asset in CACHES[cache]:
        (build / asset).mkdir(parents=True)
        (build / asset / "manifest.json").write_text("{}")
    monkeypatch.setattr(meshes, "DEFAULT_BUILD_DIR", build)
    seen = {}
    monkeypatch.setattr(cli, "run_windowed", lambda config, **kw: seen.update(kw, config=config))
    toml = tmp_path / "c.toml"
    toml.write_text(f"[render]\nwidth = 640\n{line}\n")
    assert cli.main(["run", "--config", str(toml)]) == 0
    render, notice = seen["config"].render, seen["mesh_notice"]
    assert render.width == 640 and render.feeds_on
    asked = {"": cache == "both", "meshes = true": True, "meshes = false": False}[line]
    assert render.meshes is asked
    if cache != "both" and line != "meshes = false":
        assert notice and "make assets" in notice, "no notice about the missing meshes"
    else:
        assert notice is None


@box
@OUTSIDE_ZONE
@pytest.mark.parametrize("shooter", [0, 1])
def test_a_shot_from_outside_the_zone_tells_its_own_driver_where_to_shoot_from(shooter):
    poses = ((6.0, 4.0, 0.0), (10.54, 4.07, math.pi))
    robots = [
        entry(a, "human", poses[r], alliance=a, **({} if r == shooter else {"auton": "idle"}))
        for r, a in enumerate(("blue", "red"))
    ]
    sim = Sim(Config(
        fuel=FuelConfig(pool_size=8, depot_count=0, chute_count=0, preload=2),
        match=MatchConfig(practice_mode=False),
        shooting=ShootingConfig(policy=ShotPolicy.MISS_EJECT),
        robots=robots,
    ))  # fmt: skip
    sim.reset(0)
    drivers = [cli.ShotFeedback(sim._field, sim.robot_alliance_names, [r]) for r in (0, 1)]
    fouls: list[float] = []
    said: list[list[tuple[float, str]]] = [[], []]
    c = Controls.zeros(2)
    for t in range(400):
        now = t * 0.02
        state = sim.step(c)
        foul = [e for e in sim.last_events if getattr(e, "kind", "") == "FOUL_G407"]
        if foul and not fouls:
            alone = cli.ShotFeedback(sim._field, sim.robot_alliance_names, [shooter])
            alone.consume(foul, state, 0.0)
        fouls += [now for _ in foul]
        for r, feedback in enumerate(drivers):
            feedback.consume(sim.last_events, state, now)
            text = feedback.snapshot(now, t)["shot_msg"]
            if text and "doesn't count" in text:
                said[r].append((now, text))
    assert fouls, "no shot from outside the zone"
    assert not said[1 - shooter], f"told about somebody else's shot: {said[1 - shooter][0]}"
    times, texts = zip(*said[shooter], strict=True)
    assert times[0] == fouls[0]
    lasts = [alone.snapshot(at, 0)["shot_msg"] is not None for at in (0.0, 2.0, 4.0)]
    assert lasts == [True, True, False], "the text was gone before it could be read, or stayed"
    zone, side = (("YOUR BLUE zone", "LEFT"), ("YOUR RED zone", "RIGHT"))[shooter]
    assert all(zone in s and s.endswith(side) for s in texts), texts[0]


# CTL-02, CTL-06

STICKS = {
    "standard": {0: LEFT, 1: FORWARD, 3: SPIN, 4: STILL},
    "4765": {0: SPIN, 1: STILL, 3: LEFT, 4: FORWARD},
}


@box
@pytest.mark.parametrize("layout", ["default", "standard", "4765"])
def test_each_stick_axis_does_its_job_in_the_configured_layout(monkeypatch, layout):
    pad = Pad()
    Usb(monkeypatch, pad)
    controls = {} if layout == "default" else {"stick_layout": layout}
    config = Config.model_validate({"controls": controls})
    config = box_config().model_copy(update={"controls": config.controls})
    marks = {}

    def script(app):
        yield 5
        for axis in (0, 1, 3, 4):
            pad.axes[axis] = -1.0
            yield 3
            marks[axis] = app.now - 1
            pad.axes[axis] = 0.0
            yield 2

    app = App().run(config, script)
    want = STICKS["standard" if layout == "default" else layout]
    for axis, at in marks.items():
        got = commands(app, 0)[at]
        assert got == pytest.approx(want[axis], abs=0.01), f"{layout}: axis {axis} gave {got}"


SIX = (
    entry("scripted", "scripted", (2.4, 1.0, 0.0)),
    entry("explicit", "human", (2.4, 2.4, 0.0), pad="pad1"),
    entry("h3", "human", (2.4, 4.9, 0.0)),
    entry("h4", "human", (2.4, 6.0, 0.0)),
    entry("h5", "human", (1.0, 4.9, 0.0)),
)


def _five_pads(monkeypatch, auto_bind: bool) -> dict[int, float]:
    """Pad n asks for a turn of its own size. Which robot turns by how much?"""
    pads = [Pad() for _ in range(5)]
    for n, pad in enumerate(pads):
        pad.axes[3] = -(0.5 + 0.1 * n)
    Usb(monkeypatch, *pads)
    config = box_config(
        robot={"start_pose": (2.4, 7.2, 0.0)}, others=SIX, controls={"auto_bind_pads": auto_bind}
    )
    app = App().run(config, lambda app: ticks_of(5))
    turns = [float(commands(app, r)[-1, 2]) for r in range(6)]
    asked = [float(cli.HidSource(config.robot_params, p, "xbox").poll().omega) for p in pads]
    assert len(set(asked)) == 5 and min(asked) > 0.5
    return {r: asked.index(t) for r, t in enumerate(turns) if t in asked}


@box
def test_five_pads_drive_the_five_humans_and_an_explicit_slot_keeps_its_robot(monkeypatch):
    assert _five_pads(monkeypatch, True) == {0: 0, 2: 1, 3: 2, 4: 3, 5: 4}


@box
def test_without_auto_bind_only_the_explicit_slot_gets_a_pad(monkeypatch):
    assert _five_pads(monkeypatch, False) == {2: 0}


# RND-05, RND-06


def _match_state(code: int, elapsed: float = 0.0) -> SimpleNamespace:
    two = np.zeros(2, dtype=int)
    match = SimpleNamespace(
        match_state=code, period={PRE: -1, AUTO: 0, TELEOP: 2}.get(code, -1),
        clock=160.0 - elapsed, elapsed=elapsed, game_data_latched=False, game_data=-1,
        hub_status=two, match_points=two, auto_fuel=two, teleop_fuel=two, tower_points=two,
        foul_points=two, rp_total=two,
    )  # fmt: skip
    return SimpleNamespace(match=match, robot_hopper=np.zeros(1, dtype=int))


def _hud(hud, state, overlay, *, size=(1280, 720), toasts=(), level=0) -> np.ndarray:
    frame = np.full((size[1], size[0], 3), level, dtype=np.uint8)
    return hud.render(frame, state, ["blue"], toasts=list(toasts), overlay=overlay)


def _texts(monkeypatch, state, overlay, **kw) -> list[tuple[str, pygame.Rect]]:
    texts = []
    blit = HudRenderer._blit_text

    def watched(self, surf, text, *args, **more):
        rect = blit(self, surf, text, *args, **more)
        texts.append((text, rect))
        return rect

    with monkeypatch.context() as mp:
        mp.setattr(HudRenderer, "_blit_text", watched)
        _hud(HudRenderer(), state, overlay, **kw)
    return texts


def _banner(monkeypatch, code: int, elapsed: float = 0.0, **overlay) -> str:
    """The words between the score row and the middle of the window."""
    texts = _texts(monkeypatch, _match_state(code, elapsed), HudOverlayState(**overlay))
    return " | ".join(text for text, rect in texts if 160 <= rect.top < 330)


@pytest.mark.parametrize("sandbox", [False, True])
def test_the_auto_banner_counts_down_to_the_moment_teleop_starts(monkeypatch, sandbox):
    left = {0.0: "0:20", 0.5: "0:20", 7.3: "0:13", 15.5: "0:05", 19.0: "0:01", 19.9: "0:01"}
    for elapsed, clock in left.items():
        words = _banner(monkeypatch, AUTO, elapsed, strict_auto=not sandbox, auto_human=sandbox)
        assert words.endswith(f"at {clock}"), f"{elapsed} s into AUTO: {words}"


def test_the_banner_says_who_drives_and_what_comes_next(monkeypatch):
    for strict, human in ((True, True), (True, False), (False, False)):
        words = _banner(monkeypatch, AUTO, strict_auto=strict, auto_human=human)
        assert "AUTONOMOUS RUNNING" in words and "YOU DRIVE" not in words
    words = _banner(monkeypatch, AUTO, strict_auto=False, auto_human=True)
    assert "YOU DRIVE" in words and "AUTONOMOUS" not in words
    assert "PRESS  M" in _banner(monkeypatch, PRE)
    assert "GO!" in _banner(monkeypatch, TELEOP, 21.0, teleop_flash=True)
    assert _banner(monkeypatch, TELEOP, 30.0) == ""
    words = _banner(monkeypatch, 3, 160.0)
    assert "MATCH OVER" in words and "GO!" not in words and "restart" in words


@box
@pytest.mark.parametrize("strict", [False, True])
def test_the_app_tells_the_banner_whether_the_human_drives_in_auto(monkeypatch, strict):
    def script(app):
        yield 2
        key(pygame.K_m)
        yield 5

    app = App().run(box_config(match={"strict_auto_lockout": strict}), script)
    last = app.ticks[-1]
    assert last.state.match.match_state == AUTO
    texts = _texts(monkeypatch, last.state, last.overlay)
    words = " | ".join(text for text, _ in texts)
    assert ("YOU DRIVE" in words) is not strict
    assert ("AUTONOMOUS RUNNING" in words) is strict


def test_the_help_covers_everything_and_keeps_its_words_inside_its_own_panel(monkeypatch):
    up, down = HudOverlayState(help_visible=True), HudOverlayState()
    hud, pre = HudRenderer(), _match_state(PRE)
    toast = ["a toast that must not cover the help"]
    for size in ((640, 480), (1280, 720)):
        w, h = size
        lit = _hud(hud, pre, down, size=size, level=200)
        dim = _hud(hud, pre, up, size=size, level=200)
        texts = _texts(monkeypatch, pre, up, size=size)
        first = next(i for i, (text, _) in enumerate(texts) if "KEYS & RULES" in text)
        words = [rect for _, rect in texts[first:]]
        assert len(words) > 20
        left, right = min(r.left for r in words), max(r.right for r in words)
        assert left >= 40 and right <= w - left, f"help text from {left} to {right} of {w} px"
        assert (lit[h // 2 :, :30].mean(axis=(1, 2)) > 60).any()
        assert dim[:, :30].max() < 60 and dim[:, -30:].max() < 60, "part of the field is not dimmed"

        shown = [
            np.abs(
                _hud(hud, pre, o, size=size, toasts=toast).astype(int)
                - _hud(hud, pre, o, size=size).astype(int)
            ).max()
            for o in (down, up)
        ]
        assert shown[0] > 150 and shown[1] < 50, f"a toast over the help: {shown}"


# RND-09, RND-12, RND-13

TAG_MAP = Path(__file__).parents[1] / "assets" / "field" / "2026-rebuilt-welded.json"
NO_FUEL = FuelConfig(pool_size=0, depot_count=0, chute_count=0, preload=0)


@contextlib.contextmanager
def _looking(sim: Sim, width: int, height: int, fovy: float = 45.0):
    """look(target, distance, azimuth, elevation) from anywhere, in degrees."""
    was = sim.model.vis.global_.fovy
    sim.model.vis.global_.fovy = fovy
    renderer = mujoco.Renderer(sim.model, height=height, width=width)

    def look(target, distance, azimuth, elevation) -> np.ndarray:
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:], cam.distance = target, distance
        cam.azimuth, cam.elevation = azimuth, elevation
        renderer.update_scene(sim._data, camera=cam)
        return renderer.render()

    try:
        yield look
    finally:
        renderer.close()
        sim.model.vis.global_.fovy = was


# x forward, y left, z above the carpet (m) and yaw (deg): robot_code.md section 3 and the CAD
# camera plates.
MOUNTS = {
    "front_left": (0.0813, 0.324, 0.4747, 45.0),
    "front_right": (0.136, -0.324, 0.4937, -52.904),
    "rear_left": (-0.0813, 0.324, 0.2527, 135.0),
    "rear_right": (-0.297, -0.297, 0.2527, -135.0),
}


def _middle_of_change(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ys, xs = np.nonzero(np.abs(a.astype(int) - b).max(axis=2) > 12)
    if len(xs) < 100:
        return np.array([np.inf, np.inf])
    return np.array([xs.min() + xs.max(), ys.min() + ys.max()]) / 2


def _cad(**config) -> Sim:
    sim = Sim(
        Config(render=RenderConfig(meshes=True), **config),
        visual=scene.build_visual_assets(tag_json=TAG_MAP),
    )
    sim.reset(0)
    return sim


@cad
def test_each_robot_camera_sees_a_ball_where_its_real_mount_and_lens_would():
    x, y, yaw = 8.27, 1.9, 0.4
    sim = _cad(
        fuel=FuelConfig(pool_size=1, depot_count=0, chute_count=0, preload=0),
        robots=(entry("r", "idle", (x, y, yaw)),),
    )
    ball = sim._fuel.qpos_slice(0).start
    focal = 300.0 / math.tan(math.radians(66.8 / 2))
    off = {}

    def see(cam, at):
        sim._data.qpos[ball : ball + 3] = at
        mujoco.mj_forward(sim.model, sim._data)
        rgb = feed.render(cam)
        assert rgb.shape == (600, 800, 3)
        return rgb

    with contextlib.closing(cameras.FeedRenderer(sim, 0)) as feed:
        for cam, (forward, left, height, turned) in MOUNTS.items():
            eye = np.array([
                x + forward * math.cos(yaw) - left * math.sin(yaw),
                y + forward * math.sin(yaw) + left * math.cos(yaw),
                height,
            ])  # fmt: skip
            ahead = yaw + math.radians(turned)
            empty = see(cam, (x, y, -5.0))
            for right, up in ((0.0, 0.0), (15.0, 0.0), (0.0, 20.0), (-20.0, 10.0)):
                across, above = math.tan(math.radians(right)), math.tan(math.radians(up))
                ray = np.array([
                    math.cos(ahead) + across * math.sin(ahead),
                    math.sin(ahead) - across * math.cos(ahead),
                    above,
                ])  # fmt: skip
                want = np.array([399.5 + focal * across, 299.5 - focal * above])
                off[cam, right, up] = _middle_of_change(see(cam, eye + 1.2 * ray), empty) - want
    assert not {k: v for k, v in off.items() if np.abs(v).max() > 6.0}


@cad
def test_only_robot_0_carries_cameras_unless_a_robot_asks():
    def cameras(**second):
        first = entry("a", "human", (2.0, 2.0, 0.0))
        both = first, entry("b", "idle", (2.0, 5.0, 0.0), **second)
        model = _cad(fuel=NO_FUEL, robots=both).model
        names = {model.camera(i).name for i in range(model.ncam)}
        return {n.split("_cam_")[0] for n in names if "_cam_" in n}

    assert cameras() == {"robot0"}
    assert cameras(cameras=True) == {"robot1"}


@cad
def test_every_tag_reads_as_itself_at_its_wpilib_pose(tmp_path, monkeypatch):
    monkeypatch.setattr(scene, "_tag_texture_dir", lambda build: tmp_path)
    sim = _cad(fuel=NO_FUEL)
    detector = cv2.aruco.ArucoDetector(
        cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    )
    exact = detector.getDetectorParameters()
    exact.errorCorrectionRate = 0.0
    exact.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    detector.setDetectorParameters(exact)

    tags = json.loads(TAG_MAP.read_text())["tags"]
    assert [t["ID"] for t in tags] == list(range(1, 33))
    away, size = 0.8, 480
    px_per_m = size / 2 / (away * math.tan(math.radians(15)))
    wrong = {}
    with _looking(sim, size, size, fovy=30.0) as look:
        for tag in tags:
            at, turn = tag["pose"]["translation"], tag["pose"]["rotation"]["quaternion"]
            yaw = 2 * math.atan2(turn["Z"], turn["W"])
            rgb = look((at["x"], at["y"], at["z"]), away, math.degrees(yaw) + 180, 0.0)
            corners, ids, _ = detector.detectMarkers(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))
            if ids is None or ids.ravel().tolist() != [tag["ID"]]:
                wrong[tag["ID"]] = f"read as {ids}"
                continue
            quad = corners[0][0]
            offset = (quad.mean(axis=0) - (size - 1) / 2) / px_per_m
            side = np.linalg.norm(quad - np.roll(quad, 1, axis=0), axis=1) / px_per_m
            if np.abs(offset).max() > 0.004 or np.abs(side - 0.1651).max() > 0.003:
                wrong[tag["ID"]] = f"{offset} m off, {side.mean():.4f} m wide"
    assert not wrong


def _lit(**lighting) -> Sim:
    sim = Sim(Config(fuel=NO_FUEL, render=RenderConfig(lighting=Lighting(**lighting))))
    sim.reset(0)
    return sim


CARPET = [(8.27, 1.6), (8.27, 6.4), (6.2, 1.0), (10.3, 7.0), (2.6, 1.7), (13.9, 6.3), (15.9, 5.4)]


@box
def test_the_carpet_is_lit_evenly_and_as_brightly_as_the_detectors_were_tuned_for():
    with _looking(_lit(), 100, 100) as look:
        carpet = [look((x, y, 0.0), 2.0, 90, -90)[45:55, 45:55].mean() for x, y in CARPET]
    assert carpet[0] == pytest.approx(66.8, abs=3.0), "brightness at the centre of the field"
    assert max(carpet) / min(carpet) < 1.5, f"pools of light on the carpet: {carpet}"


@box
def test_shadows_darken_the_carpet_beside_a_robot_only_when_asked_for():
    def view(**lighting):
        with _looking(_lit(**lighting), 320, 240) as look:
            return look((2.4, 4.0, 0.0), 3.0, 60, -35).astype(int)

    default = view()
    assert np.abs(view(shadows=False) - default).max() <= 1
    darker = (default - view(shadows=True)).max(axis=2) > 8
    assert darker.mean() > 0.05, "shadows = true casts no shadow"


# RND-16, PER-01


class VirtualTime:
    """Stands in for the time module of the render pipeline: sleeping takes no time."""

    def __init__(self) -> None:
        self.now = 1000.0

    def perf_counter(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


class VirtualBus:
    """Publishes a snapshot every 5 ms of virtual time, far more often than any target."""

    closed = False

    def __init__(self, clock: VirtualTime) -> None:
        self.time = clock

    def latest(self):
        seq = int(self.time.now / 0.005)
        return SimpleNamespace(seq=seq, t_capture=self.time.now)

    def wait_newer(self, last_seq: int, timeout: float):
        if self.latest().seq <= last_seq:
            self.time.now = (last_seq + 1.001) * 0.005
        return self.latest()


def _paced(monkeypatch, worker, seconds: float = 4.0, render: float = 0.010) -> float:
    """Frames per second of a render worker whose every frame takes ``render`` seconds."""
    clock = VirtualTime()
    monkeypatch.setattr(pipeline, "time", clock)
    bus = VirtualBus(clock)
    end, stale = clock.now + seconds, []

    def draw(snap):
        stale.append(bus.latest().seq - snap.seq)
        clock.now += render
        if clock.now >= end:
            worker._stop_evt.set()

    worker._bus, worker._setup = bus, lambda: (draw, None)
    worker.run()
    assert worker.error is None
    assert max(stale) == 0, f"drew a snapshot that was {max(stale)} publications old"
    return len(stale) / seconds


@cad
def test_the_main_view_reaches_60_fps_and_the_feeds_24_and_each_frame_is_the_newest(monkeypatch):
    pipe = pipeline.RenderPipeline(_cad(fuel=NO_FUEL), feed_robot=0)
    rates = {w.name: _paced(monkeypatch, w) for w in pipe._workers}
    assert set(rates) == {"topdown", "feeds-a", "feeds-b", "panel"}
    assert rates.pop("topdown") == pytest.approx(60.0, abs=1.0)
    assert list(rates.values()) == pytest.approx([24.0] * 3, abs=1.0)


@box
def test_a_snapshot_keeps_its_own_tick_while_the_physics_moves_on():
    sim = Sim(box_config())
    sim.reset(0)
    c = Controls.zeros(1)
    c.chassis[0] = FORWARD
    snap = pipeline.snapshot_from_sim(sim, sim.step(c), 1)
    then = sim._data.qpos.copy()
    for _ in range(30):
        sim.step(c)
    assert np.abs(sim._data.qpos - then).max() > 0.1
    assert np.array_equal(snap.qpos, then)


@box
@pytest.mark.parametrize("view", ["topdown", "driver"])
def test_drawing_an_old_snapshot_leaves_the_live_physics_alone(view):
    sim = Sim(box_config())
    sim.reset(0)
    c = Controls.zeros(1)
    c.chassis[0] = FORWARD
    pipe = pipeline.RenderPipeline(sim, view=view)
    old = pipe.publish(sim.step(c))
    for _ in range(30):
        sim.step(c)
    live = sim._data.qpos.copy(), sim._data.xpos.copy()
    assert np.abs(live[0] - old.qpos).max() > 0.1
    pipe.start()
    try:
        assert eventually(lambda: pipe.topdown_frames.peek() or pipe.check_health())
    finally:
        pipe.close()
    assert np.array_equal(sim._data.qpos, live[0]) and np.array_equal(sim._data.xpos, live[1])


@cad
def test_hiding_the_tags_in_the_exported_frames_does_not_touch_the_live_model():
    sim = _cad(fuel=NO_FUEL)
    frames = []
    sink = frame_export.CallbackSink(lambda cam, bgr, t: frames.append(bgr))
    config = frame_export.FrameExportConfig(cameras=("front_left",))
    export = frame_export.FrameExport(sim, sink, config)
    export.set_tags_visible(False)
    before = sim.model.geom_group.copy()
    pipe = pipeline.RenderPipeline(sim)
    worker = export.attach(pipe)
    worker.start()
    pipe.publish(sim.state())
    try:
        assert eventually(lambda: frames or worker.error)
    finally:
        pipe.close()
        worker.stop()
    assert worker.error is None
    assert (pipe._model.geom_group != before).sum() == 32, "the tags were not hidden"
    assert np.array_equal(sim.model.geom_group, before)


DOTS = [(x, y) for x in range(40, 790, 120) for y in range(40, 590, 104)]
PAINT = {
    "front_left": (250, 30, 30),
    "front_right": (250, 140, 30),
    "rear_left": (30, 60, 250),
    "rear_right": (30, 250, 60),
}


class Painted:
    """A FeedRenderer without GL: each camera sees the same dots, on its own background."""

    def __init__(self, sim, robot, *, model=None) -> None:
        pass

    def render_from(self, data, cam: str) -> np.ndarray:
        rgb = np.full((600, 800, 3), PAINT[cam], dtype=np.uint8)
        for dot in DOTS:
            cv2.circle(rgb, dot, 7, (255, 255, 255), -1, cv2.LINE_AA)
        return rgb

    def close(self) -> None:
        pass


def _through(lens, dist) -> np.ndarray:
    """Where OpenCV's forward model puts the pinhole points DOTS."""
    rays = (np.array(DOTS, float) - lens.K[[0, 1], 2]) / np.diag(lens.K)[:2]
    rays = np.column_stack([rays, np.ones(len(rays))])
    return cv2.projectPoints(rays, np.zeros(3), np.zeros(3), lens.K, dist)[0].reshape(-1, 2)


def _centroid(ink: np.ndarray, x: float, y: float, reach: int = 14) -> tuple[float, float]:
    x0, y0 = int(x) - reach, int(y) - reach
    patch = ink[y0 : y0 + 2 * reach + 1, x0 : x0 + 2 * reach + 1]
    ys, xs = np.mgrid[0 : patch.shape[0], 0 : patch.shape[1]]
    return x0 + (xs * patch).sum() / patch.sum(), y0 + (ys * patch).sum() / patch.sum()


@box
def test_exported_frames_are_bgr_through_the_lens_of_their_own_camera_and_stamped(monkeypatch):
    monkeypatch.setattr(cameras, "FeedRenderer", Painted)
    sim = Sim(box_config())
    sim.reset(0)
    got = {}
    sink = frame_export.CallbackSink(lambda cam, bgr, t: got.setdefault(cam, (bgr, t)))
    worker = frame_export.FrameExport(sim, sink).attach(pipeline.RenderPipeline(sim))
    draw, close = worker._setup()
    started = time.time()
    draw(pipeline.snapshot_from_sim(sim, sim.state(), 1))
    close()
    assert list(got) == list(PAINT)
    for cam, (bgr, stamp) in got.items():
        assert bgr.shape == (600, 800, 3) and bgr.dtype == np.uint8
        assert started <= stamp <= time.time(), "not stamped with the wall clock"
        assert tuple(bgr[300, 340]) == PAINT[cam][::-1], f"{cam}: colours or camera mixed up"

        lens = CAMERA_CALIB[cam]
        want = _through(lens, lens.dist)
        ink = bgr.min(axis=2).astype(float) - min(PAINT[cam])
        seen = np.array([_centroid(ink, x, y) for x, y in want])
        off = np.linalg.norm(seen - want, axis=1).max()
        assert off < 0.15, f"{cam}: a dot is {off:.2f} px from where the lens puts it"
        no_tangential = np.linalg.norm(want - _through(lens, lens.dist * [1, 1, 0, 0, 1]), axis=1)
        assert no_tangential.max() > 0.3, "too small a part of the lens for this test to see"


@box
def test_the_export_runs_at_30_fps_whatever_the_display_feeds_do(monkeypatch):
    sim = Sim(box_config(render={"meshes": False, "feed_fps": 10}))
    pipe = pipeline.RenderPipeline(sim)
    sink = frame_export.CallbackSink(lambda *a: None)
    for export in (frame_export.FrameExport(sim, sink), frame_export.build_export(sim, sink)):
        assert _paced(monkeypatch, export.attach(pipe)) == pytest.approx(30.0, abs=1.0)
    faster = frame_export.build_export(sim, sink, rate_hz=45.0)
    assert _paced(monkeypatch, faster.attach(pipe)) == pytest.approx(45.0, abs=1.0)


# IO-08


@box
def test_global_pose_is_each_robots_own_estimate_with_its_own_time_and_nothing_without_one():
    sim = Sim(Config(
        fuel=NO_FUEL,
        robots=(entry("a", "idle", (2.0, 2.0, 0.0)), entry("b", "idle", (2.0, 5.0, 1.0)),
                entry("c", "idle", (2.0, 6.5, 0.5))),
    ))  # fmt: skip
    sim.reset(0)
    given = {0: (3.25, 1.5, 0.75), 1: (11.0, 6.5, -2.0)}
    age_us = 150_000
    stamps = []

    class Estimator:
        def poll(self, robot, now_us):
            if robot not in given:
                return None
            stamps.append(now_us - age_us)
            return ExternalPose(*given[robot], timestamp_us=now_us - age_us)

    with serving(sim, external_pose=Estimator()) as (server, client):
        roots = [f"{ROOT}/Robot{r}" for r in range(3)]
        subs = {r: client.every_value(f"{root}/Global/pose_arr", "double[]")
                for r, root in enumerate(roots)}  # fmt: skip

        def published():
            server.publish(sim.state())
            return all(
                client.read(f"{roots[r]}/Global/{topic}", kind)
                for r in given
                for topic, kind in (("pose", "struct:Pose2d"), ("pose_arr", "double[]"))
            ) and client.read(f"{roots[2]}/Global/TruePose_arr", "double[]")

        assert eventually(published)
        for r, pose in given.items():
            assert client.read(f"{roots[r]}/Global/pose_arr", "double[]") == pytest.approx(pose)
            assert client.read(f"{roots[r]}/Global/pose", "struct:Pose2d") == pytest.approx(pose)
            sent = [v.server_time() for v in subs[r].readQueue() if v.isValid()]
            assert sent and set(sent) <= set(stamps), "not the estimator's own capture time"
        for topic, kind in (("pose", "struct:Pose2d"), ("pose_arr", "double[]")):
            assert client.read(f"{roots[2]}/Global/{topic}", kind) is None, "an invented estimate"


# REC-01, REC-04, REC-05


@pytest.fixture(scope="module")
def session(tmp_path_factory) -> SimpleNamespace:
    """260 ticks of two robots that aim, shoot on the trigger, unclog and move their arms."""
    config = Config(
        seed=7,
        fuel=FuelConfig(pool_size=8, depot_count=0, chute_count=0, preload=2),
        mechanism=MechanismConfig(jam_intake_rate=0.0, jam_end_rate=0.0),
        shooting=ShootingConfig(manual_fire=True),
        render=RenderConfig(width=640, height=360),
        robots=(
            entry("b", "scripted", (2.4, 5.6, 0.0)),
            entry("r", "scripted", (14.2, 2.4, 2.5), alliance="red"),
        ),
    )
    rng = np.random.default_rng(3)
    sim = Sim(config)
    sim.reset(config.seed)
    path = tmp_path_factory.mktemp("rec") / "s.parquet"
    recorder = ParquetRecorder(config, path)
    states, controls, events = [], [], []
    for t in range(260):
        if t == 20:
            sim.start_match()
        c = Controls.zeros(2)
        c.chassis[:] = [[0.4, 0.2, 0.7], [-0.3, 0.3, -0.9]]
        c.shoot[:] = t > 60, t > 90
        c.extake[:] = (t > 200) & (rng.random(2) < 0.3)
        c.intake_active[:] = rng.random(2) < 0.5
        c.wrist_cmd[:] = [(-1, 0, 1, 2)[t // 40 % 4], (2, -1, 0, 1)[t // 30 % 4]]
        states.append(sim.step(c).copy())
        controls.append(c)
        events += [(e.tick, str(getattr(e, "kind", None) or e.type.value), getattr(e, "robot", -1))
                   for e in sim.last_events]  # fmt: skip
        recorder.record(t, states[-1], c, sim.last_events)
    recorder.close()
    return SimpleNamespace(config=config, path=path, states=states, controls=controls,
                           events=events, reader=SessionReader(path))  # fmt: skip


def _arrays(value) -> dict[str, np.ndarray]:
    return {f.name: np.asarray(getattr(value, f.name)) for f in dataclasses.fields(value)
            if f.name not in ("match", "schema")}  # fmt: skip


def _different(a, b) -> list[str]:
    a, b = _arrays(a), _arrays(b)
    return [n for n in a if a[n].dtype != b[n].dtype or a[n].tobytes() != b[n].tobytes()]


@box
def test_a_recording_holds_every_field_of_every_tick_and_who_did_what(session):
    turret = np.array([s.robot_turret_err for s in session.states])
    assert turret.min() < -0.01 and turret.max() > 0.01
    fired = {robot for _, kind, robot in session.events if kind == "FIRED"}
    assert fired == {0, 1}

    assert session.reader.num_ticks == 260
    for t, (state, applied) in enumerate(zip(session.states, session.controls, strict=True)):
        assert _different(session.reader.state_at(t), state) == [], f"tick {t}"
        assert _different(session.reader.state_at(t).match, state.match) == [], f"tick {t}"
        assert _different(session.reader.controls_at(t), applied) == [], f"tick {t}"
    assert [(e.tick, e.kind, e.robot) for e in session.reader.events] == session.events


@box
def test_the_header_spells_out_the_settings_that_were_left_at_their_defaults(session):
    def names(value, at=""):
        if not isinstance(value, dict):
            return {at}
        return set().union({at}, *(names(v, f"{at}.{k}") for k, v in value.items()))

    header = json.loads(session.path.with_suffix(".header.json").read_text())["config"]
    missing = names(session.config.model_dump(mode="json")) - names(header)
    assert not missing, f"{len(missing)} settings are not in the header: {sorted(missing)[:5]}"
    assert header["robot_params"]["max_vel"] == session.config.robot_params.max_vel


@box
def test_the_header_and_the_controls_alone_play_the_same_match_again(session):
    reader = SessionReader(session.path)
    sim = Sim(reader.rebuild_config())
    sim.reset(reader.rebuild_config().seed)
    for t, c in enumerate(reader.iter_controls()):
        if t == reader.header.match_start_tick:
            sim.start_match()
        assert _different(sim.step(c), session.states[t]) == [], f"tick {t}"
    assert t == 259


def _replayed(monkeypatch, session, ticks: int) -> list[SimpleNamespace]:
    """What the replay draws for the first ticks: the field, the picture, the HUD's input."""
    drawn = []
    render_surface = HudRenderer.render_surface

    def watched(self, frame, state, alliances, *args, **kw):
        out = render_surface(self, frame, state, alliances, *args, **kw)
        picture = np.transpose(pygame.surfarray.array3d(out), (1, 0, 2))
        drawn.append(SimpleNamespace(field=frame.copy(), picture=picture, state=state))
        return out

    with monkeypatch.context() as mp:
        mp.setattr(HudRenderer, "render_surface", watched)
        assert replay.run_replay(session.path, headless_probe=ticks) == 0
    return drawn


@box
def test_the_replay_shows_the_recorded_scene_of_its_tick_under_the_hud(session, monkeypatch):
    drawn = _replayed(monkeypatch, session, 200)
    assert len(drawn) == 200, "the replay has no HUD"
    sim = Sim(session.config)
    sim.reset(session.config.seed)
    robots = [sim.model.joint(f"robot{r}_free").qposadr[0] for r in range(2)]
    hud = HudRenderer()
    with contextlib.closing(TopDownRenderer(sim)) as view:

        def scene_of(t):
            state = session.states[t]
            for r, at in enumerate(robots):
                sim._data.qpos[at : at + 7] = [
                    *state.robot_pose[r, :2], state.robot_z[r], *state.robot_quat[r]
                ]  # fmt: skip
            for b in range(8):
                sim._data.qpos[sim._fuel.qpos_slice(b).start :][:3] = state.fuel_pos[b]
            mujoco.mj_forward(sim.model, sim._data)
            return view.render().astype(int).copy()

        for t in (60, 120, 199):
            want = scene_of(t)
            assert drawn[t].state.tick == session.states[t].tick
            assert (np.abs(scene_of(t - 12) - want).max(axis=2) > 25).sum() > 10
            assert (np.abs(drawn[t].field - want).max(axis=2) > 25).sum() == 0, f"tick {t}"
            field = drawn[t].field.astype(np.uint8)
            headed = hud.render(field, session.states[t], ["blue", "red"])
            assert np.array_equal(drawn[t].picture, headed), f"another HUD at tick {t}"


# LIB-09


def test_every_wrist_number_of_the_config_reaches_the_shared_wrist():
    base = MechanismConfig()
    was = from_mechanism_config(base)
    names = [f.name for f in dataclasses.fields(WristParams)]
    of = {n: next(k for k in (f"wrist_{n}", f"wrist_{n}_rot", f"wrist_{n}_s")
                  if k in MechanismConfig.model_fields) for n in names}  # fmt: skip
    for name, key_ in of.items():
        moved = getattr(base, key_) * 1.01
        params = from_mechanism_config(base.model_copy(update={key_: moved}))
        changed = {n for n in names if getattr(params, n) != getattr(was, n)}
        assert changed == {name} and getattr(params, name) == moved


@box
def test_the_arm_of_the_3d_sim_follows_the_configured_wrist():
    def raised(**wrist) -> np.ndarray:
        mechanism = MechanismConfig(**wrist)
        sim = Sim(Config(fuel=NO_FUEL, mechanism=mechanism))
        sim.reset(0)
        c = Controls.zeros(1)
        c.wrist_cmd[0] = WRIST_CMD_TOP
        params = from_mechanism_config(mechanism)
        shared = WristState.at((1,), params.u_bottom)
        shared.command(np.full(1, params.u_top), params)
        arm = []
        for _ in range(80):
            sim.step(c)
            shared.advance(0.02, params)
            assert sim._wrist.u[0] == pytest.approx(shared.u[0], abs=1e-6)
            arm.append(float(sim._wrist.u[0]))
        return np.array(arm)

    fast, slow = raised(), raised(wrist_w_up0=MechanismConfig().wrist_w_up0 * 0.6)
    assert fast[-1] > slow[-1] + 0.01


def test_the_2d_sim_drives_on_the_robot_params_of_the_3d_sim():
    ours = sim2d_params.default_params()
    shared = from_robot_params(RobotParams(), drive_law="tracker")
    different = [
        f.name for f in dataclasses.fields(shared)
        if not np.array_equal(getattr(ours, f.name), getattr(shared, f.name))
    ]  # fmt: skip
    assert different == []
    assert sim2d_params.default_params(wheel_cof=0.7).wheel_cof == 0.7


# AST-03


REPO = Path(__file__).parents[1]
FIELD = REPO / "assets" / "field" / "rebuilt_2026.toml"


def _generator(monkeypatch, out: Path, *argv: str) -> int:
    monkeypatch.setattr(gen_field_from_cad, "_OUT_TOML", out)
    monkeypatch.setattr("sys.argv", ["gen_field_from_cad", *argv])
    return gen_field_from_cad.main()


def test_check_fails_for_one_edited_digit_and_for_a_missing_file(tmp_path, monkeypatch):
    out = tmp_path / "field.toml"
    out.write_bytes(FIELD.read_bytes())
    assert _generator(monkeypatch, out, "--check") == 0
    good = out.read_text()
    edited = good.replace("length = 16.5", "length = 16.4", 1)
    assert len(edited) == len(good) and edited != good
    out.write_text(edited)
    assert _generator(monkeypatch, out, "--check") != 0, "an edited digit went unnoticed"
    assert out.read_text() == edited, "--check changed the file"
    out.unlink()
    assert _generator(monkeypatch, out, "--check") != 0
    assert not out.exists()


def test_make_field_rewrites_the_file_the_sim_reads_from_the_cad(tmp_path, monkeypatch):
    called = tmp_path / "called"
    uv = tmp_path / "bin" / "uv"
    uv.parent.mkdir()
    uv.write_text(f'#!/bin/sh\nprintf "%s\\n" "$@" >> "{called}"\n')
    uv.chmod(0o755)
    env = os.environ | {"PATH": f"{uv.parent}:{os.environ['PATH']}"}
    subprocess.run(["make", "-C", str(REPO), "field"], env=env, check=True, capture_output=True)
    run, python, dash_m, module, *argv = called.read_text().split()
    assert [run, python, dash_m, module] == ["run", "python", "-m", "scripts.gen_field_from_cad"]

    assert gen_field_from_cad._OUT_TOML == FIELD == Config().field_file.resolve()
    out = tmp_path / "field" / "field.toml"
    out.parent.mkdir()
    out.write_text("stale")
    assert _generator(monkeypatch, out, *argv) == 0
    assert out.read_bytes() == FIELD.read_bytes()
    assert list(out.parent.iterdir()) == [out]
