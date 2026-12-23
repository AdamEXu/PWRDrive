"""What the driver sees: measured in the app's own window, or in the scene its renderers draw."""

from __future__ import annotations

import contextlib
import json
import math
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import mujoco
import numpy as np
import pygame
import pytest
from app_rig import App, box_config

import pwrdrive.app.cli as cli
from pwrdrive.config.models import Config, RobotEntry
from pwrdrive.core.sim import Controls, Sim
from pwrdrive.render.pipeline import FrameMailbox, snapshot_from_sim, sync_render_data
from pwrdrive.render.topdown import TopDownRenderer

box = pytest.mark.build("box")
cad = pytest.mark.build("cad")

FIELD_L, FIELD_W = 16.541, 8.069
HUB = {"blue": (4.6256, 4.0345), "red": (11.9154, 4.0345)}
CAMERAS = ("front_left", "front_right", "rear_left", "rear_right")
PATIENCE_S = 90.0


def robot(alliance: str, x: float, y: float, yaw: float, **more) -> RobotEntry:
    pose = (x, y, yaw) if alliance == "blue" else (FIELD_L - x, FIELD_W - y, yaw + math.pi)
    entry = {"name": f"{alliance}{x}", "control": "idle"} | more
    return RobotEntry(alliance=alliance, start_pose=pose, **entry)


def window() -> np.ndarray:
    return np.transpose(pygame.surfarray.array3d(pygame.display.get_surface()), (1, 0, 2))


class Screen:
    """Which tick the frame on screen was rendered from, and a wait for the newest one."""

    def __init__(self) -> None:
        self.drawn: dict[str, int] = {}
        self.tick = -1

    @contextlib.contextmanager
    def watching(self):
        put, take = FrameMailbox.put, FrameMailbox.take
        names: dict[int, str] = {}

        def noted_put(mailbox, packet):
            name = threading.current_thread().name
            names[id(mailbox)] = name
            put(mailbox, packet)
            self.drawn[name] = packet.seq - 1

        def noted_take(mailbox):
            packet = take(mailbox)
            if packet is not None and names[id(mailbox)] != "panel":
                self.tick = packet.seq - 1
            return packet

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(FrameMailbox, "put", noted_put)
            mp.setattr(FrameMailbox, "take", noted_take)
            mp.setattr(pygame.display, "get_desktop_sizes", lambda: [(3840, 2160)])
            yield self

    def show_newest(self, app: App, view: str = "topdown"):
        newest = app.now - 1
        end = time.monotonic() + PATIENCE_S
        while self.drawn.get(view, -1) < newest:
            assert time.monotonic() < end, f"the {view} worker drew nothing for {PATIENCE_S} s"
            time.sleep(0.001)
        yield 1
        assert self.tick >= newest, "a finished frame did not reach the window"


def dismiss_help(app: App):
    yield from app.tap(pygame.K_F1)


# ---------------------------------------------------------------------------------------- RND-02

DRIVER_W, DRIVER_H = 1280, 720
EYE_BACK, EYE_UP, EYE_HFOV = 0.75, 2.20, 100.0
EYE_AIM = 6.0044  # m from the own wall, where the middle of the view meets the carpet
BELOW_HUD = slice(232, 610)
ROBOT_HALF, ROBOT_Z = 0.4572, (0.06, 0.50)


def driver_pixel(alliance: str, points: np.ndarray) -> np.ndarray:
    """Pinhole projection of world points for a driver standing at ``alliance``'s wall."""
    p = np.asarray(points, dtype=float).copy()
    if alliance == "red":
        p[:, 0], p[:, 1] = FIELD_L - p[:, 0], FIELD_W - p[:, 1]
    ahead, left, up = p[:, 0] + EYE_BACK, p[:, 1] - FIELD_W / 2, p[:, 2] - EYE_UP
    down = math.atan2(EYE_UP, EYE_AIM + EYE_BACK)
    depth = ahead * math.cos(down) - up * math.sin(down)
    height = ahead * math.sin(down) + up * math.cos(down)
    focal = DRIVER_W / 2 / math.tan(math.radians(EYE_HFOV / 2))
    return np.stack(
        [DRIVER_W / 2 - focal * left / depth, DRIVER_H / 2 - focal * height / depth], axis=1
    )


def robot_outline(alliance: str, pose: np.ndarray) -> np.ndarray:
    import cv2

    c, s = math.cos(pose[2]), math.sin(pose[2])
    corners = [
        (pose[0] + c * i - s * j, pose[1] + s * i + c * j, z)
        for i in (-ROBOT_HALF, ROBOT_HALF)
        for j in (-ROBOT_HALF, ROBOT_HALF)
        for z in ROBOT_Z
    ]
    hull = cv2.convexHull(driver_pixel(alliance, np.array(corners)).astype(np.float32))
    mask = np.zeros((DRIVER_H, DRIVER_W), np.uint8)
    cv2.fillConvexPoly(mask, np.round(hull).astype(np.int32), 1)
    mask[: BELOW_HUD.start] = mask[BELOW_HUD.stop :] = 0
    return mask.astype(bool)


def painted(frame: np.ndarray, alliance: str) -> np.ndarray:
    channel = {"red": 0, "blue": 2}[alliance]
    own = frame[..., channel].astype(int)
    others = np.delete(frame, channel, axis=2).max(axis=2)
    mask = (own > 35) & (others < 0.35 * own)
    mask[: BELOW_HUD.start] = mask[BELOW_HUD.stop :] = False
    return mask


def assert_robots_where_the_driver_sees_them(frame, alliance, poses) -> None:
    drawn = painted(frame, alliance)
    expected = np.logical_or.reduce([robot_outline(alliance, p) for p in poses])
    overlap = (drawn & expected).sum() / (drawn | expected).sum()
    # The white nose and a pixel of rounding along the edges are the only honest differences.
    assert overlap > 0.965, f"{alliance} driver: own robots overlap their projection {overlap:.2f}"


def driver_session(alliance: str):
    """The app in the driver view, before and after its driver backs off toward the own wall."""
    human = {"control": "human"}
    entries = [
        robot("blue", 3.0, 6.6, 0.5, **(human if alliance == "blue" else {})),
        robot("blue", 2.4, FIELD_W / 2, 0.0),
        robot("red", 3.0, 6.6, 0.5, **(human if alliance == "red" else {})),
        robot("red", 2.4, FIELD_W / 2, 0.0),
    ]
    size = {"meshes": False, "width": DRIVER_W, "height": DRIVER_H}
    config = box_config(render=size).model_copy(update={"robots": tuple(entries)})
    screen, frames = Screen(), []
    mine = slice(0, 2) if alliance == "blue" else slice(2, 4)

    def script(app):
        yield from dismiss_help(app)
        yield 60
        yield from screen.show_newest(app, "driver")
        frames.append((window(), app.ticks[screen.tick].state.robot_pose[mine]))
        back = pygame.K_s if alliance == "blue" else pygame.K_w
        app.down(back)
        yield 25
        app.up(back)
        yield 80
        yield from screen.show_newest(app, "driver")
        frames.append((window(), app.ticks[screen.tick].state.robot_pose[mine]))

    with screen.watching():
        App().run(config, script, view="driver")
    return config, frames


def frame_with_nothing_hidden(config, alliance: str) -> np.ndarray:
    sim = Sim(config)
    sim.reset(0)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    aim = EYE_AIM if alliance == "blue" else FIELD_L - EYE_AIM
    cam.lookat[:] = (aim, FIELD_W / 2, 0.0)
    cam.distance = math.hypot(EYE_AIM + EYE_BACK, EYE_UP)
    cam.elevation = -math.degrees(math.atan2(EYE_UP, EYE_AIM + EYE_BACK))
    cam.azimuth = 0.0 if alliance == "blue" else 180.0
    half = math.tan(math.radians(EYE_HFOV / 2)) * DRIVER_H / DRIVER_W
    sim.model.vis.global_.fovy = 2 * math.degrees(math.atan(half))
    with mujoco.Renderer(sim.model, height=DRIVER_H, width=DRIVER_W) as renderer:
        renderer.update_scene(sim._data, camera=cam)
        return renderer.render()


@box
def test_driver_view_renders_a_frame_for_each_alliance():
    seen = {}
    for alliance in ("blue", "red"):
        config, frames = driver_session(alliance)
        (before, was), (after, now) = frames
        moved = np.hypot(*(now - was)[0, :2])
        assert moved > 0.4 and np.abs(now - was)[1].max() < 0.01, "only the driven robot moves"
        for frame, poses in frames:
            assert frame.shape == (DRIVER_H, DRIVER_W, 3)
            lit = (frame[BELOW_HUD].max(axis=2) > 25).mean()
            # Only the space above the guardrails is black: 83% was lit when this was written.
            assert lit > 0.7, f"{alliance} driver sees a black frame: {lit:.0%} lit"
            assert_robots_where_the_driver_sees_them(frame, alliance, poses)
            far = FIELD_L if alliance == "blue" else 0.0
            side = 1.0 if alliance == "blue" else -1.0
            u, v = driver_pixel(alliance, np.array([(far, FIELD_W / 2 + side * 2.8, 0.6)]))[0]
            wall = frame[round(v) - 3 : round(v) + 4, round(u) - 3 : round(u) + 4]
            assert wall.min() > 60, f"{alliance} driver: the far alliance wall is not drawn"
        blocked = painted(frame_with_nothing_hidden(config, alliance), alliance)
        assert not blocked.any(), "the own wall no longer stands between this eye and the robots"
        seen[alliance] = before

    # The field and these robots turned half a revolution are themselves, so each driver has the
    # other's picture with the alliance colours exchanged: own robots near, the opponent's far.
    for near_is_own in (True, False):
        blue = painted(seen["blue"], "blue" if near_is_own else "red")
        red = painted(seen["red"], "red" if near_is_own else "blue")
        assert blue.sum() > (20000 if near_is_own else 300)
        same, flipped = ((blue & r).sum() / (blue | r).sum() for r in (red, red[:, ::-1]))
        assert same > 0.93, f"the two drivers' pictures overlap {same:.2f}"
        assert flipped < 0.75, "a picture flipped left to right would pass unnoticed"


# ---------------------------------------------------------------------------------------- RND-08

TOP_W, TOP_H, PX_PER_M = 1280, 720, 72.97
REACH = 64
CREAM, SCORE_GREEN = 150, np.array([60, 200, 80])
RING = {"blue": (60, 90, 235), "red": (221, 40, 40)}
SCORE_DIGITS = {"blue": (slice(34, 86), slice(18, 120)), "red": (slice(34, 86), slice(1022, 1124))}


def topdown_pixel(x: float, y: float) -> tuple[int, int]:
    return (
        round(TOP_W / 2 + (x - FIELD_L / 2) * PX_PER_M),
        round(TOP_H / 2 - (y - FIELD_W / 2) * PX_PER_M),
    )


_DY, _DX = np.mgrid[-REACH : REACH + 1, -REACH : REACH + 1]
RADIUS = np.hypot(_DX, _DY)


def around(frame: np.ndarray, x: float, y: float) -> np.ndarray:
    u, v = topdown_pixel(x, y)
    return frame[v - REACH : v + REACH + 1, u - REACH : u + REACH + 1].astype(int)


def shots_session(robots: tuple[RobotEntry, ...], *spans: range):
    """One preloaded ball per robot, and for the ticks of ``spans`` what the window showed around
    each robot and hub and in the score digits."""
    render = {"meshes": False, "width": TOP_W, "height": TOP_H, "fps": 1000}
    # The net of the corrected hub stops shots from the neutral side.
    old_field = Config().field_file.with_name("rebuilt_2026.toml")
    config = box_config(render=render, fuel={"preload": 1}).model_copy(
        update={"robots": robots, "field_file": old_field}
    )
    screen, shown = Screen(), {}

    def script(app):
        yield from dismiss_help(app)
        yield from app.tap(pygame.K_m)
        for span in spans:
            yield span.start - app.now
            while app.now < span.stop:
                yield from screen.show_newest(app)
                frame = window()
                poses = app.ticks[screen.tick].state.robot_pose
                shown[screen.tick] = {
                    "robots": [around(frame, *pose[:2]) for pose in poses],
                    "hubs": {a: around(frame, *HUB[a]) for a in HUB},
                    "digits": {a: frame[SCORE_DIGITS[a]].astype(int) for a in HUB},
                }

    with screen.watching():
        app = App().run(config, script)
    return app, shown


def flash_radius(patch: np.ndarray) -> float:
    lit = (patch.min(axis=2) > CREAM) & (RADIUS <= 17)
    return float(RADIUS[lit].max()) if lit.any() else 0.0


def ring(patch: np.ndarray, quiet: np.ndarray) -> tuple[int, float, np.ndarray]:
    changed = (np.abs(patch - quiet).max(axis=2) > 12) & (RADIUS > 21) & (RADIUS < 63)
    if not changed.any():
        return 0, 0.0, np.zeros(3)
    return int(changed.sum()), float(RADIUS[changed].mean()), np.median(patch[changed], axis=0)


def digit_pixels(patch: np.ndarray) -> tuple[int, int]:
    green = (np.abs(patch - SCORE_GREEN).max(axis=2) < 25).sum()
    white = (patch.min(axis=2) > 215).sum()
    return int(green), int(white)


@pytest.mark.old_intake
@box
def test_muzzle_flash_hub_pulse_and_score_flash_frames():
    # The driven blue robot fires in AUTO; the red one waits, by its idle auton, for TELEOP.
    entries = (
        robot("blue", 2.5, 2.0, 0.5, control="human"),
        robot("red", 1.4, 6.2, -0.5, auton="idle"),
    )
    app, shown = shots_session(entries, range(90, 215), range(1090, 1225))
    shots, arrivals = app.kinds("FIRED"), app.kinds("ARRIVAL")
    assert len(shots) == len(arrivals) == 2, f"one shot each: {shots}, {arrivals}"
    assert shots[0] < 110 + 5 and shots[1] > 1090, f"blue fires in AUTO, red in TELEOP: {shots}"

    def frame(tick):
        assert tick in shown or tick + 1 in shown, f"no frame of tick {tick} was shown"
        return shown.get(tick) or shown[tick + 1]

    for i, (alliance, channel, shot, tick) in enumerate(
        zip(("blue", "red"), (2, 0), shots, arrivals, strict=True)
    ):
        [data] = [data for kind, data in app.ticks[tick].events if kind == "ARRIVAL"]
        assert data[1:3] == (alliance[0].upper(), True), f"{alliance} was meant to score: {data}"
        other = {"blue": "red", "red": "blue"}[alliance]
        quiet = frame(shot - 4)

        body = quiet["robots"][i][REACH, REACH]
        assert body[channel] > 150 and np.delete(body, channel).max() < 60, f"not robot {i}: {body}"
        sizes = {dt: flash_radius(frame(shot + dt)["robots"][i]) for dt in (-4, 0, 9, 16, 18, 30)}
        assert sizes[-4] == 0, "a flash before the shot"
        assert 12 <= sizes[0] <= 15, f"{alliance}'s flash starts {sizes[0]:.1f} px wide"
        assert 4 <= sizes[9] <= 8, f"0.18 s on, {alliance}'s flash is {sizes[9]:.1f} px wide"
        assert 0 < sizes[16] < 6, f"{alliance}'s flash is {sizes[16]:.1f} px after 0.32 of 0.35 s"
        assert sizes[18] == sizes[30] == 0, f"{alliance}'s flash outlives 0.35 s: {sizes}"
        bystander = [flash_radius(frame(shot + dt)["robots"][1 - i]) for dt in range(0, 18, 3)]
        assert not any(bystander), f"{other} flashes for {alliance}'s shot: {bystander}"

        def pulse(dt, at=tick, where=alliance, quiet=quiet):
            return ring(frame(at + dt)["hubs"][where], quiet["hubs"][where])

        assert pulse(-3)[0] == 0, f"the {alliance} hub pulses before the ball arrives"
        count, radius, colour = pulse(0)
        assert count > 450, f"the {alliance} hub's ring is {count} px"
        assert 24 <= radius <= 28, f"the {alliance} hub's ring starts at {radius:.1f} px"
        assert np.abs(colour - RING[alliance]).max() < 25, f"{alliance} ring is {colour}"
        count, radius, colour = pulse(17)
        assert count > 700 and 37 <= radius <= 43, f"0.34 s on: {count} px at {radius:.1f}"
        # Half way through its life it is half way to white.
        assert np.abs(colour - (np.array(RING[alliance]) + 255) / 2).max() < 25, f"{colour}"
        assert pulse(32)[0] > 500, f"the {alliance} hub's ring ends before 0.7 s"
        assert pulse(36)[0] == pulse(50)[0] == 0, f"the {alliance} hub's ring outlives 0.7 s"
        assert not any(pulse(dt, where=other)[0] for dt in range(0, 50, 5)), f"{other} hub pulses"

        for dt in (-3, 0, 37, 41, 50):
            green, white = digit_pixels(frame(tick + dt)["digits"][alliance])
            wanted = dt in (0, 37)
            assert (green > 60) == wanted and (white > 60) != wanted, (
                f"{alliance} score {dt} ticks after scoring: {green} green, {white} white px"
            )
            green, white = digit_pixels(frame(tick + dt)["digits"][other])
            assert green == 0 and white > 60, f"{other}'s score flashes for {alliance}'s ball"


@pytest.mark.old_intake
@box
@pytest.mark.filterwarnings("ignore:.*outside its own blue ALLIANCE ZONE")
def test_a_ball_that_does_not_count_pulses_the_hub_but_not_the_score():
    app, shown = shots_session((robot("blue", 6.6, 6.0, 3.1, control="human"),), range(100, 205))
    [tick] = app.kinds("ARRIVAL")
    [data] = [data for kind, data in app.ticks[tick].events if kind == "ARRIVAL"]
    assert data[1:3] == ("B", False), f"the ball was meant to go in and not count: {data}"
    [shot] = app.kinds("FIRED")
    quiet = min(shown, key=lambda t: abs(t - (shot - 4)))
    after = [t for t in shown if tick <= t < tick + 45]
    assert len(after) > 20
    first = ring(shown[after[0]]["hubs"]["blue"], shown[quiet]["hubs"]["blue"])
    assert first[0] > 450, f"no ring at the blue hub: {first}"
    for t in after:
        green = [digit_pixels(shown[t]["digits"][a])[0] for a in HUB]
        assert green == [0, 0], f"a score flashed {t - tick} ticks after a ball that scored nothing"


# ---------------------------------------------------------------------------------------- RND-10

PANEL_X, PANEL_W, HEADER_H, LABEL_H, FEED_H = 640, 320, 22, 20, 240


def misprint(bar: np.ndarray, text: str, y: int) -> float:
    """The largest difference, 0 to 1, between a drawn bar and ``text`` in the panel's font."""
    pygame.font.init()
    font = pygame.font.SysFont("monospace", 14, bold=True)
    clean = pygame.Surface((PANEL_W, bar.shape[0]))
    clean.blit(font.render(text, True, (255, 255, 255)), (6, y))
    expected = np.transpose(pygame.surfarray.array3d(clean), (1, 0, 2)).mean(axis=2) / 255
    grey = bar.mean(axis=2)
    return float(np.abs((grey - grey.min()) / max(np.ptp(grey), 1) - expected).max())


def likeness(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.corrcoef(a.astype(float).ravel(), b.astype(float).ravel())[0, 1])


def still_scene_reached_the_panel(app: App):
    """Both feed workers draw the standing robot twice, then the panel is composed twice."""
    end = time.monotonic() + PATIENCE_S
    for names in (("feeds-a", "feeds-b"), ("panel",)):
        workers = [t for t in threading.enumerate() if t.name in names]
        assert len(workers) == len(names), f"the app has no worker {names}"
        start = {w.name: w.frames_rendered for w in workers}
        while any(w.frames_rendered < start[w.name] + 3 for w in workers):
            assert time.monotonic() < end, f"{names} drew nothing for {PATIENCE_S} s"
            time.sleep(0.005)
            yield 1


@cad
def test_feed_panel_labels_and_order(monkeypatch):
    import cv2

    sims, grabbed = [], []
    reset = Sim.reset
    monkeypatch.setattr(Sim, "reset", lambda sim, seed: sims.append(sim) or reset(sim, seed))
    render = {"meshes": True, "width": PANEL_X, "height": 1080}
    config = box_config(robot={"start_pose": (3.0, 6.6, 0.5), "cameras": True}, render=render)

    def script(app):
        yield from dismiss_help(app)
        yield 200
        yield from still_scene_reached_the_panel(app)
        yield 2
        grabbed.append((window(), sims[0]._data.qpos.copy()))

    with Screen().watching():
        App().run(config, script, max_ticks=40000)
    [(frame, qpos)] = grabbed
    assert frame.shape == (1080, PANEL_X + PANEL_W, 3), "the panel adds a column 320 px wide"
    panel = frame[:, PANEL_X:]

    texts = ["CAM 0 FRONT LEFT", "CAM 1 FRONT RIGHT", "CAM 2 REAR LEFT", "CAM 3 REAR RIGHT"]
    model = sims[0].model
    data = mujoco.MjData(model)
    data.qpos[:] = qpos
    mujoco.mj_forward(model, data)
    truth = []
    with mujoco.Renderer(model, height=600, width=800) as renderer:
        for name in CAMERAS:
            renderer.update_scene(data, camera=f"robot0_cam_{name}")
            small = cv2.resize(renderer.render(), (PANEL_W, FEED_H), interpolation=cv2.INTER_AREA)
            truth.append(small)
    assert misprint(panel[:HEADER_H], "robot0 cameras - C to hide", 3) < 0.05, "the header"
    for slot in range(4):
        top = HEADER_H + slot * (LABEL_H + FEED_H)
        wrong = [misprint(panel[top : top + LABEL_H], text, 2) for text in texts]
        assert wrong[slot] < 0.05 < min(np.delete(wrong, slot)), (
            f"label {slot} should read {texts[slot]!r}; difference from each: {np.round(wrong, 2)}"
        )
        feed = panel[top + LABEL_H : top + LABEL_H + FEED_H]
        scores = [likeness(feed, t) for t in truth]
        assert int(np.argmax(scores)) == slot and scores[slot] > 0.97, (
            f"under {texts[slot]!r}: likeness to each camera's own view: {np.round(scores, 2)}"
        )
        assert sorted(scores)[-2] < 0.9, "two cameras see the same thing; the order is unproven"


# ---------------------------------------------------------------------------------------- RND-11

FIVE_CAMERAS_CHILD = r"""
import json, sys
import mujoco, pygame
import pwrdrive.app.cli as cli
from pwrdrive.core.sim import Sim
from pwrdrive.render.pipeline import RenderWorker

sims, workers, seen = [], [], {"flips": 0, "panel": False}
reset, flip, start = Sim.reset, pygame.display.flip, RenderWorker.start

def noted_start(worker):
    workers.append(worker)
    start(worker)

def noted_reset(sim, seed):
    sims.append(sim)
    return reset(sim, seed)

def noted_flip():
    flip()
    seen["flips"] += 1
    column = pygame.surfarray.array3d(pygame.display.get_surface())[320:]
    seen["panel"] = seen["flips"] > 5 and column.size > 0 and float(column.std()) > 20
    if seen["flips"] == 2:
        pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_F1))
    if seen["panel"] or seen["flips"] > 3000:
        pygame.event.post(pygame.event.Event(pygame.QUIT))

Sim.reset, pygame.display.flip, RenderWorker.start = noted_reset, noted_flip, noted_start
raised = None
try:
    cli.main(["run", "--config", sys.argv[1]])
except Exception as exc:
    raised = [type(exc).__name__, str(exc), repr(exc.__cause__)]

for worker in workers:
    worker.join(60)
deaths = {w.name: [type(w.error).__name__, *map(str, w.error.args)] for w in workers if w.error}
from pwrdrive.render.cameras import CAMERA_RES
model = sims[0].model
names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_CAMERA, i) for i in range(model.ncam)]
print("RESULT " + json.dumps({"raised": raised, "deaths": deaths, "panel": seen["panel"],
                              "resolution": CAMERA_RES, "workers": [w.name for w in workers],
                              "cameras": [n for n in names if n and "_cam_" in n]}))
"""


def run_with_rig(folder: Path, rig: str | None) -> dict:
    config = folder / "five.toml"
    config.write_text(
        "[render]\nwidth = 320\nheight = 180\nmeshes = true\n"
        "[fuel]\npool_size = 8\ndepot_count = 0\nchute_count = 0\npreload = 0\n"
        '[[robots]]\nname = "r0"\nalliance = "blue"\ncontrol = "human"\ncameras = true\n'
    )
    repo = Path(cli.__file__).resolve().parents[2]
    path = os.pathsep.join(p for p in (str(repo), os.environ.get("PYTHONPATH", "")) if p)
    env = {k: v for k, v in os.environ.items() if k != "PWRDRIVE_CAMERA_RIG"}
    env |= {"PYTHONPATH": path} | ({"PWRDRIVE_CAMERA_RIG": rig} if rig else {})
    child = subprocess.run(
        [sys.executable, "-c", FIVE_CAMERAS_CHILD, str(config)],
        cwd=folder, env=env, capture_output=True, text=True, timeout=300,
    )  # fmt: skip
    results = [ln for ln in child.stdout.splitlines() if ln.startswith("RESULT ")]
    assert len(results) == 1, f"the app process ended without a result: {child.stderr[-1500:]}"
    return json.loads(results[0].removeprefix("RESULT "))


def test_five_camera_rig_feed_panel_crash_is_pinned(tmp_path):
    five = run_with_rig(tmp_path, "ar0234_5cam")
    assert five["cameras"] == [f"robot0_cam_{n}" for n in (*CAMERAS, "rear_left_out")]
    assert five["resolution"] == [1920, 1200]
    assert five["deaths"].get("panel") == ["KeyError", "rear_left_out"], (
        f"the feed panel has no label for the fifth camera: {five['deaths']}"
    )
    # The feeds die too: the offscreen buffer is only as large as the window or 800x600.
    for name in ("feeds-a", "feeds-b"):
        kind, message = five["deaths"].get(name, ["alive", ""])
        assert kind == "ValueError" and "Image width 1920 > framebuffer width 800" in message, (
            f"{name}: {kind} {message}"
        )
    assert "topdown" in five["workers"] and "topdown" not in five["deaths"]
    # Whichever dead worker the loop finds first is the one it names.
    kind, message, cause = five["raised"] or ["nothing", "", ""]
    assert kind == "RuntimeError" and message in {
        f"render worker {name!r} died" for name in ("panel", "feeds-a", "feeds-b")
    }, f"the crash stops the app: {five['raised']}"
    assert cause.startswith("KeyError('rear_left_out'" if "panel" in message else "ValueError(")
    assert not five["panel"]

    four = run_with_rig(tmp_path, None)
    assert four["cameras"] == [f"robot0_cam_{n}" for n in CAMERAS]
    assert four["resolution"] == [800, 600]
    assert four["raised"] is None and not four["deaths"] and four["panel"], (
        f"the default rig runs and draws its panel: {four}"
    )


# ---------------------------------------------------------------------------------------- RND-14


@pytest.fixture(scope="module")
def cad_field():
    """A red robot first and a blue one second, seen from above: the frame, and by geom name the
    pixels it covers."""
    entries = (robot("red", 2.9, 2.0, 0.5), robot("blue", 2.5, 2.0, 0.5))
    render = {"meshes": True, "width": 1600, "height": 900}
    config = box_config(render=render).model_copy(update={"robots": entries})
    sim = Sim(config, visual=cli._try_build_visual(config))
    assert sim.model.nmesh, "no CAD build in assets/build: run `make assets`"
    sim.reset(0)
    for _ in range(10):
        sim.step(Controls.zeros(2))
    view = TopDownRenderer(sim)
    frame = view.render().astype(float)
    view.close()
    with mujoco.Renderer(sim.model, height=900, width=1600) as renderer:
        renderer.enable_segmentation_rendering()
        renderer.update_scene(sim._data, camera="topdown")
        ids, kinds = np.moveaxis(renderer.render(), 2, 0)
    ids = np.where(kinds == mujoco.mjtObj.mjOBJ_GEOM, ids, -1)

    def pixels(prefix: str) -> np.ndarray:
        geoms = [
            i for i in range(sim.model.ngeom) if (sim.model.geom(i).name or "").startswith(prefix)
        ]
        assert geoms, f"the scene has no geom {prefix}*"
        return np.isin(ids, geoms)

    return frame, pixels


@cad
def test_mesh_material_mapping_red_and_blue(cad_field):
    frame, pixels = cad_field
    for i, (own, x) in enumerate(((0, FIELD_L - 2.9), (2, 2.5))):
        bumper = pixels(f"robot{i}_mesh_bumper")
        assert bumper.sum() > 1500, f"robot {i}'s bumper covers {bumper.sum()} px"
        assert abs(np.nonzero(bumper)[1].mean() - (800 + (x - FIELD_L / 2) * 91.2)) < 8
        colour = frame[bumper].mean(axis=0)
        assert colour[own] > 150 and np.delete(colour, own).max() < 40, (
            f"robot {i}, {('red', None, 'blue')[own]}, has a bumper of colour {colour.round()}"
        )
        chassis = frame[pixels(f"robot{i}_mesh_chassis")].mean(axis=0)
        assert np.ptp(chassis) < 8, f"robot {i}'s chassis took a colour: {chassis.round()}"


FIELD_COLOURS = {  # each part's colour over its brightest channel
    "vis_field_GE-26300_Hub_1": (1.00, 0.83, 0.42),
    "vis_field_GE-26300_Hub_2": (1.00, 0.83, 0.42),
    "vis_field_GE-26100_Bump_1": (1.00, 0.60, 0.20),
    "vis_field_GE-26100_Bump_2": (1.00, 0.60, 0.20),
    "vis_field_GE-26100_Bump_3": (1.00, 0.48, 0.17),
    "vis_field_GE-26100_Bump_4": (1.00, 0.48, 0.17),
    "vis_field_GE-26200_Trench": (0.86, 0.91, 1.00),
    "vis_field_GE-26600_Depot": (1.00, 0.88, 0.29),
    "vis_field_Gaffer_Tape_Red": (1.00, 0.22, 0.22),
    "vis_field_Gaffer_Tape_Blue": (0.24, 0.38, 1.00),
    "vis_field_Gaffer_Tape_White": (0.97, 0.98, 1.00),
}


@cad
def test_field_meshes_and_tape_are_drawn_in_their_own_colours(cad_field):
    frame, pixels = cad_field
    for part, expected in FIELD_COLOURS.items():
        mask = pixels(part)
        assert mask.sum() > 800, f"{part} covers {mask.sum()} px"
        colour = frame[mask].mean(axis=0)
        # Lights are white, so shade changes the level and not the ratios: 0.03 is edge blending.
        assert np.abs(colour / colour.max() - expected).max() < 0.03, f"{part}: {colour.round()}"
    black = pixels("vis_field_Gaffer_Tape_Black")
    assert black.sum() > 5000 and frame[black].mean() < 35
    # The manual wants each starting line in the colour of the zone it bounds. The CAD's own part
    # names put red tape in front of the blue zone, and that is what is drawn.
    assert np.nonzero(pixels("vis_field_Gaffer_Tape_Red_2in_Wide_317"))[1].max() < 800
    assert np.nonzero(pixels("vis_field_Gaffer_Tape_Blue_2in_Wide_317"))[1].min() > 800


# ---------------------------------------------------------------------------------------- RND-15


def drawn_turret(view: TopDownRenderer, i: int) -> tuple[float, np.ndarray]:
    """World heading and axis of robot ``i``'s turret in the scene just drawn, from its mesh
    alone: the hood curves up behind the ring it turns on, and the ball leaves the other way."""
    model, scene = view._model, view._renderer.scene
    triangles = []
    for geom in scene.geoms[: scene.ngeom]:
        if geom.objtype != mujoco.mjtObj.mjOBJ_GEOM:
            continue
        if not (model.geom(geom.objid).name or "").startswith(f"robot{i}_mesh_turret__"):
            continue
        mesh = model.mesh(model.geom_dataid[geom.objid])
        vert = model.mesh_vert[mesh.vertadr[0] :][: mesh.vertnum[0]]
        face = model.mesh_face[mesh.faceadr[0] :][: mesh.facenum[0]]
        triangles.append((vert @ geom.mat.T + geom.pos)[face])
    assert triangles, f"robot {i}'s turret is not in the drawn scene"
    tri = np.concatenate(triangles)
    floor = tri[..., 2].min()
    ring_xy = tri[tri[..., 2] < floor + 0.03][:, :2]
    axis = (ring_xy.min(axis=0) + ring_xy.max(axis=0)) / 2
    hood = tri[tri[..., 2].min(axis=1) > floor + 0.07]
    area = np.linalg.norm(np.cross(hood[:, 1] - hood[:, 0], hood[:, 2] - hood[:, 0]), axis=1)
    centre = (hood.mean(axis=1) * area[:, None]).sum(axis=0)[:2] / area.sum()
    assert np.hypot(*(axis - centre)) > 0.03, "the hood does not stand off the turret's axis"
    return math.atan2(*(axis - centre)[::-1]), axis


def degrees_apart(a: float, b: float) -> float:
    return math.degrees(math.remainder(a - b, 2 * math.pi))


@cad
def test_turret_mesh_angle_and_sign_against_the_hub():
    entries = (robot("blue", 2.5, 2.0, -0.4), robot("red", 1.6, 5.6, 1.9))
    render = {"meshes": True, "width": 320, "height": 180}
    # A turret follows its hub only while its robot holds a ball, and before the match it keeps it.
    config = box_config(render=render, fuel={"preload": 1})
    config = config.model_copy(update={"robots": entries})
    sim = Sim(config, visual=cli._try_build_visual(config))
    sim.reset(0)
    view = TopDownRenderer(sim)
    data = mujoco.MjData(sim.model)
    angles, lags = [], []

    def compare(state, *, settled: bool):
        sync_render_data(sim.model, data, snapshot_from_sim(sim, state, 1).qpos)
        view.render_from(data)
        for i, alliance in enumerate(("blue", "red")):
            heading, axis = drawn_turret(view, i)
            turret, yaw = float(state.robot_turret[i]), float(state.robot_pose[i, 2])
            off = degrees_apart(heading, yaw + turret)
            assert abs(off) < 1.0, (
                f"robot {i}: drawn {math.degrees(heading):.1f} deg, simulated "
                f"{math.degrees(yaw + turret):.1f} deg"
            )
            to_hub = math.atan2(*(np.array(HUB[alliance]) - axis)[::-1])
            missed = abs(degrees_apart(heading, to_hub))
            if settled:
                assert missed < 1.0, f"robot {i}'s turret points {missed:.1f} deg off its hub"
                angles.append(math.degrees(turret))
            else:
                lags.append(missed)

    controls = Controls.zeros(2)
    for _ in range(60):
        state = sim.step(controls)
    compare(state, settled=True)
    for spin in ((7.0, -7.0), (-7.0, 7.0)):
        controls.chassis[:, 2] = spin
        for tick in range(30):
            state = sim.step(controls)
            if tick % 3 == 0:
                compare(state, settled=False)
        controls.chassis[:, 2] = 0
        for _ in range(120):
            state = sim.step(controls)
        compare(state, settled=True)
    view.close()
    assert max(lags) > 5, f"the turret never lagged its hub: {max(lags):.1f} deg"
    assert min(angles) < -40 and max(angles) > 40, f"both signs, away from symmetry: {angles}"
    assert all(10 < abs(a) < 170 and abs(abs(a) - 90) > 5 for a in angles[:2]), angles
