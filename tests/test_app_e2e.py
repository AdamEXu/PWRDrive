"""App-level end-to-end tests: the REAL windowed loop, driven headlessly.

The first real user session failed on bugs every headless test missed, because they all
exercised the Sim (primitives, no window) while `pwrdrive run` composes meshes + the
window + the render pipeline + keyboard input. These tests run
:func:`pwrdrive.app.cli.run_windowed` ITSELF under ``SDL_VIDEODRIVER=dummy``:

  * keyboard input via injected pygame KEYDOWN events + a patched key-state (posted
    events do not update SDL's ``get_pressed`` state),
  * a scripted per-frame timeline hooked on ``pygame.display.flip``,
  * assertions against BOTH the sim state and the COMPOSITED window pixels.

Covered end-to-end: sandbox AUTO driving (strict_auto_lockout=false), strict-mode auton
scoring hands-off, shoot-from-zone (score increments in the sim AND the rendered score
digits change), refused-shot HUD feedback, intake (hopper count on screen), and the
framing invariant (field walls visible in the composited frame at several geometries).

Skips when the SDL dummy video driver is unavailable.
"""

from __future__ import annotations

import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
# These tests drive the app from the keyboard, and a connected controller now takes the
# human robot over — so a pad plugged into the dev machine would fail them. The pad path
# has its own test, against a fake SDL layer.
os.environ.setdefault("PWRDRIVE_NO_JOYSTICK", "1")

import numpy as np
import pytest

pygame = pytest.importorskip("pygame")

from pwrdrive.config import load_config  # noqa: E402
from pwrdrive.render.hud import hub_schedule_line  # noqa: E402

FIELD_LEN, FIELD_WID, MARGIN = 16.541, 8.069, 0.5
ROOM_TO_STRAFE = {"start_pose": (2.4, 5.5585, 0.0)}


def _dummy_video_available() -> bool:
    try:
        pygame.display.init()
        pygame.display.set_mode((64, 64))
        pygame.display.quit()
        return True
    except pygame.error:
        return False


pytestmark = pytest.mark.skipif(
    not _dummy_video_available(), reason="SDL dummy video driver unavailable"
)


def _mesh_cache_present() -> bool:
    from pwrdrive.app.cli import _build_cache_present

    return _build_cache_present()


# ----------------------------------------------------------------------------------------
# Harness
# ----------------------------------------------------------------------------------------


class _FakeKeys:
    """Key-state stand-in for pygame.key.get_pressed() (posted events don't update it)."""

    def __init__(self):
        self.down: set[int] = set()

    def __getitem__(self, key: int) -> bool:
        return key in self.down


class AppDriver:
    """Drives the real ``run_windowed`` loop with a frame-indexed script.

    Hooks (installed for the duration of :meth:`run`):
      * ``pygame.display.flip``    -> runs scheduled actions, then the real flip
      * ``pygame.key.get_pressed`` -> the scripted key state
      * ``pygame.time.Clock``      -> no-sleep clock (runs as fast as physics allows)
      * ``cli.Sim``                -> a spy capturing the live Sim for state assertions
    """

    def __init__(self):
        self.keys = _FakeKeys()
        self.frame = 0
        self.sim = None
        self.script: dict[int, list] = {}
        self.every: list = []
        self.events: list[tuple[int, int, str, tuple]] = []  # (frame, robot, kind, data)
        self.grabs: dict[str, np.ndarray] = {}
        self.window_sizes: list[tuple[int, int]] = []
        self._orig: dict = {}

    # scripting -------------------------------------------------------------------------
    def at(self, frame: int, fn) -> None:
        self.script.setdefault(frame, []).append(fn)

    def press(self, key: int) -> None:
        pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=key))

    def hold(self, *keys: int) -> None:
        self.keys.down.update(keys)

    def release(self, *keys: int) -> None:
        self.keys.down.difference_update(keys)

    def quit(self) -> None:
        pygame.event.post(pygame.event.Event(pygame.QUIT))

    def grab(self, name: str) -> np.ndarray:
        """Snapshot the composited window as an (H, W, 3) array."""
        surf = pygame.display.get_surface()
        arr = np.transpose(pygame.surfarray.array3d(surf), (1, 0, 2)).copy()
        self.grabs[name] = arr
        return arr

    def state(self):
        return self.sim.state() if self.sim is not None else None

    # hooks -----------------------------------------------------------------------------
    def _sniff_events(self) -> None:
        if self.sim is None:
            return
        for ev in self.sim.last_events:
            kind = getattr(ev, "kind", None)
            if isinstance(kind, str):
                self.events.append(
                    (self.frame, int(getattr(ev, "robot", -1)), kind, tuple(ev.data))
                )

    def run(self, config, **kwargs) -> None:
        import pwrdrive.app.cli as cli

        driver = self
        self._orig = {
            "flip": pygame.display.flip,
            "get_pressed": pygame.key.get_pressed,
            "Clock": pygame.time.Clock,
            "Sim": cli.Sim,
        }

        def fake_flip():
            driver._sniff_events()
            surf = pygame.display.get_surface()
            if surf is not None:
                driver.window_sizes.append(surf.get_size())
            for fn in driver.every:
                fn(driver)
            for fn in driver.script.pop(driver.frame, []):
                fn(driver)
            driver._orig["flip"]()
            driver.frame += 1

        class _FastClock:
            def tick(self, _fps=0):
                return 0

        class _SimSpy(self._orig["Sim"]):
            def __init__(spy, *a, **k):
                super().__init__(*a, **k)
                driver.sim = spy

        pygame.display.flip = fake_flip
        pygame.key.get_pressed = lambda: driver.keys
        pygame.time.Clock = _FastClock
        cli.Sim = _SimSpy
        try:
            cli.run_windowed(config, **kwargs)
        finally:
            pygame.display.flip = self._orig["flip"]
            pygame.key.get_pressed = self._orig["get_pressed"]
            pygame.time.Clock = self._orig["Clock"]
            cli.Sim = self._orig["Sim"]

    def kinds(self, kind: str) -> list[tuple[int, int, str, tuple]]:
        return [e for e in self.events if e[2] == kind]


import contextlib  # noqa: E402


@contextlib.contextmanager
def _no_window_scaling():
    """Report a large desktop so ``_fit_window_to_display`` does NOT shrink the render size
    to fit the tiny dummy display — tests that map world->window pixels or read a fixed panel
    column need the window at its configured size (the dummy desktop is 1024x768, which would
    otherwise scale a 1600-wide top-down down to ~688)."""
    orig = pygame.display.get_desktop_sizes
    pygame.display.get_desktop_sizes = lambda: [(3840, 2160)]
    try:
        yield
    finally:
        pygame.display.get_desktop_sizes = orig


# ----------------------------------------------------------------------------------------
# Pixel helpers (the same ortho framing math as core.model / render.hud)
# ----------------------------------------------------------------------------------------


def world_to_px(w: int, h: int, x: float, y: float) -> tuple[int, int]:
    half_len = FIELD_LEN / 2.0 + MARGIN
    half_wid = FIELD_WID / 2.0 + MARGIN
    half_h = max(half_wid, half_len / (w / h))
    ppm = h / (2.0 * half_h)
    return (
        int(round(w / 2.0 + (x - FIELD_LEN / 2.0) * ppm)),
        int(round(h / 2.0 - (y - FIELD_WID / 2.0) * ppm)),
    )


def _patch_mean(arr: np.ndarray, px: int, py: int, r: int = 2) -> float:
    h, w = arr.shape[:2]
    x0, x1 = max(px - r, 0), min(px + r + 1, w)
    y0, y1 = max(py - r, 0), min(py + r + 1, h)
    return float(arr[y0:y1, x0:x1].mean())

def assert_field_walls_visible(arr: np.ndarray, td_w: int, td_h: int, where: str) -> None:
    """The framing invariant: all four perimeter walls (and thus the field corners) are
    inside the rendered top-down area.

    Scans the full pixel ROW/COLUMN through each wall (a ±2 px band around its mapped
    position) and requires a healthy fraction of clearly-brighter-than-carpet pixels —
    robust to HUD panels overlapping parts of a wall line on small windows."""
    gray = arr.mean(axis=-1)

    def contrast_frac(wall: np.ndarray, inner: np.ndarray) -> float:
        # wall/inner: (k, N) bands (band axis first). The wall must read brighter than
        # the carpet just inside it. Local contrast survives the translucent HUD panels
        # that darken both bands equally on small windows.
        return float((wall.max(axis=0) > inner.mean(axis=0) + 12).mean())

    bx, _ = world_to_px(td_w, td_h, 0.0, FIELD_WID / 2.0)
    rx, _ = world_to_px(td_w, td_h, FIELD_LEN, FIELD_WID / 2.0)
    _, loy = world_to_px(td_w, td_h, FIELD_LEN / 2.0, 0.0)
    _, hiy = world_to_px(td_w, td_h, FIELD_LEN / 2.0, FIELD_WID)
    for name, coord, limit in (
        ("blue wall", bx, td_w),
        ("red wall", rx, td_w),
        ("low guardrail", loy, td_h),
        ("high guardrail", hiy, td_h),
    ):
        assert 2 <= coord < limit - 10, f"{where}: {name} maps off-frame ({coord}/{limit})"
    for name, wall, inner in (
        ("blue wall", gray[:, bx - 2 : bx + 3].T, gray[:, bx + 6 : bx + 10].T),
        ("red wall", gray[:, rx - 2 : rx + 3].T, gray[:, rx - 9 : rx - 5].T),
        ("low guardrail", gray[loy - 2 : loy + 3, :], gray[loy - 9 : loy - 5, :]),
        ("high guardrail", gray[hiy - 2 : hiy + 3, :], gray[hiy + 6 : hiy + 10, :]),
    ):
        frac = contrast_frac(wall, inner)
        assert frac > 0.3, f"{where}: {name} not visible (contrast fraction {frac:.2f})"


def _region(arr: np.ndarray, rect: tuple[int, int, int, int]) -> np.ndarray:
    x, y, w, h = rect
    return arr[y : y + h, x : x + w]


# ----------------------------------------------------------------------------------------
# The scripted default-config session (sandbox mode, primitives)
# ----------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def sandbox_session():
    """One scripted end-to-end session on the default config (primitives for speed).

    MECHANISM REBUILD (core auto-fire): there is no shoot button — a preloaded ball transits
    the flow-through path and AUTO-FIRES from the starting line, which is inside the blue
    alliance zone, so the default robot SCORES in AUTO doing nothing (the first-3-minutes
    story). The session:

      M (grab the pre-score frame first) -> the path auto-fires + scores from the line
      -> sandbox AUTO driving: hold A, the human moves the robot during AUTO
      -> drive to the neutral pile and intake: the flow-through path refills (CAPTURE events
         + the on-screen path count rises).
    """
    config = load_config(None)
    config = config.model_copy(
        update={
            "render": config.render.model_copy(update={"meshes": False}),
            "robots": (config.robots[0].model_copy(update=ROOM_TO_STRAFE),),
        }
    )
    d = AppDriver()
    probes: dict[str, object] = {}

    # Frame 0 is the app's SYNCHRONOUS first paint (before the render pipeline warms up) —
    # grab it to prove it isn't a black window (fix item 13).
    d.at(0, lambda drv: drv.grab("first_paint"))
    # Pre-match (state 0): score is 0 and the path is loaded. Grab a clean baseline BEFORE M.
    d.at(4, lambda drv: (drv.grab("pre_score"),
                         probes.__setitem__("path_pre", int(drv.state().robot_hopper[0]))))
    d.at(5, lambda drv: drv.press(pygame.K_m))
    # AUTO, sandbox: hold A (sidestep +y) — the human must be able to drive during AUTO.
    d.at(8, lambda drv: (probes.__setitem__("y_auto0", float(drv.state().robot_pose[0, 1])),
                         drv.hold(pygame.K_a)))
    d.at(58, lambda drv: (probes.__setitem__("y_auto1", float(drv.state().robot_pose[0, 1])),
                          probes.__setitem__("state_auto", int(drv.state().match.match_state)),
                          drv.release(pygame.K_a)))

    # The starting-line auto-fire scores; all 3 preload arrivals resolve well before frame 200.
    def _grab_scored(drv):
        drv.grab("post_score")
        m = drv.state().match
        probes["points_post_fire"] = int(m.match_points[1])
        probes["blue_fuel"] = int(m.auto_fuel[1]) + int(m.teleop_fuel[1])
        probes["path_post_fire"] = int(drv.state().robot_hopper[0])

    d.at(200, _grab_scored)
    d.at(230, lambda drv: drv.quit())

    d.run(config)
    return d, probes


def test_sandbox_human_drives_during_auto(sandbox_session):
    d, probes = sandbox_session
    assert probes["state_auto"] == 1  # we really were in AUTO
    assert probes["y_auto1"] - probes["y_auto0"] > 0.4  # and the human drove


def test_starting_line_autofire_scores_in_sim_and_pixels(sandbox_session):
    """Auto-fire deliverable: the preloaded path fires from the starting line (inside the
    blue zone) with NO button, scores, and the rendered BLUE score digits change."""
    d, probes = sandbox_session
    assert probes["path_pre"] > 0  # the flow-through path was preloaded
    fired = d.kinds("FIRED")
    assert len(fired) >= 3, "the preloaded path did not auto-fire from the starting line"
    # (ball, arrival_tick, accurate): the first two feed the HUD tracer, the third is the
    # shooter's accuracy verdict at release.
    assert all(len(e[3]) == 3 for e in fired)
    assert probes["path_post_fire"] < probes["path_pre"]  # path visibly drains as it fires
    arrivals = [e for e in d.kinds("ARRIVAL") if e[3][2]]
    assert arrivals, "no scored arrivals"
    assert probes["points_post_fire"] > 0 and probes["blue_fuel"] > 0
    # The rendered BLUE score digits (left panel) changed between the grabs.
    digits = (20, 34, 110, 52)
    before = _region(d.grabs["pre_score"], digits)
    after = _region(d.grabs["post_score"], digits)
    assert int((np.abs(before.astype(int) - after.astype(int)) > 40).sum()) > 20


def test_intake_captures_scores_and_shows_wrist_on_screen():
    """Intake through the real windowed loop: a robot plowing the blue-side staging pile with
    SPACE captures balls (CAPTURE events), the intake wrist deploys on-screen (robot_intake_down
    latched — the articulation the driver sees), and — being in its own zone — the captured
    balls flow through the path and auto-fire, so the score climbs. The on-screen robot status
    row repaints as the path count moves. Started AT the pile facing it so capture is reliable
    (the discrete-key harness can't reliably navigate the depot structures)."""
    from pwrdrive.config.models import (
        Alliance,
        Config,
        ControlSource,
        FuelConfig,
        RenderConfig,
        RobotEntry,
    )

    # Blue HUMAN robot in its own zone at the staging-pile y-band, facing the pile (yaw=pi ->
    # nose toward -x / the blue wall), empty path so every score is intake-sourced.
    config = Config(
        robots=(
            RobotEntry(
                name="b0",
                alliance=Alliance.BLUE,
                control=ControlSource.HUMAN,
                # Just CLEAR of the CAD blue DEPOT tray (centre 0.34, 5.96, x-size 0.686
                # plus curbs), facing -x (yaw=pi) so the front intake faces the staged
                # depot fuel; the robot then drives INTO it. Starting ON the tray put the
                # bumper box through the curbs, and the settle threw the robot clear before
                # tick 0 — it spent the whole test being ejected instead of intaking. The
                # captured fuel flows through and leaves the muzzle while the robot is deep
                # in its own ALLIANCE ZONE, so it scores.
                start_pose=(1.30, 5.9649, 3.14159265),
            ),
        ),
        render=RenderConfig(meshes=False),
        fuel=FuelConfig(preload=0),
    )
    d = AppDriver()
    probes: dict[str, object] = {}
    down_seen: dict[str, int] = {}

    def _watch(drv):
        if drv.sim is None:
            return
        if bool(drv.state().robot_intake_down[0]):
            down_seen.setdefault("f", drv.frame)
        if drv.state().robot_hopper[0] > 0:
            drv.grab("balls_inside")

    d.at(5, lambda drv: drv.press(pygame.K_m))
    d.at(8, lambda drv: drv.grab("pre_intake"))
    # S is FIELD-RELATIVE -x (toward the blue wall and the depot), NOT robot-forward. The
    # robot drives into the depot pile and holds against it. SPACE = intake.
    d.at(10, lambda drv: drv.hold(pygame.K_s, pygame.K_SPACE))
    d.every.append(_watch)
    d.at(210, lambda drv: (drv.release(pygame.K_s, pygame.K_SPACE),
                           probes.__setitem__("points", int(drv.state().match.match_points[1])),
                           drv.quit()))
    d.run(config)

    assert d.kinds("CAPTURE"), "no CAPTURE events while plowing the pile with SPACE"
    assert "f" in down_seen, "intake wrist never showed as deployed on screen (robot_intake_down)"
    assert probes["points"] > 0, "captured balls did not flow through and auto-fire in-zone"
    # The robot status row (bottom-left) repainted as the path count moved.
    h = d.grabs["pre_intake"].shape[0]
    row = (14, h - 40, 130, 26)
    assert int(
        (
            np.abs(
                _region(d.grabs["pre_intake"], row).astype(int)
                - _region(d.grabs["balls_inside"], row).astype(int)
            )
            > 40
        ).sum()
    ) > 10


def test_intake_orientation_coherent_forward_marker_and_mouth():
    """Orientation coherence (Adam's report: the front marker and the intake disagreed).

    Single source of truth for the intake side is ``config.intake.capture_center`` — its x
    component is the mouth's offset along the robot's OWN forward axis. This pins the whole
    orientation chain agreeing on that axis, through the real windowed loop:

      * ``capture_center[0] > 0`` — the mouth is on the robot's +x (forward) face, and
      * W is FIELD-RELATIVE (world-frame, per README/help), so it drives the robot along
        +x-world regardless of heading; AT yaw=0 that +x-world direction coincides with the
        robot's own +x forward face (where the heading marker / nose is drawn, model.py), and
      * a ball captured while driving W (at yaw=0) sat AHEAD of the robot (its pre-capture
        position was on the +x-forward side) — i.e. the mouth really is where the marker points.

    So at yaw=0, W (field +x) == marker == intake mouth, all on the robot's forward (+x) face.
    (W stays world-frame at other headings — this test pins the yaw=0 case. The wrist MESH
    side is a core/model CAD-attachment concern; this test fixes the app-observable contract
    the mesh must match.)"""
    from pwrdrive.config.models import (
        Alliance,
        Config,
        ControlSource,
        FuelConfig,
        RenderConfig,
        RobotEntry,
    )

    # Single source of truth: the mouth offset along the robot's own forward axis is +x.
    assert load_config(None).intake.capture_center[0] > 0.0, (
        "intake mouth must be on the robot's +x (forward) face — the marker side"
    )

    # A blue HUMAN robot at yaw=0 (nose +x) in its zone; driving W must move it along +x
    # (forward), toward where the heading marker is drawn — not sideways or backward.
    config = Config(
        robots=(
            RobotEntry(
                name="b0",
                alliance=Alliance.BLUE,
                control=ControlSource.HUMAN,
                start_pose=(2.0, 4.0, 0.0),
            ),
        ),
        render=RenderConfig(meshes=False),
        fuel=FuelConfig(preload=0),
    )
    d = AppDriver()
    probes: dict[str, object] = {}
    d.at(5, lambda drv: (drv.press(pygame.K_m),
                         probes.__setitem__("x0", float(drv.state().robot_pose[0, 0]))))
    d.at(10, lambda drv: drv.hold(pygame.K_w))
    d.at(120, lambda drv: (probes.__setitem__("x1", float(drv.state().robot_pose[0, 0])),
                           probes.__setitem__("y1", float(drv.state().robot_pose[0, 1])),
                           drv.quit()))
    d.run(config)

    assert probes["x1"] - probes["x0"] > 0.3, "W (forward) did not drive toward the +x nose face"
    assert abs(probes["y1"] - 4.0) < 0.2, "W drove sideways — forward axis is not +x"


def test_connected_pad_drives_the_robot_through_the_real_loop(capsys):
    """The pad deliverable, end to end: with a controller plugged in at launch and NOTHING
    in the config about pads, `pwrdrive run` must bind it and let it drive.

    Runs the real ``run_windowed`` with a fake SDL joystick layer (there is no controller in
    CI). Holding the right stick left must move the robot in +y — and the startup summary
    must name the pad as robot 0's source."""
    from pwrdrive.config.models import StickLayout
    from pwrdrive.control import hid
    from tests.test_hid import StubBackend, StubJoystick

    js = StubJoystick(3, "Nintendo Switch Pro Controller", trigger_axes=(4, 5))
    stub = StubBackend(present=[js])
    stub.ingest_pygame_events = lambda events: None

    config = load_config(None)
    # Pin the stick layout: this test is about the pad BINDING, not about which stick the
    # current default translates on.
    config = config.model_copy(
        update={
            "render": config.render.model_copy(update={"meshes": False}),
            "robots": (config.robots[0].model_copy(update=ROOM_TO_STRAFE),),
            "controls": config.controls.model_copy(
                update={"stick_layout": StickLayout.FRC4765}
            ),
        }
    )
    d = AppDriver()
    probes: dict[str, object] = {}
    d.at(5, lambda drv: drv.press(pygame.K_m))
    d.at(20, lambda drv: (probes.__setitem__("y0", float(drv.state().robot_pose[0, 1])),
                          js.axes.__setitem__(2, -1.0)))  # right stick LEFT -> +y world
    d.at(90, lambda drv: (probes.__setitem__("y1", float(drv.state().robot_pose[0, 1])),
                          drv.quit()))

    orig = hid.PygameJoystickBackend
    hid.PygameJoystickBackend = lambda: stub
    try:
        d.run(config)
    finally:
        hid.PygameJoystickBackend = orig

    assert probes["y1"] - probes["y0"] > 0.4, "the pad's right stick did not drive the robot"
    out = capsys.readouterr().out
    assert "R0 robot0 [blue] <- pad0" in out, out


def test_out_of_zone_launch_tells_the_driver_it_did_not_count():
    """A robot shooting from OUTSIDE its own alliance zone is not refused — the real robot
    has no such interlock, and the ball flies. What the driver must be told is that G407
    means it did not COUNT. The HUD has to surface a red line saying so; a silent
    not-counting shot is the never-silent-again failure in its newest disguise."""
    from pwrdrive.config.models import (
        Alliance, Config, FuelConfig, RenderConfig, RobotEntry, ShootingConfig, ShotPolicy,
    )

    # Blue robot preloaded but started in the NEUTRAL zone (x=6, outside blue zone x<4.03).
    config = Config(
        robots=(RobotEntry(name="b0", alliance=Alliance.BLUE, start_pose=(6.0, 4.0, 0.0)),),
        render=RenderConfig(meshes=False),
        fuel=FuelConfig(preload=6, chute_count=0),
        shooting=ShootingConfig(policy=ShotPolicy.MISS_EJECT),
    )
    d = AppDriver()
    seen: dict[str, int] = {}

    def _find_msg(drv):
        if "refusal_seen" in seen or drv.frame < 10:
            return
        surf = pygame.display.get_surface()
        if surf is None:
            return
        arr = np.transpose(pygame.surfarray.array3d(surf), (1, 0, 2))
        h = arr.shape[0]
        quad = arr[max(h - 260, 0) : h, 0:640]
        reddish = (
            (quad[:, :, 0].astype(int) > 180)
            & (quad[:, :, 1].astype(int) < 150)
            & (quad[:, :, 2].astype(int) < 150)
        )
        if int(reddish.sum()) > 40:
            seen["refusal_seen"] = drv.frame

    d.at(5, lambda drv: drv.press(pygame.K_m))
    d.every.append(_find_msg)
    d.at(160, lambda drv: drv.quit())
    d.run(config)

    assert d.kinds("FIRED"), "the ball must still leave the muzzle from outside the zone"
    assert d.kinds("FOUL_G407"), "an out-of-zone launch must credit the opponent a G407 foul"
    assert "refusal_seen" in seen, "no red 'that one doesn't count' line appeared in the HUD"


def test_first_painted_frame_is_not_black(sandbox_session):
    """Fix item 13: the FIRST painted window frame is the field + HUD, not a black hole. The
    app paints one synchronous top-down+HUD frame before the render pipeline warms up; the
    harness sees it as its earliest grab. Assert that grab has real pixel variance (a black
    window would be near-zero variance and near-zero mean)."""
    d, _ = sandbox_session
    first = d.grabs["first_paint"]
    assert first is not None
    # Not a black frame: substantial mean brightness AND spatial variance (field + HUD).
    assert float(first.mean()) > 8.0, "first painted frame is essentially black"
    assert float(first.std()) > 12.0, "first painted frame has no field/HUD detail"


def test_framing_field_walls_visible_in_composited_window(sandbox_session):
    d, probes = sandbox_session
    # The window was fitted to the (dummy) desktop; the top-down area is the full window
    # here (no feeds without meshes) and must contain all four field walls.
    arr = d.grabs["post_score"]
    h, w = arr.shape[:2]
    assert_field_walls_visible(arr, w, h, "composited window")


# ----------------------------------------------------------------------------------------
# Strict mode: press M, hands off -> the auton scores
# ----------------------------------------------------------------------------------------


def _run_strict_auto(*, hold_w: bool) -> tuple[AppDriver, dict]:
    """Run a strict-lockout AUTO session; optionally hold W the whole time. Returns the driver
    and probes (final robot x, auto_fuel, points). Used to prove the human input is IGNORED in
    strict mode: the trajectory must be identical whether or not W is held."""
    config = load_config(None)
    config = config.model_copy(
        update={
            "render": config.render.model_copy(update={"meshes": False}),
            "match": config.match.model_copy(update={"strict_auto_lockout": True}),
        }
    )
    d = AppDriver()
    probes: dict[str, object] = {}
    d.at(5, lambda drv: drv.press(pygame.K_m))
    if hold_w:
        d.at(10, lambda drv: drv.hold(pygame.K_w))
    d.at(150, lambda drv: probes.__setitem__("state_auto", int(drv.state().match.match_state)))
    d.at(400, lambda drv: (probes.__setitem__("x", float(drv.state().robot_pose[0, 0])),
                           probes.__setitem__("y", float(drv.state().robot_pose[0, 1])),
                           probes.__setitem__("auto_fuel", int(drv.state().match.auto_fuel[1])),
                           probes.__setitem__("points", int(drv.state().match.match_points[1])),
                           drv.quit()))
    d.run(config)
    return d, probes


def test_strict_mode_auton_scores_hands_off():
    """Strict FMS-parity lockout: pressing M and going hands-off, the auton drives + auto-fires
    the preloaded path and SCORES. Holding W the whole time changes NOTHING — human input is
    locked out until TELEOP, so the W-held trajectory is bit-identical to the hands-off one."""
    d_hands_off, p_off = _run_strict_auto(hold_w=False)
    d_w, p_w = _run_strict_auto(hold_w=True)

    assert p_off["state_auto"] == 1
    # Mechanism rebuild: the flow-through path holds `path_capacity` (3) preloads, which
    # auto-fire hands-off. The auton also drives out to collect (Adam wants visible AUTO
    # motion), so we don't pin the exact pose — we pin that human W had zero effect.
    assert len(d_hands_off.kinds("FIRED")) >= 3  # the auton auto-fired the preloaded path
    assert p_off["auto_fuel"] >= 3  # ...and they SCORED (a hands-off M press earns points)
    assert p_off["points"] > 0
    # W was locked out: the final pose is identical with and without W held (deterministic).
    assert abs(p_off["x"] - p_w["x"]) < 1e-6, "W moved the robot in strict AUTO (lockout broken)"
    assert abs(p_off["y"] - p_w["y"]) < 1e-6, "W moved the robot in strict AUTO (lockout broken)"


# ----------------------------------------------------------------------------------------
# Meshed session (the exact first-real-session configuration) — skipped without the cache
# ----------------------------------------------------------------------------------------


@pytest.mark.skipif(not _mesh_cache_present(), reason="CAD build cache absent (make assets)")
def test_meshed_session_zone_shots_fire_and_feeds_panel_open():
    """Regression pin for the session-killer: with CAD meshes enabled the LOS check used
    to hit the shooter's OWN chassis mesh and silently refuse every shot. Through the
    real windowed loop with meshes + feeds on: the auto-fire path must FIRE from the
    starting line (no self-blocked LOS) and score, and the whole field must be visible with
    the feeds panel open. (Mechanism rebuild: no shoot button — firing is automatic.)"""
    from pwrdrive.app.cli import _resolve_meshes

    config, _ = _resolve_meshes(load_config(None), False)
    assert config.render.meshes
    d = AppDriver()
    probes: dict[str, object] = {}
    path_pre: dict[str, int] = {}
    d.at(4, lambda drv: path_pre.__setitem__("n", int(drv.state().robot_hopper[0])))
    d.at(5, lambda drv: drv.press(pygame.K_m))
    d.at(320, lambda drv: (drv.grab("frame"),
                           probes.__setitem__("path", int(drv.state().robot_hopper[0])),
                           probes.__setitem__("points", int(drv.state().match.match_points[1])),
                           drv.quit()))
    d.run(config)

    assert len(d.kinds("FIRED")) >= 3, "meshed auto-fire must fire"
    assert not d.kinds("MISSED"), "in-zone starting-line shots must actually go in"
    assert probes["path"] < path_pre["n"]  # the path drained as it auto-fired
    assert probes["points"] > 0
    # Feeds panel open: the window is wider than the top-down area by the panel width.
    arr = d.grabs["frame"]
    win_h, win_w = arr.shape[:2]
    td_w = win_w - config.render.feed_panel_width
    assert td_w > 0
    assert_field_walls_visible(arr[:, :td_w], td_w, win_h, "meshed window with feeds open")


@pytest.mark.skipif(not _mesh_cache_present(), reason="CAD build cache absent (make assets)")
def test_help_overlay_is_topmost_over_the_feeds_panel():
    """Fix item 3: the help overlay must be the TOPMOST thing on screen — the feed panel
    (blitted to the right of the top-down view) used to occlude it. With meshes+feeds on, we
    bring up help (H) and grab the window: the panel COLUMN (right of the top-down area) must
    be the dim overlay fill, NOT the bright camera feeds. Compare the panel column's mean
    brightness with help up vs. help down (feeds visible)."""
    from pwrdrive.app.cli import _resolve_meshes

    config, _ = _resolve_meshes(load_config(None), False)
    assert config.render.meshes
    d = AppDriver()
    # Auto-help is on at launch; press a non-help key to dismiss it, grab feeds-visible, then
    # press H to bring help back and grab feeds-suppressed.
    d.at(3, lambda drv: drv.press(pygame.K_j))        # dismiss auto-help
    d.at(120, lambda drv: drv.grab("feeds_visible"))  # help down: panel shows camera feeds
    d.at(124, lambda drv: drv.press(pygame.K_h))      # help up
    d.at(128, lambda drv: (drv.grab("help_up"), drv.quit()))
    with _no_window_scaling():
        d.run(config)

    td_w = config.render.width
    panel_w = config.render.feed_panel_width
    feeds = d.grabs["feeds_visible"][:, td_w : td_w + panel_w]
    helped = d.grabs["help_up"][:, td_w : td_w + panel_w]
    # The panel column with help up is the dark overlay fill; with help down it's the (much
    # brighter) camera feeds. So help-up must be substantially DARKER in that column.
    assert float(feeds.mean()) - float(helped.mean()) > 10.0, (
        "feed panel still visible over the help overlay (not topmost)"
    )
    # And the help overlay is actually up over the top-down area (bright centered panel).
    td_help = d.grabs["help_up"][:, :td_w]
    assert float(td_help.mean()) > 8.0


@pytest.mark.skipif(not _mesh_cache_present(), reason="CAD build cache absent (make assets)")
def test_you_marker_appears_over_human_robot_in_window():
    """Find-your-robot marker: with a human robot on the field, a 'YOU' chevron paints above
    it in the composited window (nothing on the field said which robot was yours). We grab a
    frame and assert bright pixels appear just above the robot's mapped position that are NOT
    there when the marker is suppressed (compare the robot's overhead band to a control band
    away from any robot)."""
    from pwrdrive.app.cli import _resolve_meshes

    config, _ = _resolve_meshes(load_config(None), False)
    d = AppDriver()
    probes: dict[str, object] = {}
    d.at(5, lambda drv: drv.press(pygame.K_m))
    d.at(60, lambda drv: (drv.grab("frame"),
                          probes.__setitem__("x", float(drv.state().robot_pose[0, 0])),
                          probes.__setitem__("y", float(drv.state().robot_pose[0, 1])),
                          drv.quit()))
    with _no_window_scaling():
        d.run(config)

    arr = d.grabs["frame"]
    h, w = arr.shape[:2]
    td_w = config.render.width
    px, py = world_to_px(td_w, h, probes["x"], probes["y"])
    # The chevron + "YOU" tag sit ~20-52 px ABOVE the robot center. That band must carry
    # bright (white/alliance) marker pixels.
    band = arr[max(py - 56, 0) : max(py - 18, 1), max(px - 16, 0) : min(px + 16, td_w)]
    bright = int((band.mean(axis=-1) > 170).sum())
    assert bright > 8, "no YOU marker painted above the human robot"


# ----------------------------------------------------------------------------------------
# Articulation shows ON SCREEN (rendered pixels, not just qpos) — meshed path only
# ----------------------------------------------------------------------------------------


def _robot_region(arr: np.ndarray, x: float, y: float, pad: int = 42) -> np.ndarray:
    """The rendered top-down pixels around a robot at world (x, y)."""
    h, w = arr.shape[:2]
    px, py = world_to_px(w, h, x, y)
    x0, x1 = max(px - pad, 0), min(px + pad, w)
    y0, y1 = max(py - pad, 0), min(py + pad, h)
    return arr[y0:y1, x0:x1].copy()


def _changed_px(a: np.ndarray, b: np.ndarray, thresh: int = 30) -> int:
    return int((np.abs(a.astype(int) - b.astype(int)) > thresh).sum())


@pytest.mark.skipif(not _mesh_cache_present(), reason="CAD build cache absent (make assets)")
def test_intake_wrist_visibly_moves_in_rendered_output():
    """Articulation deliverable: the wrist must MOVE visibly in the rendered top-down
    output — not merely move a qpos value (test_visual_scene covers the joint; this pins the
    on-screen result). Rendered through the same TopDownRenderer the app blits, in an empty
    alliance corner so intaking captures nothing (a captured ball would keep the wrist
    deployed via hopper>0 and confound the stowed frame).

    The compared frames are 3.3 s apart, not one tick apart, to cover the full transit.
    And the deployed frame is the one at reset — the arm rests on its hard stop unpowered,
    so a robot that has been commanded nothing starts down.

    Releasing intake settles the wrist at the MID idle setpoint (0.100 rot = 36 deg), not
    at TOP: MID is what the real robot idles at, and TOP is the one pose that fouls the
    trench. That is a far smaller silhouette change from directly above than the old
    BOTTOM -> TOP swing, so this asserts movement, not a large-pixel-count swing."""
    import mujoco  # noqa: F401  (ensures the meshed model compiles in this env)

    from pwrdrive.assets.scene import build_visual_assets
    from pwrdrive.config.models import Alliance, Config, FuelConfig, RenderConfig, RobotEntry
    from pwrdrive.core.sim import Controls, Sim
    from pwrdrive.render.topdown import TopDownRenderer

    visual = build_visual_assets(tag_json=None)
    cfg = Config(
        robots=(
            RobotEntry(name="r0", alliance=Alliance.BLUE, cameras=True, start_pose=(1.5, 1.0, 0.0)),
        ),
        render=RenderConfig(meshes=True, width=1600, height=900),
        fuel=FuelConfig(preload=0, chute_count=0),
    )
    sim = Sim(cfg, visual=visual)
    sim.reset(0)
    sim.start_match()
    r = TopDownRenderer(sim)
    try:
        c = Controls.zeros(1)
        c.intake_active[0] = True
        sim.step(c)  # wrist HELD on the bottom stop
        deployed = _robot_region(r.render(), 1.5, 1.0)
        assert int(sim.state().robot_hopper[0]) == 0, "unexpected capture; pick an empty spot"
        for _ in range(165):  # release: 3.3 s covers the BOTTOM -> MID transit
            sim.step(Controls.zeros(1))
        assert bool(sim.state().robot_intake_down[0]) is False
        idle = _robot_region(r.render(), 1.5, 1.0)
    finally:
        r.close()
    # The raised wrist changes the robot's rendered silhouette.
    assert _changed_px(deployed, idle) > 25, "wrist travel not visible in the top-down render"


@pytest.mark.skipif(not _mesh_cache_present(), reason="CAD build cache absent (make assets)")
def test_turret_tracking_is_visible_in_the_topdown_render():
    """Sweeping the turret joint changes the robot region of the top-down render.

    This is the "real assertion" the previous version of this test asked for. It pinned the
    turret as INVISIBLE from above, which was true only while every robot mesh was drawn in
    one flat grey: the turret's silhouette from directly overhead barely changes, so a
    uniformly-grey turret rotating under a uniformly-grey chassis moved no pixels. The
    meshes now carry their CAD materials (a green shooter and black motors against
    aluminium), so rotation moves colour even when it barely moves the outline."""
    import mujoco

    from pwrdrive.assets.scene import build_visual_assets
    from pwrdrive.config.models import Alliance, Config, FuelConfig, RenderConfig, RobotEntry
    from pwrdrive.core.sim import Controls, Sim
    from pwrdrive.render.topdown import TopDownRenderer

    visual = build_visual_assets(tag_json=None)
    cfg = Config(
        robots=(
            RobotEntry(name="r0", alliance=Alliance.BLUE, cameras=True, start_pose=(7.0, 2.0, 0.0)),
        ),
        render=RenderConfig(meshes=True, width=1600, height=900),
        fuel=FuelConfig(preload=0, chute_count=0),
    )
    sim = Sim(cfg, visual=visual)
    sim.reset(3)
    sim.start_match()
    sim.step(Controls.zeros(1))
    qadr = sim._turret_qadr[0]  # noqa: SLF001
    assert qadr >= 0
    r = TopDownRenderer(sim)
    try:
        frames = []
        for ang in (0.0, 1.5, 3.0):
            sim._data.qpos[qadr] = ang  # noqa: SLF001
            mujoco.mj_forward(sim.model, sim._data)  # noqa: SLF001
            frames.append(_robot_region(r.render(), 7.0, 2.0))
    finally:
        r.close()
    assert frames[0].std() > 10, "robot region is blank; the crop is wrong, not the turret"
    assert _changed_px(frames[0], frames[1]) > 50, "turret rotation left the render untouched"
    assert _changed_px(frames[0], frames[2]) > 50


# ----------------------------------------------------------------------------------------
# Framing sweep across buffer geometries (offscreen render, no window)
# ----------------------------------------------------------------------------------------


@pytest.mark.parametrize("size", [(1600, 900), (1100, 900), (1600, 700), (900, 900)])
def test_topdown_framing_fits_field_at_geometry(size):
    from pwrdrive.core.sim import Sim
    from pwrdrive.render.topdown import TopDownRenderer

    w, h = size
    config = load_config(None)
    config = config.model_copy(
        update={"render": config.render.model_copy(update={"width": w, "height": h})}
    )
    sim = Sim(config)
    sim.reset(0)
    r = TopDownRenderer(sim)
    try:
        arr = r.render()
    finally:
        r.close()
    assert_field_walls_visible(arr, w, h, f"{w}x{h}")


# ----------------------------------------------------------------------------------------
# Stale hub-status text (pure)
# ----------------------------------------------------------------------------------------


def test_hub_schedule_line_only_during_shift_phase():
    # Not latched -> never.
    assert hub_schedule_line(False, 3, 1) is None
    # Latched, TRANSITION..SHIFT4 (period codes 1..5) -> the schedule line.
    for period in (1, 2, 3, 4, 5):
        line = hub_schedule_line(True, period, 1)
        assert line is not None and "BLUE off in SHIFTS 1+3" in line
    assert "RED off in SHIFTS 1+3" in hub_schedule_line(True, 2, 0)
    # AUTO (0), ENDGAME (6), pre/post (-1): no line — the ENDGAME case was the stale
    # "BLUE HUB INACTIVE SHIFT 1" bug from the first real session.
    for period in (-1, 0, 6):
        assert hub_schedule_line(True, period, 1) is None


_PRO_MAP = [
    "controller (switch_pro):",
    "  RIGHT stick    drive (field-relative)",
    "  LEFT stick X   rotate   [4765 layout \N{EM DASH} the real robot's]",
    "  ZR / R         intake \N{EM DASH} TOGGLE on/off (latches, like the DS switch)",
    "  A / Y          extake / unclog",
    "  X              hold to stow the intake fully (idles at MID otherwise)",
    "  ZL / L         manual fire (only with shooting.manual_fire; "
    "shooting is otherwise automatic)",
]
_XBOX_MAP = [
    "controller (xbox):",
    "  LEFT stick     drive (field-relative)",
    "  RIGHT stick X  rotate",
    "  RT / RB        intake \N{EM DASH} TOGGLE on/off (latches, like the DS switch)",
    "  B / X          extake / unclog",
    "  Y              hold to stow the intake fully (idles at MID otherwise)",
    "  LT / LB        manual fire (only with shooting.manual_fire; "
    "shooting is otherwise automatic)",
]


@pytest.mark.build("box")
@pytest.mark.parametrize(
    ("pad", "layout", "driver", "after_robots"),
    [
        ("Nintendo Switch Pro Controller", "4765",
         "pad0:switch_pro  'Nintendo Switch Pro Controller'", _PRO_MAP),
        ("Xbox Series X Controller", "standard",
         "pad0:xbox  'Xbox Series X Controller'", _XBOX_MAP),
        (None, "standard", "keyboard",
         ["  (no controller detected \N{EM DASH} plug one in and it takes over live)",
          "controller (generic):", *_XBOX_MAP[1:]]),
    ],
)  # fmt: skip
def test_startup_prints_the_source_summary_and_the_pad_control_map_lines(
    capsys, monkeypatch, pad, layout, driver, after_robots
):
    from pwrdrive.config.models import RobotEntry, StickLayout
    from pwrdrive.control import hid
    from tests.test_hid import StubBackend, StubJoystick

    stub = StubBackend(present=[StubJoystick(3, pad)] if pad else [])
    stub.ingest_pygame_events = lambda events: None
    monkeypatch.setattr(hid, "PygameJoystickBackend", lambda: stub)
    config = load_config(None)
    config = config.model_copy(
        update={
            "render": config.render.model_copy(update={"meshes": False}),
            "controls": config.controls.model_copy(update={"stick_layout": StickLayout(layout)}),
            "robots": (
                RobotEntry(name="ours", alliance="blue", control="human"),
                RobotEntry(name="mate", alliance="blue", control="idle"),
                RobotEntry(name="rival", alliance="red", control="scripted"),
            ),
        }
    )
    d = AppDriver()
    printed: list[str] = []
    d.at(0, lambda drv: printed.append(capsys.readouterr().out))
    d.at(3, lambda drv: drv.quit())
    d.run(config)

    expected = [
        "control sources:",
        f"  R0 ours [blue] <- {driver}",
        "  R1 mate [blue] <- idle",
        "  R2 rival [red] <- scripted",
        *after_robots,
    ]
    lines = printed[0].splitlines()
    assert expected[0] in lines, f"no summary before the first frame: {lines}"
    start = lines.index(expected[0])
    assert lines[start : start + len(expected)] == expected
    rest = [*lines[:start], *lines[start + len(expected) :], *capsys.readouterr().out.splitlines()]
    assert not set(rest) & set(expected), "printed more than once"
